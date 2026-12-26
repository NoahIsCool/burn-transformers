//! Added layers in whole models of any family, around every computation and in its place.
//!
//! [`HookedModel::components`](crate::architecture::HookedModel::components) lists the
//! computations that a model offers to an [`ExtendedModel`]. [`assert_components_conform`]
//! checks every one of them:
//!
//! | what | against |
//! | --- | --- |
//! | logits with a wrapper | edits of the original at the component's input and output |
//! | logits with a replacement | an edit of the component's output, computed from its input |
//! | the final states of a pass in stages, with either layer | those of the complete pass |
//! | all activations and the logits of cached passes, with many layers | one stateless pass |
//!
//! The last row includes the cache itself. All layers of a decode state hold the same
//! tokens, so a pass has to fill the part of a replaced attention too.

use core::{cell::RefCell, marker::PhantomData};

use burn::{
    module::{Module, ModuleDisplay},
    tensor::{Tensor, backend::Backend},
};

use super::{
    expert_conformance::{Model, Rows, logits},
    hook_conformance::{HookCase, assert_cached_hooks_conform},
    test_support::{TestBackend, floats, max_gap},
};
use crate::{
    Result,
    architecture::HookedCausalLanguageModel,
    extension::{ExtendedModel, LayerStep, TokenLayer},
    intervention::{Component, Hooks},
};

/// Largest accepted difference of two logits.
const TOLERANCE: f32 = 2e-5;

/// A layer without parameters, for a place around a computation or instead of it.
#[derive(Module, Debug)]
pub(crate) struct Detour<B: Backend> {
    /// Whether the original computation runs inside the layer.
    #[module(skip)]
    around: bool,
    /// Keeps the backend.
    backend: PhantomData<B>,
}

impl<B: Backend> Detour<B> {
    /// Runs the computation on [`enter`] of its input and returns [`leave`] of its output.
    pub(crate) const AROUND: Self = Self {
        around: true,
        backend: PhantomData,
    };

    /// Returns [`bend`] of its input, and runs nothing else.
    pub(crate) const INSTEAD: Self = Self {
        around: false,
        backend: PhantomData,
    };
}

impl<B: Backend> TokenLayer for Detour<B> {
    /// Any backend.
    type Backend = B;

    /// Evaluates the layer's variant.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        if self.around {
            step.original(enter(hidden)).map(leave)
        } else {
            Ok(bend(hidden))
        }
    }
}

// None of these functions makes its input smaller: the checks require that every
// activation still has an effect behind all layers.

/// What a wrapper hands to the computation inside it: `3 h / 2 + 0.1`.
fn enter<B: Backend>(hidden: Tensor<B, 3>) -> Tensor<B, 3> {
    hidden * 1.5 + 0.1
}

/// What a wrapper makes of the result: `5 y / 4 - 0.2`.
fn leave<B: Backend>(output: Tensor<B, 3>) -> Tensor<B, 3> {
    output * 1.25 - 0.2
}

/// What a replacement computes: `h + h² / 4`.
fn bend<B: Backend>(hidden: Tensor<B, 3>) -> Tensor<B, 3> {
    hidden.clone() + hidden.clone() * hidden * 0.25
}

/// A model with some [`Detour`]s.
type Extended<M> = ExtendedModel<TestBackend, M, Detour<TestBackend>>;

/// Extends a copy of `model` with a layer around each component, or in its place.
fn detoured<M>(model: &M, components: &[Component], layer: &Detour<TestBackend>) -> Extended<M>
where
    M: HookedCausalLanguageModel<TestBackend> + ModuleDisplay,
{
    let mut model = ExtendedModel::new(model.clone());
    for &component in components {
        let added = if layer.around {
            model.wrap(component, layer.clone())
        } else {
            model.replace(component, layer.clone())
        };
        added.unwrap_or_else(|error| panic!("{component}: {error}"));
    }
    model
}

/// Runs the blocks of `model` one by one, and requires the final states of its complete pass.
fn assert_stages_agree<M: Model<TestBackend>>(context: &str, model: &M, rows: &Rows) {
    use super::expert_conformance::{input, valid};

    let tokens = |states: Tensor<TestBackend, 3>| {
        let width = states.dims()[2];
        let states = floats(states);
        let states = states.chunks(width).zip(valid(rows).concat());
        let states = states.filter_map(|(state, valid)| valid.then_some(state));
        states.collect::<Vec<_>>().concat()
    };
    let mut hooks = Hooks::new();
    let expected = hooks.capture(model.stack().final_norm());
    logits(model, rows, &mut hooks);
    let mut state = model.embed(input(rows)).unwrap();
    for block in 0..model.num_layers() {
        state = model.run_layers(state, block..block + 1).unwrap();
    }
    let actual = tokens(model.normalize(state).unwrap().hidden);
    let gap = max_gap(&actual, &tokens(hooks.get(&expected).unwrap()));
    assert!(gap <= TOLERANCE, "{context} in stages: {gap:e}");
}

/// Checks every computation that `model` offers; see the module documentation.
///
/// `rows` is a batch with or without padding, whose first `prompt` columns the cached
/// passes read at once. Every row needs a token in the last of these columns.
pub(crate) fn assert_components_conform<M>(model: &M, rows: &Rows, prompt: usize)
where
    M: HookedCausalLanguageModel<TestBackend> + Model<TestBackend> + ModuleDisplay,
{
    let components = model.components().unwrap();
    assert!(!components.is_empty(), "the model offers no computation");
    let untouched = floats(logits(model, rows, &mut Hooks::new()));
    let assert_equal = |component: &Component, layer, edits: &mut Hooks<'_, TestBackend>| {
        let expected = floats(logits(model, rows, edits));
        let model = detoured(model, &[*component], &layer);
        let actual = floats(logits(&model, rows, &mut Hooks::new()));
        let gap = max_gap(&actual, &expected);
        assert!(gap <= TOLERANCE, "{component}, {layer:?}: {gap:e}");
        let gap = max_gap(&actual, &untouched);
        assert!(
            gap > 1e-3,
            "{component}, {layer:?} changed nothing: {gap:e}"
        );
        assert_stages_agree(&format!("{component}, {layer:?}"), &model, rows);
    };
    for component in &components {
        let mut edits = Hooks::new();
        edits.edit(component.input(), enter);
        edits.edit(component.output(), leave);
        assert_equal(component, Detour::AROUND, &mut edits);

        let input = RefCell::new(None);
        let mut edits = Hooks::new();
        edits.observe(component.input(), |hidden| {
            input.replace(Some(hidden));
        });
        edits.edit(component.output(), |_| {
            bend(input.take().expect("a component reads its input first"))
        });
        assert_equal(component, Detour::INSTEAD, &mut edits);
    }

    let rows = rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let case = HookCase::new(&rows, prompt);
    let wrapped = detoured(model, &components, &Detour::AROUND);
    assert!(assert_cached_hooks_conform(&wrapped, &case).is_empty());
    // Each turn replaces one computation of every layer, a different one in neighbours.
    let layers = components.chunk_by(|one, next| one.layer() == next.layer());
    let layers = layers.collect::<Vec<_>>();
    let turns = layers.iter().map(|parts| parts.len()).max().unwrap_or(0);
    for turn in 0..turns {
        let parts = layers.iter().enumerate();
        let parts = parts.filter_map(|(index, parts)| parts.get((index + turn) % turns));
        let parts = parts.copied().collect::<Vec<_>>();
        let replaced = detoured(model, &parts, &Detour::INSTEAD);
        let untracked = assert_cached_hooks_conform(&replaced, &case);
        assert!(untracked.is_empty(), "{parts:?}: {untracked:?}");
    }
}
