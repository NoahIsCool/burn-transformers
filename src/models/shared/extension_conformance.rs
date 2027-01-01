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
//! | all activations and the logits in F16 and BF16, with a replacement in every block | one stateless pass, up to rounding |
//! | the cache, when a layer withholds an activation that a hook needs | the cache before that pass |
//!
//! The rows about cached passes include the cache itself. All layers of a decode state hold
//! the same tokens, so a pass has to fill the part of a replaced attention too, in the dtype
//! of the others.
//!
//! [`assert_layers_with_memory_conform`] checks layers that keep a state of their own beside
//! that of the model, and [`assert_copied_attentions_conform`] the copies of a model's own
//! attentions.

use core::{cell::RefCell, marker::PhantomData, num::NonZeroUsize};

use burn::{
    module::{Module, ModuleDisplay},
    tensor::{Tensor, backend::Backend},
};

use super::{
    expert_conformance::{Model, Rows, logits},
    hook_conformance::{
        HookCase, assert_cached_hooks_conform, assert_half_precision_captures_conform,
        assert_late_failures_leave_the_cache, assert_rearranged_caches_conform,
    },
    test_support::{TestBackend, deterministic_parameters, floats, max_gap},
};
use crate::{
    Result,
    architecture::HookedCausalLanguageModel,
    attention::GroupedQueryAttentionConfig,
    cache::CacheConfig,
    extension::{
        AttentionLayer, ExtendedModel, KeyValueState, LayerStep, SequenceLayer, TokenLayer,
    },
    intervention::{Axis, Component, Hooks, Layer, Point, PointInfo, Stack},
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

/// A layer that returns its input and lists an activation which it never shows.
#[derive(Module, Debug)]
struct Silent<B: Backend> {
    /// Keeps the backend; the layer has no parameters.
    backend: PhantomData<B>,
}

impl<B: Backend> Silent<B> {
    /// The activation that `layer` withholds.
    fn withheld(layer: Layer) -> Point<3> {
        layer.point("withheld", [Axis::Batch, Axis::Token, Axis::Channel])
    }
}

impl<B: Backend> TokenLayer for Silent<B> {
    /// Any backend.
    type Backend = B;

    /// Lists the withheld activation.
    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        vec![Self::withheld(layer).info()]
    }

    /// Returns its input.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        _step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        Ok(hidden)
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
        assert_half_precision_captures_conform(&replaced, &case);
    }

    let mut silent = ExtendedModel::new(model.clone());
    let layer = Silent {
        backend: PhantomData,
    };
    let layer = silent.insert(Layer::decoder(0).residual_post(), layer);
    let withheld = Silent::<TestBackend>::withheld(layer.unwrap());
    assert_late_failures_leave_the_cache(&silent, &case, &withheld);
}

/// Adds to every state what an attention of its own reads from the row's tokens so far.
#[derive(Module, Debug)]
struct Recall<B: Backend> {
    /// The attention, whose keys and values are the layer's memory.
    attention: AttentionLayer<B>,
}

impl<B: Backend> SequenceLayer for Recall<B> {
    /// Any backend.
    type Backend = B;
    /// That of the attention.
    type State = KeyValueState<B>;

    /// Creates the state of the attention.
    fn new_state(&self, cache: &CacheConfig, device: &B::Device) -> Result<KeyValueState<B>> {
        self.attention.new_state(cache, device)
    }

    /// Lists the points of the attention.
    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        self.attention.activation_points(layer)
    }

    /// Attends and adds the result to the input.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        state: Option<&mut KeyValueState<B>>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let read = self.attention.forward(hidden.clone(), state, step)?;
        Ok(hidden + read)
    }
}

/// Checks layers that remember earlier tokens, beside the cache of the model.
///
/// One layer takes the place of the first block's attention and reads the latest three tokens.
/// The other follows the second block and reads all of them. Their states have to go along when
/// rows of the cache move or lose tokens, of which row `i` keeps the first `kept[i]`; see
/// [`assert_rearranged_caches_conform`]. `rows` and `prompt` are as in
/// [`assert_components_conform`].
pub(crate) fn assert_layers_with_memory_conform<M>(
    model: &M,
    rows: &Rows,
    prompt: usize,
    kept: [usize; 3],
) where
    M: HookedCausalLanguageModel<TestBackend> + ModuleDisplay,
{
    let catalog = model.cached_activation_points().unwrap();
    let embedding = Stack::Decoder.embedding().info();
    let embedding = catalog.iter().find(|point| **point == embedding);
    let width = embedding.unwrap().size(Axis::Channel).unwrap();
    let recall = |seed, window| {
        let config = GroupedQueryAttentionConfig::new(width, 4, 2, 4);
        let attention = config.init(&Default::default()).unwrap();
        let mut attention = AttentionLayer::new(deterministic_parameters(attention, seed));
        attention.window = window;
        Recall { attention }
    };
    let extended = |window| {
        let mut model = ExtendedModel::new(model.clone());
        let replaced = model.replace(Layer::decoder(0).attention(), recall(1, window));
        replaced.unwrap();
        let place = Layer::decoder(1).residual_post();
        model.insert(place, recall(2, None)).unwrap();
        model
    };

    let rows = rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let case = HookCase::new(&rows, prompt);
    let model = extended(NonZeroUsize::new(3));
    let untracked = assert_cached_hooks_conform(&model, &case);
    assert!(untracked.is_empty(), "{untracked:?}");
    assert_half_precision_captures_conform(&model, &case);
    // A state with a window has forgotten what the next token of a shorter row reads.
    assert_rearranged_caches_conform(&extended(None), kept);
}

/// Checks a model in which copies of its attentions take the place of the originals.
///
/// `copies` holds one for each block. The model must return what it did, with all activations of
/// a complete pass in cached ones, although the copies store their keys themselves. `rows` and
/// `prompt` are as in [`assert_components_conform`].
pub(crate) fn assert_copied_attentions_conform<M>(
    model: &M,
    copies: impl IntoIterator<Item = AttentionLayer<TestBackend>>,
    rows: &Rows,
    prompt: usize,
) where
    M: HookedCausalLanguageModel<TestBackend> + Model<TestBackend> + ModuleDisplay,
{
    let mut copied = ExtendedModel::new(model.clone());
    for (block, copy) in copies.into_iter().enumerate() {
        let original = Layer::decoder(block).attention();
        copied.replace(original, copy).unwrap();
    }
    assert_eq!(copied.layers().len(), model.num_layers());
    let expected = floats(logits(model, rows, &mut Hooks::new()));
    let actual = floats(logits(&copied, rows, &mut Hooks::new()));
    let gap = max_gap(&actual, &expected);
    assert!(gap <= TOLERANCE, "copies compute something else: {gap:e}");

    let rows = rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let case = HookCase::new(&rows, prompt);
    let untracked = assert_cached_hooks_conform(&copied, &case);
    assert!(untracked.is_empty(), "{untracked:?}");
    assert_half_precision_captures_conform(&copied, &case);
}
