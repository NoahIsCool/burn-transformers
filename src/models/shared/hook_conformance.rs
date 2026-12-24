//! The contract of cached hook passes, checked for any causal family.
//!
//! Hooks must not notice a decode cache. Processing a text in passes (a prompt in
//! one or more chunks, then one token at a time) with a set of actions has to give
//! what one stateless hooked pass over the complete text gives with the same
//! actions: the same captures, the same effect of every edit on every later token,
//! and the same logits and hidden states. [`assert_cached_hooks_conform`] checks
//! this for every point of a model's catalog:
//!
//! | Check | Reference |
//! |---|---|
//! | the order in which a pass emits its points | the catalog |
//! | captures of every point, with fused and with materialized attention | captures of the stateless pass |
//! | an edit at each kind of point, limited to some tokens | the same edit in the stateless pass |
//! | attention knockout by key and head, and replayed activations | the same actions in the stateless pass |
//! | a failing edit at every point | a cache that never saw the failed call |
//!
//! Further functions check the same contract for
//!
//! - random actions on random texts ([`assert_random_actions_conform`]),
//! - half-precision copies of a model ([`assert_half_precision_hooks_conform`]),
//! - complete greedy generations, whose text the stateless pass reads afterwards
//!   ([`assert_generation_hooks_conform`]),
//! - [`ForwardOptions::attentions`] ([`assert_cached_attentions_conform`]), and
//! - gradients that reach activations of earlier passes through the cache
//!   (`assert_cached_gradients_conform`).
//!
//! Scores need care: a stateless pass scores every key before its causal mask
//! hides the later ones, while a cached pass never sees them. Scores are therefore
//! compared only at links whose stateless probability is positive.

use core::ops::Range;
use std::{cell::RefCell, iter};

use burn::{
    module::{ModuleMapper, Param},
    tensor::{DType, Tensor, TensorData, backend::Backend},
};
use proptest::{prelude::*, sample::Index};

use super::test_support::{TestBackend, register_failing_edit};
use crate::{
    CausalGenerationRequest, CausalLmInput, CausalLmOutput, DecodeInput, Error, ForwardOptions,
    GenerationConfig, LogitsSelection, Result,
    architecture::{DecodeState, HookedCausalLanguageModel, TokenMask, bool_tensor_from_values},
    cache::CacheConfig,
    generation::generate_causal_with_hooks,
    intervention::{
        Axis, DynamicActivation, DynamicCapture, Hooks, Layer, Point, PointInfo, SequencePlan,
        Stack,
        random_actions::{RandomAction, Text},
    },
};

/// Hook collection on the test backend.
type TestHooks<'a> = Hooks<'a, TestBackend>;

/// One text and the way it is split into passes.
#[derive(Clone, Debug)]
pub(crate) struct HookCase {
    /// Complete rows of equal width; `None` is a column without a token.
    rows: Vec<Vec<Option<i64>>>,
    /// Columns of the prompt.
    prompt: usize,
    /// Largest number of prompt columns per pass.
    chunk: usize,
    /// Largest number of later columns per pass; one, as in generation, by default.
    step: usize,
    /// Number of leading passes that run without hooks, before the sequence starts.
    plain: usize,
    /// Cache capacity per row.
    capacity: usize,
    /// Largest accepted difference, relative above one.
    tolerance: f32,
}

impl HookCase {
    /// Describes `rows` whose first `prompt` columns are processed in one pass.
    pub(crate) fn new(rows: &[&[Option<i64>]], prompt: usize) -> Self {
        let columns = rows[0].len();
        assert!(rows.iter().all(|row| row.len() == columns) && prompt <= columns);
        Self {
            rows: rows.iter().map(|row| row.to_vec()).collect(),
            prompt,
            chunk: prompt,
            step: 1,
            plain: 0,
            capacity: columns,
            tolerance: 2e-5,
        }
    }

    /// Continues after the prompt in passes of at most `step` columns.
    pub(crate) fn stepped(mut self, step: usize) -> Self {
        self.step = step;
        self
    }

    /// Processes the prompt in passes of at most `chunk` columns.
    pub(crate) fn chunked(mut self, chunk: usize) -> Self {
        self.chunk = chunk;
        self
    }

    /// Accepts differences up to `tolerance`, relative above one.
    pub(crate) fn with_tolerance(mut self, tolerance: f32) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Returns the number of columns.
    fn columns(&self) -> usize {
        self.rows[0].len()
    }

    /// Returns the column ranges of the passes.
    fn passes(&self) -> Vec<Range<usize>> {
        let chunks = (0..self.prompt)
            .step_by(self.chunk)
            .map(|start| start..(start + self.chunk).min(self.prompt));
        let steps = (self.prompt..self.columns())
            .step_by(self.step)
            .map(|start| start..(start + self.step).min(self.columns()));
        chunks.chain(steps).collect()
    }

    /// Returns the columns that are cached when the hooked sequence starts.
    fn cached(&self) -> usize {
        let plain = &self.passes()[..self.plain];
        plain.last().map_or(0, |columns| columns.end)
    }

    /// Returns which rows hold a token in `columns`.
    fn active(&self, columns: &Range<usize>) -> Vec<bool> {
        self.rows
            .iter()
            .map(|row| row[columns.clone()].iter().any(Option::is_some))
            .collect()
    }

    /// Returns the row-major validity of `columns`.
    fn valid(&self, columns: Range<usize>) -> Vec<Vec<bool>> {
        self.rows
            .iter()
            .map(|row| row[columns.clone()].iter().map(Option::is_some).collect())
            .collect()
    }

    /// Builds the model input of `columns`, masked when a column lacks a token.
    fn input<B: Backend>(&self, columns: Range<usize>) -> CausalLmInput<B> {
        let width = columns.len();
        let tokens = self
            .rows
            .iter()
            .flat_map(|row| row[columns.clone()].iter().map(|token| token.unwrap_or(0)))
            .collect::<Vec<_>>();
        let shape = [self.rows.len(), width];
        let device = Default::default();
        let input = CausalLmInput::new(Tensor::from_data(TensorData::new(tokens, shape), &device));
        let valid = self.valid(columns).concat();
        if valid.iter().all(|&valid| valid) {
            return input;
        }
        input.with_mask(TokenMask::new(bool_tensor_from_values(
            valid, shape, &device,
        )))
    }
}

/// Draws rows of up to nine columns with padding anywhere, and a way to split them into passes.
///
/// Every row holds a token somewhere, because stateless passes require one. Some
/// leading passes may run before the hooked sequence, which still gets a token.
pub(crate) fn random_cases(vocabulary: usize) -> impl Strategy<Value = HookCase> {
    let token = 0..i64::try_from(vocabulary).unwrap();
    let shape = (1_usize..4, 2_usize..10);
    shape.prop_flat_map(move |(batch, columns)| {
        let row = prop::collection::vec(prop::option::weighted(0.75, token.clone()), columns);
        let row = (row, 0..columns, token.clone()).prop_map(|(mut row, column, token)| {
            row[column] = row[column].or(Some(token));
            row
        });
        let rows = prop::collection::vec(row, batch);
        let split = (1..=columns, 1..=columns, 1..=columns);
        (rows, split, any::<Index>()).prop_map(move |(rows, (prompt, chunk, step), plain)| {
            let mut case = HookCase {
                rows,
                prompt,
                chunk,
                step,
                plain: 0,
                capacity: columns,
                tolerance: 2e-5,
            };
            let passes = case.passes();
            case.plain = plain.index(passes.len());
            while !case.active(&(case.cached()..columns)).contains(&true) {
                case.plain -= 1;
            }
            case
        })
    })
}

/// Requests everything that a pass returns, except attention probabilities.
fn all_outputs() -> ForwardOptions {
    ForwardOptions {
        logits: LogitsSelection::All,
        hidden_states: true,
        ..ForwardOptions::default()
    }
}

/// Runs the complete text in one stateless pass.
fn stateless<B: Backend, M: HookedCausalLanguageModel<B>>(
    model: &M,
    case: &HookCase,
    hooks: &mut Hooks<'_, B>,
) -> Result<CausalLmOutput<B>> {
    model.forward_with_hooks(case.input(0..case.columns()), &all_outputs(), hooks)
}

/// The outputs of consecutive passes, each with the columns it covers.
type Outputs<B> = Vec<(Range<usize>, CausalLmOutput<B>)>;

/// Runs the text in the case's passes and returns the outputs of the hooked ones.
fn in_passes<B: Backend, M: HookedCausalLanguageModel<B>>(
    model: &M,
    case: &HookCase,
    hooks: &mut Hooks<'_, B>,
) -> Result<Outputs<B>> {
    let device = Default::default();
    let batch = case.rows.len();
    let config = CacheConfig::new(batch, case.capacity)?;
    let mut state = model.new_decode_state_for(config, &device)?;
    let mut passes = case.passes();
    let hooked = passes.split_off(case.plain);
    for columns in passes {
        if case.active(&columns).contains(&true) {
            run_pass(model, case, columns, &mut state, &mut Hooks::new())?;
        }
    }
    let mut plan = SequencePlan::new(case.columns());
    if case.cached() > 0 {
        plan = plan.after_prompt(&case.valid(0..case.cached()).concat(), batch)?;
    }
    hooks.run_passes(model.cached_activation_points()?, plan, |hooks| {
        let mut outputs = Vec::new();
        for columns in hooked {
            let active = case.active(&columns);
            if !active.contains(&true) {
                hooks.skip_columns(columns.len())?;
                continue;
            }
            let output = run_pass(model, case, columns.clone(), &mut state, hooks)?;
            outputs.push((columns, output));
        }
        Ok(outputs)
    })
}

/// Runs one pass: `prefill` for prompt columns in which every row holds a token, else `decode`.
fn run_pass<B: Backend, M: HookedCausalLanguageModel<B>>(
    model: &M,
    case: &HookCase,
    columns: Range<usize>,
    state: &mut M::State,
    hooks: &mut Hooks<'_, B>,
) -> Result<CausalLmOutput<B>> {
    let whole = columns.end <= case.prompt && !case.active(&columns).contains(&false);
    let input = case.input(columns);
    if whole {
        model.prefill_with_hooks(input, state, &all_outputs(), hooks)
    } else {
        model.decode_with_hooks(continuation(input), state, &all_outputs(), hooks)
    }
}

/// Turns prompt input into decode input; positions continue from the cache.
fn continuation<B: Backend>(input: CausalLmInput<B>) -> DecodeInput<B> {
    DecodeInput {
        token_ids: input.token_ids,
        token_mask: input.token_mask,
        position_ids: None,
    }
}

/// Reads a tensor of any floating dtype as row-major F32 values.
fn host<const D: usize>(tensor: Tensor<TestBackend, D>) -> Vec<f32> {
    tensor.into_data().convert::<f32>().to_vec().unwrap()
}

/// Asserts elementwise agreement wherever `relevant` holds.
fn assert_agrees(
    context: &str,
    actual: &[f32],
    expected: &[f32],
    tolerance: f32,
    relevant: impl Fn(usize) -> bool,
) {
    assert_eq!(actual.len(), expected.len(), "{context}: size");
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let gap = (actual - expected).abs();
        assert!(
            !relevant(index) || gap <= tolerance * expected.abs().max(1.0),
            "{context}: element {index} is {actual}, expected {expected}"
        );
    }
}

/// Names everything an output returns per token, each `[batch, token, channel]`.
fn returned<B: Backend>(output: &CausalLmOutput<B>) -> Vec<(String, Tensor<B, 3>)> {
    let last = output.final_hidden_state.iter();
    let last = last.map(|state| ("final hidden state".to_string(), state.clone()));
    let states = output.hidden_states.iter().enumerate();
    let states = states.map(|(index, state)| (format!("hidden state {index}"), state.clone()));
    iter::once(("logits".to_string(), output.logits.clone()))
        .chain(last)
        .chain(states)
        .collect()
}

/// Asserts that every pass returns what the stateless pass does wherever a row holds a token.
fn assert_outputs_agree(
    context: &str,
    case: &HookCase,
    actual: Outputs<TestBackend>,
    expected: &CausalLmOutput<TestBackend>,
) {
    let expected = returned(expected);
    for (columns, output) in actual {
        let valid = case.valid(columns.clone()).concat();
        let output = returned(&output);
        assert_eq!(output.len(), expected.len(), "{context}: returned states");
        for ((name, actual), (_, expected)) in output.into_iter().zip(&expected) {
            let channels = expected.dims()[2];
            let expected = expected.clone().narrow(1, columns.start, columns.len());
            assert_eq!(actual.dtype(), expected.dtype(), "{context}: {name}");
            assert_agrees(
                &format!("{context}: {name} of columns {columns:?}"),
                &host(actual),
                &host(expected),
                case.tolerance,
                |index| valid[index / channels],
            );
        }
    }
}

/// Host copy of a captured activation of any rank.
struct Captured {
    /// The captured point.
    point: PointInfo,
    /// Row-major values.
    values: Vec<f32>,
    /// Dimensions in the order of the point's axes.
    shape: Vec<usize>,
    /// Element type of the activation.
    dtype: DType,
}

/// Registers a capture of every listed point.
fn capture_all(hooks: &mut TestHooks<'_>, points: &[PointInfo]) -> Vec<DynamicCapture> {
    points
        .iter()
        .map(|point| hooks.capture_dynamic(point.clone()))
        .collect()
}

/// Reads captures to the host.
fn read_all(hooks: &TestHooks<'_>, captures: &[DynamicCapture]) -> Vec<Captured> {
    captures
        .iter()
        .map(|capture| {
            let DynamicActivation { values, shape } = hooks
                .get_dynamic(capture)
                .unwrap_or_else(|error| panic!("{}: {error}", capture.point().name));
            Captured {
                point: capture.point().clone(),
                dtype: values.dtype(),
                values: host(values),
                shape,
            }
        })
        .collect()
}

/// Whether captures of `point` have one entry per token, so that passes can be joined.
fn follows_tokens(point: &PointInfo) -> bool {
    point.axes.iter().any(Axis::follows_tokens)
}

/// Asserts that two passes captured the same activations.
fn assert_captures_agree(
    context: &str,
    actual: &[Captured],
    expected: &[Captured],
    tolerance: f32,
) {
    assert_eq!(actual.len(), expected.len());
    for (actual, stateless) in actual.iter().zip(expected) {
        let name = &stateless.point.name;
        assert_eq!(actual.point, stateless.point);
        if !follows_tokens(&stateless.point) {
            continue;
        }
        assert_eq!(actual.shape, stateless.shape, "{context}: shape of {name}");
        assert_eq!(actual.dtype, stateless.dtype, "{context}: dtype of {name}");
        let links = name.strip_suffix(".scores").map(|prefix| {
            let pattern = format!("{prefix}.pattern");
            expected
                .iter()
                .find(|captured| captured.point.name == pattern)
                .unwrap_or_else(|| panic!("{name} is compared only where {pattern} is positive"))
        });
        assert_agrees(
            &format!("{context}: {name}"),
            &actual.values,
            &stateless.values,
            tolerance,
            |index| links.is_none_or(|pattern| pattern.values[index] > 0.0),
        );
    }
}

/// Registers the edit `x / 2 + x² / 4` of the tokens `columns` of a point of any rank.
///
/// It keeps zeros, so a hidden attention link stays hidden, and is not a
/// scaling, which a following normalization would undo.
fn bend(hooks: &mut TestHooks<'_>, point: &PointInfo, columns: Range<usize>) {
    /// Registers the edit at a point of known rank.
    fn typed<const D: usize>(hooks: &mut TestHooks<'_>, point: &PointInfo, columns: Range<usize>) {
        let point = Point::<D>::try_from(point.clone()).expect("catalog point has this rank");
        hooks.edit(point.tokens(columns), |x| {
            x.clone() * 0.5 + x.clone() * x * 0.25
        });
    }
    match point.rank() {
        2 => typed::<2>(hooks, point, columns),
        3 => typed::<3>(hooks, point, columns),
        4 => typed::<4>(hooks, point, columns),
        5 => typed::<5>(hooks, point, columns),
        rank => panic!("no token point has rank {rank}: {}", point.name),
    }
}

/// Picks one point of every kind, spreading the kinds over the layers that have them.
fn one_of_each_kind(points: &[PointInfo]) -> Vec<PointInfo> {
    let kind = |point: &PointInfo| {
        let parts = point.name.split('.').collect::<Vec<_>>();
        let kept = parts.iter().filter(|part| part.parse::<usize>().is_err());
        kept.copied().collect::<Vec<_>>().join(".")
    };
    let mut kinds: Vec<(String, Vec<&PointInfo>)> = Vec::new();
    for point in points {
        let name = kind(point);
        match kinds.iter_mut().find(|(known, _)| *known == name) {
            Some((_, members)) => members.push(point),
            None => kinds.push((name, vec![point])),
        }
    }
    kinds
        .iter()
        .enumerate()
        .map(|(index, (_, members))| members[index % members.len()].clone())
        .collect()
}

/// Runs `register`ed actions statelessly and in passes, and compares outputs and final states.
///
/// Returns the stateless final states, so callers can check that an action had an effect.
fn assert_actions_agree<M: HookedCausalLanguageModel<TestBackend>>(
    context: &str,
    model: &M,
    case: &HookCase,
    register: impl Fn(&mut TestHooks<'_>),
) -> Vec<f32> {
    let watched = [Stack::Decoder.final_norm().info()];
    let mut reference = Hooks::new();
    register(&mut reference);
    let expected = capture_all(&mut reference, &watched);
    let complete = stateless(model, case, &mut reference).unwrap();
    let mut hooks = Hooks::new();
    register(&mut hooks);
    let actual = capture_all(&mut hooks, &watched);
    let outputs = in_passes(model, case, &mut hooks).unwrap();
    assert_outputs_agree(context, case, outputs, &complete);
    let expected = read_all(&reference, &expected);
    assert_captures_agree(
        context,
        &read_all(&hooks, &actual),
        &expected,
        case.tolerance,
    );
    expected.into_iter().next().unwrap().values
}

/// Asserts the complete contract of the module documentation for one text.
///
/// Points without a token axis, such as a final recurrent state, hold the latest
/// pass and are not compared; the caller gets their names and checks them itself.
pub(crate) fn assert_cached_hooks_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
) -> Vec<String> {
    let catalog = model.cached_activation_points().unwrap();
    assert_catalog_order(model, case, &catalog);
    assert_captures_conform(model, case, &catalog);
    assert_edits_conform(model, case, &catalog);
    assert_failures_leave_the_cache(model, case, &catalog);
    let untracked = catalog.into_iter().filter(|point| !follows_tokens(point));
    untracked.map(|point| point.name).collect()
}

/// Every pass emits every point of the catalog once, in the catalog's order.
fn assert_catalog_order<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
    catalog: &[PointInfo],
) {
    /// Records the name of a point of known rank whenever a pass emits it.
    fn typed<'h, 'p: 'h, const D: usize>(
        hooks: &mut TestHooks<'h>,
        point: &'p PointInfo,
        seen: &'h RefCell<Vec<&'p str>>,
    ) {
        let typed = Point::<D>::try_from(point.clone()).expect("catalog point has this rank");
        hooks.observe(typed, move |_| seen.borrow_mut().push(&point.name));
    }
    let seen = RefCell::new(Vec::new());
    let mut hooks = Hooks::new();
    // Registered backwards, so that the order of registration cannot be mistaken for it.
    for point in catalog.iter().rev() {
        match point.rank() {
            1 => typed::<1>(&mut hooks, point, &seen),
            2 => typed::<2>(&mut hooks, point, &seen),
            3 => typed::<3>(&mut hooks, point, &seen),
            4 => typed::<4>(&mut hooks, point, &seen),
            5 => typed::<5>(&mut hooks, point, &seen),
            rank => panic!("no activation point has rank {rank}: {}", point.name),
        }
    }
    let passes = in_passes(model, case, &mut hooks).unwrap().len();
    drop(hooks);
    let names = catalog.iter().map(|point| point.name.as_str());
    let expected = names.collect::<Vec<_>>().repeat(passes);
    assert_eq!(seen.into_inner(), expected, "emission order");
}

/// Compares captures of every point, first without and then with materialized attention.
fn assert_captures_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
    catalog: &[PointInfo],
) {
    let materialized = [".scores", ".pattern", ".sink_probability"];
    let fused = catalog
        .iter()
        .filter(|point| {
            !materialized
                .iter()
                .any(|suffix| point.name.ends_with(suffix))
        })
        .cloned()
        .collect::<Vec<_>>();
    for (context, points) in [("fused", fused.as_slice()), ("materialized", catalog)] {
        let mut reference = Hooks::new();
        let expected = capture_all(&mut reference, points);
        let complete = stateless(model, case, &mut reference).unwrap();
        let mut hooks = Hooks::new();
        let actual = capture_all(&mut hooks, points);
        let outputs = in_passes(model, case, &mut hooks).unwrap();
        assert_outputs_agree(context, case, outputs, &complete);
        assert_captures_agree(
            context,
            &read_all(&hooks, &actual),
            &read_all(&reference, &expected),
            case.tolerance,
        );
        assert!(
            hooks.unreached().is_empty(),
            "{context}: every column was processed"
        );
    }
}

/// Compares edits, knockouts, and replacements, and requires that each changes the final states.
fn assert_edits_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
    catalog: &[PointInfo],
) {
    let untouched = assert_actions_agree("no action", model, case, |_| {});
    let assert_effect = |context: &str, edited: &[f32]| {
        let gap = edited
            .iter()
            .zip(&untouched)
            .map(|(edited, untouched)| (edited - untouched).abs())
            .fold(0.0, f32::max);
        assert!(
            gap > 10.0 * case.tolerance,
            "{context} changed nothing ({gap:e})"
        );
    };
    // Half of the prompt and all but the last decoded column.
    let columns = case.prompt / 2..(case.columns() - 1).max(case.prompt);
    for point in one_of_each_kind(catalog) {
        if !follows_tokens(&point) || point.name.ends_with(".sink_probability") {
            continue;
        }
        let context = format!("bent {}", point.name);
        let edited = assert_actions_agree(&context, model, case, |hooks| {
            bend(hooks, &point, columns.clone());
        });
        assert_effect(&context, &edited);
    }
    let patterns = catalog
        .iter()
        .filter(|point| point.name.ends_with("attention.pattern"))
        .cloned()
        .collect::<Vec<_>>();
    if let Some(pattern) = patterns.last() {
        // The last prompt column holds a token of every row and is visible to later queries.
        let point = Point::<4>::try_from(pattern.clone()).unwrap();
        let key = case.prompt - 1;
        let edited = assert_actions_agree("knockout", model, case, |hooks| {
            hooks.edit(point.keys(key..key + 1).head(0), |links| links.zeros_like());
        });
        assert_effect("knockout", &edited);
    }
    // Replay the activations of another text into every column.
    let mut donor = case.clone();
    for token in donor.rows.iter_mut().flatten().flatten() {
        *token = (*token + 1) % 7 + 1;
    }
    let residual = Layer::decoder(0).residual_post();
    let mut hooks = Hooks::new();
    let saved = hooks.capture(&residual);
    let _output = stateless(model, &donor, &mut hooks).unwrap();
    let saved = hooks.get(&saved).unwrap();
    let edited = assert_actions_agree("replayed residual", model, case, |hooks| {
        hooks.replace(&residual, saved.clone());
    });
    assert_effect("replayed residual", &edited);
}

/// A failing edit at any point reports that point and leaves the cache as it was.
fn assert_failures_leave_the_cache<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
    catalog: &[PointInfo],
) {
    let device = Default::default();
    let config = CacheConfig::new(case.rows.len(), case.capacity).unwrap();
    // A pass that every row takes part in, after passes that filled the cache.
    let passes = case.passes();
    let Some(tested) = passes
        .iter()
        .rposition(|columns| !case.active(columns).contains(&false))
    else {
        panic!("the case needs a pass with a token in every row");
    };
    let mut state = model.new_decode_state_for(config, &device).unwrap();
    let run = |columns: &Range<usize>, state: &mut M::State, hooks: &mut TestHooks<'_>| {
        run_pass(model, case, columns.clone(), state, hooks)
    };
    for columns in &passes[..tested] {
        if case.active(columns).contains(&true) {
            run(columns, &mut state, &mut Hooks::new()).unwrap();
        }
    }
    let lengths = state.lengths().to_vec();
    for point in catalog {
        let mut hooks = Hooks::new();
        register_failing_edit(&mut hooks, point);
        match run(&passes[tested], &mut state, &mut hooks) {
            Err(Error::Intervention { point: failed, .. }) => assert_eq!(failed, point.name),
            Err(other) => panic!(
                "{}: expected an intervention error, found {other}",
                point.name
            ),
            Ok(_) => panic!("{}: a failing edit did not abort the pass", point.name),
        }
        assert_eq!(
            state.lengths(),
            lengths,
            "{}: committed lengths",
            point.name
        );
    }
    let after = run(&passes[tested], &mut state, &mut Hooks::new()).unwrap();
    let complete = stateless(model, case, &mut Hooks::new()).unwrap();
    assert_outputs_agree(
        "after failed passes",
        case,
        vec![(passes[tested].clone(), after)],
        &complete,
    );
}

/// Asserts that `actions` act in passes as they do in one stateless pass.
pub(crate) fn assert_random_actions_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
    actions: &[RandomAction],
) {
    let catalog = model.cached_activation_points().unwrap();
    let mut hooks = Hooks::new();
    let captures = capture_all(&mut hooks, &catalog);
    let _output = stateless(model, case, &mut hooks).unwrap();
    let points = read_all(&hooks, &captures)
        .into_iter()
        .filter(|captured| follows_tokens(&captured.point))
        .map(|captured| (captured.point, captured.shape))
        .collect::<Vec<_>>();
    let text = Text {
        points: &points,
        cached: case.cached(),
    };
    let register = |hooks: &mut TestHooks<'_>, whole| {
        let actions = actions.iter();
        let readers = actions.map(|action| action.register(hooks, &text, whole));
        readers.collect::<Vec<_>>()
    };
    let mut reference = Hooks::new();
    let expected = register(&mut reference, true);
    let complete = stateless(model, case, &mut reference).unwrap();
    let mut hooks = Hooks::new();
    let actual = register(&mut hooks, false);
    let outputs = in_passes(model, case, &mut hooks).unwrap();
    // Edits may enlarge what later layers compute, and rounding with it.
    let tolerance = 10.0 * case.tolerance;
    let case = case.clone().with_tolerance(tolerance);
    assert_outputs_agree("random actions", &case, outputs, &complete);
    for (action, (actual, expected)) in actions.iter().zip(actual.iter().zip(&expected)) {
        let ((shape, values), (stateless_shape, expected)) = (actual(&hooks), expected(&reference));
        assert_eq!(shape, stateless_shape, "{action:?}");
        let name = &action.point(&text).name;
        assert_agrees(name, &values, &expected, tolerance, |_| true);
    }
    assert!(hooks.unreached().is_empty(), "every column was processed");
}

/// Casts every floating parameter to one dtype.
struct Cast(
    /// The requested dtype.
    DType,
);

impl ModuleMapper<TestBackend> for Cast {
    /// Converts one parameter and keeps its identity.
    fn map_float<const D: usize>(
        &mut self,
        param: Param<Tensor<TestBackend, D>>,
    ) -> Param<Tensor<TestBackend, D>> {
        let (id, tensor, mapper) = param.consume();
        Param::from_mapped_value(id, tensor.cast(self.0), mapper)
    }
}

/// Asserts the contract for F16 and BF16 copies of the model, up to the case's tolerance.
///
/// Every activation must keep the dtype that it has in the stateless pass, also
/// where the hook engine fills in zeros for tokens and keys that a pass lacks.
pub(crate) fn assert_half_precision_hooks_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
) {
    for dtype in [DType::F16, DType::BF16] {
        let model = model.clone().map(&mut Cast(dtype));
        let catalog = model.cached_activation_points().unwrap();
        assert_captures_conform(&model, case, &catalog);
        for point in one_of_each_kind(&catalog) {
            if follows_tokens(&point) && !point.name.ends_with(".sink_probability") {
                let context = format!("{dtype:?}, bent {}", point.name);
                let columns = case.prompt / 2..case.columns();
                assert_actions_agree(&context, &model, case, |hooks| {
                    bend(hooks, &point, columns.clone());
                });
            }
        }
    }
}

/// Asserts that hooked greedy generations equal stateless passes over the texts they produce.
///
/// Generates three times: to the end of the budget, with rows that stop at
/// different steps, and with every row stopping at its first token, which the
/// model never reads. Every row of the prompt must end with a token. Returns the
/// number of tokens per row of the second generation, so that a caller can check
/// that some model does stop its rows at different steps.
pub(crate) fn assert_generation_hooks_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    prompt: &HookCase,
    new_tokens: usize,
    vocabulary: usize,
) -> Vec<usize> {
    assert_eq!(
        prompt.prompt,
        prompt.columns(),
        "the case holds a prompt only"
    );
    let generate = |ends| assert_generation_conforms(model, prompt, new_tokens, vocabulary, ends);
    let complete = generate(Vec::new());
    assert!(complete.iter().all(|row| row.len() == new_tokens));
    let first = complete.iter().map(|row| row[0]).collect();
    assert!(generate(first).iter().all(|row| row.len() == 1));
    // The token whose first appearance differs most between the rows.
    let length = |row: &Vec<u32>, end: u32| {
        let step = row.iter().position(|&token| token == end);
        step.map_or(new_tokens, |step| step + 1)
    };
    let spread = |end: &u32| {
        let lengths = complete.iter().map(|row| length(row, *end));
        lengths.clone().max().unwrap() - lengths.min().unwrap()
    };
    let end = complete.iter().flatten().copied().max_by_key(spread);
    generate(vec![end.unwrap()]).iter().map(Vec::len).collect()
}

/// Checks one generation, which any of the tokens `ends` may end, and returns its tokens per row.
///
/// Steers every generated token, knocks out one prompt key, and captures every
/// point; then checks the captures and that each generated token is the stateless
/// pass's greedy choice under the same actions.
fn assert_generation_conforms<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    prompt: &HookCase,
    new_tokens: usize,
    vocabulary: usize,
    ends: Vec<u32>,
) -> Vec<Vec<u32>> {
    let columns = prompt.columns();
    let catalog = model.cached_activation_points().unwrap();
    let register = |hooks: &mut TestHooks<'_>, steered: bool| {
        if steered {
            let residual = Layer::decoder(0).residual_post();
            hooks.edit(residual.tokens(columns..), |hidden| hidden * 0.5 + 0.25);
        }
        let pattern = Layer::decoder(1).self_attention().pattern();
        if catalog.contains(&pattern.info()) {
            hooks.edit(pattern.keys(columns - 1..columns), |links| {
                links.zeros_like()
            });
        }
        capture_all(hooks, &catalog)
    };
    let mut hooks = Hooks::new();
    let actual = register(&mut hooks, true);
    let request = CausalGenerationRequest {
        prompt: prompt.input(0..columns),
        cache: CacheConfig::new(prompt.rows.len(), columns + new_tokens).unwrap(),
        generation: GenerationConfig {
            max_new_tokens: new_tokens,
            eos_token_ids: ends,
            ..GenerationConfig::default()
        },
        prefill_chunk_size: (prompt.chunk < columns).then_some(prompt.chunk),
        vocabulary_size: vocabulary,
    };
    let output = generate_causal_with_hooks(model, request, &mut hooks).unwrap();
    let rows = output.sequences.into_iter().map(|row| row.token_ids);
    let rows = rows.collect::<Vec<_>>();

    // No row's last token is read back; a row that has ended holds no token in later columns.
    let read = rows.iter().map(Vec::len).max().unwrap() - 1;
    let mut complete = prompt.clone();
    for (row, tokens) in complete.rows.iter_mut().zip(&rows) {
        let tokens = tokens[..tokens.len() - 1].iter();
        let tokens = tokens.map(|&token| Some(i64::from(token)));
        row.extend(tokens.chain(iter::repeat(None)).take(read));
    }
    assert_eq!(
        hooks.unreached().len(),
        usize::from(read == 0),
        "only a generation that reads nothing back leaves the steering edit without tokens"
    );
    let mut reference = Hooks::new();
    let expected = register(&mut reference, read > 0);
    let stateless = stateless(model, &complete, &mut reference).unwrap();
    assert_captures_agree(
        "generation",
        &read_all(&hooks, &actual),
        &read_all(&reference, &expected),
        prompt.tolerance,
    );
    let greedy = stateless.logits.argmax(2).into_data();
    let greedy = greedy.iter::<i64>().collect::<Vec<_>>();
    for (row, tokens) in rows.iter().enumerate() {
        let start = row * (columns + read) + columns - 1;
        let chosen = &greedy[start..start + tokens.len()];
        let tokens = tokens.iter().map(|&token| i64::from(token));
        assert!(
            tokens.eq(chosen.iter().copied()),
            "greedy tokens of row {row}"
        );
    }
    rows
}

/// Asserts that attention captures of nothing but padding read zero, as in one stateless pass.
///
/// No pass computes these links: the cache holds no such key, and no query of
/// theirs is processed.
pub(crate) fn assert_padding_links_conform<M: HookedCausalLanguageModel<TestBackend>>(model: &M) {
    let rows: [&[Option<i64>]; 2] = [
        &[Some(3), Some(8), None, None],
        &[Some(5), None, None, None],
    ];
    let case = HookCase::new(&rows, 1);
    let pattern = Layer::decoder(1).self_attention().pattern();
    let register = |hooks: &mut TestHooks<'_>| {
        [
            hooks.capture(pattern.tokens(2..)),
            hooks.capture(pattern.tokens(2..3)),
            hooks.capture(pattern.keys(3..)),
            hooks.capture(pattern.keys(2..4)),
        ]
    };
    let mut reference = Hooks::new();
    let expected = register(&mut reference);
    let _output = stateless(model, &case, &mut reference).unwrap();
    let mut hooks = Hooks::new();
    let actual = register(&mut hooks);
    let _outputs = in_passes(model, &case, &mut hooks).unwrap();
    for (actual, expected) in actual.iter().zip(&expected) {
        let (actual, expected) = (hooks.get(actual), reference.get(expected));
        let (actual, expected) = (actual.unwrap(), expected.unwrap());
        assert_eq!(actual.dims(), expected.dims());
        assert_eq!(host(actual), host(expected));
    }
}

/// Asserts that cached passes return the stateless attention probabilities on request.
///
/// A cached pass numbers its keys by cache position: key `p` is the row's
/// `p`-th token. Queries without a token, and positions that a row has not
/// reached, read zero.
pub(crate) fn assert_cached_attentions_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
) {
    let options = ForwardOptions {
        attentions: true,
        ..all_outputs()
    };
    let complete = model
        .forward(case.input(0..case.columns()), &options)
        .unwrap();
    let expected = complete.attentions.iter();
    let expected = expected
        .map(|links| host(links.clone()))
        .collect::<Vec<_>>();
    // The columns of every row's tokens, in cache order.
    let stored = case.rows.iter().map(|row| {
        let tokens = row.iter().enumerate();
        let tokens = tokens.filter_map(|(column, token)| token.map(|_| column));
        tokens.collect::<Vec<_>>()
    });
    let stored = stored.collect::<Vec<_>>();
    let config = CacheConfig::new(case.rows.len(), case.capacity).unwrap();
    let mut state = model
        .new_decode_state_for(config, &Default::default())
        .unwrap();
    for columns in case.passes() {
        let input = case.input(columns.clone());
        let output = if case.active(&columns).contains(&false) {
            model.decode(continuation(input), &mut state, &options)
        } else {
            model.prefill(input, &mut state, &options)
        };
        let output = output.unwrap();
        let longest = state.lengths().iter().copied().max().unwrap();
        assert_eq!(output.attentions.len(), expected.len());
        for (layer, (actual, expected)) in output.attentions.into_iter().zip(&expected).enumerate()
        {
            let [batch, heads, queries, keys] = actual.dims();
            assert_eq!(
                [batch, queries, keys],
                [case.rows.len(), columns.len(), longest]
            );
            let actual = host(actual);
            for (index, &actual) in actual.iter().enumerate() {
                let (query, position) = (index / keys % queries, index % keys);
                let head = index / (keys * queries);
                let column = stored[head / heads].get(position);
                let expected =
                    column
                        .filter(|&&column| column < columns.end)
                        .map_or(0.0, |column| {
                            let query = columns.start + query;
                            expected[(head * case.columns() + query) * case.columns() + column]
                        });
                assert!(
                    (actual - expected).abs() <= case.tolerance,
                    "layer {layer}, columns {columns:?}, head {head} of the batch, query {query}, position {position}: {actual}, expected {expected}"
                );
            }
        }
    }
}

/// Asserts that gradients at captured activations are the same through a cache and without one.
///
/// The loss is the sum of the squared logits of the last column, in which every
/// row must hold a token. Its gradient at activations of *earlier* passes flows
/// through the cached keys and values. The stateless gradient is itself checked
/// against a central finite difference along the gradient's own direction.
#[cfg(feature = "autodiff")]
pub(crate) fn assert_cached_gradients_conform<M>(model: &M, case: &HookCase)
where
    M: HookedCausalLanguageModel<burn::backend::Autodiff<TestBackend>>,
{
    /// The differentiable test backend.
    type Ad = burn::backend::Autodiff<TestBackend>;
    let last = case.columns() - 1;
    let loss = |logits: Tensor<Ad, 3>| logits.powi_scalar(2).sum();
    let layer = Layer::decoder(0);
    let attention = Layer::decoder(1).self_attention();
    let places = [attention.key(), attention.value(), attention.pattern()];
    let register = |hooks: &mut Hooks<'_, Ad>| {
        let hidden = hooks.capture_with_grad(layer.residual_post());
        (
            hidden,
            places
                .each_ref()
                .map(|point| hooks.capture_with_grad(point)),
        )
    };
    let mut reference = Hooks::new();
    let (hidden, attended) = register(&mut reference);
    let complete = stateless(model, case, &mut reference).unwrap();
    let gradients = loss(complete.logits.narrow(1, last, 1)).backward();
    let direction = reference.gradient(&hidden, &gradients).unwrap();

    let mut hooks = Hooks::new();
    let (cached_hidden, cached_attended) = register(&mut hooks);
    let (columns, output) = in_passes(model, case, &mut hooks).unwrap().pop().unwrap();
    let cached = loss(output.logits.narrow(1, columns.len() - 1, 1)).backward();
    let expected = host(direction.clone());
    // Only the last column of the last layer sees itself; the rest of the gradient is history's.
    let width = direction.dims()[2];
    let history = expected[..last * width]
        .iter()
        .map(|x| x.abs())
        .fold(0.0, f32::max);
    assert!(history > 0.01, "the loss barely depends on earlier tokens");
    assert_agrees(
        "gradient at the residual stream",
        &host(hooks.gradient(&cached_hidden, &cached).unwrap()),
        &expected,
        10.0 * case.tolerance,
        |_| true,
    );
    for ((cached_capture, capture), point) in cached_attended.iter().zip(&attended).zip(&places) {
        let values = |hooks: &Hooks<'_, Ad>, capture, gradients| {
            host::<4>(hooks.gradient(capture, gradients).unwrap())
        };
        // A link a mask hides has a gradient of its own only in the stateless pass.
        let hidden_links = *point == attention.pattern();
        let activation = host(reference.get(capture).unwrap().inner());
        assert_agrees(
            &format!("gradient at {}", point.info().name),
            &values(&hooks, cached_capture, &cached),
            &values(&reference, capture, &gradients),
            10.0 * case.tolerance,
            |index| !hidden_links || activation[index] > 0.0,
        );
    }

    // d/dε L(a + ε·g) at 0 is ‖g‖².
    let step = 1e-3 / direction.clone().abs().max().into_scalar();
    let shifted = |sign: f32| {
        let shift = Tensor::<Ad, 3>::from_inner(direction.clone() * (sign * step));
        let mut hooks = Hooks::new();
        hooks.edit(layer.residual_post(), move |a| a + shift.clone());
        let output = stateless(model, case, &mut hooks).unwrap();
        f64::from(loss(output.logits.narrow(1, last, 1)).into_scalar())
    };
    let slope = (shifted(1.0) - shifted(-1.0)) / (2.0 * f64::from(step));
    let norm = f64::from(direction.powi_scalar(2).sum().into_scalar());
    assert!(
        (slope / norm - 1.0).abs() < 0.02,
        "slope {slope}, squared norm {norm}"
    );
}
