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
//! | the extents that the catalog states | every axis that does not depend on the input |
//! | the order in which a pass draws lazy parameters | a pass without hooks |
//! | the numbers that a pass returns, with fused attention | a pass without hooks, exactly |
//! | captures of every point, with fused and with materialized attention | captures of the stateless pass |
//! | captures in a column without a token, beside a capture of each kind | the shape and dtype of the stateless pass, and zeros |
//! | an edit at each kind of point, limited to some tokens | the same edit in the stateless pass |
//! | the hidden states that a pass returns, under these edits | captures of the same pass |
//! | attention knockout by key and head, and replayed activations | the same actions in the stateless pass |
//! | edits of every state and of every branch's input and output | what follows from the edited values |
//! | a failing edit at every point | a cache that never saw the failed call |
//!
//! Further functions check the same contract for
//!
//! - random actions on random texts ([`assert_random_actions_conform`]),
//! - edits inside every kind of mixer in every split of one text
//!   ([`assert_every_split_conforms`]),
//! - edits of proposals that a transaction accepts or takes back
//!   ([`assert_proposals_conform`]),
//! - models that hold the same numbers in another form ([`assert_same_activations`]),
//! - caches whose rows moved or lost tokens ([`assert_rearranged_caches_conform`]),
//! - calls without any token ([`assert_calls_without_a_token_conform`]), and passes that fail
//!   after their last computation ([`assert_late_failures_leave_the_cache`]),
//! - edits that combine rows, heads, or channels ([`assert_mixing_edits_conform`]),
//! - passes that fail after they wrote to the cache
//!   ([`assert_abandoned_passes_leave_the_cache`]) and calls that are refused
//!   ([`assert_refused_calls_conform`]),
//! - rows that move, end, and start again between two passes, and proposals that come and go
//!   ([`assert_session_conforms`](sessions::assert_session_conforms)),
//! - half-precision copies of a model ([`assert_half_precision_hooks_conform`]),
//!   which also show that attention keeps its fused kernel wherever nobody asks
//!   for its matrix ([`assert_unrequested_matrices_stay_fused`]),
//! - complete greedy generations, whose text the stateless pass reads afterwards
//!   ([`assert_generation_hooks_conform`]),
//! - captures of padding that no pass computes, beside a request for every other point
//!   ([`assert_padding_captures_conform`]),
//! - [`ForwardOptions::attentions`] ([`assert_cached_attentions_conform`]),
//! - passes in stages ([`assert_stages_conform`]) and their attention policies
//!   ([`assert_policies_conform`]), and
//! - gradients that reach activations of earlier passes through the cache
//!   (`assert_cached_gradients_conform`, and `assert_cached_recurrence_gradients_conform`
//!   inside recurrent mixers).
//!
//! All of these compare a model with itself. [`OfficialRuns`](official::OfficialRuns) compares
//! its points, and what edits of them do, with the official code, and
//! [`assert_twins_conform`](twins::assert_twins_conform) compares those of a composed model
//! with the family that it copies.
//!
//! Scores need care: a stateless pass scores every key before its causal mask
//! hides the later ones, while a cached pass never sees them. Scores are therefore
//! compared only at links whose stateless probability is positive.
//!
//! Not every block has an attention. Checks about attention patterns look them up in the
//! model's catalog, and recurrent mixers take part with their
//! [`RecurrencePoints`](crate::intervention::RecurrencePoints). A family declares two more
//! properties by the check that it calls:
//!
//! | property | instead of | call |
//! |---|---|---|
//! | padding between two tokens keeps them apart in a complete pass | [`random_cases`] | [`random_runs`] |
//! | no mixer reads positions | [`assert_explicit_positions_conform`] | [`assert_unread_positions_conform`] |

use core::ops::Range;
use std::{
    cell::RefCell,
    iter,
    sync::{Arc, Mutex},
};

use burn::{
    module::{ModuleMapper, Param},
    tensor::{DType, Tensor, TensorData, backend::Backend},
};
use proptest::{prelude::*, sample::Index};

use super::test_support::{TestBackend, max_gap, register_failing_edit};
use crate::{
    CausalGenerationRequest, CausalLmInput, CausalLmOutput, DecodeInput, Error, ForwardOptions,
    GenerationConfig, LogitsSelection, Result,
    architecture::{
        DecodeState, HookedCausalLanguageModel, HookedModel, StagedModel, TokenMask,
        bool_tensor_from_values,
    },
    attention::fused_audit,
    cache::{CacheConfig, TensorDecodeState},
    experiment::{AttentionPolicy, HiddenState},
    generation::generate_causal_with_hooks,
    intervention::{
        Axis, DynamicActivation, DynamicCapture, Hooks, Layer, Point, PointInfo, SequencePlan,
        Stack,
        random_actions::{RandomAction, Text},
    },
};

mod half_precision;
pub(crate) mod official;
pub(crate) mod sessions;
pub(crate) mod twins;

pub(crate) use half_precision::{
    assert_half_precision_captures_conform, assert_half_precision_hooks_conform,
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
    /// The first column after each pass, for a split that `chunk` and `step` cannot describe.
    ends: Option<Vec<usize>>,
    /// Number of leading passes that run without hooks, before the sequence starts.
    plain: usize,
    /// Cache capacity per row.
    capacity: usize,
    /// Largest accepted difference, relative above one.
    tolerance: f32,
    /// Whether every attention kernel of the model computes scores and probabilities.
    computes_matrices: bool,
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
            ends: None,
            plain: 0,
            capacity: columns,
            tolerance: 2e-5,
            computes_matrices: false,
        }
    }

    /// Returns the text once for every way to split its columns into passes.
    fn every_split(&self) -> impl Iterator<Item = Self> {
        let columns = self.columns();
        // Bit `i` of a number says whether a pass ends after column `i`; one always ends last.
        (0..1_u32 << (columns - 1)).map(move |cuts| {
            let is_end = |end: &usize| *end == columns || cuts >> (end - 1) & 1 == 1;
            Self {
                ends: Some((1..=columns).filter(is_end).collect()),
                ..self.clone()
            }
        })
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

    /// Declares that every attention kernel of the model computes scores and probabilities.
    ///
    /// [`assert_unrequested_matrices_stay_fused`] then expects that reading them changes
    /// nothing at all.
    pub(crate) fn with_computed_matrices(mut self) -> Self {
        self.computes_matrices = true;
        self
    }

    /// Returns other tokens in the same cells and passes.
    fn other_text(&self) -> Self {
        let mut other = self.clone();
        for token in other.rows.iter_mut().flatten().flatten() {
            *token = (*token + 1) % 7 + 1;
        }
        other
    }

    /// Returns the number of columns.
    fn columns(&self) -> usize {
        self.rows[0].len()
    }

    /// Returns the column ranges of the passes.
    fn passes(&self) -> Vec<Range<usize>> {
        if let Some(ends) = &self.ends {
            let starts = iter::once(&0).chain(ends);
            return starts.zip(ends).map(|(&start, &end)| start..end).collect();
        }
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

    /// Whether a pass over `columns` reads a prompt, in which every row holds a token.
    fn is_prompt(&self, columns: &Range<usize>) -> bool {
        columns.end <= self.prompt && !self.active(columns).contains(&false)
    }

    /// Returns the same text with a token in place of all padding.
    fn without_padding(&self) -> Self {
        let mut case = self.clone();
        for token in case.rows.iter_mut().flatten() {
            token.get_or_insert(0);
        }
        case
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
    cases_of(vocabulary, |columns| {
        let valid = prop::collection::vec(prop::bool::weighted(0.75), columns);
        let valid = (valid, 0..columns).prop_map(|(mut valid, column)| {
            valid[column] = true;
            valid
        });
        valid.boxed()
    })
}

/// Draws cases like [`random_cases`], in which the tokens of a row follow each other.
///
/// For models that read physical columns in a complete pass, as the reference convolution
/// of Mamba-2 does. A column without a token then keeps its neighbours apart, while a cache
/// holds nothing but tokens. Padding before and after them has no such effect.
pub(crate) fn random_runs(vocabulary: usize) -> impl Strategy<Value = HookCase> {
    cases_of(vocabulary, |columns| {
        let valid = (0..columns, 0..columns).prop_map(move |(one, other)| {
            let run = one.min(other)..=one.max(other);
            (0..columns).map(|column| run.contains(&column)).collect()
        });
        valid.boxed()
    })
}

/// Draws rows with tokens in the columns that `valid` selects, and a way to split them.
///
/// `valid` gets the number of columns, and has to select one of them at least.
fn cases_of(
    vocabulary: usize,
    valid: fn(usize) -> BoxedStrategy<Vec<bool>>,
) -> impl Strategy<Value = HookCase> {
    let token = 0..i64::try_from(vocabulary).unwrap();
    let shape = (1_usize..4, 2_usize..10);
    shape.prop_flat_map(move |(batch, columns)| {
        let tokens = prop::collection::vec(token.clone(), columns);
        let row = (valid(columns), tokens).prop_map(|(valid, tokens)| {
            let row = valid.into_iter().zip(tokens);
            row.map(|(valid, token)| valid.then_some(token)).collect()
        });
        let rows = prop::collection::vec(row, batch);
        let split = (1..=columns, 1..=columns, 1..=columns);
        (rows, split, any::<Index>()).prop_map(move |(rows, (prompt, chunk, step), plain)| {
            let mut case = HookCase {
                rows,
                prompt,
                chunk,
                step,
                ends: None,
                plain: 0,
                capacity: columns,
                tolerance: 2e-5,
                computes_matrices: false,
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
    let is_prompt = case.is_prompt(&columns);
    let input = case.input(columns);
    if is_prompt {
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

/// Asserts that a tensor of `dtype` holds zeros alone. A value that is no number is not zero.
fn assert_zeros<const D: usize>(context: &str, tensor: Tensor<TestBackend, D>, dtype: DType) {
    assert_eq!(tensor.dtype(), dtype, "{context}");
    let nonzero = host(tensor).into_iter().find(|&value| value != 0.0);
    assert_eq!(nonzero, None, "{context}");
}

/// Returns the largest of the `relevant` magnitudes, but at least one.
fn magnitude(values: &[f32], relevant: impl Fn(usize) -> bool) -> f32 {
    let relevant = (0..values.len()).filter(|&index| relevant(index));
    relevant.fold(1.0, |largest, index| largest.max(values[index].abs()))
}

/// Asserts agreement wherever `relevant` holds.
///
/// The limit is relative to the largest of these values. Every number of a hidden state is a
/// sum over terms of that size, so it carries their rounding errors, however small it is.
fn assert_agrees(
    context: &str,
    actual: &[f32],
    expected: &[f32],
    tolerance: f32,
    relevant: impl Fn(usize) -> bool,
) {
    assert_eq!(actual.len(), expected.len(), "{context}: size");
    let largest = magnitude(expected, &relevant);
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let gap = (actual - expected).abs();
        assert!(
            !relevant(index) || gap <= tolerance * largest,
            "{context}: element {index} is {actual}, expected {expected}, with values up to {largest}"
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

/// Puts together what passes over consecutive columns return, like the output of one pass.
fn returned_in_passes(outputs: &Outputs<TestBackend>) -> Vec<(String, Tensor<TestBackend, 3>)> {
    let mut passes = outputs.iter().map(|(_, output)| returned(output));
    let first = passes.next().expect("at least one pass");
    passes.fold(first, |joined, pass| {
        let pairs = joined.into_iter().zip(pass);
        let pairs = pairs.map(|((name, left), (_, right))| (name, vec![left, right]));
        pairs
            .map(|(name, parts)| (name, Tensor::cat(parts, 1)))
            .collect()
    })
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
        let expected = expected.iter().map(|(name, expected)| {
            let expected = expected.clone();
            let expected = expected.narrow(1, columns.start, columns.len());
            (name.clone(), expected)
        });
        let expected = expected.collect::<Vec<_>>();
        assert_output_agrees(context, case, &columns, &output, &expected, case.tolerance);
    }
}

/// Asserts that the pass over `columns` returned `expected` wherever a row holds a token.
fn assert_output_agrees(
    context: &str,
    case: &HookCase,
    columns: &Range<usize>,
    output: &CausalLmOutput<TestBackend>,
    expected: &[(String, Tensor<TestBackend, 3>)],
    tolerance: f32,
) {
    let valid = case.valid(columns.clone()).concat();
    let output = returned(output);
    assert_eq!(output.len(), expected.len(), "{context}: returned states");
    for ((name, actual), (_, expected)) in output.into_iter().zip(expected) {
        let channels = expected.dims()[2];
        assert_eq!(actual.dtype(), expected.dtype(), "{context}: {name}");
        assert_agrees(
            &format!("{context}: {name} of columns {columns:?}"),
            &host(actual),
            &host(expected.clone()),
            tolerance,
            |index| valid[index / channels],
        );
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

/// Reads a capture of some columns of one point.
type ColumnReader = Box<dyn Fn(&TestHooks<'_>) -> Captured>;

/// Captures the tokens `columns` of a point of any rank.
fn capture_columns(
    hooks: &mut TestHooks<'_>,
    point: &PointInfo,
    columns: Range<usize>,
) -> ColumnReader {
    /// Captures them at a point of known rank.
    fn typed<const D: usize>(
        hooks: &mut TestHooks<'_>,
        point: PointInfo,
        columns: Range<usize>,
    ) -> ColumnReader {
        let typed = Point::<D>::try_from(point.clone()).expect("catalog point has this rank");
        let capture = hooks.capture(typed.tokens(columns));
        Box::new(move |hooks| {
            let values = hooks.get(&capture);
            let values = values.unwrap_or_else(|error| panic!("{}: {error}", point.name));
            Captured {
                point: point.clone(),
                shape: values.dims().to_vec(),
                dtype: values.dtype(),
                values: host(values),
            }
        })
    }
    let point = point.clone();
    match point.rank() {
        2 => typed::<2>(hooks, point, columns),
        3 => typed::<3>(hooks, point, columns),
        4 => typed::<4>(hooks, point, columns),
        5 => typed::<5>(hooks, point, columns),
        rank => panic!("no token point has rank {rank}: {}", point.name),
    }
}

/// Returns the attention pattern of every block of a catalog that attends, in block order.
fn pattern_points(catalog: &[PointInfo]) -> Vec<Point<4>> {
    let patterns = catalog.iter();
    let patterns = patterns.filter(|point| point.name.ends_with("attention.pattern"));
    let patterns = patterns.map(|point| Point::try_from(point.clone()));
    patterns.collect::<Result<_>>().unwrap()
}

/// Whether captures of `point` have one entry per token, so that passes can be joined.
fn follows_tokens(point: &PointInfo) -> bool {
    point.axes.iter().any(Axis::follows_tokens)
}

/// Tells which elements of an activation count.
type Relevant<'a> = dyn Fn(usize) -> bool + 'a;

/// Asserts that two passes captured the same activations.
fn assert_captures_agree(
    context: &str,
    actual: &[Captured],
    expected: &[Captured],
    tolerance: f32,
) {
    assert_captures_agree_within(context, actual, expected, |_, _| tolerance);
}

/// [`assert_captures_agree`] with a tolerance for each point that has a token axis.
///
/// `tolerance` gets the index of the point and tells which of its elements count. It is called in
/// the order of `expected`.
fn assert_captures_agree_within(
    context: &str,
    actual: &[Captured],
    expected: &[Captured],
    mut tolerance: impl FnMut(usize, &Relevant<'_>) -> f32,
) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, stateless)) in actual.iter().zip(expected).enumerate() {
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
        let relevant = |element: usize| links.is_none_or(|pattern| pattern.values[element] > 0.0);
        assert_agrees(
            &format!("{context}: {name}"),
            &actual.values,
            &stateless.values,
            tolerance(index, &relevant),
            relevant,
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

/// Returns the points whose activations a pass also returns as its hidden states.
///
/// These are the embedding, the residual stream after every block, and the final states, or
/// the output of the last layer that was added there.
fn returned_points(catalog: &[PointInfo]) -> Vec<PointInfo> {
    let stack = Stack::Decoder;
    let [first, last] = [stack.embedding(), stack.final_norm()].map(|point| point.info().name);
    let mut returned: Vec<PointInfo> = Vec::new();
    // Whether only added layers lie between a returned state and the current point.
    let mut directly_after = false;
    for point in catalog {
        let name = &point.name;
        if name.contains(".added.") {
            if directly_after && name.ends_with(".output") {
                returned.pop();
                returned.push(point.clone());
            }
            continue;
        }
        directly_after = *name == first || name.ends_with(".residual.post") || *name == last;
        if directly_after {
            returned.push(point.clone());
        }
    }
    returned
}

/// Asserts that a complete pass returns the hidden states that the hooks left behind.
///
/// `captured` holds [`returned_points`] after every other action. Comparing the outputs of a cached
/// pass with a complete one cannot show this, because the two could return the same wrong states.
fn assert_returned_states_are_captured(
    context: &str,
    case: &HookCase,
    output: &CausalLmOutput<TestBackend>,
    captured: &[Captured],
) {
    let valid = case.valid(0..case.columns()).concat();
    let states = output.hidden_states.iter();
    assert_eq!(states.len(), captured.len(), "{context}: returned states");
    // Models that keep them name the final states a second time.
    let states = states.chain(&output.final_hidden_state);
    for (state, captured) in states.zip(captured.iter().chain(captured.last())) {
        let channels = state.dims()[2];
        assert_agrees(
            &format!("{context}: returned {}", captured.point.name),
            &host(state.clone()),
            &captured.values,
            0.0,
            |index| valid[index / channels],
        );
    }
}

/// Runs `register`ed actions statelessly and in passes, and compares outputs and hidden states.
///
/// Returns the stateless final states, so callers can check that an action had an effect.
fn assert_actions_agree<M: HookedCausalLanguageModel<TestBackend>>(
    context: &str,
    model: &M,
    case: &HookCase,
    register: impl Fn(&mut TestHooks<'_>),
) -> Vec<f32> {
    let watched = returned_points(&model.cached_activation_points().unwrap());
    let mut reference = Hooks::new();
    register(&mut reference);
    let expected = capture_all(&mut reference, &watched);
    let complete = stateless(model, case, &mut reference).unwrap();
    let expected = read_all(&reference, &expected);
    assert_returned_states_are_captured(context, case, &complete, &expected);
    let mut hooks = Hooks::new();
    register(&mut hooks);
    let actual = capture_all(&mut hooks, &watched);
    let outputs = in_passes(model, case, &mut hooks).unwrap();
    assert_outputs_agree(context, case, outputs, &complete);
    assert_captures_agree(
        context,
        &read_all(&hooks, &actual),
        &expected,
        case.tolerance,
    );
    let last = expected.into_iter().next_back();
    last.expect("the final states are watched").values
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
    assert_extents_are_stated(&catalog);
    assert_catalog_order(model, case, &catalog);
    assert_parameters_are_drawn_in_order(model, case, &catalog);
    assert_captures_keep_every_number("F32", model, case, &catalog);
    assert_captures_conform(model, case, &catalog);
    assert_columns_without_a_token_conform(model, case, &catalog);
    assert_edits_conform(model, case, &catalog);
    assert_edits_reach_every_reader(model, case, &catalog);
    assert_failures_leave_the_cache(model, case, &catalog);
    let untracked = catalog.into_iter().filter(|point| !follows_tokens(point));
    untracked.map(|point| point.name).collect()
}

/// The catalog states how many heads, channels, experts, and slots each of its points has.
///
/// A pass fails when an activation contradicts a stated extent, so only a missing one can
/// stay unnoticed. What the points of a consumer's own layer state is up to the consumer.
fn assert_extents_are_stated(catalog: &[PointInfo]) {
    let of_the_input = [Axis::Batch, Axis::Token, Axis::Query, Axis::Key];
    let built_in = catalog.iter();
    for point in built_in.filter(|point| !point.name.contains(".added.")) {
        for axis in &point.axes {
            let known = of_the_input.contains(axis) || point.size(*axis).is_some();
            assert!(known, "{} does not state its {axis:?}", point.name);
        }
    }
}

/// Every pass emits every point of the catalog once, in the catalog's order.
pub(crate) fn assert_catalog_order<M: HookedCausalLanguageModel<TestBackend>>(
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

/// Makes every parameter lazy and notes which ones are drawn, by their place in the module.
struct Undrawn {
    /// The place of every drawn parameter, in the order of drawing.
    drawn: Arc<Mutex<Vec<usize>>>,
    /// The number of parameters visited so far.
    visited: usize,
}

impl ModuleMapper<TestBackend> for Undrawn {
    /// Replaces a parameter by a lazy one with the same value.
    fn map_float<const D: usize>(
        &mut self,
        param: Param<Tensor<TestBackend, D>>,
    ) -> Param<Tensor<TestBackend, D>> {
        let (id, tensor, _mapper) = param.consume();
        let (device, shape) = (tensor.device(), tensor.shape());
        let (drawn, place) = (Arc::clone(&self.drawn), self.visited);
        self.visited += 1;
        let draw = move |_: &_, _| {
            drawn.lock().unwrap().push(place);
            tensor.clone()
        };
        Param::uninitialized(id, draw, device, false, shape)
    }
}

/// Listing points draws no parameter of a fresh model, and captures leave the order of drawing.
///
/// Burn draws a parameter when something first reads it. In another order, the same seed gives
/// another model, so even a capture would seem to change what the model computes.
///
/// Tokens take the place of padding here. A capture of router scores may send padding to
/// other experts, which draws their parameters.
fn assert_parameters_are_drawn_in_order<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
    catalog: &[PointInfo],
) {
    let case = case.without_padding();
    let options = ForwardOptions::default();
    let fresh = || {
        let mut undrawn = Undrawn {
            drawn: Arc::default(),
            visited: 0,
        };
        (model.clone().map(&mut undrawn), undrawn.drawn)
    };
    let (listed, drawn) = fresh();
    let stateless = listed.activation_points().unwrap();
    assert_eq!(stateless, model.activation_points().unwrap());
    assert_eq!(listed.cached_activation_points().unwrap(), catalog);
    let drawn = drawn.lock().unwrap();
    assert!(drawn.is_empty(), "listing the points draws {drawn:?}");
    let order = |cached: bool, points: Option<&[PointInfo]>| {
        let (model, drawn) = fresh();
        let input = case.input(0..case.columns());
        let mut hooks = Hooks::new();
        capture_all(&mut hooks, points.unwrap_or_default());
        let output = if cached {
            let config = CacheConfig::new(case.rows.len(), case.columns()).unwrap();
            let state = model.new_decode_state_for(config, &Default::default());
            let mut state = state.unwrap();
            match points {
                None => model.prefill(input, &mut state, &options),
                Some(_) => model.prefill_with_hooks(input, &mut state, &options, &mut hooks),
            }
        } else {
            match points {
                None => model.forward(input, &options),
                Some(_) => model.forward_with_hooks(input, &options, &mut hooks),
            }
        };
        output.unwrap();
        drawn.lock().unwrap().clone()
    };
    let fused = without_matrices(catalog);
    let mut sets = vec![Vec::new(), fused, catalog.to_vec()];
    sets.extend(
        one_of_each_kind(catalog)
            .into_iter()
            .map(|point| vec![point]),
    );
    for cached in [false, true] {
        let expected = order(cached, None);
        assert!(!expected.is_empty(), "a pass draws the parameters it uses");
        for points in &sets {
            let names = points.iter().map(|point| &point.name).collect::<Vec<_>>();
            assert_eq!(
                order(cached, Some(points)),
                expected,
                "cached {cached}: parameters drawn while capturing {names:?}"
            );
        }
    }
}

/// Returns the points whose capture leaves the fused attention kernel in use.
fn without_matrices(catalog: &[PointInfo]) -> Vec<PointInfo> {
    let matrices = [".scores", ".pattern", ".sink_probability"];
    let kept = catalog.iter().filter(|point| {
        let mut suffixes = matrices.iter();
        !suffixes.any(|suffix| point.name.ends_with(suffix))
    });
    kept.cloned().collect()
}

/// Asserts that captures change no number of a pass while its attention keeps the fused kernel.
///
/// All other checks compare one pass with hooks to another, up to rounding. If the mere presence
/// of hooks took a pass through a coarser dtype, only this one would show it.
///
/// The text has tokens in place of its padding. A capture of router scores may send padding to
/// other experts, and some backends then round the tokens beside it in another way.
///
/// Returns whether passes without hooks also return every number of a complete pass.
fn assert_captures_keep_every_number<M: HookedCausalLanguageModel<TestBackend>>(
    context: &str,
    model: &M,
    case: &HookCase,
    catalog: &[PointInfo],
) -> bool {
    let case = &case.without_padding();
    let options = all_outputs();
    let config = CacheConfig::new(case.rows.len(), case.capacity).unwrap();
    let state = model.new_decode_state_for(config, &Default::default());
    let mut state = state.unwrap();
    let plain = case.passes().into_iter().map(|columns| {
        let input = case.input(columns.clone());
        let output = if case.is_prompt(&columns) {
            model.prefill(input, &mut state, &options)
        } else {
            model.decode(continuation(input), &mut state, &options)
        };
        returned(&output.unwrap())
    });
    let plain = plain.collect::<Vec<_>>();
    let everything = 0..case.columns();
    let complete = model.forward(case.input(everything.clone()), &options);
    let complete = returned(&complete.unwrap());

    for (actions, points) in [
        ("no action", Vec::new()),
        ("captures", without_matrices(catalog)),
    ] {
        let context = format!("{context}, {actions}");
        let mut hooks = Hooks::new();
        capture_all(&mut hooks, &points);
        let hooked = in_passes(model, case, &mut hooks).unwrap();
        for ((columns, output), expected) in hooked.into_iter().zip(&plain[case.plain..]) {
            assert_output_agrees(&context, case, &columns, &output, expected, 0.0);
        }
        let mut hooks = Hooks::new();
        capture_all(&mut hooks, &points);
        let output = stateless(model, case, &mut hooks).unwrap();
        assert_output_agrees(&context, case, &everything, &output, &complete, 0.0);
    }
    let mut passes = case.passes().into_iter().zip(plain);
    passes.all(|(columns, states)| {
        let mut states = states.into_iter().zip(&complete);
        states.all(|((_, state), (_, complete))| {
            let complete = complete.clone().narrow(1, columns.start, columns.len());
            host(state) == host(complete)
        })
    })
}

/// Compares captures of every point, first without and then with materialized attention.
fn assert_captures_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
    catalog: &[PointInfo],
) {
    let fused = without_matrices(catalog);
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

/// Captures in a column where no row holds a token have the stateless shape and read zero.
///
/// The model never processes such a column, so the passes before it have to tell the shape of
/// every point there. They compute one other point at a time. A kernel that leaves the rest
/// out calls [`Hooks::skip_point`] for it.
fn assert_columns_without_a_token_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
    catalog: &[PointInfo],
) {
    let last = case.columns();
    let ends = case.passes().into_iter().map(|columns| columns.end);
    let mut case = HookCase {
        ends: Some(ends.chain([last + 1]).collect()),
        ..case.clone()
    };
    for row in &mut case.rows {
        row.push(None);
    }
    let points = catalog.iter().filter(|point| follows_tokens(point));
    let points = points.collect::<Vec<_>>();
    let capture_last = |hooks: &mut TestHooks<'_>| {
        let captures = points.iter();
        let captures = captures.map(|point| capture_columns(hooks, point, last..last + 1));
        captures.collect::<Vec<_>>()
    };
    let mut reference = Hooks::new();
    let expected = capture_last(&mut reference);
    let _output = stateless(model, &case, &mut reference).unwrap();
    let expected = expected.iter().map(|capture| capture(&reference));
    let expected = expected.collect::<Vec<_>>();
    for beside in one_of_each_kind(catalog) {
        let mut hooks = Hooks::new();
        if follows_tokens(&beside) {
            let _reader = capture_columns(&mut hooks, &beside, 0..last);
        } else {
            hooks.capture_dynamic(beside.clone());
        }
        let captures = capture_last(&mut hooks);
        let _outputs = in_passes(model, &case, &mut hooks).unwrap();
        for (capture, expected) in captures.iter().zip(&expected) {
            let actual = capture(&hooks);
            let context = format!("{} beside {}", actual.point.name, beside.name);
            assert_eq!(actual.shape, expected.shape, "{context}: shape");
            assert_eq!(actual.dtype, expected.dtype, "{context}: dtype");
            let blank = actual.values.iter().all(|value| *value == 0.0);
            assert!(blank, "{context}: a column without a token reads zero");
        }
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
        if !follows_tokens(&point) || point.is_read_only() {
            continue;
        }
        let context = format!("bent {}", point.name);
        let edited = assert_actions_agree(&context, model, case, |hooks| {
            bend(hooks, &point, columns.clone());
        });
        assert_effect(&context, &edited);
    }
    if let Some(point) = pattern_points(catalog).pop() {
        // The last prompt column holds a token of every row and is visible to later queries.
        let key = case.prompt - 1;
        let edited = assert_actions_agree("knockout", model, case, |hooks| {
            hooks.edit(point.keys(key..key + 1).head(0), |links| links.zeros_like());
        });
        assert_effect("knockout", &edited);
    }
    // Replay the activations of another text into every column.
    let residual = Layer::decoder(0).residual_post();
    let mut hooks = Hooks::new();
    let saved = hooks.capture(&residual);
    let _output = stateless(model, &case.other_text(), &mut hooks).unwrap();
    let saved = hooks.get(&saved).unwrap();
    let edited = assert_actions_agree("replayed residual", model, case, |hooks| {
        hooks.replace(&residual, saved.clone());
    });
    assert_effect("replayed residual", &edited);
}

/// Every computation, and the caller, reads what an edit left, and not what was there before.
///
/// Comparing both kinds of pass cannot show an edit that both of them lose, or that reaches
/// only one of two readers: a state goes into a branch and into the next state. So one
/// stateless pass puts in the activations of two texts in turns. A branch depends on its input
/// alone, and everything after a state depends on that state alone. This tells what each
/// activation must be before its own change:
///
/// | Activation | Before its change | Change |
/// |---|---|---|
/// | state of the residual stream | the state before it plus the branches in between, all as changed | that of the other text |
/// | input of a branch | that of the text whose state was put in last | that of the other text |
/// | output of a branch | that of the text whose input was put in | an edit |
///
/// The final states follow from the state before them as an input does. The hidden states that
/// the pass returns are those that were put in, and its logits belong to the last of them.
fn assert_edits_reach_every_reader<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
    catalog: &[PointInfo],
) {
    // Layers that a consumer added change the stream between two of these points.
    if !model.added_layers().is_empty() {
        return;
    }
    let is_watched = |point: &&PointInfo| {
        let parts = point.name.split('.').collect::<Vec<_>>();
        matches!(
            parts[..],
            ["decoder", "embedding" | "final_norm"]
                | ["decoder", "layers", _, "residual", _]
                | ["decoder", "layers", _, _, "input" | "output"]
        )
    };
    let watched = catalog.iter().filter(is_watched).cloned();
    let points = watched.map(|point| Point::<3>::try_from(point).unwrap());
    let points = points.collect::<Vec<_>>();
    // All activations and the logits of this text and of another one.
    let texts = [case.clone(), case.other_text()].map(|text| {
        let mut hooks = Hooks::new();
        let captures = points.iter().map(|point| hooks.capture(point));
        let captures = captures.collect::<Vec<_>>();
        let output = stateless(model, &text, &mut hooks).unwrap();
        let shown = captures.iter().map(|capture| hooks.get(capture).unwrap());
        (shown.collect::<Vec<_>>(), output.logits)
    });
    let edit = |output: Tensor<TestBackend, 3>| output * -0.5 + 0.25;

    let mut hooks = Hooks::new();
    // The text whose state was put in last, that state plus the branches after it, and the
    // states that the pass has to return.
    let (mut text, mut state, mut returned) = (0, texts[0].0[0].clone(), Vec::new());
    let mut expected = Vec::new();
    for (index, point) in points.iter().enumerate() {
        let shown = hooks.capture(point);
        let of = |text: usize| texts[text].0[index].clone();
        let name = &point.info().name;
        let before = if name.ends_with(".input") {
            hooks.replace(point, of(1 - text));
            of(text)
        } else if name.ends_with(".output") {
            hooks.edit(point, edit);
            state = state + edit(of(1 - text));
            of(1 - text)
        } else {
            let is_sum = name.contains(".residual.");
            let before = if is_sum { state } else { of(text) };
            text = 1 - text;
            state = of(text);
            hooks.replace(point, state.clone());
            if !is_sum || name.ends_with(".post") {
                returned.push(state.clone());
            }
            before
        };
        expected.push((name.clone(), shown, before));
    }
    let output = stateless(model, case, &mut hooks).unwrap();

    let valid = case.valid(0..case.columns()).concat();
    let agree = |context: &str, actual: Tensor<TestBackend, 3>, expected| {
        let [_, _, channels] = actual.dims();
        let (actual, expected) = (host::<3>(actual), host::<3>(expected));
        let is_token = |index| valid[index / channels];
        assert_agrees(context, &actual, &expected, case.tolerance, is_token);
    };
    for (name, shown, before) in expected {
        let context = format!("{name} after other edits");
        agree(&context, hooks.get(&shown).unwrap(), before);
    }
    assert_eq!(output.hidden_states.len(), returned.len());
    let states = output.hidden_states.into_iter().zip(returned);
    for (index, (actual, expected)) in states.enumerate() {
        agree(&format!("returned state {index}"), actual, expected);
    }
    let last = output.final_hidden_state.unwrap();
    agree("returned final state", last, state);
    agree(
        "logits of edited states",
        output.logits,
        texts[text].1.clone(),
    );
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
///
/// Several edits at once may enlarge rounding, for example by shrinking the divisor of a
/// normalization, and every run of the suite draws new ones. The limit is therefore ten times
/// that of the case, which is twenty times the largest difference seen: relative above one,
/// 1.04e-5 in 1,500 runs of each of the eight callers on an Apple M3 Max, and 2.9e-6 in 4,000
/// of each on an Intel i9-10900KF.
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
    // A collection may serve any number of sequences, and one that failed.
    let _earlier = in_passes(model, case, &mut hooks).unwrap();
    let plan = SequencePlan::new(case.columns());
    let failed = hooks.run_passes(catalog, plan, |_| -> Result<()> { Err(deliberate()) });
    assert!(matches!(failed, Err(Error::Generation(_))));
    let outputs = in_passes(model, case, &mut hooks).unwrap();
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

/// Asserts that edits may combine all but tokens: the rows, heads, or channels of an activation.
///
/// The edit is `x / 2 + mean(x)` at one point, over one of these axes. Scores are
/// left out: a mean over rows or heads would mix in entries without a defined value.
///
/// One edit of this kind enlarges rounding little, so the case keeps its tolerance: in 1,500
/// runs of each of the eight callers no number differed by more than 3.6e-6, relative above
/// one, on an Apple M3 Max, nor by more than 1.9e-6 on an Intel i9-10900KF.
pub(crate) fn assert_mixing_edits_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
    point: Index,
    axis: Index,
) {
    /// Registers the edit at a point of known rank.
    fn typed<const D: usize>(hooks: &mut TestHooks<'_>, point: &PointInfo, axis: usize) {
        let point = Point::<D>::try_from(point.clone()).expect("catalog point has this rank");
        hooks.edit(point, move |x| x.clone() * 0.5 + x.mean_dim(axis));
    }
    let points = model.cached_activation_points().unwrap().into_iter();
    let points = points
        .filter(|point| {
            follows_tokens(point) && !point.is_read_only() && !point.name.ends_with(".scores")
        })
        .collect::<Vec<_>>();
    let point = point.get(&points);
    let mixed = (0..point.rank())
        .filter(|&axis| !point.axes[axis].follows_tokens() && point.axes[axis] != Axis::Key)
        .collect::<Vec<_>>();
    let axis = *axis.get(&mixed);
    let mut case = case.clone();
    case.plain = 0;
    let context = format!("{} mixed over {:?}", point.name, point.axes[axis]);
    let _states = assert_actions_agree(&context, model, &case, |hooks| match point.rank() {
        2 => typed::<2>(hooks, point, axis),
        3 => typed::<3>(hooks, point, axis),
        4 => typed::<4>(hooks, point, axis),
        5 => typed::<5>(hooks, point, axis),
        rank => panic!("no token point has rank {rank}: {}", point.name),
    });
}

/// Asserts that two models show and return the same in a complete pass, with and without an edit.
///
/// They hold the same numbers in different forms, such as packed and unpacked matrices. The edit is
/// at one point of each kind, over all tokens: a kernel may only read some matrices, or read them
/// in another way, when an action needs what it hides.
pub(crate) fn assert_same_activations<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    reference: &M,
    case: &HookCase,
) {
    let catalog = model.cached_activation_points().unwrap();
    assert_eq!(catalog, reference.cached_activation_points().unwrap());
    let edited = one_of_each_kind(&catalog).into_iter();
    let edited = edited.filter(|point| follows_tokens(point) && !point.is_read_only());
    for edited in iter::once(None).chain(edited.map(Some)) {
        let context = edited.as_ref();
        let context = context.map_or("no action", |point| point.name.as_str());
        let [(actual, output), (expected, complete)] = [model, reference].map(|model| {
            let mut hooks = Hooks::new();
            if let Some(point) = &edited {
                bend(&mut hooks, point, 0..case.columns());
            }
            let captures = capture_all(&mut hooks, &catalog);
            let output = stateless(model, case, &mut hooks).unwrap();
            (read_all(&hooks, &captures), output)
        });
        assert_captures_agree(context, &actual, &expected, case.tolerance);
        assert_outputs_agree(context, case, vec![(0..case.columns(), output)], &complete);
    }
}

/// Picks one point of every kind that lies inside the mixers of a model and takes edits.
fn points_inside_mixers<M: HookedCausalLanguageModel<TestBackend>>(model: &M) -> Vec<PointInfo> {
    let mut points = model.cached_activation_points().unwrap();
    points.retain(|point| {
        point.name.contains(".attention.") && follows_tokens(point) && !point.is_read_only()
    });
    one_of_each_kind(&points)
}

/// Asserts that an edit inside a mixer acts on all later passes, however the text is split.
///
/// Edits one point of every kind below `attention.` at all columns but the first and the last,
/// and compares every split of `rows` with one stateless pass. Each split runs twice: with
/// `prefill` for every pass that it accepts, and with `decode` alone. A mixer may have a
/// kernel for each.
pub(crate) fn assert_every_split_conforms<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    rows: &[&[Option<i64>]],
) {
    let columns = rows[0].len();
    let text = HookCase::new(rows, columns);
    for point in points_inside_mixers(model) {
        let register = |hooks: &mut TestHooks<'_>| bend(hooks, &point, 1..columns - 1);
        let mut hooks = Hooks::new();
        register(&mut hooks);
        let complete = stateless(model, &text, &mut hooks).unwrap();
        for split in text.every_split() {
            for prompt in [columns, 0] {
                let split = HookCase {
                    prompt,
                    ..split.clone()
                };
                let mut hooks = Hooks::new();
                register(&mut hooks);
                let outputs = in_passes(model, &split, &mut hooks).unwrap();
                let context = format!("bent {}, {:?}", point.name, split.passes());
                assert_outputs_agree(&context, &split, outputs, &complete);
            }
        }
    }
}

/// Asserts that a transaction keeps what actions did to the accepted tokens, and nothing else.
///
/// Both `rows` hold a prompt of three tokens, some proposals, and a last token. One pass
/// reads all proposals and edits the second of them inside a mixer. Then the first row keeps
/// some of them, and the second row as many as the first rejects. What the last token sees
/// has to be what a stateless pass over each row's accepted text gives, in which the edit is
/// missing if its token was rejected.
///
/// `new_state` allocates a decode state with room for the proposals, and `tensors` borrows
/// the tensors of one.
pub(crate) fn assert_proposals_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    rows: [&[i64]; 2],
    new_state: impl Fn() -> M::State,
    tensors: impl Fn(&mut M::State) -> &mut TensorDecodeState<TestBackend>,
) {
    let prompt = 3;
    let last = rows[0].len() - 1;
    let proposals = last - prompt;
    let texts = rows.map(|row| row.iter().copied().map(Some).collect::<Vec<_>>());
    let text = HookCase::new(&texts.each_ref().map(Vec::as_slice), prompt);
    let run = |columns, state: &mut M::State, mut hooks: TestHooks<'_>| {
        let input = continuation(text.input(columns));
        let output = model.decode_with_hooks(input, state, &all_outputs(), &mut hooks);
        output.unwrap().logits
    };
    for point in points_inside_mixers(model) {
        for kept in 0..=proposals {
            let accepted = [kept, proposals - kept];
            let mut state = new_state();
            run(0..prompt, &mut state, Hooks::new());
            let mark = tensors(&mut state).begin_transaction().unwrap();
            let mut hooks = Hooks::new();
            bend(&mut hooks, &point, 1..2);
            let staged = run(prompt..last, &mut state, hooks);
            let committed = tensors(&mut state).commit_prefixes(mark, &accepted, None);
            committed.unwrap();
            let next = run(last..last + 1, &mut state, Hooks::new());
            for (row, accepted) in accepted.into_iter().enumerate() {
                let mut tokens = texts[row][..prompt + accepted].to_vec();
                tokens.push(texts[row][last]);
                let mut hooks = Hooks::new();
                if accepted > 1 {
                    bend(&mut hooks, &point, prompt + 1..prompt + 2);
                }
                let alone = HookCase::new(&[&tokens], prompt);
                let complete = stateless(model, &alone, &mut hooks).unwrap().logits;
                // The accepted proposals are the first ones of the pass, or none.
                let vocabulary = complete.dims()[2];
                let mut actual = host(staged.clone().narrow(0, row, 1));
                actual.truncate(accepted * vocabulary);
                actual.extend(host(next.clone().narrow(0, row, 1)));
                assert_agrees(
                    &format!("bent {}, row {row} keeps {accepted}", point.name),
                    &actual,
                    &host(complete.narrow(1, prompt, accepted + 1)),
                    alone.tolerance,
                    |_| true,
                );
            }
        }
    }
}

/// The error of a callback that fails on purpose.
fn deliberate() -> Error {
    Error::Generation("deliberate".into())
}

/// Asserts that nothing a failed pass wrote reaches a later one.
///
/// Before the pass that `failing` picks, another one reads all remaining columns
/// with infinite keys and values and then fails. The passes after it are shorter,
/// so they read slots that it has written. What its attention returns is zeroed: a
/// router refuses scores that are not finite, and every layer has to write its keys
/// before the pass fails.
pub(crate) fn assert_abandoned_passes_leave_the_cache<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
    failing: Index,
) {
    let config = CacheConfig::new(case.rows.len(), case.capacity).unwrap();
    let mut state = model
        .new_decode_state_for(config, &Default::default())
        .unwrap();
    let catalog = model.cached_activation_points().unwrap();
    let mut passes = case.passes();
    passes.retain(|columns| case.active(columns).contains(&true));
    let failing = failing.index(passes.len());
    let mut outputs = Vec::new();
    for (index, columns) in passes.into_iter().enumerate() {
        if index == failing {
            let mut hooks = Hooks::new();
            for point in &catalog {
                if [".key", ".value"]
                    .iter()
                    .any(|end| point.name.ends_with(end))
                {
                    let point = Point::<4>::try_from(point.clone()).unwrap();
                    hooks.edit(point, |stored| stored * f32::INFINITY);
                } else if point.name.ends_with(".attention.output") {
                    let point = Point::<3>::try_from(point.clone()).unwrap();
                    hooks.edit(point, |output| output.zeros_like());
                }
            }
            hooks.try_edit(Stack::Decoder.final_norm(), |_| Err(deliberate()));
            let rest = columns.start..case.columns();
            let error = run_pass(model, case, rest, &mut state, &mut hooks).unwrap_err();
            assert!(matches!(error, Error::Intervention { .. }), "{error}");
        }
        let output = run_pass(model, case, columns.clone(), &mut state, &mut Hooks::new());
        outputs.push((columns, output.unwrap()));
    }
    let complete = stateless(model, case, &mut Hooks::new()).unwrap();
    assert_outputs_agree("after an abandoned pass", case, outputs, &complete);
}

/// Asserts that a pass which fails after its last computation leaves the cache as it was.
///
/// The model lists `unseen` and never emits it. A pass that has to capture it finds that out when
/// everything has run, so a model that fills its cache before the hooks have accepted the pass
/// shows here. Each pass of the case fails once and is then repeated without hooks.
pub(crate) fn assert_late_failures_leave_the_cache<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
    unseen: &Point<3>,
) {
    let config = CacheConfig::new(case.rows.len(), case.capacity).unwrap();
    let state = model.new_decode_state_for(config, &Default::default());
    let mut state = state.unwrap();
    let mut passes = case.passes();
    passes.retain(|columns| case.active(columns).contains(&true));
    let outputs = passes.into_iter().map(|columns| {
        let lengths = state.lengths().to_vec();
        let mut hooks = Hooks::new();
        let _capture = hooks.capture(unseen);
        let error = run_pass(model, case, columns.clone(), &mut state, &mut hooks).unwrap_err();
        let error = error.to_string();
        assert!(error.contains(&unseen.info().name), "{error}");
        assert_eq!(state.lengths(), lengths, "columns {columns:?}");
        let output = run_pass(model, case, columns.clone(), &mut state, &mut Hooks::new());
        (columns, output.unwrap())
    });
    let outputs = outputs.collect();
    let complete = stateless(model, case, &mut Hooks::new()).unwrap();
    assert_outputs_agree("after a late failure", case, outputs, &complete);
}

/// Asserts that a cache whose rows moved or lost tokens serves hooks like the text that is left.
///
/// Hooked passes fill a cache with six, three, and five tokens in three rows. Then each row keeps
/// its first `kept` tokens, or rows move, or both. Two more hooked passes follow, and what they
/// return and show at every point has to be what one stateless pass computes for the rearranged
/// text. The same edits act throughout, so cached tokens keep what they did to them.
///
/// The dropped tokens leave keys and values behind that are not finite, so that a single read of
/// them spoils a row, even with a weight of zero. What an attention or an added layer returns for
/// these tokens is zeroed, because a router refuses such scores. A pass also multiplies the values
/// that its earlier tokens may not see, so no pass holds both kept and dropped tokens of a row.
///
/// A ring can only drop tokens before it is full, or all tokens of a row, and a recurrent state
/// only the latter.
pub(crate) fn assert_rearranged_caches_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    kept: [usize; 3],
) {
    let filled = 7;
    let rows: [&[Option<i64>]; 3] = [
        &[
            None,
            Some(12),
            Some(5),
            Some(30),
            Some(9),
            Some(21),
            Some(4),
            Some(7),
            Some(26),
            None,
        ],
        &[
            Some(17),
            None,
            Some(8),
            Some(25),
            None,
            None,
            None,
            Some(2),
            Some(28),
            Some(6),
        ],
        &[
            None,
            None,
            Some(3),
            Some(14),
            Some(1),
            Some(10),
            Some(19),
            Some(11),
            None,
            None,
        ],
    ];
    let columns = rows[0].len();
    let batch = rows.len();
    // The columns of the tokens that the cache holds before it is rearranged.
    let places = rows.map(|row| {
        (0..filled)
            .filter(|&column| row[column].is_some())
            .collect()
    });
    let places: [Vec<usize>; 3] = places;
    let everything = [6, 3, 5];
    assert_eq!(places.each_ref().map(Vec::len), everything);

    let catalog = model.cached_activation_points().unwrap();
    let mut tokenwise = catalog.clone();
    tokenwise.retain(follows_tokens);
    let edited = tokenwise.iter().filter(|point| {
        let first = point.name.contains(".layers.0.");
        first
            && [".residual.pre", ".attention.value", ".attention.key"]
                .iter()
                .any(|end| point.name.ends_with(end))
    });
    let edited = edited.collect::<Vec<_>>();
    let register = |hooks: &mut TestHooks<'_>, columns: Range<usize>| {
        for point in &edited {
            bend(hooks, point, columns.clone());
        }
    };
    for (context, kept, sources) in [
        ("moved rows", everything, [2, 1, 1]),
        ("dropped tokens", kept, [0, 1, 2]),
        ("dropped tokens and moved rows", kept, [1, 2, 0]),
    ] {
        let config = CacheConfig::new(batch, columns).unwrap();
        let state = model.new_decode_state_for(config, &Default::default());
        let mut state = state.unwrap();
        let mut hooks = Hooks::new();
        register(&mut hooks, 0..filled);
        let mut ends = vec![4, filled, filled + 2, columns];
        for (row, places) in places.iter().enumerate() {
            let Some(&first) = places.get(kept[row]) else {
                continue;
            };
            ends.push(first);
            for point in &catalog {
                if [".attention.key", ".attention.value"]
                    .iter()
                    .any(|end| point.name.ends_with(end))
                {
                    let point = Point::<4>::try_from(point.clone()).unwrap();
                    let dropped = point.batch(row).tokens(first..filled);
                    hooks.edit(dropped, |stored| stored * f32::INFINITY);
                } else if point.name.ends_with(".attention.output")
                    || point.name.contains(".added.") && point.name.ends_with(".output")
                {
                    let point = Point::<3>::try_from(point.clone()).unwrap();
                    let dropped = point.batch(row).tokens(first..filled);
                    hooks.edit(dropped, |output| output.zeros_like());
                }
            }
        }
        ends.sort_unstable();
        ends.dedup();
        let text = HookCase {
            ends: Some(ends),
            ..HookCase::new(&rows, filled)
        };
        let (passes, later) = text
            .passes()
            .into_iter()
            .partition::<Vec<_>, _>(|columns| columns.end <= filled);
        let plan = SequencePlan::new(filled);
        let filling = hooks.run_passes(catalog.clone(), plan, |hooks| {
            for columns in passes {
                run_pass(model, &text, columns, &mut state, hooks)?;
            }
            Ok(())
        });
        filling.unwrap();
        if kept != everything {
            state.truncate(&kept).unwrap();
        }
        if sources != [0, 1, 2] {
            state.reorder(&sources).unwrap();
        }
        assert_eq!(state.lengths(), sources.map(|row| kept[row]), "{context}");

        // The text that is left, with its cached tokens right before the later ones.
        let left = sources.map(|row| {
            let cached = places[row][..kept[row]]
                .iter()
                .map(|&column| rows[row][column]);
            let padding = iter::repeat_n(None, filled - kept[row]);
            let later = rows[row][filled..].iter().copied();
            padding.chain(cached).chain(later).collect::<Vec<_>>()
        });
        let left = left.each_ref().map(Vec::as_slice);
        let left = HookCase::new(&left, filled);
        let show = |hooks: &mut TestHooks<'_>| {
            let readers = tokenwise.iter();
            let readers = readers.map(|point| capture_columns(hooks, point, filled..columns));
            readers.collect::<Vec<_>>()
        };
        let read = |hooks: &TestHooks<'_>, readers: Vec<ColumnReader>| {
            readers.iter().map(|read| read(hooks)).collect::<Vec<_>>()
        };
        let mut reference = Hooks::new();
        register(&mut reference, 0..columns);
        let expected = show(&mut reference);
        let complete = stateless(model, &left, &mut reference).unwrap();
        let mut hooks = Hooks::new();
        register(&mut hooks, filled..columns);
        let actual = show(&mut hooks);
        let plan = SequencePlan::new(columns);
        let plan = plan.after_prompt(&left.valid(0..filled).concat(), batch);
        let outputs = hooks.run_passes(catalog.clone(), plan.unwrap(), |hooks| {
            let outputs = later.into_iter().map(|columns| {
                let output = run_pass(model, &left, columns.clone(), &mut state, hooks)?;
                Ok((columns, output))
            });
            outputs.collect::<Result<Outputs<_>>>()
        });
        assert_outputs_agree(context, &left, outputs.unwrap(), &complete);
        let (actual, expected) = (read(&hooks, actual), read(&reference, expected));
        assert_captures_agree(context, &actual, &expected, left.tolerance);
    }
}

/// Asserts that a refused cached call releases earlier captures and names the plain call's reason.
pub(crate) fn assert_refused_calls_conform<M: HookedCausalLanguageModel<TestBackend>>(model: &M) {
    let options = ForwardOptions::default();
    let new_state = |rows: usize| {
        let config = CacheConfig::new(rows, 4).unwrap();
        model.new_decode_state_for(config, &Default::default())
    };
    let hidden = Layer::decoder(0).residual_post();

    // Three more tokens do not fit behind two in a cache of four.
    let long = HookCase::new(&[&[3, 17, 8, 25, 11].map(Some)], 2);
    let mut state = new_state(1).unwrap();
    let mut hooks = Hooks::new();
    let captured = hooks.capture(&hidden);
    model
        .prefill_with_hooks(long.input(0..2), &mut state, &options, &mut hooks)
        .unwrap();
    assert_eq!(hooks.get(&captured).unwrap().dims()[1], 2);
    let rest = continuation(long.input(2..5));
    model
        .decode_with_hooks(rest, &mut state, &options, &mut hooks)
        .unwrap_err();
    assert!(hooks.get(&captured).is_err(), "captures of another call");
    assert_eq!(state.lengths(), [2]);

    // A prompt needs a token in every row, with and without actions.
    let empty = HookCase::new(&[&[Some(3), Some(17)], &[None, None]], 2);
    let mut state = new_state(2).unwrap();
    let plain = model.prefill(empty.input(0..2), &mut state, &options);
    let plain = plain.unwrap_err().to_string();
    for registered in [false, true] {
        let mut hooks = Hooks::new();
        if registered {
            let _captured = hooks.capture(&hidden);
        }
        let hooked = model.prefill_with_hooks(empty.input(0..2), &mut state, &options, &mut hooks);
        assert_eq!(hooked.unwrap_err().to_string(), plain);
    }
    assert_eq!(state.lengths(), [0, 0]);
}

/// Asserts that a call without any token returns zeros like the tensors of every other call.
///
/// A caller joins the outputs of all its calls, so their shapes and dtypes have to agree, in half
/// precision too. No block runs in such a call, so the family has to know both by itself. A loss
/// over routers averages no token then, and is zero instead of undefined.
pub(crate) fn assert_calls_without_a_token_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
) {
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let model = model.clone().map(&mut Cast(dtype));
        for logits in [
            LogitsSelection::All,
            LogitsSelection::Last,
            LogitsSelection::Positions(vec![1, 0, 1]),
        ] {
            let context = format!("{dtype:?}, {logits:?}");
            let options = ForwardOptions {
                logits,
                hidden_states: true,
                attentions: true,
                router_logits: true,
                auxiliary_losses: true,
            };
            let [usual, empty] = [Some(3), None].map(|token| {
                let rows = [[Some(5), Some(8), token, token]; 2];
                let case = HookCase::new(&rows.each_ref().map(|row| row.as_slice()), 2);
                let config = CacheConfig::new(rows.len(), case.columns()).unwrap();
                let state = model.new_decode_state_for(config, &Default::default());
                let mut state = state.unwrap();
                let prompt = case.input(0..2);
                model.prefill(prompt, &mut state, &options).unwrap();
                let step = continuation(case.input(2..4));
                model.decode(step, &mut state, &options).unwrap()
            });
            let states = [&usual, &empty].map(|output| {
                let routers = output.routers.iter().enumerate();
                let routers = routers.map(|(index, router)| {
                    let scores = router.logits.clone().expect("the router ran");
                    (format!("scores of router {index}"), scores)
                });
                returned(output).into_iter().chain(routers)
            });
            let [expected, actual] = states.map(Iterator::collect::<Vec<_>>);
            assert_eq!(actual.len(), expected.len(), "{context}");
            for ((name, actual), (_, expected)) in actual.into_iter().zip(expected) {
                assert_eq!(actual.dims(), expected.dims(), "{context}: {name}");
                assert_zeros(&format!("{context}: {name}"), actual, expected.dtype());
            }
            let losses = [&usual, &empty].map(|output| {
                let routers = output.routers.iter();
                let routers = routers.map(|router| [&router.load_balancing_loss, &router.z_loss]);
                let losses = iter::once(&output.load_balancing_loss).chain(routers.flatten());
                losses.cloned().collect::<Vec<_>>()
            });
            let [expected, actual] = losses;
            assert_eq!(actual.len(), expected.len(), "{context}: losses");
            for pair in actual.into_iter().zip(expected) {
                match pair {
                    (Some(actual), Some(expected)) => {
                        assert_zeros(&format!("{context}: losses"), actual, expected.dtype());
                    }
                    (None, None) => {}
                    _ => panic!("{context}: a loss is missing or not requested"),
                }
            }
            assert_eq!(empty.attentions.len(), usual.attentions.len(), "{context}");
            for (actual, expected) in empty.attentions.into_iter().zip(usual.attentions) {
                let [batch, heads, queries, _] = expected.dims();
                // The cache still holds the prompt alone.
                assert_eq!(actual.dims(), [batch, heads, queries, 2], "{context}");
                assert_zeros(&format!("{context}: attentions"), actual, expected.dtype());
            }
        }
    }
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

/// Asserts that attention keeps its fused kernel in every pass that needs no attention matrix.
///
/// Looks at the first attention of the model, and counts the calls that leave the matrices to
/// the backend. Compared are plain passes, passes with captures elsewhere, and passes before
/// the first selected key exists; their outputs must also agree bit for bit. The
/// text needs a row with padding, for which stateless passes declare validity.
///
/// The bits are those of BF16. A captured activation reads zero at padding, which may
/// then choose other experts, and the last bits of an F32 product, or of an F16 product on
/// x86-64 (see [`assert_half_precision_hooks_conform`]), depend on the number of tokens in it.
/// A BF16 product is an F32 sum rounded once.
pub(crate) fn assert_unrequested_matrices_stay_fused<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
) {
    let model = model.clone().map(&mut Cast(DType::BF16));
    let catalog = model.cached_activation_points().unwrap();
    let elsewhere = catalog
        .iter()
        .filter(|point| !point.axes.contains(&Axis::Key) && !point.name.ends_with("probability"));
    let elsewhere = elsewhere.cloned().collect::<Vec<_>>();
    let pattern = pattern_points(&catalog).swap_remove(0);
    let last = case.columns() - 1;
    // Logits of all tokens, one entry per pass, and the number of fused calls, in the
    // stateless pass and in cached passes.
    let run = |register: &dyn Fn(&mut TestHooks<'_>)| {
        let tokens = |columns: Range<usize>, output: CausalLmOutput<TestBackend>| {
            let valid = case.valid(columns).concat();
            let width = output.logits.dims()[2];
            let logits = host(output.logits).into_iter().enumerate();
            let logits = logits.filter(|(index, _)| valid[index / width]);
            logits.map(|(_, logit)| logit).collect::<Vec<_>>()
        };
        let mut hooks = Hooks::new();
        register(&mut hooks);
        let (complete, fused) = fused_audit::count(|| stateless(&model, case, &mut hooks).unwrap());
        let complete = (vec![tokens(0..last + 1, complete)], fused);
        let (passes, fused) = fused_audit::count(|| in_passes(&model, case, &mut hooks).unwrap());
        let passes = passes.into_iter();
        let passes = passes.map(|(columns, output)| tokens(columns, output));
        [complete, (passes.collect::<Vec<_>>(), fused)]
    };
    let plain = run(&|_| {});
    let captured = run(&|hooks| drop(capture_all(hooks, &elsewhere)));
    assert_eq!(captured, plain, "captures away from the matrices");

    // Attention without a fused kernel computes its matrices in any case, so that reading
    // them changes no bit. A case declares it (`HookCase::with_computed_matrices`).
    let read = run(&|hooks| {
        let _links = hooks.capture(&pattern);
    });
    if case.computes_matrices {
        assert_eq!(read, plain, "passes that read the pattern");
        assert!(
            plain.iter().all(|(_, fused)| *fused == 0),
            "a fused kernel ran"
        );
        return;
    }
    let late = run(&|hooks| {
        let _links = hooks.capture(pattern.keys(last..));
    });
    let [_, (passes, _)] = &plain;
    let before = passes.len() - 1;
    assert_eq!(
        late[1].0[..before],
        passes[..before],
        "before the first key"
    );
    let fused = |runs: &[(Vec<Vec<f32>>, usize); 2]| [runs[0].1, runs[1].1];
    let [complete, cached] = fused(&plain);
    assert_eq!(
        fused(&read),
        [complete - 1, cached - passes.len()],
        "every pass reads links"
    );
    assert_eq!(
        fused(&late),
        [complete - 1, cached - 1],
        "only the last pass reads links"
    );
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
        let patterns = pattern_points(&catalog);
        if let Some(pattern) = patterns.get(patterns.len() / 2) {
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
    let patterns = pattern_points(&model.cached_activation_points().unwrap());
    assert!(!patterns.is_empty(), "the model does not attend");
    let register = |hooks: &mut TestHooks<'_>| {
        let mut captures = Vec::new();
        for pattern in &patterns {
            captures.extend([
                hooks.capture(pattern.tokens(2..)),
                hooks.capture(pattern.tokens(2..3)),
                hooks.capture(pattern.keys(3..)),
                hooks.capture(pattern.keys(2..4)),
            ]);
        }
        captures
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

/// Asserts that captures of nothing but padding keep their shape, whatever else a pass computes.
///
/// The text is a token and a column of padding, in two passes, so no pass computes the second
/// column. Each pass must then tell the shape of every point that it leaves out. Which points it
/// leaves out depends on the others: a request for the scores, for example, makes attention
/// take the path that also computes the context. Every point is therefore read at the padding
/// once without another request and once beside each point of the catalog.
pub(crate) fn assert_padding_captures_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
) {
    /// Returns the shape and the values of one capture.
    type Read = Box<dyn Fn(&TestHooks<'_>) -> Result<(Vec<usize>, Vec<f32>)>>;

    /// Captures the second column of a point of known rank.
    fn typed<const D: usize>(hooks: &mut TestHooks<'_>, point: &PointInfo) -> Read {
        let point = Point::<D>::try_from(point.clone()).expect("catalog point has this rank");
        let capture = hooks.capture(point.tokens(1..));
        Box::new(move |hooks| {
            let padding = hooks.get(&capture)?;
            Ok((padding.dims().to_vec(), host(padding)))
        })
    }
    let case = HookCase::new(&[&[Some(0), None]], 1);
    let catalog = model.cached_activation_points().unwrap();
    let mut reference = Hooks::new();
    let captures = capture_all(&mut reference, &catalog);
    let _output = stateless(model, &case, &mut reference).unwrap();
    let mut expected = read_all(&reference, &captures);
    expected.retain(|captured| follows_tokens(&captured.point));
    for captured in &mut expected {
        let tokens = captured.point.axes.iter().position(Axis::follows_tokens);
        captured.shape[tokens.unwrap()] = 1;
    }
    for requested in iter::once(None).chain(catalog.iter().map(Some)) {
        let mut hooks = Hooks::new();
        let _requested = requested.map(|point| hooks.capture_dynamic(point.clone()));
        let readers = expected.iter().map(|captured| {
            let point = &captured.point;
            match point.rank() {
                2 => typed::<2>(&mut hooks, point),
                3 => typed::<3>(&mut hooks, point),
                4 => typed::<4>(&mut hooks, point),
                5 => typed::<5>(&mut hooks, point),
                rank => panic!("no token point has rank {rank}: {}", point.name),
            }
        });
        let readers = readers.collect::<Vec<_>>();
        let _outputs = in_passes(model, &case, &mut hooks).unwrap();
        for (read, captured) in readers.iter().zip(&expected) {
            let beside = requested.map_or("no other point", |point| &point.name);
            let context = format!("{} beside {beside}", captured.point.name);
            let (shape, values) = read(&hooks).unwrap_or_else(|error| panic!("{context}: {error}"));
            assert_eq!(shape, captured.shape, "{context}");
            assert!(values.iter().all(|value| *value == 0.0), "{context}");
        }
    }
}

/// Asserts that a pass in stages shows and edits every point as the complete pass does.
///
/// The embedding, each block, and the final norm run alone, with the actions that the complete
/// pass has in all of them: edits of every state of the residual stream and of every attention
/// pattern, and a capture of every point. They have to agree at padding too, which both edits
/// would revive if they reached it.
pub(crate) fn assert_stages_conform<M>(model: &M, case: &HookCase)
where
    M: HookedModel<TestBackend, Input = CausalLmInput<TestBackend>> + StagedModel<TestBackend>,
{
    let catalog = model.activation_points().unwrap();
    // Registers the actions at the points of the stage whose names start with `prefix`.
    let watch = |hooks: &mut TestHooks<'_>, prefix: &str| {
        let points = catalog
            .iter()
            .filter(|point| point.name.starts_with(prefix));
        let points = points.cloned().collect::<Vec<_>>();
        for point in &points {
            let parts = point.name.split('.').collect::<Vec<_>>();
            match parts[..] {
                [_, "embedding" | "final_norm"] | [_, _, _, "residual", _] => {
                    let state = Point::<3>::try_from(point.clone()).unwrap();
                    hooks.edit(state, |state| state * 0.5 + 0.25);
                }
                [_, _, _, "attention", "pattern"] => {
                    let pattern = Point::<4>::try_from(point.clone()).unwrap();
                    hooks.edit(pattern, |pattern| pattern + 0.125);
                }
                _ => {}
            }
        }
        capture_all(hooks, &points)
    };
    let input = || case.input(0..case.columns());
    let mut hooks = Hooks::new();
    let expected = watch(&mut hooks, "decoder.");
    let complete = model.forward_with_hooks(input(), &ForwardOptions::default(), &mut hooks);
    drop(complete.unwrap());
    let expected = read_all(&hooks, &expected);

    let mut actual = Vec::new();
    let mut stage = |prefix: &str, run: &dyn Fn(&mut TestHooks<'_>) -> Result<HiddenState<_>>| {
        let mut hooks = Hooks::new();
        let captures = watch(&mut hooks, prefix);
        let state = run(&mut hooks).unwrap();
        actual.extend(read_all(&hooks, &captures));
        state
    };
    let mut state = stage("decoder.embedding", &|hooks| {
        model.embed_with_hooks(input(), hooks)
    });
    for block in 0..model.num_layers() {
        state = stage(&format!("decoder.layers.{block}."), &|hooks| {
            model.run_layers_with_hooks(state.clone(), block..block + 1, hooks)
        });
    }
    state = stage("decoder.final_norm", &|hooks| {
        model.normalize_with_hooks(state.clone(), hooks)
    });
    assert_captures_agree("in stages", &actual, &expected, case.tolerance);
    let last = actual.last().unwrap();
    assert_eq!(last.point.name, "decoder.final_norm");
    assert_eq!(host(state.hidden), last.values, "the returned state");
}

/// Asserts that the attention policies of staged passes mean what [`AttentionPolicy`] says.
///
/// In a layer with a policy, a token spreads its probability in proportion to
/// `exp(score + bias)` over the keys that causality, the allowed links, and padding leave it.
/// The pass shows the scores and the probabilities, so this needs no second implementation.
/// The probabilities of a token are compared after division by their sum, because a learned
/// sink takes a share of the whole. Without hooks the pass has to return the same states.
pub(crate) fn assert_policies_conform<M>(model: &M, case: &HookCase)
where
    M: HookedModel<TestBackend> + StagedModel<TestBackend>,
{
    let blocks = 0..model.num_layers();
    let columns = 0..case.columns();
    let valid = case.valid(columns.clone());
    // The states of the real tokens.
    let real = |states: Tensor<TestBackend, 3>| {
        let channels = states.dims()[2];
        let states = host(states);
        let tokens = states.chunks(channels).zip(valid.concat());
        let tokens = tokens.filter(|(_, is_token)| *is_token);
        tokens
            .flat_map(|(token, _)| token.to_vec())
            .collect::<Vec<_>>()
    };
    let catalog = model.activation_points().unwrap();
    let mut layers = blocks
        .clone()
        .map(|block| model.layer(block))
        .collect::<Vec<_>>();
    layers.retain(|layer| catalog.contains(&layer.self_attention().pattern().info()));
    assert!(!layers.is_empty(), "the model does not attend");
    for layer in layers {
        let points = layer.self_attention();
        // Runs all blocks, this one with a policy.
        let run = |policy: &AttentionPolicy<TestBackend>, hooks: &mut TestHooks<'_>| {
            let mut state = model.embed(case.input(columns.clone())).unwrap();
            state.context = state.context.with_layer_attention(layer, policy.clone());
            let state = model.run_layers_with_hooks(state, blocks.clone(), hooks);
            real(state.unwrap().hidden)
        };
        let watch = |policy: &AttentionPolicy<TestBackend>| {
            let mut hooks = Hooks::new();
            let captures = [points.scores(), points.pattern()].map(|point| hooks.capture(point));
            let states = run(policy, &mut hooks);
            (captures.map(|capture| hooks.get(&capture).unwrap()), states)
        };
        let ([scores, _], untouched) = watch(&AttentionPolicy::causal());
        let shape = scores.dims();
        // Computes a number for the row, head, query, and key of every link.
        let plane = |number: &dyn Fn([usize; 4]) -> f32| {
            let [_, heads, queries, keys] = shape;
            let links = (0..shape.iter().product()).map(|link: usize| {
                let (query, key) = (link / keys, link % keys);
                let (head, query) = (query / queries, query % queries);
                number([head / heads, head % heads, query, key])
            });
            let links = TensorData::new(links.collect::<Vec<_>>(), shape);
            Tensor::<TestBackend, 4>::from_data(links, &Default::default())
        };
        let bias = plane(&|[row, head, query, key]| {
            ((5 * row + 3 * head + 7 * query + 4 * key) % 9) as f32 / 4.0 - 1.0
        });
        let some = plane(&|[row, head, query, key]| {
            f32::from(query == key || (row + head + 2 * query + key) % 3 != 0)
        });
        for (causal, allowed, bias) in [
            (true, None, Some(&bias)),
            (true, Some(&some), None),
            (false, Some(&some), Some(&bias)),
            (false, None, None),
        ] {
            let context = format!(
                "{}, causal: {causal}, some links: {}, a bias: {}",
                points.pattern().info().name,
                allowed.is_some(),
                bias.is_some()
            );
            let policy = AttentionPolicy {
                causal,
                allowed: allowed.map(|allowed| allowed.clone().equal_elem(1.0)),
                bias: bias.cloned(),
            };
            let ([scores, pattern], states) = watch(&policy);
            let pattern = pattern * plane(&|[row, _, query, _]| f32::from(valid[row][query]));
            let mut visible = plane(&|[row, _, query, key]| {
                f32::from(valid[row][query] && valid[row][key] && (!causal || key <= query))
            });
            if let Some(allowed) = allowed {
                visible = visible * allowed.clone();
            }
            let hidden = pattern
                .clone()
                .mask_fill(visible.clone().equal_elem(1.0), 0.0);
            assert_eq!(hidden.abs().max().into_scalar(), 0.0, "{context}");
            let scores = bias.map_or(scores.clone(), |bias| scores + bias.clone());
            let [actual, expected] = [pattern, visible * scores.exp()].map(|weights| {
                let whole = weights.clone().sum_dim(3).clamp_min(f32::MIN_POSITIVE);
                host(weights / whole)
            });
            assert_agrees(&context, &actual, &expected, case.tolerance, |_| true);
            let fused = run(&policy, &mut Hooks::new());
            assert_agrees(&context, &fused, &states, case.tolerance, |_| true);
            let gap = max_gap(&states, &untouched);
            assert!(gap > 1e-3, "{context}: no effect ({gap:e})");
        }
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

/// Asserts that explicit positions of a cached call reach the model, with and without hooks.
pub(crate) fn assert_explicit_positions_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
) {
    for (hooked, moved) in effect_of_another_position(model) {
        assert!(moved > 1e-3, "hooked: {hooked}, {moved:e}");
    }
}

/// Asserts that a model without position information accepts explicit positions and ignores them.
///
/// It replaces [`assert_explicit_positions_conform`] for such a model.
pub(crate) fn assert_unread_positions_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
) {
    for (hooked, moved) in effect_of_another_position(model) {
        assert_eq!(moved, 0.0, "hooked: {hooked}");
    }
}

/// Returns how far another position of one token moves its logits, without and with hooks.
///
/// The token follows three cached ones. Its default position is 3, and naming that position
/// must change nothing.
fn effect_of_another_position<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
) -> [(bool, f32); 2] {
    let options = ForwardOptions::default();
    let case = HookCase::new(&[&[3, 17, 8, 25].map(Some)], 3);
    let logits = |position: Option<i64>, hooked: bool| {
        let config = CacheConfig::new(1, 4).unwrap();
        let mut state = model
            .new_decode_state_for(config, &Default::default())
            .unwrap();
        model
            .prefill(case.input(0..3), &mut state, &options)
            .unwrap();
        let mut step = continuation(case.input(3..4));
        step.position_ids =
            position.map(|position| Tensor::from_data([[position]], &Default::default()));
        let mut hooks = Hooks::new();
        if hooked {
            hooks.edit(Layer::decoder(0).residual_post(), |hidden| hidden);
        }
        let output = model.decode_with_hooks(step, &mut state, &options, &mut hooks);
        host(output.unwrap().logits)
    };
    [false, true].map(|hooked| {
        let default = logits(None, hooked);
        assert_eq!(default, logits(Some(3), hooked));
        (hooked, max_gap(&default, &logits(Some(11), hooked)))
    })
}

/// Asserts that gradients at captured activations are the same through a cache and without one.
///
/// The loss is the sum of the squared logits of the last column, in which every
/// row must hold a token. Its gradient at activations of *earlier* passes flows
/// through the cached keys and values. The stateless gradient is itself checked
/// against a central finite difference of an edit along its own direction.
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
    let catalog = model.cached_activation_points().unwrap();
    let blocks = (1..catalog.len()).map(|index| Layer::decoder(index).self_attention());
    let mut attentions = blocks.filter(|block| catalog.contains(&block.pattern().info()));
    let attention = attentions.next().expect("a block after the first attends");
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
    let residual = layer.residual_post().info().name;
    let actual = host(hooks.gradient(&cached_hidden, &cached).unwrap());
    assert_gradients_agree(&residual, case, &actual, &expected);
    assert_gradient_is_the_effect_of_an_edit(model, case, layer.residual_post(), direction);
    for ((cached_capture, capture), point) in cached_attended.iter().zip(&attended).zip(places) {
        let actual = hooks.gradient(cached_capture, &cached).unwrap();
        let expected = reference.gradient(capture, &gradients).unwrap();
        let name = point.info().name;
        assert_gradients_agree(&name, case, &host(actual), &host(expected.clone()));
        assert_gradient_is_the_effect_of_an_edit(model, case, point, expected);
    }
}

/// Asserts that gradients inside recurrent mixers are the same through a cache and without one.
///
/// The loss is that of [`assert_cached_gradients_conform`], which reaches the tokens of
/// earlier passes through the recurrent state here. `recurrence_conformance` compares the
/// stateless gradients with differences of the equations.
#[cfg(feature = "autodiff")]
pub(crate) fn assert_cached_recurrence_gradients_conform<M>(model: &M, case: &HookCase)
where
    M: HookedCausalLanguageModel<burn::backend::Autodiff<TestBackend>>,
{
    /// Compares the gradients at a point of known rank.
    fn typed<M, const D: usize>(model: &M, case: &HookCase, point: &PointInfo)
    where
        M: HookedCausalLanguageModel<burn::backend::Autodiff<TestBackend>>,
    {
        let typed = Point::<D>::try_from(point.clone()).expect("catalog point has this rank");
        let gradient = |cached: bool| {
            let mut hooks = Hooks::new();
            let capture = hooks.capture_with_grad(&typed);
            let logits = if cached {
                let (_, last) = in_passes(model, case, &mut hooks).unwrap().pop().unwrap();
                last.logits
            } else {
                stateless(model, case, &mut hooks).unwrap().logits
            };
            let last = logits.dims()[1] - 1;
            let loss = logits.narrow(1, last, 1).powi_scalar(2).sum();
            host(hooks.gradient(&capture, &loss.backward()).unwrap())
        };
        assert_gradients_agree(&point.name, case, &gradient(true), &gradient(false));
    }
    let mut recurrences = model.cached_activation_points().unwrap();
    recurrences.retain(|point| point.name.contains(".recurrence."));
    assert!(!recurrences.is_empty(), "the model has no recurrence");
    for point in &recurrences {
        match point.rank() {
            3 => typed::<M, 3>(model, case, point),
            4 => typed::<M, 4>(model, case, point),
            rank => panic!("no point of a recurrence has rank {rank}: {}", point.name),
        }
    }
}

/// Asserts that the gradient at `point` is the same through a cache and without one.
///
/// Differences are relative to the largest expected entry, however small. A loss may depend so
/// weakly on a point that a limit for numbers near one would accept a gradient of zero. Each
/// entry is a sum over all later uses of an activation, whose terms may be far larger than it,
/// so the limit is ten times that of the case. The largest difference of all families was 8.8e-6
/// of the largest entry, at the read vectors of Mamba-2 on an Intel i9-10900KF.
#[cfg(feature = "autodiff")]
fn assert_gradients_agree(point: &str, case: &HookCase, actual: &[f32], expected: &[f32]) {
    let largest = expected.iter().map(|x| x.abs()).fold(0.0, f32::max);
    assert!(largest > 1e-4, "the loss barely depends on {point}");
    let relative = |gradient: &[f32]| gradient.iter().map(|x| x / largest).collect::<Vec<_>>();
    let (actual, expected) = (relative(actual), relative(expected));
    let (context, tolerance) = (format!("gradient at {point}"), 10.0 * case.tolerance);
    assert_agrees(&context, &actual, &expected, tolerance, |_| true);
}

/// Compares a gradient `g` with the effect of edits: the slope of `L(a + ε·g)` at 0 is `‖g‖²`.
///
/// `L` is the loss of [`assert_cached_gradients_conform`] in a stateless pass. The
/// check fails when `g` has an entry where an edit changes nothing, such as an
/// attention link that a mask hides.
#[cfg(feature = "autodiff")]
fn assert_gradient_is_the_effect_of_an_edit<M, const D: usize>(
    model: &M,
    case: &HookCase,
    point: Point<D>,
    gradient: Tensor<TestBackend, D>,
) where
    M: HookedCausalLanguageModel<burn::backend::Autodiff<TestBackend>>,
{
    let step = 1e-3 / gradient.clone().abs().max().into_scalar();
    let shifted = |sign: f32| {
        let shift = Tensor::from_inner(gradient.clone() * (sign * step));
        let mut hooks = Hooks::new();
        hooks.edit(&point, move |a| a + shift.clone());
        let output = stateless(model, case, &mut hooks).unwrap();
        let logits = output.logits.narrow(1, case.columns() - 1, 1);
        f64::from(logits.powi_scalar(2).sum().into_scalar())
    };
    let slope = (shifted(1.0) - shifted(-1.0)) / (2.0 * f64::from(step));
    let norm = f64::from(gradient.powi_scalar(2).sum().into_scalar());
    assert!(
        (slope / norm - 1.0).abs() < 0.02,
        "{}: slope {slope}, squared norm {norm}",
        point.info().name
    );
}
