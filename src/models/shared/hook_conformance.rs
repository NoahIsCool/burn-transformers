//! The contract of cached hook passes, checked for any causal family.
//!
//! Hooks must not notice a decode cache. Processing a text in passes (a prompt in
//! one or more chunks, then one token at a time) with a set of actions has to give
//! what one stateless hooked pass over the complete text gives with the same
//! actions: the same captures, the same effect of every edit on every later token,
//! and the same logits. [`assert_cached_hooks_conform`] checks this for every
//! point of a model's catalog:
//!
//! | Check | Reference |
//! |---|---|
//! | captures of every point, with fused and with materialized attention | captures of the stateless pass |
//! | an edit at each kind of point, limited to some tokens | the same edit in the stateless pass |
//! | attention knockout by key and head, and replayed activations | the same actions in the stateless pass |
//! | a failing edit at every point | a cache that never saw the failed call |
//!
//! [`assert_generation_hooks_conform`] does the same for a complete greedy
//! generation, whose text it feeds to the stateless pass afterwards,
//! [`assert_cached_attentions_conform`] for [`ForwardOptions::attentions`], and
//! `assert_cached_gradients_conform` for gradients that reach activations of
//! earlier passes through the cache.
//!
//! Scores need care: a stateless pass scores every key before its causal mask
//! hides the later ones, while a cached pass never sees them. Scores are therefore
//! compared only at links whose stateless probability is positive.

use core::ops::Range;

use burn::tensor::{Tensor, TensorData, backend::Backend};

use super::test_support::{TestBackend, register_failing_edit};
use crate::{
    CausalGenerationRequest, CausalLmInput, DecodeInput, Error, ForwardOptions, GenerationConfig,
    LogitsSelection, Result,
    architecture::{DecodeState, HookedCausalLanguageModel, TokenMask, bool_tensor_from_values},
    cache::CacheConfig,
    generation::generate_causal_with_hooks,
    intervention::{
        Axis, DynamicActivation, DynamicCapture, Hooks, Layer, Point, PointInfo, SequencePlan,
        Stack,
    },
};

/// Hook collection on the test backend.
type TestHooks<'a> = Hooks<'a, TestBackend>;

/// One text and the way it is split into passes.
#[derive(Clone, Debug)]
pub(crate) struct HookCase {
    /// Complete rows of equal width; `None` is a column without a token.
    rows: Vec<Vec<Option<i64>>>,
    /// Columns of the prompt; every later column is a decode step.
    prompt: usize,
    /// Largest number of prompt columns per pass.
    chunk: usize,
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
            capacity: columns,
            tolerance: 2e-5,
        }
    }

    /// Processes the prompt in passes of at most `chunk` columns.
    pub(crate) fn chunked(mut self, chunk: usize) -> Self {
        self.chunk = chunk;
        self
    }

    /// Accepts differences up to `tolerance`, relative above one.
    #[allow(dead_code, reason = "families with longer accumulations need it")]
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
        let steps = (self.prompt..self.columns()).map(|column| column..column + 1);
        chunks.chain(steps).collect()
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

/// Requests logits at every position.
fn all_logits() -> ForwardOptions {
    ForwardOptions {
        logits: LogitsSelection::All,
        ..ForwardOptions::default()
    }
}

/// Runs the complete text in one stateless pass and returns `[batch, columns, vocabulary]` logits.
fn stateless<B: Backend, M: HookedCausalLanguageModel<B>>(
    model: &M,
    case: &HookCase,
    hooks: &mut Hooks<'_, B>,
) -> Result<Tensor<B, 3>> {
    let output = model.forward_with_hooks(case.input(0..case.columns()), &all_logits(), hooks)?;
    Ok(output.logits)
}

/// Runs the text in the case's passes and returns each pass's columns and logits.
fn in_passes<B: Backend, M: HookedCausalLanguageModel<B>>(
    model: &M,
    case: &HookCase,
    hooks: &mut Hooks<'_, B>,
) -> Result<Vec<(Range<usize>, Tensor<B, 3>)>> {
    let device = Default::default();
    let batch = case.rows.len();
    let config = CacheConfig::new(batch, case.capacity)?;
    let mut state = model.new_decode_state_for(config, &device)?;
    let plan = SequencePlan::with_prompt(
        case.columns(),
        &case.valid(0..case.prompt).concat(),
        batch,
        case.prompt,
        &device,
    )?;
    hooks.run_passes(model.cached_activation_points()?, plan, |hooks| {
        let mut outputs = Vec::new();
        for columns in case.passes() {
            let active = case.active(&columns);
            if !active.contains(&true) {
                hooks.skip_columns(columns.len())?;
                continue;
            }
            let logits = run_pass(model, case, columns.clone(), &mut state, hooks)?;
            outputs.push((columns, logits));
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
) -> Result<Tensor<B, 3>> {
    let whole = columns.end <= case.prompt && !case.active(&columns).contains(&false);
    let input = case.input(columns);
    let output = if whole {
        model.prefill_with_hooks(input, state, &all_logits(), hooks)?
    } else {
        let input = DecodeInput {
            token_ids: input.token_ids,
            token_mask: input.token_mask,
            position_ids: None,
        };
        model.decode_with_hooks(input, state, &all_logits(), hooks)?
    };
    Ok(output.logits)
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

/// Asserts that the logits of every pass equal the stateless ones wherever a row holds a token.
fn assert_logits_agree(
    context: &str,
    case: &HookCase,
    actual: Vec<(Range<usize>, Tensor<TestBackend, 3>)>,
    expected: &Tensor<TestBackend, 3>,
) {
    let vocabulary = expected.dims()[2];
    for (columns, logits) in actual {
        let valid = case.valid(columns.clone()).concat();
        let expected = expected.clone().narrow(1, columns.start, columns.len());
        assert_agrees(
            &format!("{context}: logits of columns {columns:?}"),
            &logits.into_data().to_vec::<f32>().unwrap(),
            &expected.into_data().to_vec::<f32>().unwrap(),
            case.tolerance,
            |index| valid[index / vocabulary],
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
                values: values.into_data().convert::<f32>().to_vec().unwrap(),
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

/// Runs `register`ed actions statelessly and in passes, and compares logits and final states.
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
    let logits = stateless(model, case, &mut reference).unwrap();
    let mut hooks = Hooks::new();
    register(&mut hooks);
    let actual = capture_all(&mut hooks, &watched);
    let outputs = in_passes(model, case, &mut hooks).unwrap();
    assert_logits_agree(context, case, outputs, &logits);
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
    assert_captures_conform(model, case, &catalog);
    assert_edits_conform(model, case, &catalog);
    assert_failures_leave_the_cache(model, case, &catalog);
    let untracked = catalog.into_iter().filter(|point| !follows_tokens(point));
    untracked.map(|point| point.name).collect()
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
        let logits = stateless(model, case, &mut reference).unwrap();
        let mut hooks = Hooks::new();
        let actual = capture_all(&mut hooks, points);
        let outputs = in_passes(model, case, &mut hooks).unwrap();
        assert_logits_agree(context, case, outputs, &logits);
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
    let _logits = stateless(model, &donor, &mut hooks).unwrap();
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
    assert_logits_agree(
        "after failed passes",
        case,
        vec![(passes[tested].clone(), after)],
        &complete,
    );
}

/// Asserts that a hooked greedy generation equals the stateless pass over the text it produced.
///
/// Steers every generated token, knocks out one prompt key, and captures every
/// point; then checks the captures and that each generated token is the stateless
/// pass's greedy choice under the same actions.
pub(crate) fn assert_generation_hooks_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    prompt: &HookCase,
    new_tokens: usize,
    vocabulary: usize,
) {
    assert_eq!(
        prompt.prompt,
        prompt.columns(),
        "the case holds a prompt only"
    );
    let columns = prompt.columns();
    let catalog = model.cached_activation_points().unwrap();
    let register = |hooks: &mut TestHooks<'_>| {
        let residual = Layer::decoder(0).residual_post();
        hooks.edit(residual.tokens(columns..), |hidden| hidden * 0.5 + 0.25);
        let pattern = Layer::decoder(1).self_attention().pattern();
        if catalog.contains(&pattern.info()) {
            hooks.edit(pattern.keys(columns - 1..columns), |links| {
                links.zeros_like()
            });
        }
        capture_all(hooks, &catalog)
    };
    let capacity = columns + new_tokens;
    let mut hooks = Hooks::new();
    let actual = register(&mut hooks);
    let request = CausalGenerationRequest {
        prompt: prompt.input(0..columns),
        cache: CacheConfig::new(prompt.rows.len(), capacity).unwrap(),
        generation: GenerationConfig {
            max_new_tokens: new_tokens,
            ..GenerationConfig::default()
        },
        prefill_chunk_size: (prompt.chunk < columns).then_some(prompt.chunk),
        vocabulary_size: vocabulary,
    };
    let output = generate_causal_with_hooks(model, request, &mut hooks).unwrap();

    // The last generated token is never read back.
    let mut complete = prompt.clone();
    for (row, sequence) in complete.rows.iter_mut().zip(&output.sequences) {
        let read = &sequence.token_ids[..new_tokens - 1];
        row.extend(read.iter().map(|&token| Some(i64::from(token))));
    }
    let mut reference = Hooks::new();
    let expected = register(&mut reference);
    let logits = stateless(model, &complete, &mut reference).unwrap();
    assert_captures_agree(
        "generation",
        &read_all(&hooks, &actual),
        &read_all(&reference, &expected),
        prompt.tolerance,
    );
    let greedy = logits
        .narrow(1, columns - 1, new_tokens)
        .argmax(2)
        .into_data()
        .iter::<i64>()
        .collect::<Vec<_>>();
    let generated = output
        .sequences
        .iter()
        .flat_map(|sequence| sequence.token_ids.iter().map(|&token| i64::from(token)))
        .collect::<Vec<_>>();
    assert_eq!(generated, greedy, "greedy tokens under the same actions");
}

/// Asserts that cached passes return the stateless attention probabilities on request.
///
/// The case must be unpadded, so that cache positions are columns.
pub(crate) fn assert_cached_attentions_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
) {
    let options = ForwardOptions {
        attentions: true,
        ..all_logits()
    };
    let complete = model
        .forward(case.input(0..case.columns()), &options)
        .unwrap();
    let config = CacheConfig::new(case.rows.len(), case.capacity).unwrap();
    let mut state = model
        .new_decode_state_for(config, &Default::default())
        .unwrap();
    for columns in case.passes() {
        let input = case.input(columns.clone());
        let output = if columns.end <= case.prompt {
            model.prefill(input, &mut state, &options).unwrap()
        } else {
            let input = DecodeInput {
                token_ids: input.token_ids,
                token_mask: input.token_mask,
                position_ids: None,
            };
            model.decode(input, &mut state, &options).unwrap()
        };
        assert_eq!(output.attentions.len(), complete.attentions.len());
        for (layer, (actual, expected)) in output
            .attentions
            .into_iter()
            .zip(&complete.attentions)
            .enumerate()
        {
            let expected = expected
                .clone()
                .narrow(2, columns.start, columns.len())
                .narrow(3, 0, columns.end);
            assert_eq!(actual.dims(), expected.dims());
            assert_agrees(
                &format!("attention of layer {layer}, columns {columns:?}"),
                &actual.into_data().to_vec::<f32>().unwrap(),
                &expected.into_data().to_vec::<f32>().unwrap(),
                case.tolerance,
                |_| true,
            );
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
    let logits = stateless(model, case, &mut reference).unwrap();
    let gradients = loss(logits.narrow(1, last, 1)).backward();
    let direction = reference.gradient(&hidden, &gradients).unwrap();

    let mut hooks = Hooks::new();
    let (cached_hidden, cached_attended) = register(&mut hooks);
    let (_columns, logits) = in_passes(model, case, &mut hooks).unwrap().pop().unwrap();
    let cached = loss(logits).backward();
    let host = |tensor: Tensor<TestBackend, 3>| tensor.into_data().to_vec::<f32>().unwrap();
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
            let gradient: Tensor<TestBackend, 4> = hooks.gradient(capture, gradients).unwrap();
            gradient.into_data().to_vec::<f32>().unwrap()
        };
        let links = |hooks: &Hooks<'_, Ad>, capture| {
            let activation: Tensor<Ad, 4> = hooks.get(capture).unwrap();
            activation.into_data().to_vec::<f32>().unwrap()
        };
        // A link a mask hides has a gradient of its own only in the stateless pass.
        let hidden_links = *point == attention.pattern();
        let activation = links(&reference, capture);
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
        let logits = stateless(model, case, &mut hooks).unwrap();
        f64::from(loss(logits.narrow(1, last, 1)).into_scalar())
    };
    let slope = (shifted(1.0) - shifted(-1.0)) / (2.0 * f64::from(step));
    let norm = f64::from(direction.powi_scalar(2).sum().into_scalar());
    assert!(
        (slope / norm - 1.0).abs() < 0.02,
        "slope {slope}, squared norm {norm}"
    );
}
