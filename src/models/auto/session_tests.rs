//! Row operations of every causal family against separate runs of each row.
//!
//! The oracle of a row is the list of token chunks it was fed, never cache
//! contents: a fresh one-row state that receives the same chunks must produce
//! the same next-token logits. Random sequences of steps, copies, clears,
//! forks, focused steps, and save/load round trips therefore check each
//! family's own bookkeeping (layouts, clean tails, recurrent states) and the
//! registry's forwarding at once. Where cached calls run hooks, the same
//! sequences also compare the activations that hooks see.

use proptest::{
    prelude::*,
    test_runner::{Config, TestRunner},
};

use super::*;
use crate::{
    architecture::{HookedCausalLanguageModel, StagedModel, tensor_bool_values},
    cache::RowCopy,
    extension::{ExtendedModel, LayerStep, TokenLayer},
    intervention::{Axis, Hooks, Layer},
};

/// Weights of every model.
const SEED: u64 = 147;
/// Rows of the main state.
const ROWS: usize = 3;
/// Tokens per row of the main state.
const CAPACITY: usize = 14;
/// Token IDs are below this, which every fixture's vocabulary holds.
const TOKENS: i64 = 32;

/// Tokens of one row, one entry per model call that appended some.
type Chunks = Vec<Vec<i64>>;

/// One operation; rows and lengths are reduced to what exists when it runs.
#[derive(Debug, Clone)]
enum Operation {
    /// Appends up to three tokens to each row of a range of rows.
    Step {
        /// First focused row and number of rows.
        focus: (usize, usize),
        /// Tokens of each row.
        tokens: Vec<Vec<i64>>,
    },
    /// Copies rows or prefixes within the state.
    CopyWithin(
        /// Source, destination, and prefix selector.
        Vec<(usize, usize, usize)>,
    ),
    /// Copies rows or prefixes from a state of another size.
    CopyFrom {
        /// Rows and tokens per row of the other state.
        size: (usize, usize),
        /// Prompt of each row of the other state.
        prompts: Vec<Vec<i64>>,
        /// Source, destination, and prefix selector.
        copies: Vec<(usize, usize, usize)>,
    },
    /// Empties rows.
    Clear(
        /// Rows.
        Vec<usize>,
    ),
    /// Shortens every row in place, which leaves its old bytes behind.
    Truncate(
        /// Prefix selector of each row.
        Vec<usize>,
    ),
    /// Continues on a fork after the original has gone on with other tokens.
    Fork(
        /// Token appended to every row of the original.
        i64,
    ),
    /// Continues on a state loaded from a file.
    SaveAndLoad,
}

/// Generates operations, steps being the most frequent.
fn operation() -> impl Strategy<Value = Operation> {
    let tokens = |least| prop::collection::vec(0..TOKENS, least..=3_usize);
    let copies = || prop::collection::vec((0..8_usize, 0..8_usize, 0..32_usize), 1..=3);
    prop_oneof![
        5 => ((0..ROWS, 1..=ROWS), prop::collection::vec(tokens(0), ROWS))
            .prop_map(|(focus, tokens)| Operation::Step { focus, tokens }),
        2 => copies().prop_map(Operation::CopyWithin),
        2 => (
            (1..=4_usize, 3..=20_usize),
            prop::collection::vec(prop::collection::vec(0..TOKENS, 1..=9), 4),
            copies(),
        )
            .prop_map(|(size, prompts, copies)| Operation::CopyFrom { size, prompts, copies }),
        1 => prop::collection::vec(0..ROWS, 1..=2).prop_map(Operation::Clear),
        1 => prop::collection::vec(0..32_usize, ROWS).prop_map(Operation::Truncate),
        1 => (0..TOKENS).prop_map(Operation::Fork),
        1 => Just(Operation::SaveAndLoad),
    ]
}

/// Returns a sequence with every kind of operation, so that no family depends on luck for one.
fn every_operation() -> Vec<Operation> {
    let step = |focus, tokens: [&[i64]; ROWS]| Operation::Step {
        focus,
        tokens: tokens.map(<[i64]>::to_vec).to_vec(),
    };
    vec![
        step((0, ROWS), [&[3, 1, 4], &[1, 5], &[9]]),
        Operation::Fork(2),
        step((1, 2), [&[], &[6, 5], &[3]]),
        Operation::CopyWithin(vec![(0, 1, 2), (1, 0, 4)]),
        Operation::CopyFrom {
            size: (2, 9),
            prompts: vec![vec![5, 8, 9, 7], vec![9, 3, 2]],
            copies: vec![(1, 2, 3), (0, 0, 2)],
        },
        Operation::Clear(vec![1]),
        step((0, 2), [&[4, 6], &[2, 6, 4], &[]]),
        Operation::Truncate(vec![3, 3, 1]),
        Operation::SaveAndLoad,
        step((0, ROWS), [&[3], &[], &[8, 3]]),
    ]
}

/// A state together with the chunks every row was fed.
struct Session<'m, M: CausalLanguageModel<TestBackend>> {
    /// Fixture name for failure messages.
    name: &'m str,
    /// Model under test.
    model: &'m M,
    /// State under test.
    state: M::State,
    /// Oracle of each row.
    rows: Vec<Chunks>,
}

/// Returns the number of tokens in all chunks.
fn length(chunks: &Chunks) -> usize {
    chunks.iter().map(Vec::len).sum()
}

/// Shortens chunks to their first `tokens` tokens.
fn prefix(chunks: &Chunks, tokens: usize) -> Chunks {
    let mut left = tokens;
    let mut kept = Vec::new();
    for chunk in chunks {
        let taken = chunk.len().min(left);
        if taken == 0 {
            break;
        }
        kept.push(chunk[..taken].to_vec());
        left -= taken;
    }
    kept
}

impl<'m, M: CausalLanguageModel<TestBackend>> Session<'m, M> {
    /// Allocates an empty state.
    fn new(name: &'m str, model: &'m M, rows: usize, capacity: usize) -> Self {
        let config = CacheConfig::new(rows, capacity).unwrap();
        Self {
            name,
            model,
            state: model
                .new_decode_state_for(config, &Default::default())
                .unwrap_or_else(|error| panic!("{name}: {error}")),
            rows: vec![Vec::new(); rows],
        }
    }

    /// Appends tokens to a range of rows in one call and checks the logits of each active row.
    fn step(&mut self, first: usize, tokens: &[Vec<i64>]) {
        let width = tokens.iter().map(Vec::len).max().unwrap_or(0);
        if width == 0 {
            return;
        }
        let batch = tokens.len();
        let device = Default::default();
        let ids: Vec<i64> = tokens
            .iter()
            .flat_map(|row| (0..width).map(|column| row.get(column).copied().unwrap_or(0)))
            .collect();
        let valid: Vec<bool> = tokens
            .iter()
            .flat_map(|row| (0..width).map(|column| column < row.len()))
            .collect();
        let token_ids = Tensor::from_data(TensorData::new(ids, [batch, width]), &device);
        let token_mask = Some(TokenMask::new(
            crate::architecture::bool_tensor_from_values(valid, [batch, width], &device),
        ));
        let options = ForwardOptions {
            logits: LogitsSelection::Last,
            ..Default::default()
        };
        let all = 0..self.state.allocated_rows();
        self.state.focus_rows(first..first + batch).unwrap();
        assert_eq!(self.state.focused_rows(), first..first + batch);
        assert_eq!(self.state.batch_size(), batch);
        let prompts = tokens
            .iter()
            .zip(first..)
            .all(|(new, row)| !new.is_empty() && self.rows[row].is_empty());
        let output = if prompts {
            self.model.prefill(
                CausalLmInput {
                    token_ids,
                    token_mask,
                    position_ids: None,
                },
                &mut self.state,
                &options,
            )
        } else {
            self.model.decode(
                DecodeInput {
                    token_ids,
                    token_mask,
                    position_ids: None,
                },
                &mut self.state,
                &options,
            )
        }
        .unwrap_or_else(|error| panic!("{}: {error}", self.name));
        self.state.focus_rows(all).unwrap();
        for (offset, new) in tokens.iter().enumerate() {
            if new.is_empty() {
                continue;
            }
            let row = first + offset;
            self.rows[row].push(new.clone());
            output
                .logits
                .clone()
                .narrow(0, offset, 1)
                .into_data()
                .assert_approx_eq::<f32>(
                    &alone(self.model, &self.rows[row]),
                    Tolerance::rel_abs(5.0e-4, 5.0e-5),
                );
        }
        self.check_lengths();
    }

    /// Appends one fixed token to every row that has room, which reads every cache.
    fn probe(&mut self) {
        let tokens: Vec<Vec<i64>> = self
            .rows
            .iter()
            .map(|chunks| {
                let room = length(chunks) < self.state.capacity();
                if room { vec![7] } else { Vec::new() }
            })
            .collect();
        self.step(0, &tokens);
    }

    /// Compares the committed lengths with the oracle.
    fn check_lengths(&self) {
        let lengths: Vec<usize> = self.rows.iter().map(length).collect();
        assert_eq!(self.state.lengths(), lengths, "{}", self.name);
    }

    /// Turns arbitrary numbers into copies that `source` can give and this state can take.
    fn copies(
        &self,
        source: &M::State,
        rows: &[Chunks],
        wanted: &[(usize, usize, usize)],
    ) -> Vec<(RowCopy, Chunks)> {
        let mut copies: Vec<(RowCopy, Chunks)> = Vec::new();
        for &(from, to, selector) in wanted {
            let (from, to) = (from % rows.len(), to % self.rows.len());
            if copies.iter().any(|(copy, _)| copy.destination() == to) {
                continue;
            }
            let whole = length(&rows[from]);
            let keep = source
                .reusable_prefix(from, selector % (whole + 1))
                .unwrap();
            if keep > 0 && keep <= self.state.capacity() {
                copies.push((RowCopy::prefix(from, to, keep), prefix(&rows[from], keep)));
            } else if whole <= self.state.capacity() {
                copies.push((RowCopy::whole(from, to), rows[from].clone()));
            }
        }
        copies
    }

    /// Applies one operation to the state and to the oracle.
    fn apply(&mut self, operation: &Operation) {
        match operation {
            Operation::Step { focus, tokens } => {
                let first = focus.0;
                let end = (first + focus.1).min(ROWS);
                let full: Vec<usize> = (first..end)
                    .filter(|&row| length(&self.rows[row]) + tokens[row].len() > CAPACITY)
                    .collect();
                if !full.is_empty() {
                    self.apply(&Operation::Clear(full));
                }
                self.step(first, &tokens[first..end]);
            }
            Operation::CopyWithin(wanted) => {
                let copies = self.copies(&self.state, &self.rows, wanted);
                let plan: Vec<RowCopy> = copies.iter().map(|(copy, _)| *copy).collect();
                self.state.copy_rows_within(&plan).unwrap();
                for (copy, chunks) in copies {
                    self.rows[copy.destination()] = chunks;
                }
            }
            Operation::CopyFrom {
                size,
                prompts,
                copies: wanted,
            } => {
                let mut other = Session::new(self.name, self.model, size.0, size.1);
                let prompts: Vec<Vec<i64>> = prompts[..size.0]
                    .iter()
                    .map(|prompt| prompt[..prompt.len().min(size.1)].to_vec())
                    .collect();
                other.step(0, &prompts);
                let copies = self.copies(&other.state, &other.rows, wanted);
                let plan: Vec<RowCopy> = copies.iter().map(|(copy, _)| *copy).collect();
                self.state.copy_rows(&other.state, &plan).unwrap();
                for (copy, chunks) in copies {
                    self.rows[copy.destination()] = chunks;
                }
                // The source keeps working and shares nothing with this state.
                other.probe();
            }
            Operation::Clear(rows) => {
                self.state.clear_rows(rows).unwrap();
                for &row in rows {
                    self.rows[row].clear();
                }
            }
            Operation::Truncate(selectors) => {
                for (row, selector) in selectors.iter().enumerate() {
                    let whole = length(&self.rows[row]);
                    let keep = self
                        .state
                        .reusable_prefix(row, selector % (whole + 1))
                        .unwrap();
                    if keep > 0 {
                        self.rows[row] = prefix(&self.rows[row], keep);
                    }
                }
                let lengths: Vec<usize> = self.rows.iter().map(length).collect();
                self.state.truncate(&lengths).unwrap();
            }
            Operation::Fork(token) => {
                let fork = Session {
                    name: self.name,
                    model: self.model,
                    state: self.state.fork().unwrap(),
                    rows: self.rows.clone(),
                };
                let mut original = core::mem::replace(self, fork);
                let tokens: Vec<Vec<i64>> = original
                    .rows
                    .iter()
                    .map(|chunks| {
                        let room = length(chunks) < CAPACITY;
                        if room { vec![*token] } else { Vec::new() }
                    })
                    .collect();
                original.step(0, &tokens);
                self.probe();
                original.probe();
            }
            Operation::SaveAndLoad => {
                let directory = tempfile::tempdir().unwrap();
                let path = directory.path().join("state.safetensors");
                self.state.save(&path, self.name).unwrap();
                let mut restored = Session::new(self.name, self.model, ROWS, CAPACITY);
                // Whatever the receiving state held is replaced.
                restored.step(0, &[vec![1, 2, 3], vec![4], vec![5, 6]]);
                assert!(restored.state.load(&path, "another model").is_err());
                restored.check_lengths();
                restored.state.load(&path, self.name).unwrap();
                self.state = restored.state;
            }
        }
        self.check_lengths();
    }
}

/// Runs chunks through a fresh one-row state and returns the last position's logits.
fn alone<M: CausalLanguageModel<TestBackend>>(model: &M, chunks: &Chunks) -> TensorData {
    let device = Default::default();
    let config = CacheConfig::new(1, CAPACITY.max(length(chunks))).unwrap();
    let mut state = model.new_decode_state_for(config, &device).unwrap();
    let options = ForwardOptions {
        logits: LogitsSelection::Last,
        ..Default::default()
    };
    let mut logits = None;
    for chunk in chunks {
        let token_ids =
            Tensor::from_data(TensorData::new(chunk.clone(), [1, chunk.len()]), &device);
        let output = if logits.is_none() {
            model.prefill(CausalLmInput::new(token_ids), &mut state, &options)
        } else {
            model.decode(DecodeInput::new(token_ids), &mut state, &options)
        };
        logits = Some(output.unwrap().logits);
    }
    logits.expect("at least one chunk").into_data()
}

/// Applies operations to an empty state, checking every row after each.
fn run<M: CausalLanguageModel<TestBackend>>(name: &str, model: &M, operations: &[Operation]) {
    let mut session = Session::new(name, model, ROWS, CAPACITY);
    for operation in operations {
        session.apply(operation);
    }
    session.probe();
}

/// Runs one fixed operation sequence and random ones, `PROPTEST_CASES` of them when set.
fn check_sessions<M: CausalLanguageModel<TestBackend>>(name: &str, model: &M) {
    run(name, model, &every_operation());
    let defaults = Config::default();
    let config = Config {
        failure_persistence: None,
        cases: match std::env::var_os("PROPTEST_CASES") {
            Some(_) => defaults.cases,
            None => 8,
        },
        ..defaults
    };
    TestRunner::new(config)
        .run(&prop::collection::vec(operation(), 1..=8), |operations| {
            run(name, model, &operations);
            Ok(())
        })
        .unwrap_or_else(|failure| panic!("{name}: {failure}"));
}

/// Any mix of row operations leaves every row continuing like its own tokens run alone.
#[test]
fn row_operations_match_separate_runs_in_every_family() {
    let device = Default::default();
    for (name, model) in tiny_auto_causal_models(&device) {
        check_sessions(name, &deterministic_parameters(model, SEED));
    }
    let modular =
        crate::models::custom::ModularCausalLm::<TestBackend>::init(tiny_modular(), &device)
            .unwrap();
    check_sessions("modular", &deterministic_parameters(modular, SEED));
}

/// Collects what one row's token `last` shows at an activation point, in row-major order.
///
/// `values` holds the activation of the leading axis in `axes` and of those
/// after it, with the sizes in `shape`. The batch axis keeps `row`, and an axis
/// of new tokens or queries keeps `last`. Keys are counted from the start of the
/// row, and other rows can make the axis longer, so zeros extend it to
/// [`CAPACITY`]. Every other axis is kept whole.
fn seen_by(
    (row, last): (usize, usize),
    axes: &[Axis],
    shape: &[usize],
    values: &[f32],
    seen: &mut Vec<f32>,
) {
    let (Some((axis, axes)), Some((&size, shape))) = (axes.split_first(), shape.split_first())
    else {
        seen.extend_from_slice(values);
        return;
    };
    let stride = values.len() / size;
    let coordinates = match axis {
        Axis::Batch => row..row + 1,
        Axis::Token | Axis::Query => last..last + 1,
        _ => 0..size,
    };
    let start = seen.len();
    for coordinate in coordinates {
        let part = &values[coordinate * stride..][..stride];
        seen_by((row, last), axes, shape, part, seen);
    }
    if matches!(axis, Axis::Key) {
        assert!(size <= CAPACITY, "{size} keys");
        let one = (seen.len() - start) / size;
        seen.resize(start + CAPACITY * one, 0.0);
    }
}

/// A model whose scores include what hooks see in its cached calls.
///
/// The last axis continues after the vocabulary with every activation point
/// that the model reports for its cached calls, at the row's last new token
/// ([`seen_by`]). Whatever compares scores then compares these activations,
/// too. Attention scores before the mask are left out: they also cover keys
/// that the token may not attend to, which depend on what the storage still
/// holds. The attention pattern shows the others.
#[derive(burn::module::Module, Debug)]
struct Observed<B: Backend> {
    /// The model whose cached calls run hooks.
    model: AutoCausalLm<B>,
}

impl Observed<TestBackend> {
    /// Runs a cached call on `token_ids` with captures and appends them to its scores.
    fn observe(
        &self,
        token_ids: Tensor<TestBackend, 2, Int>,
        token_mask: Option<TokenMask<TestBackend>>,
        call: impl FnOnce(&mut Hooks<'_, TestBackend>) -> Result<CausalLmOutput<TestBackend>>,
    ) -> Result<CausalLmOutput<TestBackend>> {
        let mut hooks = Hooks::new();
        let mut points = self.model.cached_activation_points()?;
        points.retain(|point| !point.name.ends_with(".scores"));
        let captures: Vec<_> = points
            .into_iter()
            .map(|point| hooks.capture_dynamic(point))
            .collect();
        let mut output = call(&mut hooks)?;
        let mut activations = Vec::new();
        for capture in &captures {
            let activation = hooks.get_dynamic(capture)?;
            let values = activation.values.into_data().to_vec::<f32>().unwrap();
            activations.push((&capture.point().axes, activation.shape, values));
        }
        let [batch, width] = token_ids.dims();
        let valid = match token_mask {
            Some(mask) => tensor_bool_values(mask.into_tensor(), "the mask of a test call")?,
            None => vec![true; batch * width],
        };
        let mut rows = Vec::new();
        for (row, valid) in valid.chunks(width).enumerate() {
            // A row without a new token has no scores to compare.
            let last = valid.iter().rposition(|&valid| valid).unwrap_or(0);
            let mut seen = Vec::new();
            for (axes, shape, values) in &activations {
                seen_by((row, last), axes, shape, values, &mut seen);
            }
            let size = [1, 1, seen.len()];
            let seen = Tensor::from_data(TensorData::new(seen, size), &token_ids.device());
            let scores = output.logits.clone().narrow(0, row, 1);
            rows.push(Tensor::cat(vec![scores, seen], 2));
        }
        output.logits = Tensor::cat(rows, 0);
        Ok(output)
    }
}

impl CausalLanguageModel<TestBackend> for Observed<TestBackend> {
    /// Configuration of the observed model.
    type Config = <AutoCausalLm<TestBackend> as CausalLanguageModel<TestBackend>>::Config;
    /// State of the observed model.
    type State = AutoCausalDecodeState<TestBackend>;

    /// Forwards to the observed model.
    fn forward(
        &self,
        input: CausalLmInput<TestBackend>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<TestBackend>> {
        self.model.forward(input, options)
    }

    /// Forwards to the observed model.
    fn new_decode_state(
        &self,
        config: CacheConfig,
        batch_size: usize,
        device: &RegistryDevice,
    ) -> Result<Self::State> {
        self.model.new_decode_state(config, batch_size, device)
    }

    /// Runs the prompt with captures.
    fn prefill(
        &self,
        input: CausalLmInput<TestBackend>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<TestBackend>> {
        let (token_ids, token_mask) = (input.token_ids.clone(), input.token_mask.clone());
        self.observe(token_ids, token_mask, |hooks| {
            self.model.prefill_with_hooks(input, state, options, hooks)
        })
    }

    /// Runs the step with captures.
    fn decode(
        &self,
        input: DecodeInput<TestBackend>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<TestBackend>> {
        let (token_ids, token_mask) = (input.token_ids.clone(), input.token_mask.clone());
        self.observe(token_ids, token_mask, |hooks| {
            self.model.decode_with_hooks(input, state, options, hooks)
        })
    }
}

/// Hooks see in a copied, focused, forked, or loaded row what they see in a row of its own.
#[test]
fn hooks_follow_the_rows_of_every_family_that_runs_them() {
    let mut observed = Vec::new();
    for (name, model) in tiny_auto_causal_models(&Default::default()) {
        if !model.family().supports_cached_hooks() {
            continue;
        }
        let points = model.cached_activation_points().unwrap();
        assert!(points.len() > model.num_layers(), "{name}: {points:?}");
        let model = deterministic_parameters(model, SEED);
        check_sessions(name, &Observed { model });
        observed.push(name);
    }
    // Full storage and a ring: the two ways in which keys are addressed.
    for name in ["Llama 3", "Mistral sliding"] {
        assert!(
            observed.contains(&name),
            "{name} is missing in {observed:?}"
        );
    }
}

/// A layer of the test's own, which treats every token by itself: `h + tanh(g h)`.
#[derive(burn::module::Module, Debug)]
struct Bend<B: Backend> {
    /// The factor `g`, one number.
    gain: burn::module::Param<Tensor<B, 1>>,
}

impl<B: Backend> TokenLayer for Bend<B> {
    /// Any backend.
    type Backend = B;

    /// Bends every state.
    fn forward(&self, hidden: Tensor<B, 3>, _: &mut LayerStep<'_, '_, B>) -> Result<Tensor<B, 3>> {
        let gain = self.gain.val().reshape([1, 1, 1]);
        Ok(hidden.clone() + (hidden * gain).tanh())
    }
}

/// Rows of a model with added layers move as those of the model itself.
#[test]
fn row_operations_match_separate_runs_with_added_layers() {
    let device = Default::default();
    let mut extended = 0;
    for (name, model) in tiny_auto_causal_models(&device) {
        if !model.family().supports_cached_hooks() {
            continue;
        }
        let model = deterministic_parameters(model, SEED);
        let mut model = ExtendedModel::new(model);
        let bend = |gain: f32| Bend {
            gain: burn::module::Param::from_data([gain], &device),
        };
        let first = Layer::decoder(0);
        model.insert(first.residual_post(), bend(0.7)).unwrap();
        model.insert(first.attention_input(), bend(-0.4)).unwrap();
        check_sessions(name, &model);
        extended += 1;
    }
    assert!(extended > 1);
}

/// Families that say so leave the same state after single tokens as after one prompt.
///
/// The serving engine continues new prompts on generated tokens only if a
/// family says so. The scores after one more token depend on all of the state.
#[test]
fn decoding_matches_prefilling_wherever_a_family_says_so() {
    let device = Default::default();
    let text: Vec<i64> = (1..CAPACITY as i64)
        .map(|token| token * 7 % TOKENS)
        .collect();
    let mut silent = Vec::new();
    for (name, model) in tiny_auto_causal_models(&device) {
        let model = deterministic_parameters(model, SEED);
        let state = Session::new(name, &model, 1, CAPACITY).state;
        if !state.decode_matches_prefill() {
            silent.push(name);
            continue;
        }
        let single = text.iter().chain(&[7]).map(|&token| vec![token]).collect();
        let whole = vec![text.clone(), vec![7]];
        alone(&model, &single)
            .assert_approx_eq::<f32>(&alone(&model, &whole), Tolerance::rel_abs(5.0e-4, 5.0e-5));
    }
    // Its reference limits the Mamba-2 time step only while it reads chunks.
    assert_eq!(silent, ["Nemotron-H"]);
}

/// A family says that its rows keep every prefix exactly if a full row does.
#[test]
fn every_family_knows_whether_its_rows_forget() {
    let mut answers = Vec::new();
    for (name, model) in tiny_auto_causal_models(&Default::default()) {
        let mut session = Session::new(name, &model, ROWS, CAPACITY);
        let answer = session.state.keeps_every_prefix();
        session.step(0, &[(0..CAPACITY as i64).collect(), vec![1], vec![2]]);
        let prefix = |limit| session.state.reusable_prefix(0, limit).unwrap();
        assert_eq!(
            answer,
            (0..=CAPACITY).all(|limit| prefix(limit) == limit),
            "{name}"
        );
        assert_eq!(session.state.keeps_every_prefix(), answer, "{name}");
        answers.push(answer);
    }
    assert!(answers.contains(&true) && answers.contains(&false));
}

/// States of two families refuse each other's rows, whatever their geometries.
#[test]
fn families_do_not_exchange_rows() {
    let device = Default::default();
    let config = CacheConfig::new(1, 4).unwrap();
    let states: Vec<_> = tiny_auto_causal_models(&device)
        .into_iter()
        .map(|(name, model)| (name, model.new_decode_state_for(config, &device).unwrap()))
        .collect();
    let mut refused = 0;
    for (name, state) in &states {
        for (other, source) in &states {
            if core::mem::discriminant(state) == core::mem::discriminant(source) {
                continue;
            }
            let error = state
                .fork()
                .unwrap()
                .copy_rows(source, &[RowCopy::whole(0, 0)])
                .expect_err(name);
            assert!(
                error.to_string().contains("one model family"),
                "{name} from {other}: {error}"
            );
            refused += 1;
        }
    }
    // Every ordered pair of the registry's families occurs.
    let families = AutoCausalConfig::ALL.len();
    assert!(refused >= families * (families - 1), "{refused}");
}
