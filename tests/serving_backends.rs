//! Continuous batching on accelerators, judged by the scores of Flex.
//!
//! The unit tests of `transformers::serving` prove on Flex that every request
//! gets the tokens it gets alone, for random scenarios on every architecture
//! family. This suite asks whether the same engine works on another backend:
//! whether its row copies, its shared model calls, the histories of its
//! requests, and its choice of tokens run there at all, and whether they are
//! right. Three tiny models (full attention, a sliding window, and a recurrent
//! hybrid) each serve [`REQUESTS`] requests that wait, join, share a
//! beginning, and finish at different times, once with free rows beside the
//! engine's slots and once without ([`SPARE_ROWS`]).
//!
//! # How an answer is judged
//!
//! Both sides hold equal weights ([`copy_parameters`]), a GPU in the memory
//! order of a loaded checkpoint ([`as_loaded`]). When a request has finished,
//! Flex computes the scores before every token of its answer in one stateless
//! call over the prompt and the answer. A token is therefore judged
//! on the prefix that was really served, and a tie, where both choices are
//! right, spoils nothing after it.
//!
//! Let every score of the accelerator lie within `τ` of Flex's score, where
//! `τ` is the [`Bound`] of the device divided by the temperature. Then
//!
//! - every log probability lies within `2τ` of Flex's: its own score moves by
//!   at most `τ`, and so does the log-sum over all scores;
//! - a greedy token scores at most `2τ` below Flex's best one: the served
//!   token `r` beat the best token `b` on the accelerator, so
//!   `z_r + τ >= z_b - τ`;
//! - a sampled token `k` was chosen because the request's random number `u`
//!   fell into its part `(c_(k-1), c_k]` of the cumulative distribution.
//!   Every probability moves by a factor between `exp(-2τ)` and `exp(2τ)`, so
//!   every sum of them moves by at most `δ = exp(2τ) - 1`, and `u` lies within
//!   `δ` of that part on Flex.
//!
//! A request may also remove all but its likeliest tokens by top-k, top-p, or
//! min-p. [`Kept`] decides whether errors of this size can change which tokens
//! remain. If they cannot, the rules above hold for the remaining ones. If they
//! can, the served token must be one that may have remained.
//!
//! A step is *decisive* when only one token satisfies these rules. The suite
//! requires that a good share of the steps is, so that it cannot pass by
//! tolerance alone.
//!
//! # Lost work
//!
//! Burn 0.21 returns wrong numbers, not an error, when a buffer does not fit
//! in the memory of an accelerator (`docs/upstream/22-cubecl-lost-allocations.md`).
//! `check_losses` provokes that on every backend and requires that
//! `DeviceWatch` notices it, because the engine and the server rely on it.
//!
//! # Running
//!
//! Flex against itself is an ordinary test. The accelerators need their
//! feature and device:
//!
//! ```text
//! cargo test --locked --features metal --test serving_backends -- --ignored --nocapture --test-threads 1
//! cargo test --locked --features cuda --test serving_backends -- --ignored --nocapture --test-threads 1
//! cargo test --locked --no-default-features --features std,flex,cpu --test serving_backends cpu -- --ignored --nocapture
//! ```

#![cfg(feature = "flex")]

#[path = "support/backend_numerics.rs"]
mod backend_numerics;
#[path = "support/deterministic_parameters.rs"]
mod deterministic_parameters;

use std::{collections::HashMap, convert};

#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    feature = "cuda",
    feature = "rocm",
    feature = "cpu"
))]
use backend_numerics::MatmulPrecision;
use backend_numerics::{Bound, TF32_BOUND, copy_parameters, host, identity};
use burn::{
    backend::Flex,
    module::{Module, ModuleMapper, Param},
    tensor::{Tensor, TensorData, backend::Backend},
};
use deterministic_parameters::deterministic_parameters;
#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    feature = "cuda",
    feature = "rocm",
    feature = "cpu"
))]
use transformers::serving::DeviceWatch;
use transformers::{
    AutoCausalLm, CausalLmInput, ForwardOptions, GenerationConfig, LogitsSelection,
    SamplingStrategy, SplitMix64,
    models::qwen3_5::{Qwen3_5ForCausalLm, Qwen3_5LayerType, Qwen3_5TextConfig},
    serving::{Engine, EngineConfig, Event, Request},
};

/// Deterministic F32 CPU backend that judges the others.
type Reference = Flex<f32, i32>;

/// Weights of every model.
const SEED: u64 = 147;

/// Requests that each model serves; more than the engine's [`SLOTS`].
const REQUESTS: usize = 9;

/// Tokens that every second prompt begins with.
const SHARED: usize = 7;

/// Requests that run at the same time.
const SLOTS: usize = 3;

/// Free rows of the decode state beside the slots; each model is served with both.
///
/// With free rows, no model call covers the whole state. Without them, the
/// calls of a full engine do, and a backend may have kernels for these alone.
const SPARE_ROWS: [usize; 2] = [2, 0];

/// Bound for two F32 backends that differ only in the order of their sums.
///
/// The value and its reasons are those of `F32_BOUND` in
/// `tests/backend_parity.rs`, which compares the same models directly.
const F32_BOUND: Bound = Bound {
    absolute: 2e-5,
    relative: 2e-5,
};

/// One of the tiny models.
enum Fixture {
    /// A committed tiny-golden configuration.
    Json(
        /// Its `config.json`.
        &'static str,
    ),
    /// Qwen3.5: three gated-DeltaNet layers and one attention layer.
    Recurrent,
}

impl Fixture {
    /// Builds the model with Burn's own random weights.
    fn build<B: Backend>(&self, device: &B::Device) -> AutoCausalLm<B> {
        match self {
            Self::Json(json) => AutoCausalLm::from_config_json(json, device).unwrap(),
            Self::Recurrent => {
                AutoCausalLm::from(Qwen3_5ForCausalLm::init(recurrent(), device).unwrap())
            }
        }
    }
}

/// Models of the suite: every kind of decode state that the engine treats differently.
const FIXTURES: [(&str, Fixture); 3] = [
    (
        "full attention (Llama 3)",
        Fixture::Json(include_str!("fixtures/tiny_goldens/llama3/config.json")),
    ),
    (
        "sliding window (Mistral)",
        Fixture::Json(include_str!(
            "fixtures/tiny_goldens/mistral-sliding/config.json"
        )),
    ),
    ("recurrent and full layers (Qwen3.5)", Fixture::Recurrent),
];

/// Configuration of [`Fixture::Recurrent`].
fn recurrent() -> Qwen3_5TextConfig {
    let mut layer_types = vec![Qwen3_5LayerType::LinearAttention; 3];
    layer_types.push(Qwen3_5LayerType::FullAttention);
    Qwen3_5TextConfig {
        vocab_size: 96,
        hidden_size: 16,
        intermediate_size: 32,
        num_hidden_layers: 4,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 8,
        max_position_embeddings: 64,
        partial_rotary_factor: Some(0.5),
        layer_types,
        linear_conv_kernel_dim: 3,
        linear_key_head_dim: 4,
        linear_value_head_dim: 4,
        linear_num_key_heads: 2,
        linear_num_value_heads: 2,
        mtp_num_hidden_layers: 0,
        ..Qwen3_5TextConfig::default()
    }
}

/// Puts the weights of projections into the memory order of a loaded checkpoint.
///
/// A checkpoint file holds such a weight as `[outputs, inputs]`, and on every
/// CubeCL backend the loader installs a transposed view of that memory.
/// [`copy_parameters`] uploads `[inputs, outputs]` memory instead. The values
/// are the same, but a kernel may read one of the orders only, and a suite with
/// the other one would then say nothing about the kernels that serve real
/// models.
#[derive(Default)]
struct LoadedOrder {
    /// Types of the modules around the current parameter, the innermost last.
    containers: Vec<String>,
    /// Weights stored again so far.
    weights: usize,
}

impl<B: Backend> ModuleMapper<B> for LoadedOrder {
    /// Notes the type of the entered module.
    fn enter_module(&mut self, _name: &str, container_type: &str) {
        self.containers.push(container_type.to_owned());
    }

    /// Returns to the module around it.
    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.containers.pop();
    }

    /// Uploads the transpose of a projection's weight and takes a transposed view of it.
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        let container = self.containers.last().map(String::as_str);
        if D != 2 || container != Some("Struct:Linear") {
            return param;
        }
        self.weights += 1;
        param.map(|weight| {
            let options = (&weight.device(), weight.dtype());
            Tensor::from_data(weight.transpose().into_data(), options).transpose()
        })
    }
}

/// Returns `model` with its projections stored as a loaded checkpoint has them ([`LoadedOrder`]).
fn as_loaded<B: Backend, M: Module<B>>(model: M) -> M {
    let mut order = LoadedOrder::default();
    let model = model.map(&mut order);
    assert!(order.weights > 0, "the model has no projections");
    model
}

/// Settings of request `index`: greedy, penalized, and sampled, some after a filter.
fn settings(index: usize) -> GenerationConfig {
    let mut config = GenerationConfig {
        max_new_tokens: 4 + index % 5,
        seed: 1000 + index as u64,
        ..GenerationConfig::default()
    };
    match index % 4 {
        0 => config.strategy = SamplingStrategy::Greedy,
        1 => {
            config.strategy = SamplingStrategy::Greedy;
            config.frequency_penalty = 0.5;
        }
        2 => {
            config.strategy = SamplingStrategy::Sample;
            config.temperature = 0.8;
            config.min_p = (index == 6).then_some(0.3);
        }
        _ => {
            config.strategy = SamplingStrategy::Sample;
            config.top_k = (index != 7).then_some(4);
            config.top_p = (index == 7).then_some(0.5);
        }
    }
    config
}

/// The settings of [`settings`] without filters, for the CubeCL CPU backend.
///
/// Top-k and top-p sort a clone of the scores and then need the original, which
/// [`cpu_sorting_a_clone_changes_the_original`] shows to be lost on this backend.
/// Min-p does not sort, but has not been measured there.
#[cfg(feature = "cpu")]
fn settings_without_filters(index: usize) -> GenerationConfig {
    GenerationConfig {
        top_k: None,
        top_p: None,
        min_p: None,
        ..settings(index)
    }
}

/// Prompt of request `index`: 1 to 13 tokens, half of them after a common beginning.
fn prompt(index: usize) -> Vec<u32> {
    let mut words = SplitMix64::new(index as u64);
    let shared = if index % 2 == 1 { SHARED } else { 0 };
    let own = 1 + (5 * index) % 6;
    (0..shared)
        .map(|place| 3 + 11 * place as u32 % 90)
        .chain((0..own).map(|_| 3 + (words.next_u64() % 90) as u32))
        .collect()
}

/// One request and what the engine answered.
struct Answer {
    /// Its prompt.
    prompt: Vec<u32>,
    /// Its settings.
    settings: GenerationConfig,
    /// Tokens served so far.
    tokens: Vec<u32>,
    /// Their log probabilities.
    log_probabilities: Vec<f64>,
}

/// Serves all requests, a third of them after the first steps, and returns the answers.
fn serve<A: Backend>(
    name: &str,
    model: &AutoCausalLm<A>,
    device: &A::Device,
    spare_rows: usize,
    settings: fn(usize) -> GenerationConfig,
) -> Vec<Answer> {
    let vocabulary = model.config().vocabulary_size();
    let mut config = EngineConfig::new(vocabulary, 24);
    config.slots = SLOTS;
    config.spare_rows = spare_rows;
    config.prompt_tokens = 5;
    config.minimum_reuse = 2;
    let mut engine = Engine::new(model, config, device).unwrap();
    let mut answers = HashMap::new();
    let mut finished = Vec::new();
    let mut next = 0;
    let mut steps = 0;
    let mut full = 0;
    while next < REQUESTS || !engine.is_idle() {
        while next < REQUESTS && (next < 2 * REQUESTS / 3 || steps > 2 * next) {
            let (prompt, settings) = (prompt(next), settings(next));
            let id = engine
                .submit(Request::new(prompt.clone(), settings.clone()))
                .unwrap();
            let answer = Answer {
                prompt,
                settings,
                tokens: Vec::new(),
                log_probabilities: Vec::new(),
            };
            answers.insert(id, answer);
            next += 1;
        }
        steps += 1;
        let events = engine.step();
        full += usize::from(engine.running() == SLOTS);
        for event in events {
            let closes = event.closes();
            let id = event.request();
            match event {
                Event::Token {
                    token_id,
                    log_probability,
                    ..
                } => {
                    let answer = answers.get_mut(&id).expect("an open request");
                    answer.tokens.push(token_id);
                    answer.log_probabilities.push(log_probability);
                }
                Event::Failed { error, .. } => panic!("{name}: {id:?} failed: {error}"),
                _ => {}
            }
            if closes {
                finished.push(answers.remove(&id).expect("an open request"));
            }
        }
    }
    let statistics = engine.statistics();
    assert_eq!(finished.len(), REQUESTS, "{name}: {statistics:?}");
    // Without a free row, a state that forgets has kept no beginning for later requests.
    assert!(
        statistics.reused_tokens > 0 || spare_rows == 0,
        "{name}: {statistics:?}"
    );
    assert!(
        statistics.model_calls < statistics.generated_tokens,
        "{name}: no call was shared: {statistics:?}"
    );
    assert!(full > 1, "{name}: the slots were taken in {full} steps");
    // The requests end at different times, and the rows of the others close up.
    assert!(statistics.row_swaps > 0, "{name}: {statistics:?}");
    finished
}

/// Natural-log softmax of one row; removed scores are `-inf`.
fn log_softmax(scores: &[f64]) -> Vec<f64> {
    let largest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = scores.iter().map(|z| (z - largest).exp()).sum();
    scores.iter().map(|z| z - largest - total.ln()).collect()
}

/// What a filter keeps of a row of scores: every one down to some limit.
#[derive(Clone, Copy, Debug)]
struct Kept {
    /// Least score that Flex keeps.
    least: f64,
    /// Least score that an accelerator may keep.
    possible: f64,
    /// Whether the accelerator must keep the same tokens.
    certain: bool,
}

impl Kept {
    /// Applies the filter of `settings`, at most one, to scores in descending order.
    ///
    /// On an accelerator the difference of two scores may be off by `error`, and
    /// a sum of probabilities by `spread`.
    ///
    /// - Top-k and min-p compare every score with a limit, which is a score or
    ///   lies a fixed distance below one. What they keep is certain when no
    ///   removed score, and for min-p no kept one either, lies within `error` of
    ///   the limit.
    /// - Top-p keeps a token when the sum before it, over all tokens that rank
    ///   higher, is below `top_p`. If Flex's last kept token scores more than
    ///   `error` above its first removed one, the kept tokens rank above all
    ///   others on the accelerator, too. A removed token then has at least the
    ///   sum of all kept ones before it, and a kept token at most the sum of all
    ///   but the least likely one. What is kept is certain when neither sum lies
    ///   within `spread` of `top_p`.
    fn new(settings: &GenerationConfig, ranked: &[f64], error: f64, spread: f64) -> Self {
        match (settings.top_k, settings.top_p, settings.min_p) {
            (None, None, None) => Self {
                least: f64::NEG_INFINITY,
                possible: f64::NEG_INFINITY,
                certain: true,
            },
            (Some(count), None, None) => {
                let least = ranked[count - 1];
                Self {
                    least,
                    possible: least - error,
                    certain: ranked.get(count).is_none_or(|next| least - next > error),
                }
            }
            (None, Some(mass), None) => {
                // The sum of the probabilities before every rank.
                let before: Vec<f64> = log_softmax(ranked)
                    .iter()
                    .scan(0.0, |sum, p| {
                        let before = *sum;
                        *sum += p.exp();
                        Some(before)
                    })
                    .collect();
                let count = before.partition_point(|&before| before < mass);
                let least = ranked[count - 1];
                let may_stay = |z: f64| {
                    let above = ranked.partition_point(|&other| other > z + error);
                    before[above] < mass + spread
                };
                Self {
                    least,
                    possible: ranked[ranked.partition_point(|&z| may_stay(z)) - 1],
                    certain: before[count - 1] + spread < mass
                        && ranked.get(count).is_none_or(|next| {
                            least - next > error && before[count] >= mass + spread
                        }),
                }
            }
            (None, None, Some(ratio)) => {
                let least = ranked[0] + ratio.ln();
                Self {
                    least,
                    possible: least - error,
                    certain: ranked.iter().all(|z| (z - least).abs() > error),
                }
            }
            filters => panic!("{filters:?}: a request of this suite has one filter at most"),
        }
    }
}

/// Judges one served token by Flex's raw scores; returns whether the step was decisive.
///
/// `served` holds the answer up to and including the token, `draw` is the
/// step's random number, and `tolerance` the largest accepted error of a raw
/// score. The module documentation derives the rules.
fn judge(
    context: &str,
    settings: &GenerationConfig,
    raw: &[f32],
    served: &[u32],
    log_probability: f64,
    draw: f64,
    tolerance: f64,
) -> bool {
    let greedy = settings.strategy == SamplingStrategy::Greedy;
    let temperature = if greedy { 1.0 } else { settings.temperature };
    let error = 2.0 * tolerance / temperature;
    let (&token, before) = served.split_last().expect("at least one served token");
    let mut scores: Vec<f64> = raw.iter().map(|&z| f64::from(z)).collect();
    for &earlier in before {
        scores[earlier as usize] -= settings.frequency_penalty;
    }
    scores.iter_mut().for_each(|z| *z /= temperature);
    let mut ranked = scores.clone();
    ranked.sort_by(|left, right| right.total_cmp(left));
    let spread = error.exp_m1();
    let token = token as usize;
    let kept = Kept::new(settings, &ranked, error, spread);
    assert!(
        scores[token] >= kept.possible,
        "{context}: the filter removes token {token}"
    );
    if !kept.certain {
        return false;
    }
    for z in &mut scores {
        if *z < kept.least {
            *z = f64::NEG_INFINITY;
        }
    }
    let expected = log_softmax(&scores);
    assert!(
        (log_probability - expected[token]).abs() <= error,
        "{context}: log probability {log_probability} instead of {}",
        expected[token]
    );
    if greedy {
        let gap = ranked[0] - scores[token];
        assert!(gap <= error, "{context}: {gap} below the best score");
        return ranked[0] - ranked[1] > error;
    }
    let below: f64 = expected[..token].iter().map(|p| p.exp()).sum();
    let above = below + expected[token].exp();
    assert!(
        below - spread < draw && draw <= above + spread,
        "{context}: the draw {draw} lies outside {below}..{above}"
    );
    below + spread < draw && draw <= above - spread
}

/// Serves requests on `A` and judges every token; returns the numbers of tokens and of decisive ones.
///
/// Every model is served once for each entry of `spare_rows`, after `arrange`
/// has chosen the memory order of its weights.
fn serves_like_flex<A: Backend>(
    device: &A::Device,
    bound: Bound,
    spare_rows: &[usize],
    settings: fn(usize) -> GenerationConfig,
    arrange: fn(AutoCausalLm<A>) -> AutoCausalLm<A>,
) -> (usize, usize) {
    let (mut total, mut total_decisive) = (0, 0);
    for (name, fixture) in FIXTURES {
        let flex_device = Default::default();
        let flex = deterministic_parameters(fixture.build::<Reference>(&flex_device), SEED);
        let model = arrange(copy_parameters(&flex, fixture.build::<A>(device), identity));
        let vocabulary = flex.config().vocabulary_size();
        let options = ForwardOptions {
            logits: LogitsSelection::All,
            ..Default::default()
        };
        let (mut steps, mut decisive) = (0, 0);
        let answers = spare_rows
            .iter()
            .flat_map(|&spare_rows| serve(name, &model, device, spare_rows, settings));
        for answer in answers {
            let sequence: Vec<i64> = answer
                .prompt
                .iter()
                .chain(&answer.tokens)
                .map(|&token| i64::from(token))
                .collect();
            let shape = [1, sequence.len()];
            let sequence = Tensor::from_data(TensorData::new(sequence, shape), &flex_device);
            let output = flex.forward(CausalLmInput::new(sequence), &options);
            let scores = host(output.unwrap().logits);
            let mut draws = SplitMix64::new(answer.settings.seed);
            assert!(!answer.tokens.is_empty(), "{name}");
            for step in 0..answer.tokens.len() {
                let place = answer.prompt.len() - 1 + step;
                let raw = &scores[place * vocabulary..][..vocabulary];
                let scale = raw.iter().fold(0.0_f32, |scale, z| scale.max(z.abs()));
                // The library's uniform number: the midpoint of one of 2^23 equal intervals.
                let draw = ((draws.next_u64() >> 41) as f64 + 0.5) / f64::from(1_u32 << 23);
                steps += 1;
                decisive += usize::from(judge(
                    &format!("{name}, {:?}, step {step}", answer.prompt),
                    &answer.settings,
                    raw,
                    &answer.tokens[..=step],
                    answer.log_probabilities[step],
                    draw,
                    f64::from(bound.allowed(scale)),
                ));
            }
        }
        println!("{name}: {steps} tokens, {decisive} of them decisive");
        total += steps;
        total_decisive += decisive;
    }
    (total, total_decisive)
}

/// Requires `share` of the tokens to be decisive.
fn check<A: Backend>(
    device: &A::Device,
    bound: Bound,
    share: f64,
    spare_rows: &[usize],
    settings: fn(usize) -> GenerationConfig,
    arrange: fn(AutoCausalLm<A>) -> AutoCausalLm<A>,
) {
    let (steps, decisive) = serves_like_flex(device, bound, spare_rows, settings, arrange);
    assert!(
        decisive as f64 >= share * steps as f64,
        "only {decisive} of {steps} tokens were decisive"
    );
}

/// Flex serves what Flex computes, under both bounds that accelerators are held to.
#[test]
fn flex_serves_like_itself() {
    let device = Default::default();
    let rows = &SPARE_ROWS;
    check::<Reference>(&device, F32_BOUND, 0.9, rows, settings, as_loaded);
    check::<Reference>(&device, TF32_BOUND, 0.25, rows, settings, convert::identity);
}

/// Storing weights in the other order changes no value.
#[test]
fn loaded_order_keeps_every_value() {
    let device = Default::default();
    for (name, fixture) in FIXTURES {
        let model = deterministic_parameters(fixture.build::<Reference>(&device), SEED);
        let loaded = as_loaded(model.clone());
        let copy = copy_parameters(&loaded, fixture.build::<Reference>(&device), identity);
        // The copy has the original's order again, so its scores are the same bits.
        let [expected, actual] = [model, copy].map(|model| {
            let tokens = Tensor::from_data([[5, 17, 40, 8, 61]], &device);
            let output = model.forward(CausalLmInput::new(tokens), &ForwardOptions::default());
            host(output.unwrap().logits)
        });
        assert_eq!(actual, expected, "{name}");
    }
}

/// A token that its scores do not justify is noticed, whatever the strategy.
#[test]
fn wrong_tokens_are_noticed() {
    let raw = [0.0, 3.0, 1.0, 2.0];
    let greedy = settings(0);
    let penalized = settings(1);
    let sampled = GenerationConfig {
        temperature: 1.0,
        ..settings(2)
    };
    // Probabilities of the raw scores: 0.032, 0.644, 0.087, 0.237.
    let accepts = |settings: &GenerationConfig, served: &[u32], log_probability: f64, draw: f64| {
        let judged = std::panic::catch_unwind(|| {
            judge("", settings, &raw, served, log_probability, draw, 1e-3)
        });
        judged.ok()
    };
    let probability = log_softmax(&raw.map(f64::from));
    assert_eq!(accepts(&greedy, &[1], probability[1], 0.5), Some(true));
    assert_eq!(accepts(&greedy, &[1], probability[1] + 0.01, 0.5), None);
    assert_eq!(accepts(&greedy, &[3], probability[3], 0.5), None);
    // Three times 0.5 less puts token 1 below token 3.
    let lowered = log_softmax(&[0.0, 1.5, 1.0, 2.0]);
    let served = [1, 1, 1, 3];
    assert_eq!(accepts(&penalized, &served, lowered[3], 0.5), Some(true));
    assert_eq!(accepts(&penalized, &[1, 1, 1, 1], lowered[1], 0.5), None);
    assert_eq!(accepts(&sampled, &[1], probability[1], 0.5), Some(true));
    assert_eq!(accepts(&sampled, &[1], probability[1], 0.677), Some(false));
    assert_eq!(accepts(&sampled, &[1], probability[1], 0.7), None);
    assert_eq!(accepts(&sampled, &[2], probability[2], 0.7), Some(true));
    // Each of these filters keeps tokens 1 and 3.
    let filtered = |top_k, top_p, min_p| GenerationConfig {
        top_k,
        top_p,
        min_p,
        ..sampled.clone()
    };
    let kept = log_softmax(&[f64::NEG_INFINITY, 3.0, f64::NEG_INFINITY, 2.0]);
    for settings in [
        filtered(Some(2), None, None),
        filtered(None, Some(0.7), None),
        filtered(None, None, Some(0.2)),
    ] {
        assert_eq!(accepts(&settings, &[3], kept[3], 0.9), Some(true));
        assert_eq!(accepts(&settings, &[3], probability[3], 0.9), None);
        assert_eq!(accepts(&settings, &[2], probability[2], 0.7), None);
    }
    // Token 3 is so close to the limit that both choices are right.
    for settings in [
        filtered(None, Some(0.644), None),
        filtered(None, None, Some((-1.0_f64).exp())),
    ] {
        assert_eq!(accepts(&settings, &[3], kept[3], 0.9), Some(false));
        assert_eq!(accepts(&settings, &[1], 0.0, 0.5), Some(false));
        assert_eq!(accepts(&settings, &[2], probability[2], 0.7), None);
    }
}

/// Checks a device whose F32 matrix products must be F32 products.
#[cfg(any(all(feature = "metal", target_os = "macos"), feature = "cpu"))]
fn check_f32<A: Backend>(
    spare_rows: &[usize],
    settings: fn(usize) -> GenerationConfig,
    arrange: fn(AutoCausalLm<A>) -> AutoCausalLm<A>,
) {
    let device = Default::default();
    assert_eq!(
        MatmulPrecision::probe::<A>(&device),
        MatmulPrecision::F32,
        "this backend is expected to multiply F32 matrices in F32"
    );
    check::<A>(&device, F32_BOUND, 0.9, spare_rows, settings, arrange);
}

/// Checks a device that may round the inputs of its F32 matrix products to TF32.
#[cfg(any(feature = "cuda", feature = "rocm"))]
fn check_probed<A: Backend>() {
    let device = Default::default();
    let precision = MatmulPrecision::probe::<A>(&device);
    println!("F32 matrix products use {precision:?} inputs");
    let share = match precision {
        MatmulPrecision::F32 => 0.9,
        MatmulPrecision::Tf32 => 0.25,
    };
    let bound = precision.bound(F32_BOUND);
    check::<A>(&device, bound, share, &SPARE_ROWS, settings, as_loaded);
}

/// A buffer that does not fit in memory is noticed, although Burn reports nothing.
///
/// With CubeCL 0.11 (Burn 0.22) a read of the buffer returns the error, and
/// no thread panics. This test then fails, and [`DeviceWatch`] can go.
#[cfg(any(
    all(feature = "metal", target_os = "macos"),
    feature = "cuda",
    feature = "rocm",
    feature = "cpu"
))]
fn check_losses<A: Backend>() {
    let device = Default::default();
    let mut watch = DeviceWatch::<A>::start(&device);
    watch.finish("start").unwrap();
    // No device has 64 TiB, so this is refused before any memory is touched.
    let absent = Tensor::<A, 1>::empty([1_usize << 44], &device);
    A::sync(&device).expect("the backend does not report the loss itself");
    let error = watch.check("allocate 64 TiB").unwrap_err().to_string();
    println!("{error}");
    assert!(error.contains("the device failed to allocate 64 TiB: "));
    drop(absent);
    // The device works on, and the loss is not reported again.
    let sum = Tensor::<A, 1>::ones([3], &device).sum();
    assert_eq!(host(sum), [3.0]);
    watch.finish("go on").unwrap();
}

/// Metal serves like Flex.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires a Metal device"]
fn metal_serves_like_flex() {
    check_f32::<burn::backend::Metal<f32, i32>>(&SPARE_ROWS, settings, as_loaded);
}

/// Work that Metal loses is noticed.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires a Metal device"]
fn metal_losses_are_noticed() {
    check_losses::<burn::backend::Metal<f32, i32>>();
}

/// CUDA serves like Flex.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_serves_like_flex() {
    check_probed::<burn::backend::Cuda<f32, i32>>();
}

/// Work that CUDA loses is noticed.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_losses_are_noticed() {
    check_losses::<burn::backend::Cuda<f32, i32>>();
}

/// ROCm serves like Flex.
#[cfg(feature = "rocm")]
#[test]
#[ignore = "requires a ROCm device"]
fn rocm_serves_like_flex() {
    check_probed::<burn::backend::Rocm<f32, i32>>();
}

/// Work that ROCm loses is noticed.
#[cfg(feature = "rocm")]
#[test]
#[ignore = "requires a ROCm device"]
fn rocm_losses_are_noticed() {
    check_losses::<burn::backend::Rocm<f32, i32>>();
}

/// The CubeCL CPU backend serves requests without a filter like Flex ([`settings_without_filters`]).
///
/// This crate has no kernels of its own for this backend, and compiling Burn's
/// takes minutes. Every model is therefore served only once, and its weights
/// stay in the order in which they were uploaded.
#[cfg(feature = "cpu")]
#[test]
#[ignore = "compiles every kernel at run time"]
fn cpu_serves_like_flex() {
    check_f32::<burn::backend::Cpu<f32, i32>>(
        &SPARE_ROWS[..1],
        settings_without_filters,
        convert::identity,
    );
}

/// Work that the CubeCL CPU backend loses is noticed.
#[cfg(feature = "cpu")]
#[test]
#[ignore = "compiles every kernel at run time"]
fn cpu_losses_are_noticed() {
    check_losses::<burn::backend::Cpu<f32, i32>>();
}

/// Burn 0.21 sorts a clone in the memory of the original on this backend.
///
/// Reads return the tensor's own memory there, and Burn sorts what it has read
/// (`docs/upstream/25-cubecl-cpu-read-aliasing.md`). Once this test fails, as it
/// should with Burn 0.22, [`settings`] can replace [`settings_without_filters`].
#[cfg(feature = "cpu")]
#[test]
#[ignore = "compiles every kernel at run time"]
fn cpu_sorting_a_clone_changes_the_original() {
    let device = Default::default();
    let original = Tensor::<burn::backend::Cpu<f32, i32>, 1>::from_floats([3.0, 1.0, 2.0], &device);
    let sorted = original.clone().sort(0);
    assert_eq!(host(sorted), [1.0, 2.0, 3.0]);
    assert_eq!(host(original), [1.0, 2.0, 3.0]);
}

/// An empty history leaves CUDA usable.
///
/// It begins with a `[1, 0]` tensor, which must only be allocated: filling it fails
/// the next read (`docs/upstream/20-cubecl-cuda-empty-tensors.md`), and with it every
/// request of an engine and every `LogitsProcessor::process` call without a history.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_accepts_an_empty_history() {
    use burn::backend::Cuda;
    let device = Default::default();
    let config = GenerationConfig::default();
    transformers::TokenHistory::<Cuda>::empty(&config, 8, 1, &device).unwrap();
    Cuda::<f32, i32>::sync(&device).expect("nothing was launched that the device rejects");
}
