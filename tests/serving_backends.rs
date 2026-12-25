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
//! Both sides hold equal weights ([`copy_parameters`]). When a request has
//! finished, Flex computes the scores before every token of its answer in one
//! stateless call over the prompt and the answer. A token is therefore judged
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

use std::collections::HashMap;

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

/// Settings of request `index`: greedy, penalized, sampled, and truncated in turn.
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
        }
        _ => {
            config.strategy = SamplingStrategy::Sample;
            config.top_k = Some(4);
        }
    }
    config
}

/// The settings of [`settings`] without truncation, for the CubeCL CPU backend.
///
/// Top-k and top-p sort a clone of the scores and then need the original, which
/// [`cpu_sorting_a_clone_changes_the_original`] shows to be lost on this backend.
#[cfg(feature = "cpu")]
fn settings_without_sorting(index: usize) -> GenerationConfig {
    GenerationConfig {
        top_k: None,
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
    finished
}

/// Natural-log softmax of one row; removed scores are `-inf`.
fn log_softmax(scores: &[f64]) -> Vec<f64> {
    let largest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = scores.iter().map(|z| (z - largest).exp()).sum();
    scores.iter().map(|z| z - largest - total.ln()).collect()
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
    if let Some(count) = settings.top_k {
        if ranked[count - 1] - ranked[count] <= error {
            // Another set of tokens may have been kept.
            assert!(
                scores[token as usize] >= ranked[count - 1] - error,
                "{context}"
            );
            return false;
        }
        for z in &mut scores {
            if *z < ranked[count - 1] {
                *z = f64::NEG_INFINITY;
            }
        }
    }
    let expected = log_softmax(&scores);
    let token = token as usize;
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
    let spread = error.exp_m1();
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
/// Every model is served once for each entry of `spare_rows`.
fn serves_like_flex<A: Backend>(
    device: &A::Device,
    bound: Bound,
    spare_rows: &[usize],
    settings: fn(usize) -> GenerationConfig,
) -> (usize, usize) {
    let (mut total, mut total_decisive) = (0, 0);
    for (name, fixture) in FIXTURES {
        let flex_device = Default::default();
        let flex = deterministic_parameters(fixture.build::<Reference>(&flex_device), SEED);
        let model = copy_parameters(&flex, fixture.build::<A>(device), identity);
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
) {
    let (steps, decisive) = serves_like_flex::<A>(device, bound, spare_rows, settings);
    assert!(
        decisive as f64 >= share * steps as f64,
        "only {decisive} of {steps} tokens were decisive"
    );
}

/// Flex serves what Flex computes, under both bounds that accelerators are held to.
#[test]
fn flex_serves_like_itself() {
    let device = Default::default();
    check::<Reference>(&device, F32_BOUND, 0.9, &SPARE_ROWS, settings);
    check::<Reference>(&device, TF32_BOUND, 0.25, &SPARE_ROWS, settings);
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
    let truncated = GenerationConfig {
        top_k: Some(2),
        ..settings(3)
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
    let kept = log_softmax(&[f64::NEG_INFINITY, 3.0, f64::NEG_INFINITY, 2.0]);
    assert_eq!(accepts(&truncated, &[3], kept[3], 0.9), Some(true));
    assert_eq!(accepts(&truncated, &[2], probability[2], 0.7), None);
}

/// Checks a device whose F32 matrix products must be F32 products.
#[cfg(any(all(feature = "metal", target_os = "macos"), feature = "cpu"))]
fn check_f32<A: Backend>(spare_rows: &[usize], settings: fn(usize) -> GenerationConfig) {
    let device = Default::default();
    assert_eq!(
        MatmulPrecision::probe::<A>(&device),
        MatmulPrecision::F32,
        "this backend is expected to multiply F32 matrices in F32"
    );
    check::<A>(&device, F32_BOUND, 0.9, spare_rows, settings);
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
    check::<A>(&device, bound, share, &SPARE_ROWS, settings);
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
    check_f32::<burn::backend::Metal<f32, i32>>(&SPARE_ROWS, settings);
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

/// The CubeCL CPU backend serves like Flex, apart from top-k ([`settings_without_sorting`]).
///
/// Every model is served only once: this crate has no kernels for whole states
/// on this backend, and compiling Burn's takes minutes.
#[cfg(feature = "cpu")]
#[test]
#[ignore = "compiles every kernel at run time"]
fn cpu_serves_like_flex() {
    check_f32::<burn::backend::Cpu<f32, i32>>(&SPARE_ROWS[..1], settings_without_sorting);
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
/// should with Burn 0.22, [`settings`] can replace [`settings_without_sorting`].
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
