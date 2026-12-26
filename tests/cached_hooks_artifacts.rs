//! Hooks in cached generation on a published checkpoint, against one stateless pass.
//!
//! `generate_causal_with_hooks` promises that hooks do not notice the cache:
//! every capture, and the effect of every edit, equals that of one stateless
//! hooked pass over the complete text. Unit tests establish this for tiny
//! random models of every family that supports it. This gate repeats it on
//! real weights, whose depth, dtype, and magnitudes tiny models lack. Both
//! sides are this crate, so no reference bundle is needed; the family gates
//! compare the stateless pass with the official implementation.
//!
//! ```text
//! TRANSFORMERS_CACHED_HOOKS_DIR=/path/to/checkpoint \
//! cargo test --release --test cached_hooks_artifacts -- --ignored --nocapture --test-threads 1
//! ```
//!
//! `TRANSFORMERS_CACHED_HOOKS_DTYPE` selects `f32` (the default), `f16`, or
//! `bf16`. The test runs on Flex, and with the `metal` or `cuda` feature also
//! on that GPU.
//!
//! # What is compared
//!
//! Two rows of [`PROMPT`] columns, the first left-padded by [`PADDING`],
//! generate [`NEW_TOKENS`] tokens greedily; the prompt is read in chunks of
//! [`CHUNK`]. The token IDs are arbitrary, because the test compares two
//! evaluation orders of one text rather than judging the text. The model's
//! catalog of points tells which layers attend and which have a recurrence, so
//! hybrids of both take part as well:
//!
//! | layers | edit | captures |
//! |---|---|---|
//! | all | the middle one changes the residual of every generated token | residual of the first, middle, and last one |
//! | that attend | in the first one no query attends to the prompt column [`HIDDEN_KEY`] | values, which come from the cache, and pattern of the first, middle, and last one |
//! | with a recurrence | in the first one the state forgets everything before the prompt column [`FORGETTING`] | decay, and what the heads read from the state, of the first, middle, and last one |
//!
//! All captures are then compared with those of one stateless pass over prompt
//! and continuation with the same actions.
//!
//! # Tolerances
//!
//! The two orders multiply differently shaped matrices, so they round
//! differently and the difference grows with depth. The gate judges the
//! root-mean-square difference of each capture relative to the capture's own
//! root-mean-square value.
//!
//! In F32 it may be [`F32_BOUND`]. In coarser arithmetic no fixed number fits
//! every checkpoint, so the gate asks this one how far rounding carries in it.
//! It repeats the stateless pass after a nudge: every channel of the embedding
//! moves by one unit in the last place. A capture may differ by [`NUDGES`] times
//! what the nudge changes in it, or times the unit where the nudge changes less.
//!
//! Largest differences on an Apple M3 Max (December 25, 2026), and the largest
//! ratio of a difference to the nudge's effect or the unit:
//!
//! | checkpoint | F32: Flex, Metal | F16: Flex, Metal | ratio in F16 |
//! |---|---|---|---|
//! | SmolLM-135M, 30 layers | 0, `1.9e-6` | 0, `1.7e-3` | 0, `0.49` |
//! | Qwen3.5-0.8B, 24 layers | `3.1e-6`, `3.6e-6` | `2.3e-2`, `2.4e-3` | `1.08`, `0.81` |
//!
//! In BF16 SmolLM-135M differs by zero on Flex; Metal does not store BF16. The
//! `2.3e-2` is rounding. At that point the cached F16 pass is `2.34e-2` from the
//! stateless pass in F32, and the stateless F16 pass is as far from it. Flex
//! rounds the partial sums of F16 products on this processor, 3,584 of them in
//! one product of the feed-forward network.
//!
//! Each generated token must also be the stateless argmax, except where the top
//! two logits are closer than four times the largest measured difference allows
//! to tell.

#[path = "support/backend_numerics.rs"]
mod backend_numerics;
#[path = "support/half_precision_calibration.rs"]
#[allow(dead_code, reason = "only the environment helpers are used here")]
mod half_precision_calibration;

use std::time::{Duration, Instant};

use backend_numerics::{MatmulPrecision, argmax, host, top_two_margin};
#[cfg(feature = "flex")]
use burn::backend::Flex;
use burn::tensor::{Int, Tensor, TensorData, backend::Backend};
use half_precision_calibration::{required_directory, run_dtype};
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalGenerationRequest, CausalLmInput, ForwardOptions,
    GenerationConfig, HookedCausalLanguageModel, LogitsSelection, StagedModel, TokenMask,
    cache::CacheConfig,
    checkpoint::{DTypePolicy, LoadOptions, TensorDType},
    generation::{CausalGenerationOutput, generate_causal, generate_causal_with_hooks},
    intervention::{DynamicCapture, Hooks, Layer, PointInfo, Stack},
};

/// Prompt columns `P`, padding included.
const PROMPT: usize = 57;
/// Padding columns before the first row's prompt.
const PADDING: usize = 17;
/// Largest number of prompt columns per model call.
const CHUNK: usize = 24;
/// Tokens generated per row.
const NEW_TOKENS: usize = 16;
/// Prompt column that no query of the first layer with attention may attend to.
const HIDDEN_KEY: usize = 30;
/// Prompt column at which the first recurrence loses its state, inside the second chunk.
const FORGETTING: usize = 40;

/// Largest admitted relative root-mean-square difference in F32.
const F32_BOUND: f64 = 1e-5;
/// Largest admitted difference in coarser arithmetic, as a multiple of what a nudge does.
const NUDGES: f64 = 3.0;

/// Returns the spacing of the numbers next to one in the coarsest arithmetic of a run.
///
/// `None` is F32 throughout.
fn coarse_unit(dtype: TensorDType, precision: MatmulPrecision) -> Option<f64> {
    match dtype {
        TensorDType::BF16 => Some(2.0_f64.powi(-7)),
        TensorDType::F16 => Some(2.0_f64.powi(-10)),
        _ => (precision == MatmulPrecision::Tf32).then(|| 2.0_f64.powi(-10)),
    }
}

/// Raises every second channel of the embedding by the factor `1 + unit` and lowers the others.
fn nudge<B: Backend>(hooks: &mut Hooks<'_, B>, unit: f64) {
    hooks.edit(Stack::Decoder.embedding(), move |embedding| {
        let channels = embedding.dims()[2];
        let steps = (0..channels).map(|channel| [unit, -unit][channel % 2] as f32);
        let steps = TensorData::new(steps.collect::<Vec<_>>(), [1, 1, channels]);
        let steps = Tensor::from_data(steps, (&embedding.device(), embedding.dtype()));
        embedding.clone() + embedding * steps
    });
}

/// Returns the first, middle, and last of `layers`, each of them once.
fn spread(layers: &[usize]) -> Vec<usize> {
    let mut chosen = Vec::new();
    if let (Some(&first), Some(&last)) = (layers.first(), layers.last()) {
        chosen = vec![first, layers[layers.len() / 2], last];
        chosen.dedup();
    }
    chosen
}

/// Registers the actions described in the module documentation.
///
/// `catalog` lists the points of a model with `layers` blocks.
fn register<B: Backend>(
    hooks: &mut Hooks<'_, B>,
    catalog: &[PointInfo],
    layers: usize,
) -> Vec<DynamicCapture> {
    let with = |point: fn(Layer) -> PointInfo| {
        let mut chosen = (0..layers).collect::<Vec<_>>();
        chosen.retain(|&layer| {
            let name = point(Layer::decoder(layer)).name;
            catalog.iter().any(|point| point.name == name)
        });
        chosen
    };
    let attending = with(|layer| layer.self_attention().pattern().info());
    let recurrent = with(|layer| layer.recurrence().decay().info());

    // Mirroring the channels changes every value and keeps their magnitude.
    hooks.edit(
        Layer::decoder(layers / 2).residual_post().tokens(PROMPT..),
        |hidden| hidden.clone() * 0.5 + hidden.flip([2]) * 0.5,
    );
    if let Some(&layer) = attending.first() {
        let pattern = Layer::decoder(layer).self_attention().pattern();
        hooks.edit(pattern.keys(HIDDEN_KEY..HIDDEN_KEY + 1), |links| {
            links.zeros_like()
        });
    }
    if let Some(&layer) = recurrent.first() {
        let decay = Layer::decoder(layer).recurrence().decay();
        hooks.edit(decay.token(FORGETTING), |decay| decay.zeros_like());
    }

    let mut points = Vec::new();
    for layer in spread(&(0..layers).collect::<Vec<_>>()) {
        points.push(Layer::decoder(layer).residual_post().info());
    }
    for layer in spread(&attending) {
        let attention = Layer::decoder(layer).self_attention();
        points.extend([attention.value().info(), attention.pattern().info()]);
    }
    for layer in spread(&recurrent) {
        let recurrence = Layer::decoder(layer).recurrence();
        points.extend([recurrence.decay().info(), recurrence.head_output().info()]);
    }
    let captures = points.into_iter();
    captures.map(|point| hooks.capture_dynamic(point)).collect()
}

/// Root-mean-square of `actual - reference` relative to that of `reference`.
fn relative_difference(actual: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(actual.len(), reference.len());
    let sum = |values: &mut dyn Iterator<Item = f64>| values.map(|x| x * x).sum::<f64>();
    let difference = sum(&mut actual
        .iter()
        .zip(reference)
        .map(|(&a, &r)| f64::from(a) - f64::from(r)));
    (difference / sum(&mut reference.iter().map(|&r| f64::from(r)))).sqrt()
}

/// Runs `work` once and returns its result and duration.
fn timed<T>(work: impl FnOnce() -> T) -> (T, Duration) {
    let start = Instant::now();
    let result = work();
    (result, start.elapsed())
}

/// Compares a hooked cached generation with one stateless hooked pass on `device`.
fn check<B: Backend>(device: &B::Device) {
    let dtype = run_dtype("TRANSFORMERS_CACHED_HOOKS_DTYPE");
    let precision = MatmulPrecision::probe::<B>(device);
    let options = AutoLoadOptions {
        checkpoint: LoadOptions {
            dtype_policy: DTypePolicy::Cast(dtype),
            ..LoadOptions::default()
        },
        load_tokenizer: false,
        ..AutoLoadOptions::default()
    };
    let directory = required_directory("TRANSFORMERS_CACHED_HOOKS_DIR");
    let model = AutoCausalLm::<B>::load_local(&directory, &options, device)
        .expect("strict load")
        .into_model();
    let vocabulary_size = model.config().vocabulary_size();
    let layers = model.num_layers();

    // Fixed IDs from the first thousand, skipping the special tokens at the start.
    let mut tokens = (0..2 * PROMPT as i64)
        .map(|i| 100 + (i * i * 37 + i * 101) % 900)
        .collect::<Vec<_>>();
    tokens[..PADDING].fill(0);
    let valid = (0..2 * PROMPT).map(|i| i >= PADDING).collect::<Vec<_>>();
    let prompt = CausalLmInput::new(Tensor::<B, 2, Int>::from_data(
        TensorData::new(tokens, [2, PROMPT]),
        device,
    ))
    .with_mask(mask(&valid, PROMPT, device));
    let request = CausalGenerationRequest {
        prompt: prompt.clone(),
        cache: CacheConfig::new(2, PROMPT + NEW_TOKENS).unwrap(),
        generation: GenerationConfig {
            max_new_tokens: NEW_TOKENS,
            ..GenerationConfig::default()
        },
        prefill_chunk_size: Some(CHUNK),
        vocabulary_size,
    };

    // The first run of either kind also compiles kernels; time the second.
    let catalog = model.cached_activation_points().unwrap();
    let mut hooks = Hooks::new();
    let captures = register(&mut hooks, &catalog, layers);
    let plain = generate_causal(&model, request.clone()).unwrap();
    generate_causal_with_hooks(&model, request.clone(), &mut hooks).unwrap();
    let (again, plain_time) = timed(|| generate_causal(&model, request.clone()).unwrap());
    assert_eq!(texts(&plain), texts(&again));
    let (output, hooked_time) = timed(|| {
        let output = generate_causal_with_hooks(&model, request, &mut hooks).unwrap();
        B::sync(device).unwrap();
        output
    });
    let generated = texts(&output);
    assert_ne!(generated, texts(&plain), "the edits changed no token");
    let cached = read(&hooks, &captures);

    // One stateless pass over the prompt and every token that was read back.
    let columns = PROMPT + NEW_TOKENS - 1;
    let continuation = generated
        .iter()
        .flat_map(|row| row[..NEW_TOKENS - 1].iter().map(|&id| i64::from(id)))
        .collect::<Vec<_>>();
    let continuation =
        Tensor::from_data(TensorData::new(continuation, [2, NEW_TOKENS - 1]), device);
    let valid = (0..2 * columns).map(|i| i >= PADDING).collect::<Vec<_>>();
    let text = CausalLmInput::new(Tensor::cat(vec![prompt.token_ids, continuation], 1))
        .with_mask(mask(&valid, columns, device));
    let all = ForwardOptions {
        logits: LogitsSelection::All,
        ..ForwardOptions::default()
    };
    model
        .forward_with_hooks(text.clone(), &all, &mut hooks)
        .unwrap();
    let (logits, stateless_time) = timed(|| {
        let logits = model
            .forward_with_hooks(text.clone(), &all, &mut hooks)
            .unwrap()
            .logits;
        host(logits)
    });
    let stateless = read(&hooks, &captures);

    let limits = match coarse_unit(dtype, precision) {
        None => vec![F32_BOUND; stateless.len()],
        Some(unit) => {
            let mut hooks = Hooks::new();
            nudge(&mut hooks, unit);
            let captures = register(&mut hooks, &catalog, layers);
            model.forward_with_hooks(text, &all, &mut hooks).unwrap();
            let nudged = read(&hooks, &captures).into_iter().zip(&stateless);
            nudged
                .map(|((_, moved), (_, reference))| {
                    NUDGES * relative_difference(&moved, reference).max(unit)
                })
                .collect()
        }
    };

    let mut largest = 0.0_f64;
    let mut beyond = Vec::new();
    for (((name, actual), (_, reference)), limit) in cached.iter().zip(&stateless).zip(limits) {
        let difference = relative_difference(actual, reference);
        eprintln!("{name}: relative RMS difference {difference:.2e} (limit {limit:.2e})");
        largest = largest.max(difference);
        // NaN is not within a limit.
        let within = difference <= limit;
        if !within {
            beyond.push(name);
        }
    }
    // A generated token must be the stateless argmax wherever that is not a near tie.
    let mut decided = 0;
    for (row, tokens) in generated.iter().enumerate() {
        for (step, &token) in tokens.iter().enumerate() {
            let start = (row * columns + PROMPT - 1 + step) * vocabulary_size;
            let scores = &logits[start..start + vocabulary_size];
            let scale = scores.iter().fold(0.0_f32, |scale, x| scale.max(x.abs()));
            if f64::from(top_two_margin(scores)) > 4.0 * largest * f64::from(scale) {
                assert_eq!(argmax(scores), token as usize, "row {row}, step {step}");
                decided += 1;
            }
        }
    }
    eprintln!(
        "{} {dtype:?}, F32 products {precision:?}: largest difference {largest:.2e}; {decided} of {} tokens decided and equal",
        model.config().model_type(),
        2 * NEW_TOKENS,
    );
    eprintln!(
        "generation: {:.1} ms per step without hooks, {:.1} ms with; recomputing the text costs {:.1} ms per step",
        plain_time.as_secs_f64() * 1e3 / NEW_TOKENS as f64,
        hooked_time.as_secs_f64() * 1e3 / NEW_TOKENS as f64,
        stateless_time.as_secs_f64() * 1e3,
    );
    assert!(beyond.is_empty(), "beyond their limits: {beyond:?}");
    assert!(decided >= NEW_TOKENS, "only {decided} tokens were decided");
}

/// Builds a `[2, columns]` validity mask.
fn mask<B: Backend>(valid: &[bool], columns: usize, device: &B::Device) -> TokenMask<B> {
    TokenMask::new(Tensor::from_data(
        TensorData::new(valid.to_vec(), [2, columns]),
        device,
    ))
}

/// Returns every row's generated token IDs.
fn texts(output: &CausalGenerationOutput) -> Vec<Vec<u32>> {
    let rows = output.sequences.iter().map(|row| row.token_ids.clone());
    rows.collect()
}

/// Reads every capture to the host under the name of its point.
fn read<B: Backend>(hooks: &Hooks<'_, B>, captures: &[DynamicCapture]) -> Vec<(String, Vec<f32>)> {
    let captures = captures.iter().map(|capture| {
        let activation = hooks.get_dynamic(capture).unwrap();
        (capture.point().name.clone(), host(activation.values))
    });
    captures.collect()
}

/// Flex: a hooked generation equals one stateless pass.
#[cfg(feature = "flex")]
#[test]
#[ignore = "needs TRANSFORMERS_CACHED_HOOKS_DIR"]
fn flex_hooked_generation_matches_a_stateless_pass() {
    check::<Flex<f32, i32>>(&Default::default());
}

/// Metal: a hooked generation equals one stateless pass.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "needs Metal and TRANSFORMERS_CACHED_HOOKS_DIR"]
fn metal_hooked_generation_matches_a_stateless_pass() {
    check::<burn::backend::Metal>(&Default::default());
}

/// CUDA: a hooked generation equals one stateless pass.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs CUDA and TRANSFORMERS_CACHED_HOOKS_DIR"]
fn cuda_hooked_generation_matches_a_stateless_pass() {
    check::<burn::backend::Cuda>(&Default::default());
}
