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
//! evaluation orders of one text rather than judging the text. In the middle
//! layer every generated token's residual is changed, and in the first layer
//! no query may attend to one prompt column. The residual stream, the values
//! (which come from the cache), and the attention pattern of the first,
//! middle, and last layer are captured, then compared with the captures of
//! one stateless pass over prompt and continuation with the same actions.
//!
//! # Tolerances
//!
//! The two orders multiply differently shaped matrices, so they round
//! differently and the difference grows with depth. [`tolerance`] bounds the
//! root-mean-square difference relative to the captured tensor's own
//! root-mean-square value. For the 30 layers of SmolLM-135M on an Apple M3 Max
//! (December 24, 2026) the largest one is zero on Flex in F32 and F16, `1.9e-6`
//! on Metal in F32, and `1.7e-3` on Metal in F16; the bounds leave more than
//! five times that for deeper checkpoints. Each generated token must also be the
//! stateless argmax, except where the top two logits are closer than four times
//! the largest measured difference allows to tell.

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
use half_precision_calibration::{is_half_precision, required_directory, run_dtype};
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalGenerationRequest, CausalLmInput, ForwardOptions,
    GenerationConfig, LogitsSelection, StagedModel, TokenMask,
    cache::CacheConfig,
    checkpoint::{DTypePolicy, LoadOptions, TensorDType},
    generation::{CausalGenerationOutput, generate_causal, generate_causal_with_hooks},
    intervention::{Capture, Hooks, Layer},
};

/// Prompt columns `P`, padding included.
const PROMPT: usize = 57;
/// Padding columns before the first row's prompt.
const PADDING: usize = 17;
/// Largest number of prompt columns per model call.
const CHUNK: usize = 24;
/// Tokens generated per row.
const NEW_TOKENS: usize = 16;
/// Prompt column that no query of the first layer may attend to.
const HIDDEN_KEY: usize = 30;

/// Returns the largest admitted relative root-mean-square difference.
fn tolerance(dtype: TensorDType, precision: MatmulPrecision) -> f64 {
    if is_half_precision(dtype) || precision == MatmulPrecision::Tf32 {
        1e-2
    } else {
        1e-5
    }
}

/// The captures of one layer.
struct Captures {
    /// Layer index.
    layer: usize,
    /// `[batch, token, hidden]` output of the block.
    residual: Capture<3>,
    /// `[batch, key-value head, token, head width]` attention values.
    value: Capture<4>,
    /// `[batch, head, query, key]` attention probabilities.
    pattern: Capture<4>,
}

/// Registers the actions described in the module documentation.
fn register<B: Backend>(hooks: &mut Hooks<'_, B>, layers: usize) -> Vec<Captures> {
    let middle = layers / 2;
    // Mirroring the channels changes every value and keeps their magnitude.
    hooks.edit(
        Layer::decoder(middle).residual_post().tokens(PROMPT..),
        |hidden| hidden.clone() * 0.5 + hidden.flip([2]) * 0.5,
    );
    hooks.edit(
        Layer::decoder(0)
            .self_attention()
            .pattern()
            .keys(HIDDEN_KEY..HIDDEN_KEY + 1),
        |links| links.zeros_like(),
    );
    [0, middle, layers - 1]
        .map(|layer| Captures {
            layer,
            residual: hooks.capture(Layer::decoder(layer).residual_post()),
            value: hooks.capture(Layer::decoder(layer).self_attention().value()),
            pattern: hooks.capture(Layer::decoder(layer).self_attention().pattern()),
        })
        .into()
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
    let bound = tolerance(dtype, precision);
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
    let mut hooks = Hooks::new();
    let captures = register(&mut hooks, layers);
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
            .forward_with_hooks(text, &all, &mut hooks)
            .unwrap()
            .logits;
        host(logits)
    });
    let stateless = read(&hooks, &captures);

    let mut largest = 0.0_f64;
    for ((name, actual), (_, reference)) in cached.iter().zip(&stateless) {
        let difference = relative_difference(actual, reference);
        eprintln!("{name}: relative RMS difference {difference:.2e}");
        largest = largest.max(difference);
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
        "{} {dtype:?}, F32 products {precision:?}: largest difference {largest:.2e} (bound {bound:.0e}); {decided} of {} tokens decided and equal",
        model.config().model_type(),
        2 * NEW_TOKENS,
    );
    eprintln!(
        "generation: {:.1} ms per step without hooks, {:.1} ms with; recomputing the text costs {:.1} ms per step",
        plain_time.as_secs_f64() * 1e3 / NEW_TOKENS as f64,
        hooked_time.as_secs_f64() * 1e3 / NEW_TOKENS as f64,
        stateless_time.as_secs_f64() * 1e3,
    );
    assert!(largest <= bound, "{largest:e} exceeds {bound:e}");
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

/// Reads every capture to the host under a readable name.
fn read<B: Backend>(hooks: &Hooks<'_, B>, captures: &[Captures]) -> Vec<(String, Vec<f32>)> {
    captures
        .iter()
        .flat_map(|layer| {
            let index = layer.layer;
            [
                (
                    format!("layer {index} residual"),
                    host(hooks.get(&layer.residual).unwrap()),
                ),
                (
                    format!("layer {index} value"),
                    host(hooks.get(&layer.value).unwrap()),
                ),
                (
                    format!("layer {index} pattern"),
                    host(hooks.get(&layer.pattern).unwrap()),
                ),
            ]
        })
        .collect()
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
