//! Opt-in prompt and decode speed of one local checkpoint on CUDA, and a decode loop to profile.
//!
//! [`generation_speed_on_cuda`] follows `BENCHMARKS.md`: three unmeasured
//! warm-ups and ten measured repetitions of a 512-token prompt and 128 cached
//! steps, each on a fresh decode state, with a finished device at both ends of
//! every timed phase. The phases are chosen so that llama.cpp's `llama-bench`
//! measures the same work on the same GPU:
//!
//! | Phase | Work | `llama-bench` counterpart |
//! | --- | --- | --- |
//! | `prefill` | one `prefill` of the prompt with logits of its last position, the greedy token read back | `-p 512 -n 0` |
//! | `decode_sync` | 128 `decode` steps, each step's greedy token read back before the next | `-p 0 -n 128 -d 512` |
//! | `decode_free` | the same steps with a forced token and one final read back | none |
//! | `generate` | `generate_causal`, the public greedy loop, prompt included | none |
//!
//! `decode_free` lets the host queue launches ahead of the GPU. Its distance
//! from `decode_sync` is therefore the cost of waiting for a token in each
//! step. The result is one line, `BENCH` and a JSON object, with every sample.
//!
//! [`decode_loop_for_a_profiler`] runs the `decode_sync` loop once more between
//! two idle gaps of [`GAP`], so that a timeline recorded by `nsys` can be cut
//! to the decode steps without markers in the program
//! (`scripts/cuda/decode_profile.py` does that).
//!
//! Environment: `TRANSFORMERS_BENCHMARK_DIR` names the checkpoint folder and
//! `TRANSFORMERS_BENCHMARK_DTYPE` one of `f32`, `bf16`, `f16`, `q8`, `q4`. The
//! packed choices convert the checkpoint into a temporary folder first and
//! keep unpacked tensors in F16; they need a Qwen3.5 text checkpoint, the
//! smallest family whose packed loading is certified.
//!
//! ```text
//! cargo test --release --features cuda --test cuda_benchmarks \
//!   generation_speed_on_cuda -- --ignored --exact --nocapture --test-threads 1
//! ```

#![cfg(feature = "cuda")]

use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

use burn::{
    backend::Cuda,
    tensor::{
        Int, Tensor, TensorData,
        backend::{Backend, BackendTypes},
    },
};
use serde_json::json;
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalGenerationRequest, CausalLmInput, DecodeInput,
    ForwardOptions, GenerationConfig, SamplingStrategy,
    cache::CacheConfig,
    checkpoint::{DTypePolicy, LoadOptions, TensorDType, quantization::SymmetricQuantization},
    generate_causal,
};

#[expect(
    dead_code,
    reason = "the supervised memory phases serve the Metal benchmarks only"
)]
#[path = "support/benchmark_metrics.rs"]
mod benchmark_metrics;
#[path = "support/qwen35_packed.rs"]
mod qwen35_packed;

use benchmark_metrics::{DECODE_STEPS, MEASURED_REPETITIONS, WARMUP_REPETITIONS, summarize};

/// Device type of Burn's CUDA backend.
type Device = <Cuda as BackendTypes>::Device;

/// Valid prompt tokens of every phase.
const PROMPT: usize = 512;

/// Idle time before and after the profiled decode loop, longer than any pause inside it.
const GAP: Duration = Duration::from_millis(1500);

/// A loaded checkpoint and what the report says about it.
struct Subject {
    /// The model under test.
    model: AutoCausalLm<Cuda>,
    /// Its device.
    device: Device,
    /// Folder name of the checkpoint.
    name: String,
    /// The requested parameter dtype or packing.
    dtype: String,
    /// Seconds from the load call to a finished device.
    load_seconds: f64,
}

impl Subject {
    /// Loads the checkpoint that the environment names; packs it first for `q8` and `q4`.
    fn from_environment() -> Self {
        let root = PathBuf::from(
            std::env::var_os("TRANSFORMERS_BENCHMARK_DIR").expect("set TRANSFORMERS_BENCHMARK_DIR"),
        );
        let dtype = std::env::var("TRANSFORMERS_BENCHMARK_DTYPE")
            .expect("set TRANSFORMERS_BENCHMARK_DTYPE");
        let (cast, packing) = match dtype.as_str() {
            "f32" => (TensorDType::F32, None),
            "bf16" => (TensorDType::BF16, None),
            "f16" => (TensorDType::F16, None),
            "q8" => (TensorDType::F16, Some(SymmetricQuantization::Q8)),
            "q4" => (TensorDType::F16, Some(SymmetricQuantization::Q4)),
            other => panic!(
                "TRANSFORMERS_BENCHMARK_DTYPE must be f32, bf16, f16, q8 or q4, not {other:?}"
            ),
        };
        let temporary = tempfile::tempdir().expect("temporary folder");
        let quantized_burnpack = packing.map(|scheme| {
            let path = temporary.path().join("packed.bpk");
            let outcome = qwen35_packed::convert(&root, scheme, cast, &path);
            eprintln!(
                "packed {} matrices into {} bytes",
                outcome.artifact.tensor_count, outcome.artifact.artifact_bytes
            );
            path
        });
        let device = Device::default();
        let start = Instant::now();
        let model = AutoCausalLm::<Cuda>::load_local(
            &root,
            &AutoLoadOptions {
                checkpoint: LoadOptions {
                    dtype_policy: DTypePolicy::Cast(cast),
                    ..LoadOptions::default()
                },
                load_tokenizer: false,
                quantized_burnpack,
                ..AutoLoadOptions::default()
            },
            &device,
        )
        .expect("the checkpoint loads")
        .into_model();
        Cuda::<f32, i32>::sync(&device).expect("the device finishes loading");
        let load_seconds = start.elapsed().as_secs_f64();
        Self {
            model,
            device,
            name: root
                .file_name()
                .map_or_else(String::new, |name| name.to_string_lossy().into_owned()),
            dtype,
            load_seconds,
        }
    }

    /// Waits until the device has finished everything queued so far.
    fn sync(&self) {
        Cuda::<f32, i32>::sync(&self.device).expect("the device synchronizes");
    }

    /// The model's vocabulary size.
    fn vocabulary(&self) -> usize {
        self.model.config().vocabulary_size()
    }

    /// Deterministic, well-spread prompt tokens without padding.
    fn prompt(&self) -> CausalLmInput<Cuda> {
        let vocabulary = self.vocabulary();
        // 7919 is prime, so consecutive positions visit distant vocabulary entries.
        let ids = (0..PROMPT)
            .map(|position| ((position * 7_919 + 13) % vocabulary) as i64)
            .collect::<Vec<_>>();
        CausalLmInput {
            token_ids: Tensor::from_data(TensorData::new(ids, [1, PROMPT]), &self.device),
            token_mask: None,
            position_ids: None,
        }
    }

    /// Cache capacity of one repetition: the prompt and every decoded token.
    fn capacity(&self) -> CacheConfig {
        CacheConfig::new(1, PROMPT + DECODE_STEPS).expect("cache capacity")
    }
}

/// Greedy token of the last position as a `[1, 1]` tensor on the device.
fn greedy(logits: Tensor<Cuda, 3>) -> Tensor<Cuda, 2, Int> {
    logits.argmax(2).squeeze_dim::<2>(2)
}

/// Reads one token back, which waits for the step that computed it.
fn read(token: &Tensor<Cuda, 2, Int>) -> i64 {
    token
        .clone()
        .into_data()
        .iter::<i64>()
        .next()
        .expect("one token")
}

/// Wraps one `[1, 1]` token as the input of a cached step.
fn step(token: Tensor<Cuda, 2, Int>) -> DecodeInput<Cuda> {
    DecodeInput {
        token_ids: token,
        token_mask: None,
        position_ids: None,
    }
}

/// Prints prompt and decode speed as one `BENCH` JSON line.
#[test]
#[ignore = "requires a local checkpoint, a CUDA GPU without other work, and minutes of run time"]
fn generation_speed_on_cuda() {
    let subject = Subject::from_environment();
    let (model, device) = (&subject.model, &subject.device);
    let options = ForwardOptions::default();
    let (mut prefill, mut decode_sync, mut decode_free, mut generate) =
        (vec![], vec![], vec![], vec![]);
    let mut first_prefill = None;
    for repetition in 0..WARMUP_REPETITIONS + MEASURED_REPETITIONS {
        let measured = repetition >= WARMUP_REPETITIONS;
        let record = |samples: &mut Vec<f64>, start: Instant| {
            let seconds = start.elapsed().as_secs_f64();
            if measured {
                samples.push(seconds);
            }
            seconds
        };

        let prompt = subject.prompt();
        let mut state = model
            .new_decode_state(subject.capacity(), 1, device)
            .expect("decode state");
        subject.sync();
        let start = Instant::now();
        let output = model
            .prefill(prompt, &mut state, &options)
            .expect("prefill");
        let mut token = greedy(output.logits);
        read(&token);
        let seconds = record(&mut prefill, start);
        first_prefill.get_or_insert(seconds);

        let start = Instant::now();
        for _ in 0..DECODE_STEPS {
            let output = model
                .decode(step(token), &mut state, &options)
                .expect("cached step");
            token = greedy(output.logits);
            read(&token);
        }
        record(&mut decode_sync, start);

        let mut state = model
            .new_decode_state(subject.capacity(), 1, device)
            .expect("decode state");
        model
            .prefill(subject.prompt(), &mut state, &options)
            .expect("prefill");
        let forced =
            Tensor::<Cuda, 2, Int>::from_data(TensorData::new(vec![7_i64], [1, 1]), device);
        subject.sync();
        let start = Instant::now();
        let mut last = None;
        for _ in 0..DECODE_STEPS {
            let output = model
                .decode(step(forced.clone()), &mut state, &options)
                .expect("cached step");
            last = Some(output.logits);
        }
        read(&greedy(last.expect("at least one step")));
        record(&mut decode_free, start);

        let prompt = subject.prompt();
        subject.sync();
        let start = Instant::now();
        let output = generate_causal(
            model,
            CausalGenerationRequest {
                prompt,
                cache: subject.capacity(),
                generation: GenerationConfig {
                    max_new_tokens: DECODE_STEPS,
                    strategy: SamplingStrategy::Greedy,
                    ..GenerationConfig::default()
                },
                prefill_chunk_size: None,
                vocabulary_size: subject.vocabulary(),
            },
        )
        .expect("generation");
        record(&mut generate, start);
        assert_eq!(output.sequences[0].token_ids.len(), DECODE_STEPS);
    }

    let phases = [
        ("prefill", prefill, PROMPT),
        ("decode_sync", decode_sync, DECODE_STEPS),
        ("decode_free", decode_free, DECODE_STEPS),
        ("generate", generate, DECODE_STEPS),
    ]
    .map(|(phase, samples, tokens)| {
        let distribution =
            summarize(&samples, Some(tokens), MEASURED_REPETITIONS).expect("valid samples");
        eprintln!(
            "{} {} {phase}: {:.1} tokens/s (median {:.3} ms per token, samples {:.1} to {:.1} tokens/s)",
            subject.name,
            subject.dtype,
            tokens as f64 / distribution.median_seconds,
            1e3 * distribution.median_seconds / tokens as f64,
            tokens as f64 / distribution.maximum_seconds,
            tokens as f64 / distribution.minimum_seconds,
        );
        (phase, distribution)
    });
    let report = json!({
        "checkpoint": subject.name,
        "dtype": subject.dtype,
        "prompt_tokens": PROMPT,
        "decode_steps": DECODE_STEPS,
        "warmups": WARMUP_REPETITIONS,
        "repetitions": MEASURED_REPETITIONS,
        "logits": "last position",
        "load_seconds": subject.load_seconds,
        "cold_prefill_seconds": first_prefill,
        "phases": phases
            .into_iter()
            .map(|(phase, distribution)| (phase.to_string(), json!(distribution)))
            .collect::<serde_json::Map<_, _>>(),
    });
    println!("BENCH {report}");
}

/// Runs warmed `decode_sync` steps between two idle gaps for a timeline profiler.
#[test]
#[ignore = "requires a local checkpoint and a CUDA GPU; run it under a profiler"]
fn decode_loop_for_a_profiler() {
    /// Cached steps between the gaps.
    const STEPS: usize = 64;

    let subject = Subject::from_environment();
    let options = ForwardOptions::default();
    let mut state = subject
        .model
        .new_decode_state(subject.capacity(), 1, &subject.device)
        .expect("decode state");
    let output = subject
        .model
        .prefill(subject.prompt(), &mut state, &options)
        .expect("prefill");
    let mut token = greedy(output.logits);
    let mut run = |steps: usize| {
        let start = Instant::now();
        for _ in 0..steps {
            let output = subject
                .model
                .decode(step(token.clone()), &mut state, &options)
                .expect("cached step");
            token = greedy(output.logits);
            read(&token);
        }
        start.elapsed().as_secs_f64()
    };
    run(DECODE_STEPS - STEPS);
    subject.sync();
    std::thread::sleep(GAP);
    let seconds = run(STEPS);
    subject.sync();
    std::thread::sleep(GAP);
    println!(
        "PROFILE {}",
        json!({
            "checkpoint": subject.name,
            "dtype": subject.dtype,
            "decode_steps": STEPS,
            "loop_seconds": seconds,
            "gap_seconds": GAP.as_secs_f64(),
        })
    );
}
