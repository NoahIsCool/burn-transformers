//! Opt-in checks of GGUF files against the checkpoints that they were made from.
//!
//! Ordinary runs skip these tests because they need local model files:
//!
//! | variable | meaning |
//! | --- | --- |
//! | `TRANSFORMERS_GGUF_ORIGINAL_DIR` | folder of the original F32 SafeTensors checkpoint |
//! | `TRANSFORMERS_GGUF_F32` | the same model, converted with `--outtype f32` |
//! | `TRANSFORMERS_GGUF_F16` | the same model, converted with `--outtype f16` |
//! | `TRANSFORMERS_GGUF_QUANTIZED` | any quantized file |
//! | `TRANSFORMERS_GGUF_LLAMA_CPP_LOGITS` | what `scripts/llama_cpp_logits.cpp` wrote for the quantized file |
//! | `TRANSFORMERS_GGUF_TIMED` | any file; only the time to load it is measured |

use std::{fs, path::PathBuf, time::Instant};

use burn::{
    backend::Flex,
    tensor::{DType, Int, Tensor, TensorData},
};
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalLmInput, ForwardOptions, LoadedModel, LogitsSelection,
    checkpoint::{DTypePolicy, LoadOptions, TensorDType},
};

/// CPU backend, whose results are deterministic.
type Cpu = Flex<f32, i32>;

/// Arbitrary tokens in the vocabulary of every model.
const TOKENS: [i32; 12] = [1, 504, 2365, 6354, 1610, 314, 260, 905, 17, 30, 2, 99];

/// Largest difference from the logits of llama.cpp.
///
/// This is the bound that `RELEASE_GATES.md` sets for real checkpoints in F32
/// on the CPU. The reference decodes the blocks exactly and computes in F32.
const LLAMA_CPP_TOLERANCE: f32 = 1e-3;

/// Returns the path that a variable holds.
fn path(variable: &str) -> PathBuf {
    std::env::var_os(variable)
        .unwrap_or_else(|| panic!("set {variable}"))
        .into()
}

/// Loads a model whose weights get the dtype that `policy` says.
fn load(variable: &str, policy: DTypePolicy) -> LoadedModel<AutoCausalLm<Cpu>> {
    let options = AutoLoadOptions {
        checkpoint: LoadOptions {
            dtype_policy: policy,
            ..LoadOptions::default()
        },
        ..AutoLoadOptions::default()
    };
    AutoCausalLm::load_local(path(variable), &options, &Default::default()).expect("strict load")
}

/// Returns the logits after every token.
fn logits(loaded: &LoadedModel<AutoCausalLm<Cpu>>, tokens: &[i32]) -> TensorData {
    let input = CausalLmInput {
        token_ids: Tensor::<Cpu, 2, Int>::from_data(
            TensorData::new(tokens.to_vec(), [1, tokens.len()]),
            &Default::default(),
        ),
        token_mask: None,
        position_ids: None,
    };
    let options = ForwardOptions {
        logits: LogitsSelection::All,
        ..ForwardOptions::default()
    };
    loaded
        .model()
        .forward(input, &options)
        .expect("forward pass")
        .logits
        .cast(DType::F32)
        .into_data()
}

/// An F32 file holds the original weights, so every logit is bitwise equal.
#[test]
#[ignore = "requires TRANSFORMERS_GGUF_ORIGINAL_DIR and TRANSFORMERS_GGUF_F32"]
fn f32_files_reproduce_the_original_logits_exactly() {
    let original = load("TRANSFORMERS_GGUF_ORIGINAL_DIR", DTypePolicy::Auto);
    let imported = load("TRANSFORMERS_GGUF_F32", DTypePolicy::Auto);
    let record = imported.load_report().gguf.as_ref().expect("GGUF record");
    println!("{record:?}");
    assert_eq!(record.weight_dtype, TensorDType::F32);
    assert_eq!(logits(&imported, &TOKENS), logits(&original, &TOKENS));
}

/// An F16 file holds the original weights rounded to F16.
#[test]
#[ignore = "requires TRANSFORMERS_GGUF_ORIGINAL_DIR and TRANSFORMERS_GGUF_F16"]
fn f16_files_equal_the_original_in_half_precision() {
    let half = DTypePolicy::Cast(TensorDType::F16);
    let original = load("TRANSFORMERS_GGUF_ORIGINAL_DIR", half);
    let imported = load("TRANSFORMERS_GGUF_F16", DTypePolicy::Auto);
    let record = imported.load_report().gguf.as_ref().expect("GGUF record");
    println!("{record:?}");
    assert_eq!(record.weight_dtype, TensorDType::F16);
    assert_eq!(logits(&imported, &TOKENS), logits(&original, &TOKENS));
}

/// Reads the tokens and the logits of a reference file.
fn reference(content: &[u8]) -> (Vec<i32>, Vec<f32>) {
    let mut words = content.as_chunks::<4>().0.iter().copied();
    let count = u32::from_le_bytes(words.next().expect("number of tokens"));
    let tokens = words
        .by_ref()
        .take(count as usize)
        .map(i32::from_le_bytes)
        .collect();
    (tokens, words.map(f32::from_le_bytes).collect())
}

/// A quantized file gives the logits that llama.cpp computes from it.
#[test]
#[ignore = "requires TRANSFORMERS_GGUF_QUANTIZED and TRANSFORMERS_GGUF_LLAMA_CPP_LOGITS"]
fn quantized_files_reproduce_the_logits_of_llama_cpp() {
    let content = fs::read(path("TRANSFORMERS_GGUF_LLAMA_CPP_LOGITS")).expect("reference");
    let (tokens, expected) = reference(&content);
    let imported = load(
        "TRANSFORMERS_GGUF_QUANTIZED",
        DTypePolicy::Cast(TensorDType::F32),
    );
    let record = imported.load_report().gguf.as_ref().expect("GGUF record");
    println!("{record:?}");
    let found: Vec<f32> = logits(&imported, &tokens).to_vec().expect("F32 logits");
    assert_eq!(found.len(), expected.len());
    assert!(found.iter().all(|logit| logit.is_finite()));
    let differences = found.iter().zip(&expected).map(|(a, b)| (a - b).abs());
    let largest = differences.fold(0.0, f32::max);
    println!("{} tokens, largest difference {largest:e}", tokens.len());
    assert!(largest <= LLAMA_CPP_TOLERANCE, "{largest:e}");
}

/// Prints how long it takes to load a file in F32 and in F16.
///
/// Only a release build gives meaningful numbers. The first of several runs
/// also measures the disk, the others find the file in memory.
#[test]
#[ignore = "requires TRANSFORMERS_GGUF_TIMED"]
fn loading_times_are_reported() {
    for dtype in [TensorDType::F32, TensorDType::F16] {
        let start = Instant::now();
        let loaded = load("TRANSFORMERS_GGUF_TIMED", DTypePolicy::Cast(dtype));
        let seconds = start.elapsed().as_secs_f64();
        let record = loaded.load_report().gguf.as_ref().expect("GGUF record");
        let bytes: u64 = record.storage.iter().map(|storage| storage.bytes).sum();
        println!(
            "{dtype:?}: {bytes} bytes in {seconds:.2} s, {:.2} GB/s",
            bytes as f64 / seconds / 1e9
        );
    }
}
