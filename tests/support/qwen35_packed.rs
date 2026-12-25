//! Converts the Qwen3.5-0.8B checkpoint to a packed Q8 or Q4 Burnpack for a test run.
//!
//! Shared by `tests/qwen35_cuda.rs` (correctness) and `tests/cuda_benchmarks.rs`
//! (speed), so both execute the same weights: symmetric codes in groups of
//! [`WeightQuantizationConfig::default`]. The conversion runs on the host and
//! writes one create-only file with the packed matrices alone; the loader reads
//! the other tensors from the checkpoint.

use std::path::Path;

use transformers::{
    checkpoint::{
        CheckpointManifest, DTypePolicy, LoadOptions, TensorDType,
        quantization::{
            CheckpointQuantizationOutcome, QuantizedCheckpointOptions, SymmetricQuantization,
            WeightQuantizationConfig, quantize_local_checkpoint_to_burnpack,
        },
    },
    models::{
        config::ModelConfig,
        qwen3_5::{Qwen3_5CheckpointOptions, Qwen3_5TextConfig},
    },
};

/// Packs the base language model below `root` into `destination`, strictly and in source order.
///
/// `root` must hold a `qwen3_5_text` checkpoint (`config.json` and its
/// SafeTensors files); any other architecture fails the strict load plan.
/// `dtype` is the one that the unpacked tensors will be loaded in. It belongs to
/// the load plan, whose digest the file records, so a file made for one dtype
/// does not load with another.
pub(crate) fn convert(
    root: &Path,
    scheme: SymmetricQuantization,
    dtype: TensorDType,
    destination: &Path,
) -> CheckpointQuantizationOutcome {
    let json = std::fs::read_to_string(root.join("config.json")).expect("config.json is readable");
    let config = Qwen3_5TextConfig::from_json_str(&json).expect("a Qwen3.5 text configuration");
    let options = LoadOptions {
        dtype_policy: DTypePolicy::Cast(dtype),
        ..LoadOptions::default()
    };
    let manifest = CheckpointManifest::discover(root, &options).expect("SafeTensors headers");
    let plan = config
        .checkpoint_contract(Qwen3_5CheckpointOptions::default())
        .expect("checkpoint contract")
        .build_load_plan(&manifest, &options)
        .expect("every language tensor maps strictly");
    quantize_local_checkpoint_to_burnpack(
        &manifest,
        &plan,
        destination,
        QuantizedCheckpointOptions {
            weights: WeightQuantizationConfig {
                scheme,
                ..WeightQuantizationConfig::default()
            },
            ..QuantizedCheckpointOptions::default()
        },
    )
    .expect("the checkpoint converts")
}
