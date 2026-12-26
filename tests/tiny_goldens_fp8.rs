//! Checkpoints whose matrices are stored in FP8, against Transformers 5.2 on the decoded weights.
//!
//! Each fixture under `tests/fixtures/tiny_goldens/<case>` holds a tiny model with random
//! weights in the files that a publisher of FP8 weights would write.
//! `scripts/generate_tiny_goldens.py` encodes the matrices with PyTorch's `float8_e4m3fn`,
//! decodes them again, and gives the decoded weights to Transformers 5.2.0 in F32. Its
//! outputs are recorded as for the other tiny goldens (`tests/support/tiny_goldens.rs`).
//! With them are its logits for the same weights after PyTorch rounded them to BF16 and to
//! F16 and, for `qwen3-moe-fp8`, after the script packed them to 8 and to 4 bits.
//!
//! | Case | Block | Scales | Other weights | Files | Total in the index |
//! | --- | --- | --- | --- | --- | --- |
//! | `deepseek-v3-fp8` | 16 × 16 | F32 | BF16; correction biases F32 | 2 | 2 bytes for each element |
//! | `qwen3-fp8` | whole matrix | BF16 | BF16 | 1 | |
//! | `qwen3-moe-fp8` | 12 × 10 | F32 | F32 | 2 | stored bytes |
//!
//! The blocks are smaller than the published 128 × 128, because the matrices are too: they are
//! cut off at both edges of most of them. In the sharded cases one matrix and its scales lie in
//! different files. The first case also has a draft layer that no causal model reads.
//!
//! The tests load every case through the strict automatic loader and compare
//!
//! 1. in F32, everything that the other suites compare with Transformers;
//! 2. the report with the numbers of matrices and elements that the generator counted;
//! 3. in BF16, which the automatic policy selects, and in F16, the weights: the model gets
//!    them back in F32, which changes no value, and must give the logits for rounded weights;
//! 4. the logits of `qwen3-moe-fp8` after its matrices are packed to 8 and to 4 bits.
//!
//! # Tolerance
//!
//! The loader must deliver the reference's weights bit for bit, rounded and packed ones, too,
//! and both sides compute in F32. So the F32 tolerance of `tests/support/tiny_goldens.rs`
//! applies everywhere. Rounding to F16 moves some logits of every case by `5e-4` or more,
//! rounding to BF16 by `6e-3`, and packing by `8e-2`.
//!
//! # Accelerators
//!
//! These checks run on Flex. Ignored tests load the cases on Metal (`--features metal`, macOS)
//! and CUDA (`--features cuda`):
//!
//! ```text
//! cargo test --locked --features metal --test tiny_goldens_fp8 -- --ignored --nocapture --test-threads 1
//! cargo test --locked --features cuda --test tiny_goldens_fp8 -- --ignored --nocapture --test-threads 1
//! ```
//!
//! The matrices are decoded on the host, so the parameters must have the bits that Flex gets:
//! in F32, in F16, and on CUDA in BF16, which the automatic policy selects. Burn 0.21 stores no
//! BF16 on Metal, and the loader must say so. In F32 the models are held to the bound of
//! `tests/support/tiny_goldens.rs` for the device. The largest deviations are `7.5e-7` for
//! logits and `1.4e-6` for hidden states on an Apple M3 Max, and `2.2e-3` and `5.0e-3` on an
//! NVIDIA RTX 3090, which rounds the inputs of F32 matrix products to TF32. Models in F16 and
//! BF16 compute in that dtype, too, and are held to `HALF_PRECISION`.

#![cfg(feature = "flex")]

#[path = "support/backend_numerics.rs"]
mod backend_numerics;
#[path = "support/base64.rs"]
mod base64;
#[path = "support/tiny_goldens.rs"]
mod tiny_goldens;

use std::{collections::BTreeMap, fs, path::Path};

use backend_numerics::host;
use burn::{
    backend::Flex,
    module::{Module, ModuleMapper, ModuleVisitor, Param},
    tensor::{DType, Tensor, backend::Backend},
};
use serde_json::Value;
use tiny_goldens::{
    F32_TOLERANCE, Golden, all_logits, check_all_logits, check_cached, check_greedy,
    check_stateless, fixture, load_options,
};
use transformers::{
    AutoCausalLm, AutoLoadOptions, LoadedModel,
    checkpoint::{
        CheckpointManifest, DTypePolicy, LoadOptions, TensorDType,
        quantization::{
            QuantizationGroupSize, QuantizedCheckpointOptions, SymmetricQuantization,
            UnalignedMatrixPolicy, WeightQuantizationConfig, quantize_local_checkpoint_to_burnpack,
        },
    },
    models::{AutoCausalConfigRef, qwen3_moe::Qwen3MoeCheckpointOptions},
};

/// Deterministic F32 CPU backend.
type B = Flex<f32, i32>;

/// Every fixture in FP8.
const CASES: [&str; 3] = ["deepseek-v3-fp8", "qwen3-fp8", "qwen3-moe-fp8"];

/// Loads the checkpoint in `root` onto a device, without a tokenizer.
fn load_on<A: Backend>(
    root: &Path,
    dtype_policy: DTypePolicy,
    device: &A::Device,
) -> Result<LoadedModel<AutoCausalLm<A>>, transformers::Error> {
    let options = AutoLoadOptions {
        checkpoint: weights(dtype_policy),
        ..load_options()
    };
    AutoCausalLm::load_local(root, &options, device)
}

/// Loads the checkpoint in `root` on Flex.
fn load(root: &Path, dtype_policy: DTypePolicy) -> LoadedModel<AutoCausalLm<B>> {
    load_on(root, dtype_policy, &Default::default())
        .unwrap_or_else(|error| panic!("{}: {error}", root.display()))
}

/// Options for reading weights in the dtype that `dtype_policy` selects.
fn weights(dtype_policy: DTypePolicy) -> LoadOptions {
    LoadOptions {
        dtype_policy,
        ..LoadOptions::default()
    }
}

/// Loads a case with F32 weights, in which its reference was computed.
fn load_f32(case: &str) -> AutoCausalLm<B> {
    load(&fixture(case), DTypePolicy::Cast(TensorDType::F32)).into_model()
}

/// Every logit of a case's input, on the host.
fn logits<A: Backend>(model: &AutoCausalLm<A>, golden: &Golden, device: &A::Device) -> Vec<f32> {
    let output = model.forward(golden.input(device), &all_logits());
    host(output.unwrap().logits)
}

/// Stateless logits and hidden states match the reference at every valid position.
#[test]
fn stateless_logits_and_hidden_states_match_transformers() {
    for case in CASES {
        let golden = Golden::case(case);
        let model = load_f32(case);
        check_stateless(&model, &golden, F32_TOLERANCE, &Default::default(), case);
        let model_type = match model.config() {
            AutoCausalConfigRef::DeepseekV2(config) => &config.model_type,
            AutoCausalConfigRef::Llama(config) => &config.model_type,
            AutoCausalConfigRef::Qwen3Moe(config) => &config.model_type,
            other => panic!("{case}: loaded as {other:?}"),
        };
        assert_eq!(*model_type, golden.model_type);
    }
}

/// Batched ragged prefill and decode reproduce the stateless and reference logits.
#[test]
fn batched_cached_decode_matches_stateless_and_reference_logits() {
    for case in CASES {
        let (golden, model) = (Golden::case(case), load_f32(case));
        check_cached(
            &model,
            &golden,
            16,
            F32_TOLERANCE,
            &Default::default(),
            case,
        );
    }
}

/// The cached greedy continuation matches the reference at every decisive step.
#[test]
fn cached_greedy_continuation_matches_transformers() {
    for case in CASES {
        let (golden, model) = (Golden::case(case), load_f32(case));
        check_greedy(&model, &golden, F32_TOLERANCE, &Default::default(), case);
    }
}

/// Reads a JSON file of a case.
fn json(case: &str, file: &str) -> Value {
    serde_json::from_slice(&fs::read(fixture(case).join(file)).unwrap()).unwrap()
}

/// The golden of a case with the logits that Transformers gives after a conversion of the weights.
fn converted(case: &str, conversion: &str) -> Golden {
    let logits = &json(case, "golden.json")["converted_logits"][conversion];
    let bytes = base64::decode(logits.as_str().unwrap());
    let (logits, rest) = bytes.as_chunks();
    assert!(rest.is_empty());
    let golden = Golden::case(case);
    assert_eq!(logits.len(), golden.logits.len());
    Golden {
        logits: logits.iter().copied().map(f32::from_le_bytes).collect(),
        ..golden
    }
}

/// The report counts the decoded matrices of the model, and names every converted weight.
#[test]
fn reports_sum_up_the_decoded_matrices() {
    for case in CASES {
        let loaded = load(&fixture(case), DTypePolicy::Auto);
        let report = loaded.load_report();
        assert!(report.is_strictly_valid());
        assert!(report.unexpected.is_empty() && report.missing.is_empty());
        let record = report.fp8.unwrap();
        let expected = &json(case, "golden.json")["fp8"];
        assert_eq!(expected["matrices"], record.matrices, "{case}");
        assert_eq!(expected["elements"], record.elements, "{case}");
        let config = json(case, "config.json");
        let block = &config["quantization_config"]["weight_block_size"];
        assert_eq!(*block, serde_json::to_value(record.block_size).unwrap());

        // Only where all the other weights are in F32 does the policy convert them.
        let converted = report.dtype_converted.len();
        let others = report.applied.len() - record.matrices as usize;
        let expected = if case == "qwen3-moe-fp8" { others } else { 0 };
        assert_eq!(converted, expected, "{case}");
        // A draft layer is passed over with its scales.
        let ignored = &report.allowlisted_ignored;
        assert_eq!(ignored.is_empty(), case != "deepseek-v3-fp8", "{ignored:?}");
        assert!(
            ignored
                .iter()
                .all(|name| name.starts_with("model.layers.4."))
        );
    }
}

/// Whether the model reads the parameter at `path` in F32 whatever its other weights are.
fn stays_in_f32(path: &[String]) -> bool {
    path.last().is_some_and(|name| name == "correction_bias")
}

/// Gives a model its parameters in F32, which holds every BF16 and F16 value.
struct Widen;

impl ModuleMapper<B> for Widen {
    /// Widens one parameter.
    fn map_float<const D: usize>(&mut self, parameter: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        parameter.map(|values| values.cast(DType::F32))
    }
}

/// Counts the parameters of a model by dtype.
#[derive(Default)]
struct Dtypes {
    /// Modules from the root to the current parameter.
    path: Vec<String>,
    /// Number of parameters by dtype, apart from those that stay in F32.
    counts: BTreeMap<String, usize>,
}

impl ModuleVisitor<B> for Dtypes {
    /// Enters a module.
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.push(name.into());
    }

    /// Leaves a module.
    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.pop();
    }

    /// Counts one parameter.
    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<B, D>>) {
        let dtype = parameter.val().dtype();
        if stays_in_f32(&self.path) {
            assert_eq!(dtype, DType::F32);
        } else {
            *self.counts.entry(format!("{dtype:?}")).or_default() += 1;
        }
    }
}

/// Weights loaded in BF16 or F16 are those that PyTorch rounds, and the model runs with them.
///
/// The automatic policy gives BF16 also if every other weight of the checkpoint is in F32.
#[test]
fn rounded_weights_match_transformers() {
    for case in CASES {
        for (dtype_policy, dtype, conversion) in [
            (DTypePolicy::Auto, DType::BF16, "bfloat16"),
            (
                DTypePolicy::Cast(TensorDType::BF16),
                DType::BF16,
                "bfloat16",
            ),
            (DTypePolicy::Cast(TensorDType::F16), DType::F16, "float16"),
        ] {
            let golden = converted(case, conversion);
            let model = load(&fixture(case), dtype_policy).into_model();
            let mut dtypes = Dtypes::default();
            model.visit(&mut dtypes);
            let dtypes: Vec<_> = dtypes.counts.into_keys().collect();
            assert_eq!(dtypes, [format!("{dtype:?}")], "{case}");
            let device = Default::default();
            let computed = logits(&model, &golden, &device);
            assert!(computed.iter().all(|logit| logit.is_finite()), "{case}");

            let widened = logits(&model.map(&mut Widen), &golden, &device);
            let context = format!("{case} in {dtype:?}");
            let gap = check_all_logits(&golden, &widened, F32_TOLERANCE, &context);
            eprintln!("{context}: largest logit gap {:.2e}", gap.deviation);
        }
    }
}

/// An FP8 checkpoint is packed to 8 and 4 bits, and the packed weights give the right logits.
#[test]
fn packed_weights_of_an_fp8_checkpoint_match_transformers() {
    let case = "qwen3-moe-fp8";
    let root = tempfile::tempdir().unwrap();
    for file in fs::read_dir(fixture(case)).unwrap() {
        let file = file.unwrap();
        fs::copy(file.path(), root.path().join(file.file_name())).unwrap();
    }
    let options = weights(DTypePolicy::Cast(TensorDType::F32));
    let model = load_f32(case);
    let AutoCausalConfigRef::Qwen3Moe(config) = model.config() else {
        panic!("not registered as Qwen3-MoE");
    };
    let contract = config
        .checkpoint_contract(Qwen3MoeCheckpointOptions::default())
        .unwrap();
    let manifest = CheckpointManifest::discover(root.path(), &options).unwrap();
    let plan = contract.build_load_plan(&manifest, &options).unwrap();

    for (scheme, conversion) in [
        (SymmetricQuantization::Q8, "q8"),
        (SymmetricQuantization::Q4, "q4"),
    ] {
        let file = format!("{conversion}.bpk");
        let packing = QuantizedCheckpointOptions {
            weights: WeightQuantizationConfig {
                scheme,
                group_size: QuantizationGroupSize::new(32).unwrap(),
            },
            // The down projections are 20 weights wide and stay in F32.
            unaligned: UnalignedMatrixPolicy::Exclude,
            ..QuantizedCheckpointOptions::default()
        };
        let path = root.path().join(&file);
        let packed = quantize_local_checkpoint_to_burnpack(&manifest, &plan, path, packing);
        // Four layers with four projections and two matrices for each of six experts, and the head.
        assert_eq!(packed.unwrap().report.quantized.len(), 4 * (4 + 2 * 6) + 1);

        let load = |policy| {
            let options = AutoLoadOptions {
                checkpoint: weights(policy),
                quantized_burnpack: Some(file.clone().into()),
                ..load_options()
            };
            AutoCausalLm::<B>::load_local(root.path(), &options, &Default::default())
        };
        // The packed file belongs to a plan with F32 weights.
        let refused = load(DTypePolicy::Auto).err().unwrap().to_string();
        assert!(refused.contains("load-plan SHA-256 mismatch"), "{refused}");
        let loaded = load(DTypePolicy::Cast(TensorDType::F32)).unwrap();
        // Only the down projections were still decoded from FP8.
        let execution = loaded.execution_stats().unwrap();
        assert_eq!(
            execution.source_reads,
            2 * 4 * 6 + (loaded.load_report().applied.len() as u64 - 65 - 24)
        );
        let golden = converted(case, conversion);
        let packed = logits(loaded.model(), &golden, &Default::default());
        let context = format!("{case} packed as {scheme:?}");
        let gap = check_all_logits(&golden, &packed, F32_TOLERANCE, &context);
        eprintln!("{context}: largest logit gap {:.2e}", gap.deviation);
    }
}

#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
mod accelerator {
    //! The checks of every case that the modules for Metal and CUDA run.

    use burn::{
        module::{Module, ModuleVisitor, Param},
        tensor::{Tensor, TensorData, backend::Backend},
    };
    use transformers::{
        AutoCausalLm,
        checkpoint::{DTypePolicy, TensorDType},
    };

    use super::{
        CASES,
        backend_numerics::Bound,
        converted, load, load_on, logits,
        tiny_goldens::{
            Golden, check_all_logits, check_cached, check_greedy, check_stateless, fixture,
            golden_bound,
        },
    };

    /// How far arithmetic in F16 or BF16 may move a logit away from that in F32: `0.2`.
    ///
    /// Rounding moves the logits by up to `3.1e-3` in F16 and about `2e-2` in BF16, except where
    /// it makes a router choose another expert. For one token of `qwen3-moe-fp8`, the scores of
    /// the second and the third best expert are 1% apart. BF16 swaps them, which moves the
    /// logits of this token by `0.11`. In Transformers it swaps two experts of another token,
    /// with an effect of `0.072`. The largest logit of each token is `0.79` or more, so a model
    /// that misreads its weights does not pass.
    const HALF_PRECISION: Bound = Bound {
        absolute: 0.2,
        relative: 0.0,
    };

    /// Reads the parameters of a model in the order of its modules.
    #[derive(Default)]
    struct Parameters(
        /// The values so far, with their dtypes and bits.
        Vec<TensorData>,
    );

    impl<A: Backend> ModuleVisitor<A> for Parameters {
        /// Reads one parameter.
        fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<A, D>>) {
            self.0.push(parameter.val().into_data());
        }
    }

    /// Reads the parameters of a model.
    fn parameters<A: Backend>(model: &AutoCausalLm<A>) -> Vec<TensorData> {
        let mut parameters = Parameters::default();
        model.visit(&mut parameters);
        parameters.0
    }

    /// Loads a case onto a device, and asserts that its parameters are those that Flex gets.
    fn load_like_flex<A: Backend>(
        case: &str,
        dtype_policy: DTypePolicy,
        device: &A::Device,
    ) -> AutoCausalLm<A> {
        let root = fixture(case);
        let model = load_on::<A>(&root, dtype_policy, device)
            .unwrap_or_else(|error| panic!("{case} with {dtype_policy:?}: {error}"))
            .into_model();
        let expected = parameters(load(&root, dtype_policy).model());
        assert!(
            parameters(&model) == expected,
            "{case} with {dtype_policy:?}: the device has other parameters than Flex"
        );
        model
    }

    /// Checks every case with F32 weights and with those of `conversions`.
    ///
    /// A conversion is a dtype policy with the name of its reference in `golden.json`.
    pub(crate) fn check_cases<A: Backend>(device: &A::Device, conversions: &[(DTypePolicy, &str)]) {
        let bound = golden_bound::<A>(device);
        for case in CASES {
            let golden = Golden::case(case);
            let model = load_like_flex(case, DTypePolicy::Cast(TensorDType::F32), device);
            check_stateless::<A>(&model, &golden, bound, device, case);
            check_cached(&model, &golden, 16, bound, device, case);
            check_greedy(&model, &golden, bound, device, case);

            for &(dtype_policy, conversion) in conversions {
                let golden = converted(case, conversion);
                let model = load_like_flex::<A>(case, dtype_policy, device);
                let computed = logits(&model, &golden, device);
                let context = format!("{case} in {conversion}");
                let gap = check_all_logits(&golden, &computed, HALF_PRECISION, &context);
                eprintln!("{context}: largest logit gap {:.2e}", gap.deviation);
            }
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal {
    //! The cases on Metal, where Burn 0.21 stores no BF16.

    use burn::backend::Metal;
    use transformers::checkpoint::{DTypePolicy, TensorDType};

    use super::{CASES, accelerator::check_cases, load_on, tiny_goldens::fixture};

    /// Metal in F32 and F16: the parameters of Flex, and the results of Transformers.
    #[test]
    #[ignore = "requires a Metal device"]
    fn metal_fp8_checkpoints_match_flex_and_transformers() {
        let half = (DTypePolicy::Cast(TensorDType::F16), "float16");
        check_cases::<Metal>(&Default::default(), &[half]);
    }

    /// Metal: the automatic policy selects BF16, and the error says that it cannot be stored.
    #[test]
    #[ignore = "requires a Metal device"]
    fn metal_refuses_the_dtype_of_the_automatic_policy() {
        for case in CASES {
            let loaded = load_on::<Metal>(&fixture(case), DTypePolicy::Auto, &Default::default());
            let error = loaded.err().unwrap().to_string();
            assert!(
                error.contains("backend cannot store checkpoint dtype BF16"),
                "{case}: {error}"
            );
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    //! The cases on CUDA.

    use burn::{backend::Cuda, tensor::DType};
    use transformers::checkpoint::{DTypePolicy, TensorDType};

    use super::{accelerator::check_cases, backend_numerics::MatmulPrecision};

    /// CUDA in F32, F16, and BF16: the parameters of Flex, and the results of Transformers.
    ///
    /// The automatic policy selects BF16. A GPU that cannot multiply BF16 matrices leaves it out.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_fp8_checkpoints_match_flex_and_transformers() {
        let device = Default::default();
        let mut conversions = vec![(DTypePolicy::Cast(TensorDType::F16), "float16")];
        let products = MatmulPrecision::probe::<Cuda>(&device).cuda_half_products();
        if products.contains(&DType::BF16) {
            conversions.push((DTypePolicy::Auto, "bfloat16"));
        }
        check_cases::<Cuda>(&device, &conversions);
    }
}
