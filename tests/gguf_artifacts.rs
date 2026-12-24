//! Opt-in checks of GGUF files against the checkpoints that they were made from.
//!
//! Ordinary runs skip these tests because they need local model files:
//!
//! | variable | meaning |
//! | --- | --- |
//! | `TRANSFORMERS_GGUF_ORIGINAL_DIR` | folder of the original F32 SafeTensors checkpoint |
//! | `TRANSFORMERS_GGUF_F32` | the same model, converted with `--outtype f32` |
//! | `TRANSFORMERS_GGUF_F16` | the same model, converted with `--outtype f16` |

use std::path::PathBuf;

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
fn logits(loaded: &LoadedModel<AutoCausalLm<Cpu>>) -> TensorData {
    let input = CausalLmInput {
        token_ids: Tensor::<Cpu, 2, Int>::from_data(
            TensorData::new(TOKENS.to_vec(), [1, TOKENS.len()]),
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
    assert_eq!(logits(&imported), logits(&original));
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
    assert_eq!(logits(&imported), logits(&original));
}
