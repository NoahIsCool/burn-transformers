//! Qwen3.5-0.8B on CUDA: the official F16 gates, and packed Q8/Q4 execution.
//!
//! The first two tests are the release gates of `tests/qwen35_release_api.rs`
//! on Burn's CUDA backend: the same bodies, the same authenticated official F16
//! reference, and the same rule (32 equal greedy tokens; full-vocabulary cosine
//! of at least 0.999 with an equal greedy decision). The projections multiply
//! F16 tensors, so the TF32 rounding of newer GPUs' F32 products does not enter
//! them. It enters the products that the model forms in F32: those of the delta
//! rule, and since January 2, 2027 the one of attention with its probabilities.
//!
//! The third test converts the checkpoint to a packed Q8 and a packed Q4
//! Burnpack in a temporary folder and holds each to three things: the model on
//! CUDA with F16 activations agrees with the quantized weights on Flex with F32
//! activations, for the prompt and for every cached step; cached decoding
//! agrees with a stateless pass; and the parameters stay packed. It also prints
//! the distance from the official unquantized logits, which measures the loss
//! of quantization itself and is no gate.
//!
//! All tests need `TRANSFORMERS_QWEN35_DIR` (the pinned checkpoint) and
//! `TRANSFORMERS_QWEN35_REFERENCE_DIR` (the parent of the reference bundle):
//!
//! ```text
//! cargo test --release --features cuda,chat-templates --test qwen35_cuda \
//!   -- --ignored --nocapture --test-threads 1
//! ```

#![cfg(all(unix, feature = "cuda", feature = "flex", feature = "chat-templates"))]

use std::path::{Path, PathBuf};

use burn::{
    backend::{Cuda, Flex},
    tensor::{DType, Int, Tensor, TensorData, backend::Backend},
};
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalLmInput, DecodeInput, ForwardOptions, LoadedModel,
    cache::CacheConfig,
    checkpoint::{
        DTypePolicy, LoadOptions, TensorDType,
        quantization::{QuantizedBurnpackArtifact, SymmetricQuantization},
    },
};

#[path = "support/qwen35_packed.rs"]
mod qwen35_packed;
#[path = "support/qwen35_release.rs"]
mod qwen35_release;
#[path = "support/qwen35_release_reference.rs"]
mod qwen35_release_reference;

use qwen35_release::{cosine, sha256_regular_file, top1};

/// Cached steps compared after the prompt, each fed the official greedy token.
const STEPS: usize = 8;

/// The public chat, tokenization, and generation path reproduces the official 32 tokens.
#[test]
#[ignore = "requires authenticated Qwen3.5-0.8B artifacts and a CUDA GPU"]
fn cuda_public_chat_generation_matches_official_32_tokens() {
    qwen35_release::assert_public_chat_generation::<Cuda>(&Default::default());
}

/// Padded rows agree with independent rows in full, cached, and chunked execution.
#[test]
#[ignore = "requires authenticated Qwen3.5-0.8B artifacts and a CUDA GPU"]
fn cuda_padded_batch_matches_independent_prefill_decode_and_generation() {
    qwen35_release::assert_padded_batch::<Cuda>(&Default::default());
}

/// Loads the checkpoint with every packed tensor of `burnpack`, which was made for `dtype`, and the rest in `dtype`.
fn load_packed<B: Backend>(
    root: &Path,
    burnpack: &Path,
    dtype: TensorDType,
) -> LoadedModel<AutoCausalLm<B>> {
    AutoCausalLm::<B>::load_local(
        root,
        &AutoLoadOptions {
            checkpoint: LoadOptions {
                dtype_policy: DTypePolicy::Cast(dtype),
                ..LoadOptions::default()
            },
            load_tokenizer: false,
            quantized_burnpack: Some(burnpack.to_path_buf()),
            ..AutoLoadOptions::default()
        },
        &B::Device::default(),
    )
    .expect("the packed checkpoint loads")
}

/// Last-position logits of a stateless pass, and of a cached prefill with teacher-forced steps.
///
/// `tokens` holds the prompt followed by the forced continuation. Entry `s` of
/// both results predicts the token after `tokens[..prompt + s]`, so equal
/// entries compare a stateless pass with cached decoding.
fn stateless_and_cached_rows<B: Backend>(
    model: &AutoCausalLm<B>,
    tokens: &[i64],
    prompt: usize,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let device = B::Device::default();
    let ids = |range: &[i64]| {
        Tensor::<B, 2, Int>::from_data(TensorData::new(range.to_vec(), [1, range.len()]), &device)
    };
    let input = |range: &[i64]| CausalLmInput {
        token_ids: ids(range),
        token_mask: None,
        position_ids: None,
    };
    let last = |logits: Tensor<B, 3>| {
        let [_, positions, vocabulary] = logits.dims();
        logits
            .slice([0..1, positions - 1..positions, 0..vocabulary])
            .cast(DType::F32)
            .into_data()
            .to_vec::<f32>()
            .expect("logits cast to F32")
    };
    let options = ForwardOptions::default();
    let steps = tokens.len() - prompt;
    let stateless = (0..=steps)
        .map(|step| {
            last(
                model
                    .forward(input(&tokens[..prompt + step]), &options)
                    .expect("stateless pass")
                    .logits,
            )
        })
        .collect();
    let mut state = model
        .new_decode_state(
            CacheConfig::new(1, tokens.len()).expect("cache capacity"),
            1,
            &device,
        )
        .expect("decode state");
    let mut cached = vec![last(
        model
            .prefill(input(&tokens[..prompt]), &mut state, &options)
            .expect("cached prefill")
            .logits,
    )];
    for &token in &tokens[prompt..] {
        let step = DecodeInput {
            token_ids: ids(&[token]),
            token_mask: None,
            position_ids: None,
        };
        cached.push(last(
            model
                .decode(step, &mut state, &options)
                .expect("cached step")
                .logits,
        ));
    }
    (stateless, cached)
}

/// Smallest cosine between two row sets, requiring the same greedy decision in every row.
fn lowest_cosine(label: &str, actual: &[Vec<f32>], expected: &[Vec<f32>]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let lowest = actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| cosine(actual, expected))
        .fold(f64::INFINITY, f64::min);
    eprintln!(
        "{label}: lowest cosine {lowest:.9} over {} rows",
        actual.len()
    );
    assert!(lowest >= 0.999, "{label}: cosine {lowest} below 0.999");
    for (row, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            top1(actual),
            top1(expected),
            "{label}: greedy decision {row} changed"
        );
    }
    lowest
}

/// Prints how many codes and scales of two packed files of the checkpoint differ, and by how much a weight does.
///
/// The checkpoint stores BF16. Packing for F16 casts the values first, which is
/// exact down to F16's smallest normal number, `2^-14`, and rounds what lies
/// below. So a group changes entirely when all its values are that small, and
/// otherwise a code changes only if such a value sits next to a rounding
/// boundary. A packed file holds only matrices whose rows end on a group
/// boundary, so every group has the same number of codes.
fn print_difference(scheme: SymmetricQuantization, first: &Path, second: &Path) {
    let open = |path: &Path| QuantizedBurnpackArtifact::open(path).expect("the packed file opens");
    let codes = |byte: u8| match scheme {
        SymmetricQuantization::Q8 => [byte as i8, 0],
        SymmetricQuantization::Q4 => [((byte << 4) as i8) >> 4, (byte as i8) >> 4],
    };
    let (mut first, mut second) = (open(first), open(second));
    let matrices: Vec<String> = first.manifest().tensors.keys().cloned().collect();
    assert!(
        matrices.iter().eq(second.manifest().tensors.keys()),
        "the two files hold different matrices"
    );
    let (mut changed_codes, mut changed_scales, mut largest) = (0_usize, 0_usize, 0.0_f32);
    for matrix in &matrices {
        let first = first.read_weight(matrix).expect("a valid packed matrix");
        let second = second.read_weight(matrix).expect("a valid packed matrix");
        assert_eq!(first.packed_values().len(), second.packed_values().len());
        assert_eq!(first.scales().len(), second.scales().len());
        let group = first.packed_values().len() / first.scales().len();
        for (index, (&first_scale, &second_scale)) in
            first.scales().iter().zip(second.scales()).enumerate()
        {
            changed_scales += usize::from(first_scale != second_scale);
            let bytes = index * group..(index + 1) * group;
            for (&first, &second) in first.packed_values()[bytes.clone()]
                .iter()
                .zip(&second.packed_values()[bytes])
            {
                for (first, second) in codes(first).into_iter().zip(codes(second)) {
                    changed_codes += usize::from(first != second);
                    let change = f32::from(first) * first_scale - f32::from(second) * second_scale;
                    largest = largest.max(change.abs());
                }
            }
        }
    }
    eprintln!(
        "{scheme:?}: packing for F16 instead of F32 changed {changed_codes} codes and {changed_scales} scales, and no weight by more than {largest:.1e}"
    );
}

/// Packed Q8 and Q4 models on CUDA agree with Flex and with their own cache.
///
/// Flex runs in F32 and CUDA in F16, and a packed file belongs to one dtype, so
/// each backend gets a file of its own. [`print_difference`] says how far the
/// two are from the same weights.
#[test]
#[ignore = "requires authenticated Qwen3.5-0.8B artifacts, 2 GB of temporary space, and a CUDA GPU"]
fn cuda_packed_q8_and_q4_models_match_flex_and_their_own_cache() {
    let root = PathBuf::from(
        std::env::var_os("TRANSFORMERS_QWEN35_DIR").expect("set TRANSFORMERS_QWEN35_DIR"),
    );
    let reference_parent = PathBuf::from(
        std::env::var_os("TRANSFORMERS_QWEN35_REFERENCE_DIR")
            .expect("set TRANSFORMERS_QWEN35_REFERENCE_DIR"),
    );
    let reference = qwen35_release_reference::load(&reference_parent);
    reference.validate_checkpoint(&root);
    let prompt = reference.input_ids().len();
    let mut tokens = reference.input_ids().to_vec();
    tokens.extend_from_slice(&reference.greedy_token_ids()[..STEPS]);

    let temporary = tempfile::tempdir().expect("temporary folder");

    for (name, scheme) in [
        ("q8", SymmetricQuantization::Q8),
        ("q4", SymmetricQuantization::Q4),
    ] {
        let pack = |dtype: TensorDType, label: &str| {
            let burnpack = temporary
                .path()
                .join(format!("qwen3.5-0.8b-{name}-{label}.bpk"));
            let outcome = qwen35_packed::convert(&root, scheme, dtype, &burnpack);
            eprintln!(
                "{name} for {label}: tensors={}, payload_bytes={}, artifact_bytes={}",
                outcome.artifact.tensor_count,
                outcome.artifact.quantized_payload_bytes,
                outcome.artifact.artifact_bytes
            );
            (burnpack, outcome)
        };

        let (reference_burnpack, _) = pack(TensorDType::F32, "Flex-F32");
        let (burnpack, outcome) = pack(TensorDType::F16, "CUDA-F16");
        print_difference(scheme, &reference_burnpack, &burnpack);
        let (_, expected) = {
            let flex = load_packed::<Flex>(&root, &reference_burnpack, TensorDType::F32);
            stateless_and_cached_rows(flex.model(), &tokens, prompt)
        };
        let loaded = load_packed::<Cuda>(&root, &burnpack, TensorDType::F16);
        assert_eq!(
            loaded.load_report().quantized.len(),
            outcome.artifact.tensor_count
        );
        let AutoCausalLm::Qwen3_5(model) = loaded.model() else {
            panic!("the configuration selects the hybrid decoder");
        };
        let first_packed = model.model.layers[0]
            .linear_attn
            .as_ref()
            .expect("the first layer is DeltaNet")
            .in_proj_qkv
            .weight
            .val()
            .dtype();
        assert!(matches!(first_packed, DType::QFloat(_)));

        let (stateless, cached) = stateless_and_cached_rows(loaded.model(), &tokens, prompt);
        lowest_cosine(
            &format!("{name} CUDA/F16 stateless against Flex/F32 cached rows"),
            &stateless,
            &expected,
        );
        lowest_cosine(
            &format!("{name} CUDA/F16 cached against Flex/F32 cached rows"),
            &cached,
            &expected,
        );
        lowest_cosine(
            &format!("{name} CUDA/F16 cached against CUDA/F16 stateless rows"),
            &cached,
            &stateless,
        );
        let official = (0..=STEPS)
            .map(|step| cosine(&cached[step], reference.teacher_row(step)))
            .fold(f64::INFINITY, f64::min);
        let agreements = (0..=STEPS)
            .filter(|&step| top1(&cached[step]) == top1(reference.teacher_row(step)))
            .count();
        eprintln!(
            "{name}: against the official unquantized F16 rows (quantization loss, not a gate): lowest cosine {official:.6}, equal greedy decisions {agreements} of {}",
            STEPS + 1
        );
    }
    reference.validate_checkpoint(&root);
}
