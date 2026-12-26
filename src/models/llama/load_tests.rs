//! Strict loading: complete tiny checkpoints load exactly, malformed
//! checkpoints fail before any payload is installed, and the sink rejects
//! targets the configured graph does not own.

use std::path::Path;

use burn::tensor::TensorData;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};

use super::*;
use crate::cache::CacheConfig;
use crate::checkpoint::{CheckpointEquivalenceRecord, ExecutionFailureCause, KeyMatcher};
use crate::models::llama::model::test_support::{
    B, assert_close, host, input, ints, max_gap, tiny_model,
};
use crate::models::llama::{LlamaFamilyConfig, LlamaVariant};
use crate::models::shared::tiny_checkpoints::tiny_checkpoint;
use crate::projection::test_support::adapter;
use crate::{CausalLanguageModel, DecodeInput, ForwardOptions, LogitsSelection};

/// Loads a fixture's configuration and allocates its graph.
fn graph(root: &Path) -> LlamaForCausalLm<B> {
    let config = std::fs::read_to_string(root.join("config.json")).unwrap();
    let config =
        <LlamaFamilyConfig as crate::models::config::ModelConfig>::from_json_str(&config).unwrap();
    LlamaForCausalLm::init(config, &Default::default()).unwrap()
}

/// Copies `case` into a temporary directory, rewriting its tensors with `edit`.
fn rewritten(
    case: &str,
    edit: impl FnOnce(&mut Vec<(String, TensorView<'_>)>),
) -> tempfile::TempDir {
    let source = tiny_checkpoint(case);
    let directory = tempfile::tempdir().unwrap();
    std::fs::copy(
        source.join("config.json"),
        directory.path().join("config.json"),
    )
    .unwrap();
    let bytes = std::fs::read(source.join("model.safetensors")).unwrap();
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    let mut entries: Vec<(String, TensorView<'_>)> = tensors.tensors().into_iter().collect();
    edit(&mut entries);
    let payload = safetensors::serialize(entries, None).unwrap();
    std::fs::write(directory.path().join("model.safetensors"), payload).unwrap();
    directory
}

/// A complete checkpoint of every variant loads with zero unexplained tensors.
#[test]
fn complete_checkpoints_load_strictly() {
    for case in [
        "llama3",
        "llama-bias-tied",
        "qwen2",
        "qwen3",
        "mistral-sliding",
        "smollm3",
        "olmo2",
    ] {
        let root = tiny_checkpoint(case);
        let mut model = graph(&root);
        let outcome = model
            .load_checkpoint(&root, &LoadOptions::default())
            .unwrap();
        assert!(outcome.report.is_strictly_valid(), "{case}");
    }
}

/// Missing, unexpected, and misshapen tensors fail during planning.
#[test]
fn malformed_checkpoints_fail_before_installation() {
    let missing = rewritten("qwen3", |entries| {
        entries.retain(|(name, _)| name != "model.layers.1.self_attn.k_norm.weight");
    });
    let unexpected = rewritten("llama-bias-tied", |entries| {
        let norm = entries.iter().find(|(name, _)| name == "model.norm.weight");
        let bias = norm.unwrap().1.clone();
        entries.push(("lm_head.bias".into(), bias));
    });
    let misshapen = rewritten("olmo2", |entries| {
        let index = entries
            .iter()
            .position(|(name, _)| name == "model.layers.0.self_attn.q_norm.weight")
            .unwrap();
        let (name, view) = entries.remove(index);
        let data = &view.data()[..8 * 4];
        let narrow = TensorView::new(Dtype::F32, vec![8], data).unwrap();
        entries.push((name, narrow));
    });
    for (directory, context) in [
        (missing, "missing"),
        (unexpected, "output bias"),
        (misshapen, "per-head-sized full-width norm"),
    ] {
        let mut model = graph(directory.path());
        let error = model
            .load_checkpoint(directory.path(), &LoadOptions::default())
            .unwrap_err();
        assert!(
            matches!(error, LlamaCheckpointLoadError::Checkpoint(_)),
            "{context}: {error}"
        );
        assert!(error.execution_failure().is_none(), "{context}");
    }
}

/// A tied checkpoint may store its head too, but only as an exact copy of the embedding.
#[test]
fn a_stored_tied_head_must_equal_the_embedding() {
    /// The payload of a head that is no copy: 96 rows of 32 zeros in F32.
    static ZEROS: [u8; 96 * 32 * 4] = [0; 96 * 32 * 4];
    let (head, embedding) = ("lm_head.weight", "model.embed_tokens.weight");
    let with_head = |copies: bool| {
        rewritten("llama-bias-tied", |entries| {
            let owner = entries.iter().find(|(name, _)| name == embedding);
            let owner = owner.unwrap().1.clone();
            let data = if copies { owner.data() } else { &ZEROS };
            let view = TensorView::new(owner.dtype(), owner.shape().to_vec(), data).unwrap();
            entries.push((head.into(), view));
        })
    };
    let load = |directory: &tempfile::TempDir, options: &LoadOptions| {
        graph(directory.path()).load_checkpoint(directory.path(), options)
    };

    let report = load(&with_head(true), &LoadOptions::default())
        .unwrap()
        .report;
    assert!(report.is_strictly_valid());
    let verified = [CheckpointEquivalenceRecord::new(head, embedding)];
    assert_eq!(report.equivalence_verified, verified);

    let different = with_head(false);
    let error = load(&different, &LoadOptions::default()).unwrap_err();
    let failure = error.execution_failure().expect("payloads are read late");
    assert!(failure.report.applied.is_empty());
    let ExecutionFailureCause::Checkpoint(CheckpointError::TensorEquivalenceMismatch {
        alias,
        owner,
        ..
    }) = &failure.cause
    else {
        panic!("{error}");
    };
    assert_eq!((alias.as_str(), owner.as_str()), (head, embedding));

    // The caller may choose to load the model without the stored head.
    let options = LoadOptions {
        allow_unexpected: vec![KeyMatcher::exact(head)],
        ..LoadOptions::default()
    };
    let report = load(&different, &options).unwrap().report;
    assert_eq!(report.allowlisted_ignored, [head]);
    assert_eq!(report.equivalence_verified, []);
}

/// The sink rejects targets outside the configured graph.
#[test]
fn the_sink_rejects_foreign_targets() {
    let mut model = tiny_model(LlamaVariant::Qwen3, 1);
    let scalar = || TensorData::new(vec![0.0_f32; 4], [4]);
    let cases = [
        ("model.unknown.weight", "unknown"),
        ("model.layers.7.mlp_norm.weight", "outside"),
        ("model.layers.x.mlp_norm.weight", "decimal"),
        ("model.layers.0", "expected"),
        ("model.layers.0.", "expected"),
        ("model.layers.0.self_attn.o_proj.bias", "projection bias"),
        ("model.layers.0.mlp.gate_proj.bias", "projection bias"),
        ("model.layers.0.mlp.fused.weight", "unknown"),
        ("model.layers.0.self_attn.rotary.weight", "unknown"),
        ("lm_head.weight", "independent LM head"),
    ];
    let mut tied = tiny_model(LlamaVariant::Llama, 1);
    for (target, fragment) in cases {
        let sink: &mut LlamaForCausalLm<B> = if target == "lm_head.weight" {
            &mut tied
        } else {
            &mut model
        };
        let error = sink.write_tensor(target, scalar()).unwrap_err();
        assert!(error.to_string().contains(fragment), "{target}: {error}");
    }
    let shape = model
        .write_tensor("model.norm.weight", scalar())
        .unwrap_err();
    assert!(matches!(shape, LlamaLoadError::Parameter { .. }), "{shape}");
    let mut unnormalized = tiny_model(LlamaVariant::Mistral, 1);
    let error = unnormalized
        .write_tensor("model.layers.0.self_attn.query_norm.weight", scalar())
        .unwrap_err();
    assert!(error.to_string().contains("query RMSNorm"), "{error}");
    let error = unnormalized
        .write_tensor("model.layers.0.self_attn.key_norm.weight", scalar())
        .unwrap_err();
    assert!(error.to_string().contains("key RMSNorm"), "{error}");
}

/// Only a tied model accepts the embedding-to-head alias.
#[test]
fn the_tied_head_alias_is_validated() {
    let mut tied = tiny_model(LlamaVariant::Llama, 2);
    tied.alias_tensor("lm_head.weight", "model.embed_tokens.weight")
        .unwrap();
    assert!(
        tied.alias_tensor("lm_head.weight", "model.norm.weight")
            .is_err()
    );
    let mut untied = tiny_model(LlamaVariant::Qwen3, 2);
    let error = untied
        .alias_tensor("lm_head.weight", "model.embed_tokens.weight")
        .unwrap_err();
    assert!(error.to_string().contains("independent LM head"), "{error}");
    let mut lazy = LlamaForCausalLm::<B>::init(
        crate::models::llama::model::test_support::tiny_config(LlamaVariant::Llama),
        &Default::default(),
    )
    .unwrap();
    let error = lazy
        .alias_tensor("lm_head.weight", "model.embed_tokens.weight")
        .unwrap_err();
    assert!(error.to_string().contains("not been installed"), "{error}");
}

/// A graph edited after planning fails in the sink and reports the partial load.
#[test]
fn sink_failures_after_planning_keep_the_partial_report() {
    let root = tiny_checkpoint("qwen3");
    let mut model = graph(&root);
    model.model.layers[1].self_attn.query_norm = None;
    let error = model
        .load_checkpoint(&root, &LoadOptions::default())
        .unwrap_err();
    let failure = error
        .execution_failure()
        .expect("planning succeeded, so execution reports the failure");
    assert_eq!(
        failure.failed_target.as_deref(),
        Some("model.layers.1.self_attn.query_norm.weight")
    );
    assert!(matches!(
        &failure.cause,
        crate::checkpoint::ExecutionFailureCause::Sink(LlamaLoadError::MissingComponent { .. })
    ));
    assert!(!failure.report.applied.is_empty());
}

/// `load_checkpoint_with` under the (empty) family options equals `load_checkpoint`.
#[test]
fn load_checkpoint_with_default_options_matches_load_checkpoint() {
    let root = tiny_checkpoint("qwen3");
    let detected = graph(&root)
        .load_checkpoint(&root, &LoadOptions::default())
        .unwrap();
    let explicit = graph(&root)
        .load_checkpoint_with(
            &root,
            &LoadOptions::default(),
            crate::models::llama::LlamaCheckpointOptions::default(),
        )
        .unwrap();
    assert!(explicit.report.is_strictly_valid());
    assert_eq!(explicit.report, detected.report);
}

/// Every projection of a model, in execution order.
fn projections(model: &mut LlamaForCausalLm<B>) -> Vec<&mut Projection<B>> {
    let mut projections = Vec::new();
    for layer in &mut model.model.layers {
        let (attention, mlp) = (&mut layer.self_attn, &mut layer.mlp);
        projections.extend([
            &mut attention.q_proj,
            &mut attention.k_proj,
            &mut attention.v_proj,
            &mut attention.o_proj,
            &mut mlp.gate_proj,
            &mut mlp.up_proj,
            &mut mlp.down_proj,
        ]);
    }
    projections.extend(model.lm_head.as_mut());
    projections
}

/// Adapters stay attached when a checkpoint replaces the weights below them, and then act
/// like merged weights in the stateless and the cached graph.
///
/// `x W + s (x D) U` and `x (W + s D U)` differ only by rounding, as cached and stateless
/// logits do, so the tolerance is the one of the model's cache parity tests.
#[test]
fn adapters_stay_attached_to_loaded_base_weights() {
    let root = tiny_checkpoint("qwen3");
    let loaded = |mut model: LlamaForCausalLm<B>| {
        let outcome = model.load_checkpoint(&root, &LoadOptions::default());
        assert!(outcome.unwrap().report.is_strictly_valid());
        model
    };
    let mut adapted = graph(&root);
    for (index, projection) in projections(&mut adapted).into_iter().enumerate() {
        let [input, output] = projection.weight.val().dims();
        let style = adapter("style", [input, 2, output], 0.05, index as f32);
        projection.adapters.push(style);
    }
    let mut adapted = loaded(adapted);
    let plain = loaded(graph(&root));
    let mut merged = plain.clone();
    for (merged, adapted) in projections(&mut merged)
        .into_iter()
        .zip(projections(&mut adapted))
    {
        assert!(adapted.is_adapted());
        merged.weight = Param::from_tensor(adapted.effective_weight().unwrap());
    }

    let options = ForwardOptions {
        logits: LogitsSelection::All,
        ..ForwardOptions::default()
    };
    let logits = |model: &LlamaForCausalLm<B>| {
        let tokens = input(ints([[3, 17, 8, 25, 11]]), None, None);
        model.forward(tokens, &options).unwrap().logits
    };
    let expected = logits(&merged);
    assert_close(logits(&adapted), expected.clone(), 2e-5, "stateless");
    let change = max_gap(&host(logits(&plain)), &host(expected.clone()));
    assert!(change > 0.1, "the adapters change the logits by {change}");

    let cache = CacheConfig::new(1, 8).unwrap();
    let mut state = adapted
        .new_decode_state(cache, 1, &Default::default())
        .unwrap();
    let prompt = input(ints([[3, 17, 8]]), None, None);
    adapted.prefill(prompt, &mut state, &options).unwrap();
    for (column, token) in [(3, 25), (4, 11)] {
        let step = DecodeInput {
            token_ids: ints([[token]]),
            position_ids: None,
            token_mask: None,
        };
        let step = adapted.decode(step, &mut state, &options).unwrap();
        let expected = expected.clone().narrow(1, column, 1);
        assert_close(step.logits, expected, 2e-5, "cached");
    }
}

/// Packed sidecar payloads install exactly the artifact, never a requantized approximation.
///
/// The sink's one installer must keep a packed column-layout weight exact on
/// every backend (as exact dequantized values on Burn Flex, whose quantized
/// transpose requantizes) and leave float payloads unchanged, as the
/// certified Qwen3-MoE and Muse sinks do.
#[test]
fn packed_payloads_install_the_artifact_exactly() {
    crate::checkpoint::packed_sink_support::assert_install_keeps_packed_weights_exact(
        |parameter, data| install("model.layers.0.self_attn.q_proj.weight", parameter, data),
    );
}
