//! DeepSeek streamed parameter installation and malformed-checkpoint rejection.

use std::{fs::File, io::Write, path::Path};

use burn::{
    backend::Flex,
    tensor::{DType, Int, Tensor, TensorData, bf16},
};
use safetensors::{Dtype, tensor::TensorView};
use serde_json::{Map, Value, json};
use tempfile::TempDir;

use super::*;
use crate::{
    CausalLmInput, ForwardOptions,
    checkpoint::{
        CheckpointError, DTypePolicy, KeyMatcher, TensorDType, TensorOperation, TensorSink,
    },
    models::deepseek_v2::{
        DeepseekV2Config,
        model::tests_support::{reference_v3_config, tiny_config},
    },
};

/// CPU backend with F32 tensor values and I32 token indices for deterministic fixtures.
type TestBackend = Flex<f32, i32>;

/// Writes a complete zero-valued F32 SafeTensors artifact.
fn write_checkpoint(
    root: &Path,
    contract: &super::super::DeepseekV2CheckpointContract,
    mutate: impl FnOnce(&mut Vec<(String, Vec<u64>)>),
) {
    let mut tensors = contract
        .mappings()
        .operations()
        .iter()
        .filter_map(|operation| match operation {
            TensorOperation::Map { source, target, .. } => {
                let shape = contract
                    .expected_tensors()
                    .iter()
                    .find(|expected| &expected.name == target)
                    .unwrap()
                    .shape
                    .clone();
                Some((source.clone(), shape))
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    mutate(&mut tensors);
    let mut offset = 0_u64;
    let mut header = Map::new();
    for (name, shape) in tensors {
        let elements = shape.iter().copied().product::<u64>();
        let end = offset + elements * 4;
        header.insert(
            name,
            json!({"dtype": "F32", "shape": shape, "data_offsets": [offset, end]}),
        );
        offset = end;
    }
    let mut header = serde_json::to_vec(&Value::Object(header)).unwrap();
    while !header.len().is_multiple_of(8) {
        header.push(b' ');
    }
    let mut file = File::create(root.join("model.safetensors")).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(&header).unwrap();
    file.write_all(&vec![0; offset as usize]).unwrap();
}

/// Writes a complete artifact of one type, zero except for the correction biases of eight experts.
fn write_with_bias(
    root: &Path,
    contract: &super::super::DeepseekV2CheckpointContract,
    dtype: Dtype,
    bias: &[u8],
) {
    let tensors: Vec<_> = contract
        .mappings()
        .operations()
        .iter()
        .map(|operation| {
            let TensorOperation::Map { source, target, .. } = operation else {
                panic!("an untied model only renames tensors: {operation:?}");
            };
            let mut expected = contract.expected_tensors().iter();
            let shape = &expected
                .find(|tensor| &tensor.name == target)
                .unwrap()
                .shape;
            let shape: Vec<_> = shape.iter().map(|&extent| extent as usize).collect();
            let content = if source.ends_with(".e_score_correction_bias") {
                bias.to_vec()
            } else {
                vec![0; bias.len() / 8 * shape.iter().product::<usize>()]
            };
            (source, shape, content)
        })
        .collect();
    let views = tensors.iter().map(|(name, shape, content)| {
        let view = TensorView::new(dtype, shape.clone(), content).unwrap();
        (name.as_str(), view)
    });
    let file = safetensors::serialize(views, None).unwrap();
    std::fs::write(root.join("model.safetensors"), file).unwrap();
}

/// The bias that selects experts keeps every bit, whatever type the weights get.
///
/// Regression: a cast to F16 or BF16 rounded it, which can select other
/// experts. Moonlight stores it in BF16, and F32 holds those values exactly.
/// Only the policy that never converts has to refuse such a file.
#[test]
fn the_correction_bias_is_never_rounded() {
    /// Values that neither half-precision format holds.
    const BIAS: [f32; 8] = [
        0.123_456_7,
        0.337_448_5,
        0.551_440_3,
        0.765_432_1,
        -0.123_456_7,
        -0.337_448_5,
        -0.551_440_3,
        -0.765_432_1,
    ];
    let config = reference_v3_config();
    let contract = config.checkpoint_contract(Default::default()).unwrap();
    let load = |stored, bias: &[u8], dtype_policy| {
        let folder = TempDir::new().unwrap();
        write_with_bias(folder.path(), &contract, stored, bias);
        let mut model =
            DeepseekV2ForCausalLm::<TestBackend>::init(config.clone(), &Default::default())
                .unwrap();
        let options = LoadOptions {
            dtype_policy,
            ..Default::default()
        };
        model.load_checkpoint(folder.path(), &options).map(|_| {
            let experts = &model.model.layers[1].sparse_mlp.as_ref().unwrap().routed;
            let bias = experts.correction_bias.as_ref().unwrap();
            (experts.router.weight.dtype(), bias.val().into_data())
        })
    };

    let full: Vec<_> = BIAS.iter().flat_map(|value| value.to_le_bytes()).collect();
    for (policy, weights) in [
        (DTypePolicy::Auto, DType::F32),
        (DTypePolicy::Preserve, DType::F32),
        (DTypePolicy::Cast(TensorDType::F16), DType::F16),
        (DTypePolicy::Cast(TensorDType::BF16), DType::BF16),
    ] {
        let (found, bias) = load(Dtype::F32, &full, policy).unwrap();
        assert_eq!(found, weights, "{policy:?}");
        assert_eq!(bias, TensorData::from(BIAS), "{policy:?}");
    }

    let short = BIAS.map(bf16::from_f32);
    let stored: Vec<_> = short.iter().flat_map(|value| value.to_le_bytes()).collect();
    for (policy, weights) in [
        (DTypePolicy::Auto, DType::BF16),
        (DTypePolicy::Cast(TensorDType::F16), DType::F16),
        (DTypePolicy::Cast(TensorDType::BF16), DType::BF16),
    ] {
        let (found, bias) = load(Dtype::BF16, &stored, policy).unwrap();
        assert_eq!(found, weights, "{policy:?}");
        assert_eq!(
            bias,
            TensorData::from(short.map(bf16::to_f32)),
            "{policy:?}"
        );
    }
    let error = load(Dtype::BF16, &stored, DTypePolicy::Preserve).unwrap_err();
    let DeepseekV2CheckpointLoadError::Checkpoint(CheckpointError::DTypeMismatch {
        tensor,
        observed: TensorDType::BF16,
        expected: TensorDType::F32,
    }) = error
    else {
        panic!("{error}");
    };
    assert_eq!(tensor, "model.layers.1.sparse_mlp.routed.correction_bias");
}

/// Invalid target syntax is rejected before model indexing.
#[test]
fn target_parser_rejects_unknown_and_malformed_indices() {
    assert!(matches!(
        parse_layer_target("not.a.layer"),
        Err(DeepseekV2LoadError::UnknownTarget { .. })
    ));
    assert!(matches!(
        parse_layer_target("model.layers.x.self_attn.q_proj.weight"),
        Err(DeepseekV2LoadError::InvalidIndex { .. })
    ));
}

/// A strict target cannot install a tensor with the wrong checkpoint shape.
#[test]
fn sink_rejects_wrong_parameter_shape() {
    let device = Default::default();
    let mut config = super::super::model::tests_support::tiny_config();
    config.tie_word_embeddings = false;
    let mut model = DeepseekV2ForCausalLm::<Flex>::init(config, &device).unwrap();
    let error = TensorSink::write_tensor(
        &mut model,
        "model.embed_tokens.weight",
        TensorData::zeros::<f32, _>([1, 1]),
    )
    .unwrap_err();
    assert!(matches!(error, DeepseekV2LoadError::Parameter { .. }));
}

/// Every dense, MLA, routed, and shared target installs and executes.
#[test]
fn complete_contract_installs_and_runs() {
    let config = tiny_config();
    let contract = config
        .checkpoint_contract(DeepseekV2CheckpointOptions::default())
        .unwrap();
    let device = Default::default();
    let mut model = DeepseekV2ForCausalLm::<TestBackend>::init(config, &device).unwrap();
    for expected in contract.expected_tensors() {
        let shape = expected
            .shape
            .iter()
            .map(|&dimension| dimension as usize)
            .collect::<Vec<_>>();
        model
            .write_tensor(&expected.name, TensorData::zeros::<f32, _>(shape))
            .unwrap_or_else(|error| panic!("{}: {error}", expected.name));
    }
    let output = model
        .forward(
            CausalLmInput {
                token_ids: Tensor::<TestBackend, 2, Int>::from_ints([[1, 2]], &device),
                token_mask: None,
                position_ids: None,
            },
            &ForwardOptions::default(),
        )
        .unwrap();
    assert!(
        output
            .logits
            .into_data()
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .all(|&value| value == 0.0)
    );
}

/// Streamed local loading opens one shard and applies every owner once.
#[test]
fn local_loader_streams_tied_and_untied_checkpoints() {
    let device = Default::default();
    for tied in [false, true] {
        let mut config = tiny_config();
        config.tie_word_embeddings = tied;
        let contract = config
            .checkpoint_contract(DeepseekV2CheckpointOptions::default())
            .unwrap();
        let temp = TempDir::new().unwrap();
        write_checkpoint(temp.path(), &contract, |_| {});
        let mut model = DeepseekV2ForCausalLm::<TestBackend>::init(config, &device).unwrap();
        let outcome = model
            .load_checkpoint(temp.path(), &LoadOptions::default())
            .unwrap();
        assert_eq!(
            outcome.report.applied.len(),
            contract.expected_tensors().len()
        );
        assert_eq!(outcome.stats.source.shard_opens, 1);
        assert_eq!(outcome.stats.source.max_open_shards, 1);
        assert_eq!(outcome.stats.aliases_applied, usize::from(tied));
    }
}

/// Draft layers and stored rotary frequencies are skipped, and the report names them.
///
/// Any other tensor that the model does not need is an error, also one that
/// only looks similar: a layer behind the declared draft layers, a tensor of
/// the draft layer under a decoder block, and draft layers that the
/// configuration does not declare. Exceptions of the caller are added to these.
/// For a layer that the configuration does not count, the error names the key
/// that is probably missing.
#[test]
fn draft_layers_and_stored_frequencies_are_skipped() {
    let load_with = |draft_layers, extra: &[&str], options: &LoadOptions| {
        let config = DeepseekV2Config {
            num_nextn_predict_layers: draft_layers,
            ..tiny_config()
        };
        let contract = config.checkpoint_contract(Default::default()).unwrap();
        let folder = TempDir::new().unwrap();
        write_checkpoint(folder.path(), &contract, |tensors| {
            tensors.extend(extra.iter().map(|name| ((*name).to_owned(), vec![1])));
        });
        let mut model =
            DeepseekV2ForCausalLm::<TestBackend>::init(config, &Default::default()).unwrap();
        model.load_checkpoint(folder.path(), options)
    };
    let load = |draft_layers, extra: &[&str]| load_with(draft_layers, extra, &Default::default());
    let skipped = [
        "model.layers.0.self_attn.rotary_emb.inv_freq",
        "model.layers.1.self_attn.rotary_emb.inv_freq",
        "model.layers.2.eh_proj.weight",
        "model.layers.3.mlp.experts.0.gate_proj.weight",
    ];
    let outcome = load(2, &skipped).unwrap();
    assert_eq!(outcome.report.allowlisted_ignored, skipped);

    let vision = LoadOptions {
        allow_unexpected: vec![KeyMatcher::prefix("vision.")],
        ..Default::default()
    };
    let with_vision = [&skipped[..], &["vision.patch.weight"]].concat();
    let outcome = load_with(2, &with_vision, &vision).unwrap();
    assert_eq!(outcome.report.allowlisted_ignored, with_vision);

    for (draft_layers, uncounted, name) in [
        (2, true, "model.layers.4.eh_proj.weight"),
        (2, true, "model.layers.20.eh_proj.weight"),
        (2, false, "model.layers.1.eh_proj.weight"),
        (
            2,
            false,
            "model.layers.1.self_attn.rotary_emb.inv_freq.weight",
        ),
        (2, false, "model.layers.x.weight"),
        (0, true, "model.layers.2.eh_proj.weight"),
        (0, true, "model.layers.2.self_attn.rotary_emb.inv_freq"),
    ] {
        let error = load(draft_layers, &[name]).unwrap_err();
        let message = error.to_string();
        assert!(message.contains(name), "{message}");
        let key = format!("{draft_layers} draft layers behind them (`num_nextn_predict_layers`)");
        assert_eq!(message.contains(&key), uncounted, "{message}");
        let DeepseekV2CheckpointLoadError::Checkpoint(CheckpointError::StrictValidation {
            report,
            ..
        }) = error
        else {
            panic!("{name}: {error}");
        };
        assert_eq!(report.unexpected, [name]);
    }
}

/// Missing, unexpected, and wrong-shaped inventory fails before first write.
#[test]
fn strict_planning_rejects_inventory_mismatches_before_loading() {
    let device = Default::default();
    let config = tiny_config();
    let contract = config
        .checkpoint_contract(DeepseekV2CheckpointOptions::default())
        .unwrap();

    let missing = TempDir::new().unwrap();
    write_checkpoint(missing.path(), &contract, |tensors| {
        tensors.retain(|(name, _)| name != "model.layers.1.mlp.gate.weight");
    });
    let mut model = DeepseekV2ForCausalLm::<TestBackend>::init(config.clone(), &device).unwrap();
    let error = model
        .load_checkpoint(missing.path(), &LoadOptions::default())
        .unwrap_err();
    assert!(matches!(
        error,
        DeepseekV2CheckpointLoadError::Checkpoint(CheckpointError::MissingMappingSource { .. })
    ));
    assert!(!model.model.embed_tokens.weight.is_initialized());

    let unexpected = TempDir::new().unwrap();
    write_checkpoint(unexpected.path(), &contract, |tensors| {
        tensors.push(("unexpected.weight".into(), vec![1]));
    });
    let mut model = DeepseekV2ForCausalLm::<TestBackend>::init(config.clone(), &device).unwrap();
    let error = model
        .load_checkpoint(unexpected.path(), &LoadOptions::default())
        .unwrap_err();
    assert!(matches!(
        error,
        DeepseekV2CheckpointLoadError::Checkpoint(CheckpointError::StrictValidation {
            unexpected: 1,
            ..
        })
    ));
    assert!(!model.model.embed_tokens.weight.is_initialized());

    let wrong = TempDir::new().unwrap();
    write_checkpoint(wrong.path(), &contract, |tensors| {
        tensors
            .iter_mut()
            .find(|(name, _)| name == "model.embed_tokens.weight")
            .unwrap()
            .1 = vec![31, 8];
    });
    let mut model = DeepseekV2ForCausalLm::<TestBackend>::init(config, &device).unwrap();
    let error = model
        .load_checkpoint(wrong.path(), &LoadOptions::default())
        .unwrap_err();
    assert!(matches!(
        error,
        DeepseekV2CheckpointLoadError::Checkpoint(CheckpointError::ShapeMismatch { .. })
    ));
    assert!(!model.model.embed_tokens.weight.is_initialized());
}

/// Query-LoRA targets and expert bounds dispatch to typed optional fields.
#[test]
fn query_lora_and_invalid_expert_targets_are_typed() {
    let device = Default::default();
    let mut config = tiny_config();
    config.q_lora_rank = Some(4);
    let contract = config.checkpoint_contract(Default::default()).unwrap();
    let mut model = DeepseekV2ForCausalLm::<TestBackend>::init(config, &device).unwrap();
    for expected in contract.expected_tensors() {
        let shape = expected
            .shape
            .iter()
            .map(|&value| value as usize)
            .collect::<Vec<_>>();
        model
            .write_tensor(&expected.name, TensorData::zeros::<f32, _>(shape))
            .unwrap_or_else(|error| panic!("{}: {error}", expected.name));
    }
    assert!(matches!(
        model.write_tensor(
            "model.layers.1.sparse_mlp.routed.routed.9.gate_proj.weight",
            TensorData::zeros::<f32, _>([6, 8]),
        ),
        Err(DeepseekV2LoadError::InvalidIndex { .. })
    ));
    assert!(matches!(
        model.write_tensor(
            "model.layers.0.self_attn.q_proj.weight",
            TensorData::zeros::<f32, _>([10, 8]),
        ),
        Err(DeepseekV2LoadError::MissingComponent { .. })
    ));
}

/// One `[1]`-shaped F32 payload; every rejection below fails before its shape matters.
fn scalar() -> TensorData {
    TensorData::from([0.0_f32])
}

/// Returns the internal target named by a sink error.
fn error_target(error: &DeepseekV2LoadError) -> String {
    match error {
        DeepseekV2LoadError::UnknownTarget { target }
        | DeepseekV2LoadError::InvalidIndex { target, .. }
        | DeepseekV2LoadError::MissingComponent { target, .. }
        | DeepseekV2LoadError::Parameter { target, .. }
        | DeepseekV2LoadError::InvalidAlias { target, .. } => target.clone(),
    }
}

/// Malformed names, out-of-range indices, and absent components each produce one typed error.
///
/// The tiny model has a dense block 0 and a greedy-routed sparse block 1,
/// a direct query projection, and no attention biases, so each target below
/// names a component the configured topology does not own.
#[test]
fn sink_reports_every_target_rejection_with_its_reason() {
    let device = Default::default();
    let mut model = DeepseekV2ForCausalLm::<TestBackend>::init(tiny_config(), &device).unwrap();
    let invalid = |target: &str, reason: &str| DeepseekV2LoadError::InvalidIndex {
        target: target.into(),
        reason: reason.into(),
    };
    let missing = |target: &str, component: &'static str| DeepseekV2LoadError::MissingComponent {
        target: target.into(),
        component,
    };
    let unknown = |target: &str| DeepseekV2LoadError::UnknownTarget {
        target: target.into(),
    };
    let sparse = "sparse routed/shared expert block";
    let cases = [
        unknown("model.bogus.weight"),
        unknown("model.layers.0.bogus.weight"),
        unknown("model.layers.1.sparse_mlp.shared_experts.bogus.weight"),
        unknown("model.layers.1.sparse_mlp.routed.routed.0.bogus.weight"),
        invalid(
            "model.layers.0",
            "expected `model.layers.<index>.<parameter>`",
        ),
        invalid("model.layers.0.", "parameter suffix must not be empty"),
        invalid(
            "model.layers.2.input_layernorm.weight",
            "layer 2 is outside 0..2",
        ),
        invalid(
            "model.layers.1.sparse_mlp.routed.routed.0",
            "expected an expert index followed by a parameter",
        ),
        invalid(
            "model.layers.1.sparse_mlp.routed.routed.x.gate_proj.weight",
            "`x` is not a decimal expert index: invalid digit found in string",
        ),
        invalid(
            "model.layers.1.sparse_mlp.routed.routed.4.gate_proj.weight",
            "expert 4 is outside 0..4",
        ),
        missing(
            "model.layers.0.self_attn.q_a_proj.weight",
            "query down-projection",
        ),
        missing(
            "model.layers.0.self_attn.q_a_proj.bias",
            "query down-projection bias",
        ),
        missing(
            "model.layers.0.self_attn.q_a_layernorm.weight",
            "query latent RMSNorm",
        ),
        missing(
            "model.layers.0.self_attn.q_b_proj.weight",
            "query up-projection",
        ),
        missing(
            "model.layers.0.self_attn.kv_a_proj_with_mqa.bias",
            "configured linear bias",
        ),
        missing(
            "model.layers.0.self_attn.o_proj.bias",
            "configured linear bias",
        ),
        missing("model.layers.0.sparse_mlp.routed.router.weight", sparse),
        missing("model.layers.0.sparse_mlp.routed.correction_bias", sparse),
        missing(
            "model.layers.0.sparse_mlp.routed.routed.0.gate_proj.weight",
            sparse,
        ),
        missing(
            "model.layers.0.sparse_mlp.shared_experts.up_proj.weight",
            sparse,
        ),
        missing(
            "model.layers.1.sparse_mlp.routed.correction_bias",
            "noaux_tc selection bias",
        ),
        missing(
            "model.layers.1.dense_mlp.gate_proj.weight",
            "dense SwiGLU block",
        ),
    ];
    for expected in cases {
        let target = error_target(&expected);
        assert_eq!(
            model.write_tensor(&target, scalar()),
            Err(expected),
            "{target}"
        );
    }

    let mut tied_config = tiny_config();
    tied_config.tie_word_embeddings = true;
    let mut tied = DeepseekV2ForCausalLm::<TestBackend>::init(tied_config, &device).unwrap();
    assert_eq!(
        tied.write_tensor("lm_head.weight", scalar()),
        Err(missing(
            "lm_head.weight",
            "independent LM head for an untied checkpoint"
        ))
    );
}

/// Only the tied embedding-to-head alias is accepted, and only after its owner is installed.
#[test]
fn alias_requires_the_tied_installed_embedding_owner() {
    let device = Default::default();
    let alias = |target: &str, source: &str, reason: &str| DeepseekV2LoadError::InvalidAlias {
        target: target.into(),
        source_target: source.into(),
        reason: reason.into(),
    };
    let mut config = tiny_config();
    config.tie_word_embeddings = true;
    let mut tied = DeepseekV2ForCausalLm::<TestBackend>::init(config, &device).unwrap();
    for (target, source) in [
        ("lm_head.weight", "model.norm.weight"),
        ("model.norm.weight", "model.embed_tokens.weight"),
    ] {
        assert_eq!(
            tied.alias_tensor(target, source),
            Err(alias(
                target,
                source,
                "only the tied embedding-to-LM-head alias is supported"
            ))
        );
    }
    assert_eq!(
        tied.alias_tensor("lm_head.weight", "model.embed_tokens.weight"),
        Err(alias(
            "lm_head.weight",
            "model.embed_tokens.weight",
            "the embedding storage owner has not been installed"
        ))
    );
    tied.write_tensor(
        "model.embed_tokens.weight",
        TensorData::zeros::<f32, _>([32, 8]),
    )
    .unwrap();
    tied.alias_tensor("lm_head.weight", "model.embed_tokens.weight")
        .expect("the installed tied owner aliases the head");

    let mut untied = DeepseekV2ForCausalLm::<TestBackend>::init(tiny_config(), &device).unwrap();
    assert_eq!(
        untied.alias_tensor("lm_head.weight", "model.embed_tokens.weight"),
        Err(alias(
            "lm_head.weight",
            "model.embed_tokens.weight",
            "the configured model declares an independent LM head"
        ))
    );
}

/// Projections that carry a bias under `attention_bias`, in marker order.
const MLA_BIASED_PROJECTIONS: [&str; 3] = ["q_a_proj", "kv_a_proj_with_mqa", "o_proj"];

/// Distinct marker for an MLA projection bias target, `None` otherwise.
///
/// For `model.layers.{l}.self_attn.{projection}.bias` the marker is
/// `kind + 10 * l`, with `kind` 1..=3 in [`MLA_BIASED_PROJECTIONS`] order, so
/// a bias installed into another projection or another layer is visible.
fn mla_bias_marker(name: &str) -> Option<f32> {
    let rest = name.strip_prefix("model.layers.")?;
    let (layer, suffix) = rest.split_once('.')?;
    let projection = suffix.strip_prefix("self_attn.")?.strip_suffix(".bias")?;
    let kind = MLA_BIASED_PROJECTIONS
        .iter()
        .position(|candidate| *candidate == projection)?;
    Some(kind as f32 + 1.0 + 10.0 * layer.parse::<f32>().ok()?)
}

/// Biased low-rank-query attention installs each bias target into its own field and runs.
///
/// The contract adds `q_a_proj.bias`, `kv_a_proj_with_mqa.bias`, and
/// `o_proj.bias` to each layer. Each carries a distinct constant from
/// [`mla_bias_marker`], and reading every Burn bias back proves the
/// dispatcher routes it to its own projection in its own layer rather than
/// a same-shaped neighbor. The all-zero vocabulary projection makes the
/// forward logits exactly zero whatever the biases contribute upstream.
#[test]
fn biased_low_rank_query_targets_install_and_run() {
    let device = Default::default();
    let mut config = tiny_config();
    config.q_lora_rank = Some(4);
    config.attention_bias = true;
    let contract = config.checkpoint_contract(Default::default()).unwrap();
    let mut model = DeepseekV2ForCausalLm::<TestBackend>::init(config, &device).unwrap();
    let mut biases = 0;
    for expected in contract.expected_tensors() {
        let shape = expected
            .shape
            .iter()
            .map(|&value| value as usize)
            .collect::<Vec<_>>();
        let data = match mla_bias_marker(&expected.name) {
            Some(marker) => {
                biases += 1;
                TensorData::full(shape, marker)
            }
            None => {
                assert!(!expected.name.ends_with(".bias"), "{}", expected.name);
                TensorData::zeros::<f32, _>(shape)
            }
        };
        model
            .write_tensor(&expected.name, data)
            .unwrap_or_else(|error| panic!("{}: {error}", expected.name));
    }
    assert_eq!(biases, 3 * 2);
    for (index, layer) in model.model.layers.iter().enumerate() {
        let attention = &layer.self_attn;
        let projections = [
            attention
                .q_a_proj
                .as_ref()
                .expect("a low-rank query owns a down-projection"),
            &attention.kv_a_proj_with_mqa,
            &attention.o_proj,
        ];
        for (kind, projection) in projections.into_iter().enumerate() {
            let expected = kind as f32 + 1.0 + 10.0 * index as f32;
            let values = projection
                .bias
                .as_ref()
                .expect("a biased projection owns a bias")
                .val()
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            assert!(!values.is_empty());
            assert!(
                values.iter().all(|&value| value == expected),
                "layer {index} {} holds {values:?}, expected {expected}",
                MLA_BIASED_PROJECTIONS[kind]
            );
        }
    }
    let output = model
        .forward(
            CausalLmInput {
                token_ids: Tensor::<TestBackend, 2, Int>::from_ints([[1, 2]], &device),
                token_mask: None,
                position_ids: None,
            },
            &ForwardOptions::default(),
        )
        .unwrap();
    assert!(
        output
            .logits
            .into_data()
            .iter::<f32>()
            .all(|value| value == 0.0)
    );
}

/// A sink rejection during streaming is an execution failure with partial diagnostics.
///
/// The checkpoint matches the configuration's contract, so planning succeeds;
/// removing block 1's expert bank afterwards makes the sink reject its first
/// sparse tensor. Configuration and discovery failures carry no execution
/// diagnostics.
#[test]
fn loader_distinguishes_configuration_planning_and_execution_failures() {
    let device = Default::default();
    let config = tiny_config();
    let contract = config.checkpoint_contract(Default::default()).unwrap();
    let temp = TempDir::new().unwrap();
    write_checkpoint(temp.path(), &contract, |_| {});

    let mut model = DeepseekV2ForCausalLm::<TestBackend>::init(config.clone(), &device).unwrap();
    model.model.layers[1].sparse_mlp = None;
    let error = model
        .load_checkpoint(temp.path(), &LoadOptions::default())
        .expect_err("the sink cannot install the expert bank");
    let failure = error
        .execution_failure()
        .expect("execution reached the sink");
    let target = failure.failed_target.as_deref().expect("failed target");
    assert!(target.starts_with("model.layers.1.sparse_mlp."), "{target}");
    assert!(matches!(
        &failure.cause,
        crate::checkpoint::ExecutionFailureCause::Sink(DeepseekV2LoadError::MissingComponent {
            component: "sparse routed/shared expert block",
            ..
        })
    ));

    let mut model = DeepseekV2ForCausalLm::<TestBackend>::init(config.clone(), &device).unwrap();
    model.model.config.topk_group = model.model.config.n_group.map(|groups| groups + 1);
    let error = model
        .load_checkpoint(temp.path(), &LoadOptions::default())
        .expect_err("an invalid configuration has no contract");
    assert!(matches!(
        &error,
        DeepseekV2CheckpointLoadError::Config(config) if config.field == "topk_group"
    ));
    assert!(error.execution_failure().is_none());

    let empty = TempDir::new().unwrap();
    let mut model = DeepseekV2ForCausalLm::<TestBackend>::init(config, &device).unwrap();
    let error = model
        .load_checkpoint(empty.path(), &LoadOptions::default())
        .expect_err("an empty directory has no checkpoint");
    assert!(matches!(
        error,
        DeepseekV2CheckpointLoadError::Checkpoint(_)
    ));
    assert!(error.execution_failure().is_none());
}

/// A tied configuration whose model nevertheless owns an independent head rejects the alias.
#[test]
fn tied_alias_rejects_a_model_that_owns_a_head() {
    let device = Default::default();
    let mut config = tiny_config();
    config.tie_word_embeddings = true;
    let mut tied = DeepseekV2ForCausalLm::<TestBackend>::init(config, &device).unwrap();
    let untied = DeepseekV2ForCausalLm::<TestBackend>::init(tiny_config(), &device).unwrap();
    tied.lm_head = untied.lm_head;
    tied.write_tensor(
        "model.embed_tokens.weight",
        TensorData::zeros::<f32, _>([32, 8]),
    )
    .unwrap();
    assert_eq!(
        tied.alias_tensor("lm_head.weight", "model.embed_tokens.weight"),
        Err(DeepseekV2LoadError::InvalidAlias {
            target: "lm_head.weight".into(),
            source_target: "model.embed_tokens.weight".into(),
            reason: "the configured model declares an independent LM head".into(),
        })
    );
}

/// `load_checkpoint_with` under the (empty) family options equals `load_checkpoint`.
#[test]
fn load_checkpoint_with_default_options_matches_load_checkpoint() {
    let device = Default::default();
    let config = tiny_config();
    let contract = config
        .checkpoint_contract(DeepseekV2CheckpointOptions::default())
        .unwrap();
    let temp = TempDir::new().unwrap();
    write_checkpoint(temp.path(), &contract, |_| {});
    let detected = DeepseekV2ForCausalLm::<TestBackend>::init(config.clone(), &device)
        .unwrap()
        .load_checkpoint(temp.path(), &LoadOptions::default())
        .unwrap();
    let explicit = DeepseekV2ForCausalLm::<TestBackend>::init(config, &device)
        .unwrap()
        .load_checkpoint_with(
            temp.path(),
            &LoadOptions::default(),
            DeepseekV2CheckpointOptions::default(),
        )
        .unwrap();
    assert!(explicit.report.is_strictly_valid());
    assert_eq!(explicit.report, detected.report);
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
        |parameter, data| install("model.layers.0.self_attn.o_proj.weight", parameter, data),
    );
}
