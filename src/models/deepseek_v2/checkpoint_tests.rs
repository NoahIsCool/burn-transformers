//! DeepSeek checkpoint inventory, expert mappings, and strict shape-validation regressions.

use std::{collections::BTreeMap, ops::RangeInclusive};

use crate::{checkpoint::TensorOperation, models::config::ModelConfig};

use super::*;

/// The pinned Lite topology has exactly the official 5,291 tensor entries.
#[test]
fn pinned_lite_inventory_count_and_shapes_are_exact() {
    let config = DeepseekV2Config::default();
    let contract = config
        .checkpoint_contract(DeepseekV2CheckpointOptions::default())
        .unwrap();
    assert_eq!(contract.expected_tensors().len(), 5_291);
    let shared = contract
        .expected_tensors()
        .iter()
        .find(|tensor| tensor.name == "model.layers.1.sparse_mlp.shared_experts.gate_proj.weight")
        .unwrap();
    assert_eq!(shared.shape, vec![2816, 2048]);
    let kv = contract
        .expected_tensors()
        .iter()
        .find(|tensor| tensor.name == "model.layers.0.self_attn.kv_b_proj.weight")
        .unwrap();
    assert_eq!(kv.shape, vec![4096, 512]);
}

/// Query-LoRA adds its three checkpoint components while direct Q uses one.
#[test]
fn optional_query_lora_changes_only_its_projection_contract() {
    let mut direct = DeepseekV2Config {
        num_hidden_layers: 2,
        n_routed_experts: 4,
        num_experts_per_tok: 2,
        first_k_dense_replace: 1,
        max_position_embeddings: 32,
        rope_scaling: None,
        ..Default::default()
    };
    let direct_count = direct
        .checkpoint_contract(Default::default())
        .unwrap()
        .expected_tensors()
        .len();
    direct.q_lora_rank = Some(6);
    let lora = direct.checkpoint_contract(Default::default()).unwrap();
    assert_eq!(lora.expected_tensors().len(), direct_count + 4);
    assert!(
        lora.mappings()
            .operations()
            .iter()
            .any(|operation| matches!(
                operation,
                TensorOperation::Map { source, target, .. }
                    if source.ends_with("q_a_layernorm.weight") && target == source
            ))
    );
}

/// `noaux_tc` requires exactly one F32 selection bias per sparse layer.
#[test]
fn noaux_routing_maps_one_correction_bias_per_sparse_layer() {
    let mut config = DeepseekV2Config::default();
    let baseline = config
        .checkpoint_contract(DeepseekV2CheckpointOptions::default())
        .unwrap()
        .expected_tensors()
        .len();
    config.scoring_func = super::super::DeepseekScoringFunction::Sigmoid;
    config.topk_method = DeepseekTopKMethod::NoAuxTc;
    let contract = config
        .checkpoint_contract(DeepseekV2CheckpointOptions::default())
        .unwrap();
    let sparse_layers = (0..config.num_hidden_layers)
        .filter(|&layer| config.is_moe_layer(layer))
        .count();
    assert_eq!(contract.expected_tensors().len(), baseline + sparse_layers);
    let bias = contract
        .expected_tensors()
        .iter()
        .find(|tensor| tensor.name == "model.layers.1.sparse_mlp.routed.correction_bias")
        .unwrap();
    assert_eq!(bias.shape, vec![64]);
    // It alone has a fixed type, so that a cast of the weights does not round it.
    for tensor in contract.expected_tensors() {
        let fixed = tensor.name.ends_with(".correction_bias");
        assert_eq!(
            tensor.dtype,
            fixed.then_some(TensorDType::F32),
            "{tensor:?}"
        );
    }
    assert!(
        contract
            .mappings()
            .operations()
            .iter()
            .any(|operation| matches!(
                operation,
                TensorOperation::Map { source, target, .. }
                    if source == "model.layers.1.mlp.gate.e_score_correction_bias"
                        && target == "model.layers.1.sparse_mlp.routed.correction_bias"
            ))
    );
    assert!(
        !contract
            .expected_tensors()
            .iter()
            .any(|tensor| tensor.name == "model.layers.0.sparse_mlp.routed.correction_bias")
    );
}

/// Biased attention adds the query-down, joint KV-A, and output biases per layer.
///
/// With a low-rank query, each layer gains `q_a_proj.bias` `[q_lora_rank]`,
/// `kv_a_proj_with_mqa.bias` `[kv_lora_rank + qk_rope_head_dim]`, and
/// `o_proj.bias` `[hidden_size]`; a direct query projection has no `q_a_proj`.
#[test]
fn attention_bias_adds_one_bias_per_biased_projection() {
    let unbiased = DeepseekV2Config {
        num_hidden_layers: 2,
        n_routed_experts: 4,
        num_experts_per_tok: 2,
        first_k_dense_replace: 1,
        max_position_embeddings: 32,
        rope_scaling: None,
        q_lora_rank: Some(6),
        ..Default::default()
    };
    let biased = DeepseekV2Config {
        attention_bias: true,
        ..unbiased.clone()
    };
    let count = |config: &DeepseekV2Config| {
        config
            .checkpoint_contract(DeepseekV2CheckpointOptions::default())
            .unwrap()
            .expected_tensors()
            .len()
    };
    assert_eq!(count(&biased), count(&unbiased) + 3 * 2);
    let contract = biased.checkpoint_contract(Default::default()).unwrap();
    let shape = |name: &str| {
        contract
            .expected_tensors()
            .iter()
            .find(|tensor| tensor.name == name)
            .unwrap_or_else(|| panic!("{name}"))
            .shape
            .clone()
    };
    assert_eq!(shape("model.layers.1.self_attn.q_a_proj.bias"), vec![6]);
    assert_eq!(
        shape("model.layers.1.self_attn.kv_a_proj_with_mqa.bias"),
        vec![512 + 64]
    );
    assert_eq!(shape("model.layers.0.self_attn.o_proj.bias"), vec![2048]);

    let direct = DeepseekV2Config {
        q_lora_rank: None,
        ..biased
    };
    // Per layer: the three low-rank query tensors become one direct `q_proj`,
    // and only the joint KV-A and output biases remain.
    let layers = 2;
    assert_eq!(
        count(&direct),
        count(&unbiased) - 3 * layers + layers + 2 * layers
    );
}

/// A validated topology whose fused query width overflows is a contract error.
///
/// Validation bounds each extent and the per-head sum, but not the products
/// `heads * width`; the checked dimension conversion names the first one.
#[test]
fn overflowing_fused_widths_are_contract_errors() {
    let config = DeepseekV2Config {
        num_attention_heads: 1 << (usize::BITS - 4),
        qk_nope_head_dim: 64,
        ..Default::default()
    };
    config
        .validate()
        .expect("each extent is individually valid");
    let error = config
        .checkpoint_contract(DeepseekV2CheckpointOptions::default())
        .expect_err("the fused query width does not fit usize");
    assert_eq!(error.architecture, "deepseek_v2");
    assert_eq!(error.field, "num_attention_heads * qk_head_dim");
    assert_eq!(error.reason, "dimension product overflows usize");
}

/// A stack without experts lists a dense MLP per layer, whatever its expert settings say.
///
/// Regression: such a stack was refused, although Transformers runs it and
/// public V3 files state it.
#[test]
fn a_stack_without_experts_lists_only_dense_blocks() {
    for base in [DeepseekV2Config::default(), DeepseekV2Config::deepseek_v3()] {
        let config = DeepseekV2Config {
            num_hidden_layers: 3,
            num_nextn_predict_layers: 0,
            first_k_dense_replace: 3,
            moe_intermediate_size: 0,
            n_shared_experts: 0,
            n_routed_experts: 0,
            num_experts_per_tok: 0,
            ..base
        };
        let contract = config.checkpoint_contract(Default::default()).unwrap();
        let names: Vec<_> = contract
            .expected_tensors()
            .iter()
            .map(|tensor| tensor.name.as_str())
            .collect();
        assert_eq!(Some(names.len()), config.checkpoint_tensor_count());
        let mlps = names.iter().filter(|name| name.contains("mlp."));
        assert_eq!(mlps.clone().count(), 3 * 3, "{names:?}");
        for name in mlps {
            assert!(name.contains(".dense_mlp."), "{name}");
        }
    }
}

/// The validation-time count equals the contract's length for every optional branch.
///
/// Validation bounds the inventory with [`DeepseekV2Config::checkpoint_tensor_count`]
/// before building it, so the formula must track the builder exactly.
#[test]
fn tensor_count_matches_the_contract_for_every_branch() {
    let base = DeepseekV2Config {
        num_hidden_layers: 3,
        n_routed_experts: 4,
        num_experts_per_tok: 2,
        first_k_dense_replace: 1,
        max_position_embeddings: 32,
        rope_scaling: None,
        ..Default::default()
    };
    let mut noaux = base.clone();
    noaux.scoring_func = super::super::DeepseekScoringFunction::Sigmoid;
    noaux.topk_method = DeepseekTopKMethod::NoAuxTc;
    let configs = [
        base.clone(),
        DeepseekV2Config {
            q_lora_rank: Some(6),
            ..base.clone()
        },
        DeepseekV2Config {
            attention_bias: true,
            q_lora_rank: Some(6),
            ..base.clone()
        },
        DeepseekV2Config {
            attention_bias: true,
            moe_layer_freq: 2,
            ..base.clone()
        },
        DeepseekV2Config {
            first_k_dense_replace: 3,
            ..base.clone()
        },
        DeepseekV2Config {
            moe_layer_freq: 5,
            ..base.clone()
        },
        noaux,
        DeepseekV2Config::default(),
    ];
    for config in configs {
        let Ok(contract) = config.checkpoint_contract(Default::default()) else {
            panic!("{config:?}");
        };
        assert_eq!(
            config.checkpoint_tensor_count(),
            Some(contract.expected_tensors().len())
        );
    }
}

/// Layers times experts beyond the artifact limit fail validation before any contract exists.
///
/// Regression for CFG-COUNT-1: `n_routed_experts = 2^40` and
/// `num_hidden_layers = 2^40` both passed validation.
#[test]
fn expert_inventories_beyond_the_artifact_limit_are_rejected_before_listing() {
    use crate::models::config::{MAX_CHECKPOINT_TENSORS, MAX_EXPERTS, MAX_LAYERS};

    let config = DeepseekV2Config {
        n_routed_experts: MAX_EXPERTS,
        n_group: Some(1),
        topk_group: Some(1),
        ..Default::default()
    };
    assert!(config.checkpoint_tensor_count().unwrap() > MAX_CHECKPOINT_TENSORS);
    let error = config.checkpoint_contract(Default::default()).unwrap_err();
    assert_eq!(error.field, "n_routed_experts");
    for (layers, experts, field) in [
        (1 << 40, 64, "num_hidden_layers"),
        (MAX_LAYERS + 1, 64, "num_hidden_layers"),
        (27, 1 << 40, "n_routed_experts"),
        (27, usize::MAX, "n_routed_experts"),
    ] {
        let error = DeepseekV2Config {
            num_hidden_layers: layers,
            n_routed_experts: experts,
            n_group: Some(1),
            topk_group: Some(1),
            ..Default::default()
        }
        .validate()
        .unwrap_err();
        assert_eq!(error.field, field, "{layers} {experts}");
    }
}

/// Every tensor of `moonshotai/Moonlight-16B-A3B` at `476b36a473d4467f94469414bef6cee75c9c8172`.
///
/// A line holds the numbers of the layers, those of the experts, the shape,
/// and the name, in which `{}` stands for the two numbers.
const MOONLIGHT: &str = "\
0-0 0-0 163840,2048 lm_head.weight
0-0 0-0 163840,2048 model.embed_tokens.weight
0-26 0-0 2048 model.layers.{}.input_layernorm.weight
0-0 0-0 2048,11264 model.layers.{}.mlp.down_proj.weight
0-0 0-0 11264,2048 model.layers.{}.mlp.gate_proj.weight
0-0 0-0 11264,2048 model.layers.{}.mlp.up_proj.weight
0-26 0-0 2048 model.layers.{}.post_attention_layernorm.weight
0-26 0-0 512 model.layers.{}.self_attn.kv_a_layernorm.weight
0-26 0-0 576,2048 model.layers.{}.self_attn.kv_a_proj_with_mqa.weight
0-26 0-0 4096,512 model.layers.{}.self_attn.kv_b_proj.weight
0-26 0-0 2048,2048 model.layers.{}.self_attn.o_proj.weight
0-26 0-0 3072,2048 model.layers.{}.self_attn.q_proj.weight
0-26 0-0 64 model.layers.{}.self_attn.rotary_emb.inv_freq
1-26 0-63 2048,1408 model.layers.{}.mlp.experts.{}.down_proj.weight
1-26 0-63 1408,2048 model.layers.{}.mlp.experts.{}.gate_proj.weight
1-26 0-63 1408,2048 model.layers.{}.mlp.experts.{}.up_proj.weight
1-26 0-0 64 model.layers.{}.mlp.gate.e_score_correction_bias
1-26 0-0 64,2048 model.layers.{}.mlp.gate.weight
1-26 0-0 2048,2816 model.layers.{}.mlp.shared_experts.down_proj.weight
1-26 0-0 2816,2048 model.layers.{}.mlp.shared_experts.gate_proj.weight
1-26 0-0 2816,2048 model.layers.{}.mlp.shared_experts.up_proj.weight
0-0 0-0 2048 model.norm.weight";

/// Every tensor of `deepseek-ai/DeepSeek-V3` at `e815299b0bcbac849fa540c768ef21845365c9eb`, without FP8 scales.
///
/// The published files hold most matrices in FP8, each with a second tensor
/// `*.weight_scale_inv`. Those 45,808 scales are a matter of storage and are
/// left out here. The lines are written as in [`MOONLIGHT`].
const DEEPSEEK_V3: &str = "\
0-0 0-0 129280,7168 lm_head.weight
0-0 0-0 129280,7168 model.embed_tokens.weight
0-61 0-0 7168 model.layers.{}.input_layernorm.weight
0-2 0-0 7168,18432 model.layers.{}.mlp.down_proj.weight
0-2 0-0 18432,7168 model.layers.{}.mlp.gate_proj.weight
0-2 0-0 18432,7168 model.layers.{}.mlp.up_proj.weight
0-61 0-0 7168 model.layers.{}.post_attention_layernorm.weight
0-61 0-0 512 model.layers.{}.self_attn.kv_a_layernorm.weight
0-61 0-0 576,7168 model.layers.{}.self_attn.kv_a_proj_with_mqa.weight
0-61 0-0 32768,512 model.layers.{}.self_attn.kv_b_proj.weight
0-61 0-0 7168,16384 model.layers.{}.self_attn.o_proj.weight
0-61 0-0 1536 model.layers.{}.self_attn.q_a_layernorm.weight
0-61 0-0 1536,7168 model.layers.{}.self_attn.q_a_proj.weight
0-61 0-0 24576,1536 model.layers.{}.self_attn.q_b_proj.weight
3-61 0-255 7168,2048 model.layers.{}.mlp.experts.{}.down_proj.weight
3-61 0-255 2048,7168 model.layers.{}.mlp.experts.{}.gate_proj.weight
3-61 0-255 2048,7168 model.layers.{}.mlp.experts.{}.up_proj.weight
3-61 0-0 256 model.layers.{}.mlp.gate.e_score_correction_bias
3-61 0-0 256,7168 model.layers.{}.mlp.gate.weight
3-61 0-0 7168,2048 model.layers.{}.mlp.shared_experts.down_proj.weight
3-61 0-0 2048,7168 model.layers.{}.mlp.shared_experts.gate_proj.weight
3-61 0-0 2048,7168 model.layers.{}.mlp.shared_experts.up_proj.weight
61-61 0-0 7168,14336 model.layers.{}.eh_proj.weight
61-61 0-0 129280,7168 model.layers.{}.embed_tokens.weight
61-61 0-0 7168 model.layers.{}.enorm.weight
61-61 0-0 7168 model.layers.{}.hnorm.weight
61-61 0-0 129280,7168 model.layers.{}.shared_head.head.weight
61-61 0-0 7168 model.layers.{}.shared_head.norm.weight
0-0 0-0 7168 model.norm.weight";

/// Lists every name of a table with its shape.
fn listed(table: &str) -> BTreeMap<String, Vec<u64>> {
    let numbers = |range: &str| -> RangeInclusive<usize> {
        let (first, last) = range.split_once('-').unwrap();
        first.parse().unwrap()..=last.parse().unwrap()
    };
    let mut tensors = BTreeMap::new();
    for line in table.lines() {
        let [layers, experts, shape, pattern] = line.split(' ').collect::<Vec<_>>()[..] else {
            panic!("four columns: {line}");
        };
        let shape: Vec<u64> = shape.split(',').map(|size| size.parse().unwrap()).collect();
        for layer in numbers(layers) {
            for expert in numbers(experts) {
                let name = pattern.replacen("{}", &layer.to_string(), 1).replacen(
                    "{}",
                    &expert.to_string(),
                    1,
                );
                let previous = tensors.insert(name, shape.clone());
                assert_eq!(previous, None, "{line} repeats a name");
            }
        }
    }
    tensors
}

/// The contracts of Moonlight and DeepSeek-V3 name exactly the tensors of the published files.
///
/// Name patterns, shapes, and totals come from the headers of the SafeTensors
/// files. What the language model does not read is skipped by name: the 27
/// rotary frequency tensors of Moonlight, and the 788 weights of V3's draft
/// layer. No skipped name covers a tensor that the model needs.
#[test]
fn published_v3_files_match_the_contract() {
    let read = |text| DeepseekV2Config::from_json_str(text).unwrap();
    for (config, table, tensors, skipped) in [
        (
            read(include_str!(
                "../../../tests/fixtures/moonlight_16b_a3b.json"
            )),
            MOONLIGHT,
            5_344,
            27,
        ),
        (
            read(include_str!("../../../tests/fixtures/deepseek_v3.json")),
            DEEPSEEK_V3,
            91_991 - 45_808,
            788,
        ),
    ] {
        let contract = config.checkpoint_contract(Default::default()).unwrap();
        let shapes: BTreeMap<_, _> = contract
            .expected_tensors()
            .iter()
            .map(|tensor| (tensor.name.as_str(), &tensor.shape))
            .collect();
        let excepted = |name: &str| {
            contract
                .allow_unexpected()
                .iter()
                .any(|matcher| matcher.matches(name))
        };
        let mut published = listed(table);
        assert_eq!(published.len(), tensors);
        for operation in contract.mappings().operations() {
            let TensorOperation::Map { source, target, .. } = operation else {
                panic!("an untied model only renames tensors: {operation:?}");
            };
            assert_eq!(
                published.remove(source).as_ref(),
                Some(shapes[target.as_str()]),
                "{source}"
            );
        }
        assert_eq!(published.len(), skipped);
        for (name, _) in published {
            assert!(excepted(&name), "{name}");
        }
        assert!(!excepted("model.layers.0.input_layernorm.weight"));
        assert!(!excepted(
            "model.layers.0.self_attn.rotary_emb.inv_freq.weight"
        ));
        let last = config.num_hidden_layers - 1;
        assert!(!excepted(&format!("model.layers.{last}.mlp.gate.weight")));
        assert!(!excepted("model.layers.610.input_layernorm.weight"));
    }
}
