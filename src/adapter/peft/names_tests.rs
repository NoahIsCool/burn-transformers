//! Tensor names of adapter files and the order of nested wrappers.

use proptest::prelude::*;

use super::*;

/// Names are taken apart with and without prefix, adapter name and wrappers.
#[test]
fn factor_names_are_taken_apart() {
    let q_proj = "model.layers.0.self_attn.q_proj";
    let experts = "model.layers.1.mlp.experts";
    for (tensor, owner, depth, factor, adapter) in [
        (
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
            q_proj,
            0,
            Factor::A,
            None,
        ),
        (
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight",
            q_proj,
            0,
            Factor::B,
            Some("default"),
        ),
        (
            "model.layers.0.self_attn.q_proj.lora_B.weight",
            q_proj,
            0,
            Factor::B,
            None,
        ),
        (
            "base_model.model.model.layers.1.mlp.experts.base_layer.lora_A.weight",
            experts,
            1,
            Factor::A,
            None,
        ),
        (
            "base_model.model.model.layers.1.mlp.experts.base_layer.base_layer.lora_B.x.weight",
            experts,
            2,
            Factor::B,
            Some("x"),
        ),
        (
            "lm_head.lora_A.weight.weight",
            "lm_head",
            0,
            Factor::A,
            Some("weight"),
        ),
    ] {
        let expected = FactorName {
            owner,
            depth,
            factor,
            adapter,
        };
        assert_eq!(FactorName::parse(tensor).unwrap(), expected, "{tensor}");
    }
}

/// Every other tensor is refused, with the reason if the kind is known.
#[test]
fn other_tensors_are_refused() {
    for (tensor, reason) in [
        (
            "base_model.model.model.embed_tokens.lora_embedding_A",
            "token embeddings",
        ),
        ("base_model.model.q_proj.lora_magnitude_vector", "DoRA"),
        (
            "base_model.model.q_proj.lora_magnitude_vector.default.weight",
            "DoRA",
        ),
        ("base_model.model.q_proj.lora_B.bias", "lora_bias"),
        (
            "base_model.model.embed.token_adapter.trainable_tokens_delta",
            "rows of the token",
        ),
        ("base_model.model.q_proj.base_layer.weight", "no factor"),
        ("base_model.model.q_proj.base_layer.bias", "no factor"),
        ("base_model.model.lm_head.weight", "no factor"),
        ("base_model.model.lora_A.weight", "no factor"),
        ("base_model.model.q_proj.lora_A", "no factor"),
        ("base_model.model.q_proj.lora_Aweight", "no factor"),
        ("base_model.model.q_proj.lora_A.a.b.weight", "no factor"),
        ("base_model.model.q_proj_lora_A.weight", "no factor"),
        ("base_model.model.base_layer.lora_A.weight", ""),
        ("", "no factor"),
    ] {
        let parsed = FactorName::parse(tensor);
        if reason.is_empty() {
            // A module may have the name of PEFT's wrapped one.
            assert_eq!(parsed.unwrap().owner, "base_layer");
            continue;
        }
        let error = parsed.unwrap_err().to_string();
        assert!(error.contains(tensor), "{error}");
        assert!(error.contains(reason), "{tensor}: {error}");
    }
}

/// Several parameters of one owner are wrapped in the order of their registration.
#[test]
fn wrappers_follow_the_registration() {
    for (parameters, expected) in [
        (vec!["down_proj"], vec!["down_proj"]),
        (vec!["anything"], vec!["anything"]),
        (
            vec!["down_proj", "gate_up_proj"],
            vec!["gate_up_proj", "down_proj"],
        ),
        (
            vec!["gate_up_proj", "down_proj"],
            vec!["gate_up_proj", "down_proj"],
        ),
        (vec!["down_proj", "up_proj"], vec!["up_proj", "down_proj"]),
    ] {
        assert_eq!(wrapping_order("experts", parameters).unwrap(), expected);
    }
    let error = wrapping_order("mlp.experts", vec!["down_proj", "other"])
        .unwrap_err()
        .to_string();
    assert!(error.contains("mlp.experts.other"), "{error}");
    assert_eq!((wrappers(0, 2), wrappers(1, 2), wrappers(0, 1)), (1, 0, 0));
}

proptest! {
    /// Written names are read back as they were meant.
    #[test]
    fn written_names_are_read_back(
        owner in "[a-z_]{1,8}(\\.[a-z0-9_]{1,8}){0,4}",
        depth in 0_usize..3,
        first in any::<bool>(),
    ) {
        prop_assume!(!owner.ends_with("base_layer") && !owner.starts_with(PREFIX));
        let factor = if first { Factor::A } else { Factor::B };
        let name = factor_name(&owner, depth, factor);
        let expected = FactorName { owner: &owner, depth, factor, adapter: None };
        prop_assert_eq!(FactorName::parse(&name).unwrap(), expected);
    }

    /// No name makes the parser panic.
    #[test]
    fn arbitrary_names_never_panic(name in "[a-z.]{0,6}(lora_[AB])?[a-z.]{0,6}(\\.weight)?") {
        let _ = FactorName::parse(&name);
    }
}
