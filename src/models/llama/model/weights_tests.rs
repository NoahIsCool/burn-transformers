//! Llama-family parameters against the activations and the logits of a run.

use super::*;
use crate::models::{
    llama::{
        LlamaVariant,
        model::test_support::{B as TestBackend, tiny_config},
    },
    shared::weight_conformance::{Anatomy, assert_causal_weights_explain, varied_parameters},
};

/// Every variant: tied and independent heads, biases, Q/K norms, and output norms.
#[test]
fn parameters_explain_every_activation() {
    for variant in LlamaVariant::ALL {
        let config = tiny_config(variant);
        let model = LlamaForCausalLm::<TestBackend>::init(config, &Default::default()).unwrap();
        let model = varied_parameters(model, 5);
        let mut anatomy = Anatomy::dense(3);
        anatomy.query_key_norm = matches!(variant, LlamaVariant::Qwen3 | LlamaVariant::Olmo2);
        assert_causal_weights_explain(&model, &anatomy);
    }
}

/// OLMo 2 normalizes what a branch writes, every other variant what it reads.
#[test]
fn norms_say_where_they_act() {
    for variant in LlamaVariant::ALL {
        let config = tiny_config(variant);
        let model = LlamaForCausalLm::<TestBackend>::init(config, &Default::default()).unwrap();
        for component in [Layer::decoder(1).attention(), Layer::decoder(1).mlp()] {
            let norms = model.norms(component).unwrap();
            let writes = variant == LlamaVariant::Olmo2;
            assert_eq!(norms.output.is_some(), writes, "{variant:?}");
            assert_eq!(norms.input.is_some(), !writes, "{variant:?}");
            assert!(norms.sum.is_none(), "{variant:?}");
        }
    }
}
