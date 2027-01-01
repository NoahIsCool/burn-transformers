//! Nemotron-H parameters against the activations and the logits of a run.

use burn::tensor::activation;

use super::*;
use crate::models::{
    nemotron_h::model::tests::tiny_config,
    shared::weight_conformance::{Anatomy, assert_causal_weights_explain, varied_parameters},
};

/// Deterministic CPU backend.
type TestBackend = burn::backend::Flex<f32, i32>;

/// Mamba-2, attention, MLP, and experts in four blocks with one branch each.
#[test]
fn parameters_explain_every_activation() {
    for (latent, bias) in [
        (None, false),
        (Some(5), false),
        (None, true),
        (Some(5), true),
    ] {
        let mut config = tiny_config(false);
        config.moe_latent_size = latent;
        config.mlp_bias = bias;
        config.attention_bias = bias;
        config.routed_scaling_factor = 1.5;
        let model = NemotronHForCausalLm::<TestBackend>::init(config, &Default::default()).unwrap();
        let model = varied_parameters(model, 11);
        let mut anatomy = Anatomy::dense(4);
        anatomy.heads = vec![1];
        (anatomy.mlps, anatomy.experts) = (vec![2], vec![3]);
        // Squared ReLU, without a gate.
        anatomy.unit = |content, gate| {
            assert!(gate.is_none());
            activation::relu(content).powi_scalar(2)
        };
        anatomy.route = Box::new(|layer, input| {
            let BlockMixer::Moe(moe) = model.block(layer).unwrap().mixer().unwrap() else {
                panic!("{layer} has experts");
            };
            let output = moe.forward(input).unwrap();
            (output.selected_experts, output.selected_weights)
        });
        assert_causal_weights_explain(&model, &anatomy);
    }
}

/// Every block says which of the two branches it lacks.
#[test]
fn blocks_name_the_branch_they_lack() {
    let model = NemotronHForCausalLm::<TestBackend>::init(tiny_config(false), &Default::default());
    let model = model.unwrap();
    let mamba = model.attention_weights(Layer::decoder(0).self_attention());
    assert!(mamba.unwrap_err().to_string().contains("Mamba-2"));
    for (error, reason) in [
        (
            model.norms(Layer::decoder(0).mlp()).unwrap_err(),
            "has no MLP",
        ),
        (
            model.mlp_weights(Layer::decoder(1)).unwrap_err(),
            "has no MLP",
        ),
        (
            model.norms(Layer::decoder(2).attention()).unwrap_err(),
            "has no sequence mixer",
        ),
        (model.mlp_weights(Layer::decoder(3)).unwrap_err(), "experts"),
        (model.experts(Layer::decoder(2)).unwrap_err(), "mlp_weights"),
    ] {
        assert!(error.to_string().contains(reason), "{error}");
    }
}
