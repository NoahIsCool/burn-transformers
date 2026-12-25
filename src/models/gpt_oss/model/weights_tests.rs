//! gpt-oss parameters against the activations and the logits of a run.

use burn::tensor::activation;

use super::*;
use crate::models::{
    gpt_oss::model::test_support::{B as TestBackend, tiny_config},
    shared::weight_conformance::{Anatomy, assert_causal_weights_explain, varied_parameters},
};

/// Biased attention with sinks, a biased router, and experts with clamped units.
#[test]
fn parameters_explain_every_activation() {
    let model = GptOssForCausalLm::<TestBackend>::init(tiny_config(), &Default::default()).unwrap();
    let model = varied_parameters(model, 10);
    let mut anatomy = Anatomy::dense(3);
    (anatomy.mlps, anatomy.experts) = (Vec::new(), vec![0, 1, 2]);
    // YaRN multiplies every rotation by `1 + 0.1 ln(factor)`, here with the factor 4.
    anatomy.rotation_scale = 1.0 + 0.1 * 4.0_f64.ln();
    anatomy.unit = |content, gate| {
        let gate = gate.expect("a gated unit").clamp_max(7.0);
        let sharp = activation::sigmoid(gate.clone() * 1.702);
        (content.clamp(-7.0, 7.0) + 1.0) * gate * sharp
    };
    anatomy.route = Box::new(|layer, input| {
        let mlp = &model.model.layers[layer.index()].mlp;
        let [batch, tokens, channels] = input.dims();
        let flat = input.reshape([batch * tokens, channels]);
        let scores = flat.matmul(mlp.router.weight.val())
            + mlp.router.bias.as_ref().expect("a bias").val().unsqueeze();
        // The reference takes the softmax of the chosen scores only.
        let (chosen, ids) = scores.topk_with_indices(2, 1);
        let shape = [batch, tokens, 2];
        (
            ids.reshape(shape),
            activation::softmax(chosen, 1).reshape(shape),
        )
    });
    assert_causal_weights_explain(&model, &anatomy);
}
