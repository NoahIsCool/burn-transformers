//! Checks the parts on tiny random models that have biases and uneven norms.

use burn::{
    module::{Module, ModuleMapper, Param},
    tensor::{Int, backend::Backend},
};

use super::*;

/// A Llama with biases in its attentions and MLPs.
const TINY_LLAMA: &str = r#"{"model_type": "llama", "vocab_size": 32, "hidden_size": 16,
    "intermediate_size": 24, "num_hidden_layers": 3, "num_attention_heads": 4,
    "num_key_value_heads": 2, "max_position_embeddings": 32, "attention_bias": true,
    "mlp_bias": true}"#;

/// Makes the elements of every bias and norm scale differ, as training does.
struct UnevenVectors;

impl ModuleMapper<B> for UnevenVectors {
    /// Adds a wave to a vector and leaves matrices alone.
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        if D != 1 {
            return param;
        }
        param.map(|vector| {
            let steps = 0..vector.dims()[0] as i64;
            let steps = Tensor::<B, 1, Int>::arange(steps, &vector.device()).float();
            let wave = (steps * 2.0).sin() * 0.8;
            vector.clone() + wave.reshape(vector.shape())
        })
    }
}

/// Builds a random model whose vectors are uneven.
fn tiny(config: &str) -> AutoCausalLm<B> {
    let device = Default::default();
    B::seed(&device, 1);
    let model = AutoCausalLm::from_config_json(config, &device).unwrap();
    model.map(&mut UnevenVectors)
}

/// Asks for two tokens after a prompt of four.
fn question() -> Question {
    let ids = [3, 17, 5, 9];
    Question {
        input: CausalLmInput::new(Tensor::from_ints([ids], &Default::default())),
        tokens: ids.map(|id| id.to_string()).to_vec(),
        answers: [11, 23],
        names: ["11".into(), "23".into()],
    }
}

/// With the output bias of every attention, the parts add up, before and after a norm.
#[test]
fn attention_biases_complete_the_sum() {
    let gemma = TINY_GEMMA.replacen('{', r#"{"attention_bias": true, "#, 1);
    for config in [TINY_LLAMA, &gemma] {
        let (model, question) = (tiny(config), question());
        // `new` panics if the parts miss a logit.
        let analysis = Analysis::new(&model, &question).unwrap();
        assert_eq!(analysis.biases.len(), 3);
        assert!(analysis.biases.iter().all(|part| part.preference() != 0.0));
        // The split by source token needs no such part: the bias is not the head's.
        for (index, head) in analysis.heads.iter().enumerate() {
            let sources = analysis.by_source_token(model.layer(index / 4), index % 4);
            let sum = sources.unwrap().iter().map(Part::preference).sum::<f32>();
            assert!((sum - head.preference()).abs() < 1e-4, "{}", head.name);
        }
    }
    let (model, question) = (tiny(TINY_GEMMA), question());
    assert!(Analysis::new(&model, &question).unwrap().biases.is_empty());
}

/// The promoted tokens are those whose logits the strongest neuron raises most.
#[test]
fn promoted_tokens_pass_the_norm_after_the_mlp() {
    let (model, question) = (tiny(TINY_GEMMA), question());
    let analysis = Analysis::new(&model, &question).unwrap();
    let mut norm_matters = false;
    for layer in (0..3).map(|index| model.layer(index)) {
        let (neurons, promoted) = analysis.by_neuron(layer).unwrap();
        let neuron = strongest(&neurons).unwrap();
        let point = layer.mlp_neurons().token(question.tokens.len() - 1);
        let mut hooks = Hooks::new();
        let values = hooks.capture(point);
        analysis.run(&mut hooks).unwrap();
        let value = rows(hooks.get(&values).unwrap()).narrow(1, neuron, 1);
        let output = model.mlp_weights(layer).unwrap().output;
        let written = output.narrow(0, neuron, 1) * value.sign();

        let top = |written: Tensor<B, 2>| {
            let one = Tensor::ones([1, 1], &written.device());
            let logits = model.readout().unwrap().component_logits(written, one);
            let (_, ids) = logits.unwrap().topk_with_indices(5, 1);
            ids.into_data().iter::<u32>().collect::<Vec<_>>()
        };
        let norm = model.norms(layer.mlp()).unwrap().output.unwrap();
        let one = Tensor::ones([1, 1], &written.device());
        assert_eq!(promoted, top(norm.share(written.clone(), one)), "{layer}");
        norm_matters |= promoted != top(written);
    }
    assert!(
        norm_matters,
        "the norm must matter for this test to mean anything"
    );
}
