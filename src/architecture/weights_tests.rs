//! Provided methods of [`ModelWeights`] and the macro that forwards all of them.

use burn::backend::Flex;

use super::*;
use crate::{Error, normalization::RmsNormConfig, readout::VocabularyHead};

/// Deterministic CPU backend.
type Cpu = Flex<f32, i32>;

/// Model whose every method fails with its own name.
struct Named;

/// Fails with the name of a method.
fn named<T>(method: &str) -> Result<T> {
    Err(Error::configuration("method", method))
}

impl ModelWeights<Cpu> for Named {
    /// Fails with its name.
    fn embedding_matrix(&self, _stack: Stack) -> Result<Tensor<Cpu, 2>> {
        named("embedding_matrix")
    }

    /// Fails with its name.
    fn position_matrix(&self, _stack: Stack) -> Result<Option<Tensor<Cpu, 2>>> {
        named("position_matrix")
    }

    /// Fails with its name.
    fn readout(&self) -> Result<Readout<'_, Cpu>> {
        named("readout")
    }

    /// Fails with its name.
    fn final_norm(&self, _stack: Stack) -> Result<Option<NormRef<'_, Cpu>>> {
        named("final_norm")
    }

    /// Fails with its name.
    fn norms(&self, _component: Component) -> Result<ComponentNorms<'_, Cpu>> {
        named("norms")
    }

    /// Fails with its name.
    fn attention_weights(&self, _attention: AttentionPoints) -> Result<AttentionWeights<Cpu>> {
        named("attention_weights")
    }

    /// Fails with its name.
    fn mlp_weights(&self, _layer: Layer) -> Result<MlpWeights<Cpu>> {
        named("mlp_weights")
    }

    /// Fails with its name.
    fn experts(&self, _layer: Layer) -> Result<ExpertsRef<'_, Cpu>> {
        named("experts")
    }
}

/// Wrapper that forwards to the model it holds.
struct Wrapper<B: Backend> {
    /// The model that answers.
    model: Box<dyn ModelWeights<B>>,
}

impl<B: Backend> ModelWeights<B> for Wrapper<B> {
    delegate_model_weights!(self => self.model);
}

/// The macro forwards every method, also those that the trait has a default for.
#[test]
fn a_wrapper_forwards_every_method() {
    let wrapper = Wrapper::<Cpu> {
        model: Box::new(Named),
    };
    let layer = Layer::decoder(0);
    for (method, result) in [
        (
            "embedding_matrix",
            wrapper.embedding_matrix(Stack::Decoder).map(|_| ()),
        ),
        (
            "position_matrix",
            wrapper.position_matrix(Stack::Decoder).map(|_| ()),
        ),
        ("readout", wrapper.readout().map(|_| ())),
        ("final_norm", wrapper.final_norm(Stack::Encoder).map(|_| ())),
        ("norms", wrapper.norms(layer.mlp()).map(|_| ())),
        (
            "attention_weights",
            wrapper
                .attention_weights(layer.self_attention())
                .map(|_| ()),
        ),
        ("mlp_weights", wrapper.mlp_weights(layer).map(|_| ())),
        ("experts", wrapper.experts(layer).map(|_| ())),
    ] {
        let Err(Error::Configuration { reason, .. }) = result else {
            panic!("{method} must reach the held model");
        };
        assert_eq!(reason, method);
    }
}

/// Smallest implementation: a table that is tied to the vocabulary head, and one norm.
struct Tied {
    /// The table.
    embedding: burn::nn::Embedding<Cpu>,
    /// The final norm.
    norm: crate::normalization::RmsNorm<Cpu>,
}

impl ModelWeights<Cpu> for Tied {
    /// The table.
    fn embedding_matrix(&self, stack: Stack) -> Result<Tensor<Cpu, 2>> {
        decoder_only(stack)?;
        Ok(self.embedding.weight.val())
    }

    /// The norm and the table.
    fn readout(&self) -> Result<Readout<'_, Cpu>> {
        let head = VocabularyHead::Tied(&self.embedding);
        Ok(Readout::new(Some((&self.norm).into()), head))
    }

    /// No blocks.
    fn norms(&self, component: Component) -> Result<ComponentNorms<'_, Cpu>> {
        named(&component.to_string())
    }

    /// No blocks.
    fn attention_weights(&self, attention: AttentionPoints) -> Result<AttentionWeights<Cpu>> {
        named(&attention.layer().to_string())
    }

    /// No blocks.
    fn mlp_weights(&self, layer: Layer) -> Result<MlpWeights<Cpu>> {
        named(&layer.to_string())
    }
}

/// Without overriding them, a decoder has no positions, no experts, and the readout's norm.
#[test]
fn defaults_describe_a_decoder_without_experts() {
    let device = Default::default();
    let model = Tied {
        embedding: burn::nn::EmbeddingConfig::new(5, 4).init(&device),
        norm: RmsNormConfig::new(4).init(&device).unwrap(),
    };
    assert!(model.position_matrix(Stack::Decoder).unwrap().is_none());
    let norm = model.final_norm(Stack::Decoder).unwrap().expect("a norm");
    assert_eq!(norm.width(), 4);
    let error = model.final_norm(Stack::Encoder).unwrap_err();
    assert!(error.to_string().contains("no encoder"), "{error}");
    let error = model.experts(Layer::decoder(2)).unwrap_err();
    assert!(error.to_string().contains("has no experts"), "{error}");
}
