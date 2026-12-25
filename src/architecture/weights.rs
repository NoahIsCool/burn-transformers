//! A model's parameters by their role, whatever its family calls them.
//!
//! Hooks show what a model computes for one input. Its parameters show what it does for
//! every input: which direction a head reads and which it writes, what a neuron
//! promotes, how one block's output arrives at the next. [`ModelWeights`] returns them in
//! one layout for all families. Hidden states are rows, so a matrix that is applied to
//! them stands on their right, `y = x W`, and its shape is `[input, output]`.

use burn::tensor::{Tensor, backend::Backend};

use crate::{
    Result,
    attention::AttentionWeights,
    feed_forward::MlpWeights,
    intervention::{AttentionPoints, Component, Layer, Stack},
    models::shared::weights::{decoder_only, no_experts},
    moe::ExpertsRef,
    normalization::NormRef,
    readout::Readout,
};

/// The norms around one branch `F` of a residual block, borrowed from the model.
///
/// With all three the residual stream `x` would become `sum(x + output(F(input(x))))`. A
/// norm that the block does not have is `None`; a block has `input` or `sum` or neither.
#[derive(Debug)]
pub struct ComponentNorms<'a, B: Backend> {
    /// Normalizes the residual stream for the branch; its divisors are emitted at
    /// [`Component::norm_scale`].
    pub input: Option<NormRef<'a, B>>,
    /// Normalizes what the branch computed, before it is added to the residual stream;
    /// its divisors are emitted at [`Component::post_norm_scale`].
    pub output: Option<NormRef<'a, B>>,
    /// Normalizes the residual stream after the branch was added to it; its divisors are
    /// emitted at [`Component::norm_scale`].
    pub sum: Option<NormRef<'a, B>>,
}

impl<B: Backend> Default for ComponentNorms<'_, B> {
    /// Describes a branch without any norm.
    fn default() -> Self {
        Self {
            input: None,
            output: None,
            sum: None,
        }
    }
}

impl<B: Backend> Clone for ComponentNorms<'_, B> {
    /// Borrows the same norms again.
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for ComponentNorms<'_, B> {}

/// Access to the parameters of a model by their role.
///
/// Every model of the crate implements it, as do the automatic loaders'
/// [`AutoCausalLm`](crate::models::AutoCausalLm) and
/// [`AutoSeq2SeqLm`](crate::models::AutoSeq2SeqLm). Addresses are those of the
/// activations, so weights and captures go together:
///
/// ```
/// use burn::{backend::Flex, tensor::{Tensor, backend::Backend}};
/// use transformers::{
///     AutoCausalLm, CausalLmInput, ForwardOptions,
///     architecture::{HookedModel, ModelWeights},
///     intervention::{Hooks, Layer, Stack},
///     operations::insert_axis,
/// };
///
/// /// How much each head of `layer` raises token `a` over token `b`, `[batch, head, token]`.
/// fn head_effects<B, M>(
///     model: &M,
///     input: CausalLmInput<B>,
///     layer: Layer,
///     [a, b]: [usize; 2],
/// ) -> transformers::Result<Tensor<B, 3>>
/// where
///     B: Backend,
///     M: HookedModel<B, Input = CausalLmInput<B>> + ModelWeights<B>,
/// {
///     let mut hooks = Hooks::new();
///     let heads = hooks.capture(layer.self_attention().head_output());
///     let divisor = hooks.capture(Stack::Decoder.final_norm_scale());
///     model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;
///     let logits = model.readout()?.token_logits(
///         hooks.get(&heads)?,                     // [batch, head, token, channel]
///         insert_axis(hooks.get(&divisor)?, 1),   // [batch, 1, token, 1]
///         &[a, b],
///     )?;
///     Ok((logits.clone().narrow(3, 0, 1) - logits.narrow(3, 1, 1)).squeeze_dim(3))
/// }
///
/// # fn main() -> transformers::Result<()> {
/// let device = Default::default();
/// let model = AutoCausalLm::<Flex>::from_config_json(
///     r#"{"model_type": "llama", "vocab_size": 32, "hidden_size": 16, "intermediate_size": 24,
///         "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2}"#,
///     &device,
/// )?;
/// let input = CausalLmInput::new(Tensor::from_ints([[3, 1, 4, 1, 5]], &device));
/// let effects = head_effects(&model, input, Layer::decoder(1), [2, 7])?;
/// assert_eq!(effects.dims(), [1, 4, 5]);
/// # Ok(())
/// # }
/// ```
///
/// A family that normalizes what a branch adds to the residual stream, such as Gemma or
/// OLMo 2, needs one step more: pass the heads through
/// [`norms(layer.attention())`](Self::norms)`.output` first. The example
/// `logit_attribution` does this and splits a head by its source tokens and an MLP into
/// its neurons.
///
/// Matrices are dense and include attached adapters. Those of a packed checkpoint are
/// unpacked on every call, so keep what you need more than once.
///
/// Implement the trait for a model of your own to use analyses that are written for any
/// model.
pub trait ModelWeights<B: Backend> {
    /// Returns the state that every token enters the first block of `stack` with, `[vocabulary, channel]`.
    ///
    /// Row `v` is what the model emits at [`Stack::embedding`] for token `v`, including
    /// a factor or a norm that the family applies to it, but without position
    /// embeddings.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`](crate::Error::Configuration) for a stack that the
    /// model does not have.
    fn embedding_matrix(&self, stack: Stack) -> Result<Tensor<B, 2>>;

    /// Returns the learned vectors that are added to the embedding, `[position, channel]`.
    ///
    /// `None` for models that encode positions in another way, which is what most do.
    ///
    /// # Errors
    ///
    /// Models with such vectors return the errors of [`Self::embedding_matrix`].
    fn position_matrix(&self, stack: Stack) -> Result<Option<Tensor<B, 2>>> {
        let _ = stack;
        Ok(None)
    }

    /// Returns the final norm and the vocabulary head that turn hidden states into logits.
    ///
    /// For an encoder-decoder they are the decoder's.
    ///
    /// # Errors
    ///
    /// Returns an error if the model has no vocabulary head.
    fn readout(&self) -> Result<Readout<'_, B>>;

    /// Returns the norm after the last block of `stack`, if the model has one.
    ///
    /// Its divisors are emitted at [`Stack::final_norm_scale`]. The default covers
    /// models without an encoder.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`](crate::Error::Configuration) for a stack that the
    /// model does not have.
    fn final_norm(&self, stack: Stack) -> Result<Option<NormRef<'_, B>>> {
        decoder_only(stack)?;
        Ok(self.readout()?.norm())
    }

    /// Returns the norms around the branch of `component`.
    ///
    /// A whole block has none of its own; they belong to its branches.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`](crate::Error::Configuration) for a component that
    /// the model does not have.
    fn norms(&self, component: Component) -> Result<ComponentNorms<'_, B>>;

    /// Returns the matrices of one attention layer, head by head.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`](crate::Error::Configuration) for an attention that
    /// the model does not have, [`Error::BackendCapability`](crate::Error::BackendCapability)
    /// for one whose heads are not linear in the hidden state (keys and values of
    /// multi-head latent attention pass a norm), and the errors of
    /// [`GroupedQueryAttention::weights`](crate::attention::GroupedQueryAttention::weights).
    fn attention_weights(&self, attention: AttentionPoints) -> Result<AttentionWeights<B>>;

    /// Returns the matrices of one layer's MLP, neuron by neuron.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`](crate::Error::Configuration) for a layer that the
    /// model does not have or that has experts instead, and the errors of
    /// [`MlpRef::weights`](crate::feed_forward::MlpRef::weights).
    fn mlp_weights(&self, layer: Layer) -> Result<MlpWeights<B>>;

    /// Returns the router and the experts of one sparse layer.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`](crate::Error::Configuration) for a layer that the
    /// model does not have or that has an ordinary MLP. The default is for models
    /// without any sparse layer.
    fn experts(&self, layer: Layer) -> Result<ExpertsRef<'_, B>> {
        Err(no_experts(layer))
    }
}

/// Implements [`ModelWeights`] for a wrapper by asking the model that it holds.
///
/// `delegate_model_weights!(self => self.model);` in an implementation's body defines
/// every method of the trait, so a wrapper cannot miss one that a family overrides.
macro_rules! delegate_model_weights {
    ($wrapper:ident => $model:expr) => {
        /// The held model's [`ModelWeights::embedding_matrix`](crate::architecture::ModelWeights::embedding_matrix).
        fn embedding_matrix(
            &$wrapper,
            stack: crate::intervention::Stack,
        ) -> crate::Result<burn::tensor::Tensor<B, 2>> {
            $model.embedding_matrix(stack)
        }

        /// The held model's [`ModelWeights::position_matrix`](crate::architecture::ModelWeights::position_matrix).
        fn position_matrix(
            &$wrapper,
            stack: crate::intervention::Stack,
        ) -> crate::Result<Option<burn::tensor::Tensor<B, 2>>> {
            $model.position_matrix(stack)
        }

        /// The held model's [`ModelWeights::readout`](crate::architecture::ModelWeights::readout).
        fn readout(&$wrapper) -> crate::Result<crate::readout::Readout<'_, B>> {
            $model.readout()
        }

        /// The held model's [`ModelWeights::final_norm`](crate::architecture::ModelWeights::final_norm).
        fn final_norm(
            &$wrapper,
            stack: crate::intervention::Stack,
        ) -> crate::Result<Option<crate::normalization::NormRef<'_, B>>> {
            $model.final_norm(stack)
        }

        /// The held model's [`ModelWeights::norms`](crate::architecture::ModelWeights::norms).
        fn norms(
            &$wrapper,
            component: crate::intervention::Component,
        ) -> crate::Result<crate::architecture::ComponentNorms<'_, B>> {
            $model.norms(component)
        }

        /// The held model's [`ModelWeights::attention_weights`](crate::architecture::ModelWeights::attention_weights).
        fn attention_weights(
            &$wrapper,
            attention: crate::intervention::AttentionPoints,
        ) -> crate::Result<crate::attention::AttentionWeights<B>> {
            $model.attention_weights(attention)
        }

        /// The held model's [`ModelWeights::mlp_weights`](crate::architecture::ModelWeights::mlp_weights).
        fn mlp_weights(
            &$wrapper,
            layer: crate::intervention::Layer,
        ) -> crate::Result<crate::feed_forward::MlpWeights<B>> {
            $model.mlp_weights(layer)
        }

        /// The held model's [`ModelWeights::experts`](crate::architecture::ModelWeights::experts).
        fn experts(
            &$wrapper,
            layer: crate::intervention::Layer,
        ) -> crate::Result<crate::moe::ExpertsRef<'_, B>> {
            $model.experts(layer)
        }
    };
}
pub(crate) use delegate_model_weights;

#[cfg(test)]
#[path = "weights_tests.rs"]
/// Provided methods and forwarding.
mod tests;
