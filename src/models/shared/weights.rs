//! Lookups and errors shared by every family's
//! [`ModelWeights`](crate::architecture::ModelWeights).
//!
//! A family finds the block that an address names, picks the module that plays the asked
//! role, and lets the shared modules return their matrices. An address that names nothing
//! is a configuration error with the address in it, never a panic.

use burn::tensor::backend::Backend;

use crate::{
    Error, Result,
    architecture::ComponentNorms,
    intervention::{AttentionPoints, Component, Layer, Part, Stack},
    normalization::NormRef,
};

/// Configuration field that errors about addresses name.
const FIELD: &str = "model_weights.address";

/// Returns the block of a decoder-only model that `layer` addresses.
///
/// # Errors
///
/// Returns [`Error::Configuration`] for a layer of another stack, one beyond the last,
/// and one that a consumer added.
pub(crate) fn decoder_block<T>(blocks: &[T], layer: Layer) -> Result<&T> {
    decoder_only(layer.stack())?;
    block(blocks, layer)
}

/// Returns the block that `layer` addresses in its stack.
///
/// # Errors
///
/// Returns [`Error::Configuration`] for a layer beyond the last, and for one that a
/// consumer added, whose parameters the model does not own.
pub(crate) fn block<T>(blocks: &[T], layer: Layer) -> Result<&T> {
    if layer.is_added() {
        return Err(missing(
            layer,
            "is an added layer; read its parameters from ExtendedModel::layer",
        ));
    }
    blocks.get(layer.index()).ok_or_else(|| {
        let problem = format!("does not exist; the stack has {} blocks", blocks.len());
        missing(layer, &problem)
    })
}

/// Fails for the encoder, which a decoder-only model does not have.
///
/// # Errors
///
/// Returns [`Error::Configuration`] for [`Stack::Encoder`].
pub(crate) fn decoder_only(stack: Stack) -> Result<()> {
    match stack {
        Stack::Decoder => Ok(()),
        Stack::Encoder => Err(Error::configuration(
            FIELD,
            "the model has no encoder; use Stack::Decoder",
        )),
    }
}

/// Returns the layer of a self-attention.
///
/// # Errors
///
/// Returns [`Error::Configuration`] for a cross attention, which only encoder-decoders have.
pub(crate) fn self_attention(attention: AttentionPoints) -> Result<Layer> {
    if attention.is_cross() {
        return Err(no_cross_attention(attention.layer()));
    }
    Ok(attention.layer())
}

/// Picks what belongs to a component of a block with one attention and one MLP.
///
/// Returns `None` for the whole block.
///
/// # Errors
///
/// Returns [`Error::Configuration`] for a cross attention.
pub(crate) fn branch<T>(component: Component, attention: T, mlp: T) -> Result<Option<T>> {
    match component.part() {
        Part::Attention => Ok(Some(attention)),
        Part::Mlp => Ok(Some(mlp)),
        Part::Block => Ok(None),
        Part::CrossAttention => Err(no_cross_attention(component.layer())),
    }
}

/// Describes a block that normalizes only what its attention and its MLP read.
///
/// # Errors
///
/// Returns the errors of [`branch`].
pub(crate) fn pre_norms<'a, B: Backend>(
    component: Component,
    attention: impl Into<NormRef<'a, B>>,
    mlp: impl Into<NormRef<'a, B>>,
) -> Result<ComponentNorms<'a, B>> {
    Ok(ComponentNorms {
        input: branch(component, attention.into(), mlp.into())?,
        ..ComponentNorms::default()
    })
}

/// Describes a block that normalizes what its branches read and what they write.
///
/// `attention` and `mlp` each hold the norm before and the norm after the branch.
///
/// # Errors
///
/// Returns the errors of [`branch`].
pub(crate) fn sandwich_norms<'a, B: Backend, N: Into<NormRef<'a, B>>>(
    component: Component,
    attention: [N; 2],
    mlp: [N; 2],
) -> Result<ComponentNorms<'a, B>> {
    let norms = branch(component, attention, mlp)?.map(|norms| norms.map(Into::into));
    Ok(ComponentNorms {
        input: norms.map(|[before, _]| before),
        output: norms.map(|[_, after]| after),
        sum: None,
    })
}

/// Reports that only an encoder-decoder has a cross attention.
pub(crate) fn no_cross_attention(layer: Layer) -> Error {
    missing(layer, "has no cross attention")
}

/// Reports that a layer has no experts.
pub(crate) fn no_experts(layer: Layer) -> Error {
    missing(layer, "has no experts; read its MLP with mlp_weights")
}

/// Reports that a layer's feed-forward network consists of experts.
pub(crate) fn no_mlp(layer: Layer) -> Error {
    missing(
        layer,
        "has experts instead of one MLP; read them with experts",
    )
}

/// Reports that a layer mixes tokens without attention heads.
pub(crate) fn no_attention(layer: Layer, mixer: &str) -> Error {
    let problem = format!("has no attention heads; its mixer is {mixer}");
    missing(layer, &problem)
}

/// Reports that latent attention has no key and value matrices.
pub(crate) fn latent_attention(layer: Layer) -> Error {
    Error::BackendCapability(format!(
        "{layer} has multi-head latent attention: a norm lies between a hidden state and its keys and values, so no matrix maps one to the other; read the parameters of the attention module itself"
    ))
}

/// Builds the error for an address that names nothing the caller asked for.
pub(crate) fn missing(layer: Layer, problem: &str) -> Error {
    Error::configuration(FIELD, format!("{layer} {problem}"))
}

#[cfg(test)]
#[path = "weights_tests.rs"]
mod tests;
