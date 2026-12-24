//! Adapter targets of custom models, named by their field paths.
//!
//! No foreign checkpoint describes a model that was assembled from a specification,
//! so its modules have the names of its own parameters, for example
//! `layers.0.mixer.Attention.attention.q_proj`. The kind of mixer and feed-forward
//! layer is part of the path, as in Burn's records.

use burn::tensor::{DType, backend::Backend};

use super::{
    ModularCausalLm, ModularLayer, ModularSeq2SeqLm,
    feed_forward::{ClampedExperts, ClampedFeedForward, ModularFeedForward},
    mixer::{ModularAttention, ModularDifferential, ModularMixer, ModularMla},
};
use crate::{adapter::AdapterTargets, projection_tree};

projection_tree!(ModularAttention { attention });
projection_tree!(ModularMla { attention });
projection_tree!(ModularDifferential { attention });
projection_tree!(
    enum ModularMixer {
        Attention,
        Mla,
        DeltaNet,
        Differential,
        Mamba2,
    }
);
projection_tree!(ClampedFeedForward { projections });
projection_tree!(ClampedExperts { experts });
projection_tree!(
    enum ModularFeedForward {
        Dense,
        MixtureOfExperts,
        Ungated,
        ClampedSwiGlu,
        Absent,
        ClampedMixtureOfExperts,
    }
);
projection_tree!(ModularLayer {
    mixer,
    feed_forward,
    cross_attention
});
projection_tree!(ModularCausalLm { layers, lm_head });
projection_tree!(ModularSeq2SeqLm {
    encoder_layers,
    decoder_layers,
    lm_head
});

impl<B: Backend> AdapterTargets<B> for ModularCausalLm<B> {
    /// Returns the dtype of the token embedding, where the hidden states begin.
    fn activation_dtype(&self) -> DType {
        self.embed_tokens.weight.val().dtype()
    }
}

impl<B: Backend> AdapterTargets<B> for ModularSeq2SeqLm<B> {
    /// Returns the dtype of the target embedding; both stacks compute in one dtype.
    fn activation_dtype(&self) -> DType {
        self.decoder_embed_tokens.weight.val().dtype()
    }
}
