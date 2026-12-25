//! Agreement between how a T5 block is built and how it is run.
//!
//! An encoder block has no cross-attention module and attends in both
//! directions; a decoder block has the module and is causal. Running a block
//! with encoder states makes it a decoder block. [`block_fault`] refuses every
//! mixture, so a block never skips its cross-attention, attends to nothing,
//! or sees future target tokens unnoticed.
//!
//! Verus checks the function in place through `verus/t5_gpt.rs` (see
//! `verus/README.md`).

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Why a block cannot run with the given inputs.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BlockFault {
    /// Encoder states were given, but the block has no cross-attention module.
    NoCrossAttention,
    /// Encoder states were given, but self-attention would see future tokens.
    Bidirectional,
    /// No encoder states were given, but the block has a decoder's sublayers.
    DecoderSublayers,
}

/// Returns why a block cannot run, or `None` if it is consistently one kind.
///
/// `encoder_states` tells whether the pass supplies encoder states,
/// `cross_attention` whether the block has the module to read them, and
/// `causal` whether its self-attention hides future tokens. Proved: the block
/// runs exactly when all three agree; with encoder states a missing module is
/// reported before missing causality.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fault =>
    ensures
        fault is None <==> encoder_states == cross_attention && cross_attention == causal,
        fault == Some(BlockFault::NoCrossAttention) <==> encoder_states && !cross_attention,
        fault == Some(BlockFault::Bidirectional) <==> encoder_states && cross_attention && !causal,
        fault == Some(BlockFault::DecoderSublayers)
            <==> !encoder_states && (cross_attention || causal),
))]
pub(super) const fn block_fault(
    encoder_states: bool,
    cross_attention: bool,
    causal: bool,
) -> Option<BlockFault> {
    match (encoder_states, cross_attention, causal) {
        (false, false, false) | (true, true, true) => None,
        (true, false, _) => Some(BlockFault::NoCrossAttention),
        (true, true, false) => Some(BlockFault::Bidirectional),
        (false, _, _) => Some(BlockFault::DecoderSublayers),
    }
}

#[cfg(test)]
#[path = "topology_tests.rs"]
/// Block kinds against the definition of encoder and decoder blocks.
mod tests;
