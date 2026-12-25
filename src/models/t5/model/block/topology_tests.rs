//! Tests for the agreement between a T5 block and its inputs.

use super::*;

/// Every combination is a consistent encoder or decoder block, or names its fault.
#[test]
fn only_whole_encoder_and_decoder_blocks_run() {
    let cases = [
        // Encoder states, cross-attention module, causal self-attention.
        ((false, false, false), None),
        ((true, true, true), None),
        ((true, false, false), Some(BlockFault::NoCrossAttention)),
        ((true, false, true), Some(BlockFault::NoCrossAttention)),
        ((true, true, false), Some(BlockFault::Bidirectional)),
        ((false, true, false), Some(BlockFault::DecoderSublayers)),
        ((false, false, true), Some(BlockFault::DecoderSublayers)),
        ((false, true, true), Some(BlockFault::DecoderSublayers)),
    ];
    for ((states, module, causal), expected) in cases {
        assert_eq!(
            block_fault(states, module, causal),
            expected,
            "encoder states {states}, module {module}, causal {causal}"
        );
    }
}
