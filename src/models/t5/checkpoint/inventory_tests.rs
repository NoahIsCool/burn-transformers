//! Tests for the ordered inventory of a T5 contract.

use super::*;

/// Entries of the module documentation, built stack by stack.
fn reference(encoder: usize, decoder: usize, gated: bool, tied: bool) -> Vec<Entry> {
    let projections = [
        Projection::Query,
        Projection::Key,
        Projection::Value,
        Projection::Output,
    ];
    let inputs: &[FeedForwardMatrix] = if gated {
        &[FeedForwardMatrix::Gate, FeedForwardMatrix::Value]
    } else {
        &[FeedForwardMatrix::Input]
    };
    let mut entries = vec![Entry::Embedding];
    for (stack, depth) in [(Stack::Encoder, encoder), (Stack::Decoder, decoder)] {
        for block in 0..depth {
            let mut tensors = Vec::new();
            tensors.extend(projections.map(BlockTensor::SelfAttention));
            tensors.extend((block == 0).then_some(BlockTensor::RelativeBias));
            tensors.push(BlockTensor::SelfAttentionNorm);
            if stack == Stack::Decoder {
                tensors.extend(projections.map(BlockTensor::CrossAttention));
                tensors.push(BlockTensor::CrossAttentionNorm);
            }
            tensors.extend(inputs.iter().copied().map(BlockTensor::FeedForward));
            tensors.push(BlockTensor::FeedForward(FeedForwardMatrix::Output));
            tensors.push(BlockTensor::FeedForwardNorm);
            entries.extend(tensors.into_iter().map(|tensor| Entry::Block {
                stack,
                block,
                tensor,
            }));
        }
        entries.push(Entry::Norm(stack));
    }
    entries.push(Entry::Head(if tied {
        HeadStorage::Embedding
    } else {
        HeadStorage::Own
    }));
    entries
}

/// The list equals the documented order and its length the closed form.
#[test]
fn inventory_lists_the_documented_entries_in_order() {
    for encoder in 0..4 {
        for decoder in 0..4 {
            for gated in [false, true] {
                for tied in [false, true] {
                    let entries = inventory(encoder, decoder, gated, tied);
                    assert_eq!(entries, reference(encoder, decoder, gated, tied));
                    let gate = usize::from(gated);
                    let expected = 4
                        + encoder * (8 + gate)
                        + usize::from(encoder > 0)
                        + decoder * (13 + gate)
                        + usize::from(decoder > 0);
                    assert_eq!(entries.len(), expected);
                    for (index, entry) in entries.iter().enumerate() {
                        assert!(!entries[..index].contains(entry), "{entry:?} twice");
                    }
                }
            }
        }
    }
}

/// Each nonempty stack owns one relative-position table, in block zero.
#[test]
fn block_zero_alone_owns_the_relative_position_table() {
    let tables = |encoder, decoder| {
        inventory(encoder, decoder, true, false)
            .into_iter()
            .filter_map(|entry| match entry {
                Entry::Block {
                    stack,
                    block,
                    tensor: BlockTensor::RelativeBias,
                } => Some((stack, block)),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(tables(3, 2), [(Stack::Encoder, 0), (Stack::Decoder, 0)]);
    assert_eq!(tables(0, 2), [(Stack::Decoder, 0)]);
    assert_eq!(tables(1, 0), [(Stack::Encoder, 0)]);
    assert_eq!(tables(0, 0), []);
}
