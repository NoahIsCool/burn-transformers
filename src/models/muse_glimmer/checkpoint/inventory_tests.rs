//! Tests for the ordered inventory of a Muse-Glimmer contract.

use super::*;

/// Entries of the module documentation, built layer by layer.
fn reference(layers: usize, attention_bias: bool, tied: bool) -> Vec<Entry> {
    let mut tensors = vec![
        LayerTensor::InputNorm,
        LayerTensor::PostAttentionNorm,
        LayerTensor::PreFeedForwardNorm,
        LayerTensor::PostFeedForwardNorm,
        LayerTensor::Query,
        LayerTensor::Key,
        LayerTensor::Value,
        LayerTensor::Gate,
        LayerTensor::Output,
    ];
    if attention_bias {
        tensors.extend([
            LayerTensor::QueryBias,
            LayerTensor::KeyBias,
            LayerTensor::ValueBias,
            LayerTensor::OutputBias,
        ]);
    }
    tensors.extend([
        LayerTensor::MlpGate,
        LayerTensor::MlpUp,
        LayerTensor::MlpDown,
    ]);
    let decoder = (0..layers).flat_map(|layer| {
        tensors
            .iter()
            .map(move |&tensor| Entry::Layer(layer, tensor))
    });
    let head = if tied {
        HeadStorage::Embedding
    } else {
        HeadStorage::Own
    };
    std::iter::once(Entry::Embedding)
        .chain(decoder)
        .chain([Entry::Norm, Entry::Head(head)])
        .collect()
}

/// The list equals the documented order and its length the closed form.
#[test]
fn inventory_lists_the_documented_entries_in_order() {
    for layers in 0..6 {
        for attention_bias in [false, true] {
            for tied in [false, true] {
                let entries = inventory(layers, attention_bias, tied);
                assert_eq!(entries, reference(layers, attention_bias, tied));
                let per_layer = if attention_bias { 16 } else { 12 };
                assert_eq!(entries.len(), 3 + layers * per_layer);
                for (index, entry) in entries.iter().enumerate() {
                    assert!(!entries[..index].contains(entry), "{entry:?} twice");
                }
            }
        }
    }
}

/// The released 52-layer model lists 627 parameters.
#[test]
fn released_model_lists_627_entries() {
    assert_eq!(inventory(52, false, false).len(), 627);
}
