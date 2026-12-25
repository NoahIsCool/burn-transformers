//! Tests for the ordered inventory of a DeepSeek-V2 contract and its length.

use proptest::prelude::*;

use super::*;

/// Entries of the module documentation, built with nested loops.
fn reference(topology: &Topology) -> Vec<Entry> {
    let matrices = [MlpMatrix::Gate, MlpMatrix::Up, MlpMatrix::Down];
    let bias = |tensor: LayerTensor| topology.attention_bias.then_some(tensor);
    let mut entries = vec![Entry::Embedding];
    for layer in 0..topology.layers {
        let mut tensors = vec![LayerTensor::InputNorm, LayerTensor::PostAttentionNorm];
        if let Some(rank) = topology.query_rank {
            tensors.push(LayerTensor::QueryDown { rank });
            tensors.extend(bias(LayerTensor::QueryDownBias { rank }));
            tensors.push(LayerTensor::QueryNorm { rank });
            tensors.push(LayerTensor::QueryUp { rank });
        } else {
            tensors.push(LayerTensor::Query);
        }
        tensors.push(LayerTensor::KeyValueDown);
        tensors.extend(bias(LayerTensor::KeyValueDownBias));
        tensors.push(LayerTensor::KeyValueNorm);
        tensors.push(LayerTensor::KeyValueUp);
        tensors.push(LayerTensor::Output);
        tensors.extend(bias(LayerTensor::OutputBias));
        let sparse = topology.frequency != 0
            && layer >= topology.first_dense
            && layer % topology.frequency == 0;
        if sparse {
            tensors.push(LayerTensor::Router);
            tensors.extend(
                topology
                    .correction_bias
                    .then_some(LayerTensor::CorrectionBias),
            );
            for expert in 0..topology.experts {
                tensors.extend(matrices.map(|matrix| LayerTensor::Expert { expert, matrix }));
            }
            tensors.extend(matrices.map(LayerTensor::Shared));
        } else {
            tensors.extend(matrices.map(LayerTensor::Dense));
        }
        entries.extend(
            tensors
                .into_iter()
                .map(|tensor| Entry::Layer(layer, tensor)),
        );
    }
    entries.push(Entry::Norm);
    entries.push(Entry::Head(if topology.tied {
        HeadStorage::Embedding
    } else {
        HeadStorage::Own
    }));
    entries
}

/// Generates small topologies with every switch in both positions.
fn topology() -> impl Strategy<Value = Topology> {
    (
        (0_usize..7, 0_usize..8, 0_usize..4, 0_usize..5),
        prop::option::of(1_u64..9),
        any::<[bool; 3]>(),
    )
        .prop_map(
            |((layers, first_dense, frequency, experts), query_rank, switches)| Topology {
                layers,
                first_dense,
                frequency,
                experts,
                query_rank,
                attention_bias: switches[0],
                correction_bias: switches[1],
                tied: switches[2],
            },
        )
}

proptest! {
    /// The list equals the documented order, holds no entry twice, and has
    /// the length that validation computes without building it.
    #[test]
    fn inventory_and_count_follow_the_documented_topology(topology in topology()) {
        let entries = inventory(&topology);
        prop_assert_eq!(&entries, &reference(&topology));
        prop_assert_eq!(tensor_count(&topology), Some(entries.len()));
        for (index, entry) in entries.iter().enumerate() {
            prop_assert!(!entries[..index].contains(entry), "{:?} twice", entry);
        }
    }
}

/// A smallest topology whose sparse layers carry `experts` experts each.
fn sparse(layers: usize, experts: usize) -> Topology {
    Topology {
        layers,
        first_dense: 0,
        frequency: 1,
        experts,
        query_rank: None,
        attention_bias: false,
        correction_bias: false,
        tied: false,
    }
}

/// The count is exact up to `usize::MAX` and `None` just above it.
#[test]
fn counts_beyond_usize_are_reported_instead_of_wrapped() {
    // One sparse layer: 3 fixed + 7 attention + 4 router and shared + 3 E.
    let largest = (usize::MAX - 14) / 3;
    assert_eq!(tensor_count(&sparse(1, largest)), Some(14 + 3 * largest));
    assert_eq!(tensor_count(&sparse(1, largest + 1)), None);
    // Experts of a schedule without sparse layers never count.
    let dense = Topology {
        frequency: 0,
        ..sparse(2, usize::MAX)
    };
    assert_eq!(tensor_count(&dense), Some(3 + 2 * 10));
}
