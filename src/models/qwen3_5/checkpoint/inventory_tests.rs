//! Tests for the ordered inventory of a Qwen3.5 contract.

use proptest::prelude::*;

use super::*;

/// Tensors of one layer in the order of the module documentation.
fn reference_layer(full_attention: bool, attention_bias: bool) -> Vec<LayerTensor> {
    let mut tensors = vec![LayerTensor::InputNorm];
    if full_attention {
        tensors.extend([
            LayerTensor::Query,
            LayerTensor::Key,
            LayerTensor::Value,
            LayerTensor::Output,
        ]);
        if attention_bias {
            tensors.extend([
                LayerTensor::QueryBias,
                LayerTensor::KeyBias,
                LayerTensor::ValueBias,
                LayerTensor::OutputBias,
            ]);
        }
        tensors.extend([LayerTensor::QueryNorm, LayerTensor::KeyNorm]);
    } else {
        tensors.extend([
            LayerTensor::DeltaDecayLog,
            LayerTensor::DeltaConvolution,
            LayerTensor::DeltaStepBias,
            LayerTensor::DeltaInputA,
            LayerTensor::DeltaInputB,
            LayerTensor::DeltaQueryKeyValue,
            LayerTensor::DeltaGate,
            LayerTensor::DeltaNorm,
            LayerTensor::DeltaOutput,
        ]);
    }
    tensors.extend([
        LayerTensor::PostAttentionNorm,
        LayerTensor::MlpGate,
        LayerTensor::MlpUp,
        LayerTensor::MlpDown,
    ]);
    tensors
}

/// Entries of the module documentation, built layer by layer.
fn reference(schedule: &[bool], bias: bool, tied: bool, mtp: Option<usize>) -> Vec<Entry> {
    let layer_entries = |stack, layer, full| {
        reference_layer(full, bias)
            .into_iter()
            .map(move |tensor| Entry::Layer {
                stack,
                layer,
                tensor,
            })
    };
    let mut entries = vec![Entry::Embedding];
    for (layer, &full) in schedule.iter().enumerate() {
        entries.extend(layer_entries(Stack::Language, layer, full));
    }
    entries.push(Entry::Norm);
    entries.push(Entry::Head(if tied {
        HeadStorage::Embedding
    } else {
        HeadStorage::Own
    }));
    if let Some(layers) = mtp {
        entries.extend(
            [
                MtpTensor::Fusion,
                MtpTensor::EmbeddingNorm,
                MtpTensor::HiddenNorm,
                MtpTensor::Norm,
            ]
            .map(Entry::Mtp),
        );
        for layer in 0..layers {
            entries.extend(layer_entries(Stack::Mtp, layer, true));
        }
    }
    entries
}

/// Whether the entry's checkpoint name lies below `mtp.`.
fn below_mtp(entry: &Entry) -> bool {
    matches!(
        entry,
        Entry::Mtp(_)
            | Entry::Layer {
                stack: Stack::Mtp,
                ..
            }
    )
}

proptest! {
    /// For every schedule, bias, tie, and MTP depth the list has the documented
    /// order and length, holds no entry twice, and enters the `mtp.`
    /// namespace exactly for a loaded stage.
    #[test]
    fn inventory_lists_the_documented_entries_in_order(
        schedule in prop::collection::vec(any::<bool>(), 0..7),
        bias in any::<bool>(),
        tied in any::<bool>(),
        mtp in prop::option::of(0_usize..4),
    ) {
        let entries = inventory(&schedule, bias, tied, mtp);
        prop_assert_eq!(&entries, &reference(&schedule, bias, tied, mtp));
        let full = schedule.iter().filter(|&&full| full).count();
        let attention = if bias { 15 } else { 11 };
        prop_assert_eq!(
            entries.len(),
            3 + 14 * (schedule.len() - full)
                + attention * full
                + mtp.map_or(0, |layers| 4 + attention * layers)
        );
        for (index, entry) in entries.iter().enumerate() {
            prop_assert!(!entries[..index].contains(entry), "{:?} twice", entry);
        }
        prop_assert_eq!(entries.iter().any(below_mtp), mtp.is_some());
    }
}

/// The released 0.8B schedule lists 321 entries, and 336 with its MTP layer.
#[test]
fn released_schedule_has_the_published_parameter_count() {
    let schedule = (0..24).map(|layer| layer % 4 == 3).collect::<Vec<_>>();
    assert_eq!(inventory(&schedule, false, true, None).len(), 321);
    assert_eq!(inventory(&schedule, false, true, Some(1)).len(), 336);
}
