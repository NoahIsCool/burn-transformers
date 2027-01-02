//! Tests of the cache layout and the slots of a compact block.
//!
//! The families' cached passes test the rest: the conformance checks of
//! `hook_conformance` compare them with complete passes.

use burn::{backend::Flex, tensor::DType};

use super::*;
use crate::cache::KvCacheStorage;

/// CPU backend of the tests.
type B = Flex;

/// A specification of `layers` layers with one key/value head of two channels.
fn spec(layers: usize, storage: KvCacheStorage) -> NativeKvCacheSpec {
    NativeKvCacheSpec::new(layers, 1, 2, storage, DType::F32).unwrap()
}

/// Three layers of which the first and last live in a ring of three tokens.
fn mixed_layout() -> CacheLayout {
    let window = NonZeroUsize::new(3).unwrap();
    CacheLayout {
        slots: vec![CacheSlot::Ring(0), CacheSlot::Full(0), CacheSlot::Ring(1)],
        full: Some(CacheGroup {
            index: 0,
            spec: spec(1, KvCacheStorage::Full),
            window: None,
        }),
        ring: Some(CacheGroup {
            index: 1,
            spec: spec(2, KvCacheStorage::SlidingRing).with_sliding_window(window),
            window: Some(window),
        }),
    }
}

/// Slots hold a row's own columns first and nothing after its last token.
#[test]
fn compact_slots_name_the_columns_of_each_row() {
    let rows = [vec![1, 2, 4], vec![], vec![3]];
    assert_eq!(
        compact_slots(&rows),
        [
            [Some(1), Some(2), Some(4)],
            [None, None, None],
            [Some(3), None, None],
        ]
        .concat()
    );
    assert_eq!(compact_slots(&[vec![0, 1]]), [Some(0), Some(1)]);
    assert_eq!(compact_slots(&[vec![], vec![]]), []);
}

/// Every layer is found in its own group, and no other layer is.
#[test]
fn layers_are_located_in_their_groups() {
    let layout = mixed_layout();
    let found: Vec<_> = (0..4)
        .map(|layer| {
            let (group, slot, ring) = layout.locate(layer)?;
            Some((group.index, slot, ring))
        })
        .collect();
    assert_eq!(
        found,
        [
            Some((1, 0, true)),
            Some((0, 0, false)),
            Some((1, 1, true)),
            None
        ]
    );
    // A slot of a missing group names no storage.
    let orphan = CacheLayout {
        full: None,
        ..layout
    };
    assert!(orphan.locate(1).is_none());
}

/// A state holds the layout that allocated it, and no other.
#[test]
fn a_state_holds_only_its_own_layout() {
    let device = Default::default();
    let layout = mixed_layout();
    let tensors: TensorDecodeState<B> = layout
        .allocate(CacheConfig::new(2, 8).unwrap(), 2, &device)
        .unwrap();
    assert!(layout.is_held_by(&tensors));

    let fewer = CacheLayout {
        ring: None,
        ..layout.clone()
    };
    assert!(!fewer.is_held_by(&tensors));
    let mut wider = layout.clone();
    if let Some(full) = &mut wider.full {
        full.spec = spec(2, KvCacheStorage::Full);
    }
    assert!(!wider.is_held_by(&tensors));

    // Groups are numbered in the order full, ring.
    let mut swapped = layout;
    if let (Some(full), Some(ring)) = (&mut swapped.full, &mut swapped.ring) {
        (full.index, ring.index) = (1, 0);
    }
    let error = swapped
        .allocate::<B>(CacheConfig::new(2, 8).unwrap(), 2, &device)
        .unwrap_err();
    assert!(error.to_string().contains("group index must be 1, found 0"));
}
