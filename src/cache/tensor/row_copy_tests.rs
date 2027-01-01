//! Row-copy planning against a brute-force model of cache slots.
//!
//! The model stores the absolute position held by every time slot of one row.
//! It appends tokens one at a time through the storage rule, so it needs none
//! of the planners under test, and then checks that a planned copy gives the
//! destination exactly the slots of a fresh row that received the same tokens.

use proptest::prelude::*;

use super::*;

/// Time slots of one row: the position stored in each, or `None` for zeros.
type Slots = Vec<Option<usize>>;

/// Builds a storage description; `window` is ignored for full storage.
fn storage(kind: KvCacheStorage, window: usize) -> RowStorage {
    RowStorage {
        storage: kind,
        window: (kind != KvCacheStorage::Full).then_some(window),
    }
}

/// Returns the number of time slots a row of this storage allocates.
fn slot_count(row: RowStorage, capacity: usize) -> usize {
    match (row.storage, row.window) {
        (KvCacheStorage::Full, _) => capacity,
        (KvCacheStorage::SlidingRing, Some(window)) => window,
        (KvCacheStorage::MirroredSlidingRing, Some(window)) => 2 * window,
        _ => panic!("ring storage needs a window"),
    }
}

/// Appends positions `[start, end)` to a row, one token at a time.
fn append(slots: &mut Slots, row: RowStorage, positions: Range<usize>) {
    for position in positions {
        match (row.storage, row.window) {
            (KvCacheStorage::SlidingRing, Some(window)) => {
                slots[position % window] = Some(position);
            }
            (KvCacheStorage::MirroredSlidingRing, Some(window)) => {
                slots[position % window] = Some(position);
                slots[position % window + window] = Some(position);
            }
            _ => slots[position] = Some(position),
        }
    }
}

/// Returns a fresh row that received `tokens` tokens.
fn filled(row: RowStorage, capacity: usize, tokens: usize) -> Slots {
    let mut slots = vec![None; slot_count(row, capacity)];
    append(&mut slots, row, 0..tokens);
    slots
}

/// Applies planned copies and stale-slot clearing to a destination row.
fn apply(
    destination: &mut Slots,
    source: &Slots,
    copies: &[SlotCopy],
    stale: Range<usize>,
    mirrored_by: Option<usize>,
) {
    for copy in copies {
        let values = source[copy.source.clone()].to_vec();
        destination[copy.destination.clone()].clone_from_slice(&values);
        if let Some(mirror) = &copy.mirror {
            destination[mirror.clone()].clone_from_slice(&values);
        }
    }
    for slot in stale {
        destination[slot] = None;
        if let Some(offset) = mirrored_by {
            destination[slot + offset] = None;
        }
    }
}

/// Every storage kind.
const KINDS: [KvCacheStorage; 3] = [
    KvCacheStorage::Full,
    KvCacheStorage::SlidingRing,
    KvCacheStorage::MirroredSlidingRing,
];

/// `RowCopy` reports exactly what it was built from.
#[test]
fn row_copies_report_their_parts() {
    let whole = RowCopy::from((2, 5));
    assert_eq!(whole, RowCopy::whole(2, 5));
    assert_eq!(
        (whole.source(), whole.destination(), whole.length()),
        (2, 5, None)
    );
    let prefix = RowCopy::prefix(1, 0, 7);
    assert_eq!(
        (prefix.source(), prefix.destination(), prefix.length()),
        (1, 0, Some(7))
    );
}

/// Resolution fills in every length, in order.
#[test]
fn resolution_fills_in_the_lengths() {
    let copies = [RowCopy::whole(1, 0), RowCopy::prefix(1, 2, 0)];
    let resolved = resolve_row_copies(&copies, &[4, 9], &[3, 6, 5], 10).unwrap();
    assert_eq!(
        resolved,
        [
            ResolvedCopy {
                source: 1,
                destination: 0,
                tokens: 9,
                source_length: 9,
                replaced_length: 3,
            },
            ResolvedCopy {
                source: 1,
                destination: 2,
                tokens: 0,
                source_length: 9,
                replaced_length: 5,
            },
        ]
    );
    assert_eq!(lengths_after_copies(&[3, 6, 5], &resolved), [9, 6, 0]);
    assert_eq!(resolve_row_copies(&[], &[1], &[2], 4), Ok(Vec::new()));
}

/// Every rule is reported for the first entry that breaks it.
#[test]
fn resolution_reports_the_first_violation() {
    use RowCopyViolation as V;
    let resolve = |copies: &[RowCopy]| resolve_row_copies(copies, &[4, 9], &[0, 0], 8);
    let fine = RowCopy::whole(0, 0);
    assert_eq!(
        resolve(&[fine, RowCopy::whole(2, 1)]),
        Err(V::SourceOutOfBounds { copy: 1 })
    );
    assert_eq!(
        resolve(&[RowCopy::whole(0, 2), RowCopy::whole(9, 9)]),
        Err(V::DestinationOutOfBounds { copy: 0 })
    );
    assert_eq!(
        resolve(&[fine, RowCopy::prefix(1, 0, 2)]),
        Err(V::DuplicateDestination { copy: 1 })
    );
    assert_eq!(
        resolve(&[RowCopy::prefix(0, 1, 5)]),
        Err(V::PrefixExceedsSource { copy: 0 })
    );
    // The whole row 1 does not fit eight slots, but its first eight tokens do.
    assert_eq!(
        resolve(&[RowCopy::whole(1, 1)]),
        Err(V::ExceedsCapacity { copy: 0, tokens: 9 })
    );
    assert!(resolve(&[RowCopy::prefix(1, 1, 8)]).is_ok());
}

/// A wrapped ring gives up its whole row but no shorter prefix.
#[test]
fn a_wrapped_ring_only_copies_whole_rows() {
    let ring = storage(KvCacheStorage::SlidingRing, 4);
    // Six tokens in four slots: positions 2..6 remain, starting at slot 2.
    let copies = plan_slot_copies(ring, 6, ring, 6).unwrap();
    assert_eq!(
        copies,
        [
            SlotCopy {
                source: 2..4,
                destination: 2..4,
                mirror: None,
            },
            SlotCopy {
                source: 0..2,
                destination: 0..2,
                mirror: None,
            },
        ]
    );
    assert_eq!(
        plan_slot_copies(ring, 6, ring, 5),
        Err(SlotCopyViolation::Evicted {
            needed: 1,
            stored: 2,
        })
    );
    assert_eq!(plan_slot_copies(ring, 6, ring, 0), Ok(Vec::new()));
    // A narrower destination needs fewer positions, so it can take a prefix.
    let narrow = storage(KvCacheStorage::SlidingRing, 2);
    assert!(plan_slot_copies(ring, 6, narrow, 4).is_ok());
    // Full storage needs every position and cannot.
    let full = storage(KvCacheStorage::Full, 0);
    assert_eq!(
        plan_slot_copies(ring, 6, full, 6),
        Err(SlotCopyViolation::Evicted {
            needed: 0,
            stored: 2,
        })
    );
}

/// Ring storage without a width is reported, not planned.
#[test]
fn ring_storage_without_a_width_is_an_error() {
    let broken = RowStorage {
        storage: KvCacheStorage::SlidingRing,
        window: None,
    };
    let full = storage(KvCacheStorage::Full, 0);
    for (source, destination) in [(broken, full), (full, broken)] {
        assert_eq!(
            plan_slot_copies(source, 3, destination, 3),
            Err(SlotCopyViolation::Segment(SegmentViolation::WindowRequired))
        );
    }
}

/// Stale slots are the used slots the new contents leave uncovered.
#[test]
fn stale_slots_are_the_uncovered_used_slots() {
    assert_eq!(stale_slots(7, 3, None), 3..7);
    assert_eq!(stale_slots(3, 7, None), 7..7);
    assert_eq!(stale_slots(9, 0, Some(4)), 0..4);
    assert_eq!(stale_slots(9, 3, Some(4)), 3..4);
    assert_eq!(stale_slots(9, 6, Some(4)), 4..4);
    assert_eq!(stale_slots(0, 0, None), 0..0);
}

/// The stale ranges are exactly the slots that only the replaced tokens used, in every storage.
#[test]
fn stale_ranges_hold_what_only_the_replaced_tokens_used() {
    for kind in KINDS {
        for window in 1..=4 {
            let row = storage(kind, window);
            for (replaced, tokens) in (0..=9).flat_map(|old| (0..=9).map(move |new| (old, new))) {
                let (before, after) = (filled(row, 9, replaced), filled(row, 9, tokens));
                let expected: Vec<usize> = (0..before.len())
                    .filter(|&slot| before[slot].is_some() && after[slot].is_none())
                    .collect();
                let ranges = stale_ranges(row, replaced, tokens);
                assert!(ranges.iter().all(|range| !range.is_empty()));
                let listed: Vec<usize> = ranges.into_iter().flatten().collect();
                assert_eq!(
                    listed, expected,
                    "{kind:?} of width {window}: {replaced} -> {tokens}"
                );
            }
        }
    }
}

/// Rings and recurrent states keep all of a row or nothing once history is gone.
#[test]
fn reusable_prefixes_follow_the_rewind_rules() {
    // Full storage keeps any prefix.
    assert_eq!(reusable_prefix_length(10, 7, None, false), 7);
    assert_eq!(reusable_prefix_length(10, 12, None, false), 10);
    // A ring that has not wrapped still holds everything.
    assert_eq!(reusable_prefix_length(4, 3, Some(4), false), 3);
    assert_eq!(reusable_prefix_length(5, 3, Some(4), false), 0);
    assert_eq!(reusable_prefix_length(5, 5, Some(4), false), 5);
    // Terminal states never rewind.
    assert_eq!(reusable_prefix_length(10, 9, None, true), 0);
    assert_eq!(reusable_prefix_length(10, 10, None, true), 10);
    assert_eq!(reusable_prefix_length(0, 5, Some(2), true), 0);
}

proptest! {
    /// Copied rows equal fresh rows, slot by slot, for every storage pair.
    #[test]
    fn a_copy_equals_a_fresh_row(
        source_kind in 0_usize..3,
        destination_kind in 0_usize..3,
        source_window in 1_usize..9,
        destination_window in 1_usize..9,
        source_length in 0_usize..24,
        cut in 0_usize..24,
        replaced in 0_usize..24,
    ) {
        let capacity = 24;
        let source_row = storage(KINDS[source_kind], source_window);
        let destination_row = storage(KINDS[destination_kind], destination_window);
        let tokens = cut.min(source_length);
        let source = filled(source_row, capacity, source_length);
        let mut destination = filled(destination_row, capacity, replaced);
        let expected = filled(destination_row, capacity, tokens);
        // What the destination must store, and whether the source has it.
        let available = expected
            .iter()
            .flatten()
            .all(|position| source.contains(&Some(*position)));
        match plan_slot_copies(source_row, source_length, destination_row, tokens) {
            Ok(copies) => {
                prop_assert!(available);
                let mirrored_by = match destination_row.storage {
                    KvCacheStorage::MirroredSlidingRing => destination_row.window,
                    _ => None,
                };
                let stale = stale_slots(replaced, tokens, destination_row.window);
                apply(&mut destination, &source, &copies, stale, mirrored_by);
                prop_assert_eq!(&destination, &expected);
                let copied: usize = copies.iter().map(|copy| copy.source.len()).sum();
                prop_assert_eq!(copied, visible_count(tokens, destination_row.window));
                for copy in &copies {
                    prop_assert_eq!(copy.source.len(), copy.destination.len());
                    prop_assert!(!copy.source.is_empty());
                }
            }
            Err(SlotCopyViolation::Evicted { needed, stored }) => {
                prop_assert!(!available);
                prop_assert!(needed < stored);
                prop_assert!(!source.contains(&Some(needed)));
                prop_assert!(source.contains(&Some(stored)));
            }
            Err(violation) => prop_assert!(false, "unexpected {violation:?}"),
        }
    }

    /// The reusable prefix is the longest answer that can really be copied.
    #[test]
    fn a_reusable_prefix_can_be_copied(
        kind in 0_usize..3,
        window in 1_usize..9,
        length in 0_usize..24,
        limit in 0_usize..28,
    ) {
        let row = storage(KINDS[kind], window);
        let prefix = reusable_prefix_length(length, limit, row.window, false);
        prop_assert!(prefix == 0 || prefix == limit.min(length));
        prop_assert!(plan_slot_copies(row, length, row, prefix).is_ok());
        if prefix < limit.min(length) {
            prop_assert!(plan_slot_copies(row, length, row, limit.min(length)).is_err());
        }
        let terminal = reusable_prefix_length(length, limit, row.window, true);
        prop_assert_eq!(terminal, if limit >= length { length } else { 0 });
    }

    /// Resolution accepts exactly the lists that satisfy every rule.
    #[test]
    fn resolution_is_exact(
        source_lengths in prop::collection::vec(0_usize..10, 1..4),
        destination_lengths in prop::collection::vec(0_usize..10, 1..4),
        capacity in 1_usize..10,
        entries in prop::collection::vec((0_usize..5, 0_usize..5, prop::option::of(0_usize..12)), 0..4),
    ) {
        let copies: Vec<RowCopy> = entries
            .iter()
            .map(|&(source, destination, length)| match length {
                Some(length) => RowCopy::prefix(source, destination, length),
                None => RowCopy::whole(source, destination),
            })
            .collect();
        let valid = |index: usize| {
            let (source, destination, length) = entries[index];
            source < source_lengths.len()
                && destination < destination_lengths.len()
                && entries[..index].iter().all(|entry| entry.1 != destination)
                && length.unwrap_or(source_lengths[source]) <= source_lengths[source].min(capacity)
        };
        let first_invalid = (0..entries.len()).find(|&index| !valid(index));
        match resolve_row_copies(&copies, &source_lengths, &destination_lengths, capacity) {
            Ok(resolved) => {
                prop_assert_eq!(first_invalid, None);
                let lengths = lengths_after_copies(&destination_lengths, &resolved);
                for (row, &length) in lengths.iter().enumerate() {
                    let expected = entries
                        .iter()
                        .find(|entry| entry.1 == row)
                        .map_or(destination_lengths[row], |&(source, _, length)| {
                            length.unwrap_or(source_lengths[source])
                        });
                    prop_assert_eq!(length, expected);
                }
            }
            Err(
                RowCopyViolation::SourceOutOfBounds { copy }
                | RowCopyViolation::DestinationOutOfBounds { copy }
                | RowCopyViolation::DuplicateDestination { copy }
                | RowCopyViolation::PrefixExceedsSource { copy }
                | RowCopyViolation::ExceedsCapacity { copy, .. },
            ) => prop_assert_eq!(first_invalid, Some(copy)),
        }
    }
}
