//! Boundary checks of the staging file's byte ranges, and a model of whole transactions.

use proptest::prelude::*;

use super::*;

/// An append starts at the committed length and refuses a file of any other length.
#[test]
fn an_append_starts_exactly_at_the_committed_length() {
    for committed in [0, 1, 41, u64::MAX] {
        assert_eq!(append_offset(committed, committed), Ok(committed));
    }
    for (committed, end) in [(0, 1), (41, 40), (41, 42), (u64::MAX, u64::MAX - 1)] {
        assert_eq!(
            append_offset(committed, end),
            Err(LengthMismatch {
                expected: committed,
                actual: end
            })
        );
    }
}

/// Only growth by exactly the payload is accepted; a shorter file reports both positions.
#[test]
fn an_append_is_accepted_only_after_exact_growth() {
    assert_eq!(check_append(10, 5, 15), Ok(()));
    assert_eq!(check_append(10, 0, 10), Ok(()));
    assert_eq!(check_append(u64::MAX - 1, 1, u64::MAX), Ok(()));
    let mismatch = |expected, actual| Err(LengthMismatch { expected, actual });
    assert_eq!(check_append(10, 5, 14), mismatch(5, 4));
    assert_eq!(check_append(10, 5, 16), mismatch(5, 6));
    assert_eq!(check_append(10, 5, 9), mismatch(10, 9));
    // `offset + payload` would wrap around to the observed end here.
    assert_eq!(check_append(u64::MAX, 2, 1), mismatch(u64::MAX, 1));
}

proptest! {
    /// Appends with injected write errors keep the file equal to the concatenated payloads.
    ///
    /// The model writes real bytes: an accepted payload stays, any other append is undone
    /// by truncating to its offset, exactly as the session does.
    #[test]
    fn transactions_leave_exactly_the_committed_payloads(
        appends in proptest::collection::vec((0_usize..9, -3_i64..4), 0..12),
    ) {
        let mut file: Vec<u8> = Vec::new();
        let mut committed = 0_u64;
        let mut expected: Vec<u8> = Vec::new();
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        for (index, (payload, error)) in appends.into_iter().enumerate() {
            let before = file.clone();
            let offset = append_offset(committed, file.len() as u64).unwrap();
            prop_assert_eq!(offset, before.len() as u64);
            // `error` bytes too many or too few reach the file.
            let written = usize::try_from((payload as i64 + error).max(0)).unwrap();
            file.extend(std::iter::repeat_n(index as u8, written));
            match check_append(offset, payload as u64, file.len() as u64) {
                Ok(()) => {
                    prop_assert_eq!(written, payload);
                    committed += payload as u64;
                    expected.extend(std::iter::repeat_n(index as u8, payload));
                    ranges.push((offset, payload as u64));
                }
                Err(mismatch) => {
                    prop_assert_eq!(
                        (mismatch.expected, mismatch.actual),
                        (payload as u64, written as u64)
                    );
                    file.truncate(usize::try_from(offset).unwrap());
                    prop_assert_eq!(&file, &before);
                }
            }
            prop_assert_eq!(&file, &expected);
            prop_assert_eq!(file.len() as u64, committed);
        }
        // The accepted ranges tile the file: each starts where the previous one ended.
        let mut next = 0;
        for (offset, length) in ranges {
            prop_assert_eq!(offset, next);
            next += length;
        }
        prop_assert_eq!(next, committed);
    }

    /// The verdict is the comparison of the end with the wide sum of offset and payload.
    #[test]
    fn append_checks_match_wide_arithmetic(
        offset in prop_oneof![any::<u64>(), 0_u64..8, u64::MAX - 8..=u64::MAX],
        payload in prop_oneof![any::<u64>(), 0_u64..8],
        end in prop_oneof![any::<u64>(), 0_u64..16, u64::MAX - 8..=u64::MAX],
    ) {
        let accepted = check_append(offset, payload, end).is_ok();
        prop_assert_eq!(accepted, u128::from(offset) + u128::from(payload) == u128::from(end));
    }
}
