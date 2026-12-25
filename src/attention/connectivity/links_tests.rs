//! Executable checks of the Verus-verified connectivity links against direct definitions.

use super::*;

/// Every rule whose width is at most `width`, the global one first.
fn rules_up_to(width: usize) -> Vec<AttentionConnectivity> {
    let mut rules = vec![AttentionConnectivity::Global];
    for size in 1..=width {
        rules.push(AttentionConnectivity::SlidingWindow { window: size });
        rules.push(AttentionConnectivity::ChunkedLocal { chunk: size });
    }
    rules
}

/// The table of the documentation, evaluated in integers that cannot overflow.
fn table(rule: AttentionConnectivity, causal: bool, query: usize, key: usize) -> bool {
    let (query, key) = (query as i128, key as i128);
    let hidden_by_rule = match rule {
        AttentionConnectivity::Global => false,
        AttentionConnectivity::SlidingWindow { window } => {
            window == 0 || key + window as i128 <= query
        }
        AttentionConnectivity::ChunkedLocal { chunk } => {
            chunk == 0 || key / chunk as i128 != query / chunk as i128
        }
    };
    (causal && key > query) || hidden_by_rule
}

/// What the tensor comparison of a plan hides for two local positions.
fn hides(rule: PositionRule, causal: bool, query: i64, key: i64) -> bool {
    let by_rule = match rule {
        PositionRule::Unrestricted => false,
        PositionRule::Window(window) => key + window <= query,
        PositionRule::Chunk { width, phase } => (key + phase) / width != (query + phase) / width,
    };
    (causal && key > query) || by_rule
}

/// The scalar oracle is the documented table, also at the ends of the integer range.
#[test]
fn excludes_is_the_documented_table() {
    let mut rules = rules_up_to(5);
    rules.push(AttentionConnectivity::SlidingWindow { window: 0 });
    rules.push(AttentionConnectivity::ChunkedLocal { chunk: 0 });
    rules.push(AttentionConnectivity::SlidingWindow { window: usize::MAX });
    rules.push(AttentionConnectivity::ChunkedLocal { chunk: usize::MAX });
    let mut positions = (0..12).collect::<Vec<usize>>();
    positions.extend([usize::MAX - 1, usize::MAX]);
    for rule in rules {
        for causal in [false, true] {
            for &query in &positions {
                for &key in &positions {
                    assert_eq!(
                        rule.excludes(causal, query, key),
                        table(rule, causal, query, key),
                        "{rule:?} causal={causal} q={query} k={key}"
                    );
                }
            }
        }
    }
}

/// A rule is refused exactly when a token cannot see itself, and names its own width.
#[test]
fn a_rule_is_refused_exactly_when_tokens_cannot_see_themselves() {
    for rule in rules_up_to(4) {
        assert_eq!(connectivity_fault(rule), None);
        assert!((0..20).all(|position| !rule.excludes(true, position, position)));
    }
    let blind = [
        (
            AttentionConnectivity::SlidingWindow { window: 0 },
            ConnectivityFault::ZeroWindow,
        ),
        (
            AttentionConnectivity::ChunkedLocal { chunk: 0 },
            ConnectivityFault::ZeroChunk,
        ),
    ];
    for (rule, fault) in blind {
        assert_eq!(connectivity_fault(rule), Some(fault));
        assert!((0..20).all(|position| rule.excludes(false, position, position)));
    }
}

/// Under causality a query sees one run of keys that ends at itself.
#[test]
fn causal_rules_show_one_run_of_keys_ending_at_the_query() {
    for rule in rules_up_to(5) {
        for query in 0..17usize {
            let first = match rule {
                AttentionConnectivity::Global => 0,
                AttentionConnectivity::SlidingWindow { window } => {
                    (query + 1).saturating_sub(window)
                }
                AttentionConnectivity::ChunkedLocal { chunk } => query - query % chunk,
            };
            let visible = (0..30usize)
                .filter(|&key| !rule.excludes(true, query, key))
                .collect::<Vec<_>>();
            assert_eq!(visible, (first..=query).collect::<Vec<_>>(), "{rule:?}");
        }
    }
}

/// A plan hides exactly the rule's links between absolute positions, at every start and length.
#[test]
fn position_plans_hide_exactly_the_links_of_the_rule() {
    for rule in rules_up_to(9) {
        for causal in [false, true] {
            for keys in 1..=7usize {
                for key_start in 0..=9usize {
                    let plan = plan_positions(rule, causal, false, 1, keys, key_start).unwrap();
                    let mut hidden = false;
                    for query in 0..keys {
                        for key in 0..keys {
                            let expected =
                                rule.excludes(causal, key_start + query, key_start + key);
                            hidden |= expected;
                            assert_eq!(
                                hides(plan.rule, causal, query as i64, key as i64),
                                expected,
                                "{rule:?} causal={causal} K={keys} start={key_start}"
                            );
                        }
                    }
                    // Positions are left out only when nothing is hidden, and
                    // then no needless plane is built for a rule alone.
                    if plan.source == PositionSource::Unneeded {
                        assert!(!hidden);
                    } else if !causal {
                        assert!(hidden);
                    }
                }
            }
        }
    }
}

/// The peak is the largest number that a mask needs: parameters, sums, and token counts.
///
/// Ordinals are formed from a running count, which reaches `K` in a row
/// without padding although the last ordinal is only `K - 1`.
#[test]
fn position_peaks_are_attained_and_never_exceeded() {
    for rule in rules_up_to(9) {
        for keys in 1..=7usize {
            for (key_start, masked) in
                (0..=9usize).flat_map(|start| [(start, false), (start, true)])
            {
                let plan = plan_positions(rule, true, masked, keys, keys, key_start).unwrap();
                let mut formed = (0..keys as i64).collect::<Vec<_>>();
                match plan.rule {
                    PositionRule::Unrestricted => {}
                    PositionRule::Window(window) => {
                        formed.extend((0..keys as i64).map(|position| position + window));
                        formed.push(window);
                    }
                    PositionRule::Chunk { width, phase } => {
                        formed.extend((0..keys as i64).map(|position| position + phase));
                        formed.extend([width, phase]);
                    }
                }
                if masked {
                    assert_eq!(plan.source, PositionSource::Ordinals { query_offset: 0 });
                    formed.extend((1..=keys).map(|count| count as i64));
                }
                assert_eq!(
                    formed.into_iter().max(),
                    Some(plan.peak),
                    "{rule:?} K={keys} start={key_start} masked={masked}"
                );
            }
        }
    }
}

/// Short key axes are refused before integers that leave `i64`, except for unpadded global rules.
#[test]
fn plans_name_the_first_fault() {
    let window = AttentionConnectivity::SlidingWindow { window: 2 };
    let chunked = AttentionConnectivity::ChunkedLocal { chunk: 2 };
    for (rule, causal, masked, refused) in [
        (AttentionConnectivity::Global, true, false, false),
        (AttentionConnectivity::Global, false, true, false),
        (AttentionConnectivity::Global, true, true, true),
        (window, false, false, true),
        (chunked, true, false, true),
    ] {
        let plan = plan_positions(rule, causal, masked, 3, 2, 0);
        assert_eq!(plan.is_err(), refused, "{rule:?}");
        if refused {
            assert_eq!(plan, Err(PositionFault::ShortKeys));
        }
    }
    // `K - 1 + W` may reach `i64::MAX` but not pass it.
    let keys = (1_usize << 62) + 1;
    let fits = AttentionConnectivity::SlidingWindow { window: keys - 2 };
    let plan = plan_positions(fits, true, false, 1, keys, 0).unwrap();
    assert_eq!(plan.peak, i64::MAX);
    let overflows = AttentionConnectivity::SlidingWindow { window: keys - 1 };
    assert_eq!(
        plan_positions(overflows, true, false, 1, keys, 0),
        Err(PositionFault::Overflow)
    );
    // A window as wide as the keys hides nothing, so nothing is added.
    let unneeded = AttentionConnectivity::SlidingWindow { window: keys };
    let plan = plan_positions(unneeded, false, false, 1, keys, 0).unwrap();
    assert_eq!(plan.source, PositionSource::Unneeded);
    // Too many queries win over a window that would also overflow.
    assert_eq!(
        plan_positions(overflows, true, false, keys + 1, keys, 0),
        Err(PositionFault::ShortKeys)
    );
}

/// Leading rows of a causal mask with more queries than keys see no key.
#[test]
fn rows_before_the_first_key_see_nothing() {
    let plan = plan_positions(AttentionConnectivity::Global, true, false, 5, 2, 0).unwrap();
    let visible = |row: i64| {
        (0..2)
            .filter(|&key| !hides(plan.rule, true, row + 2 - 5, key))
            .count()
    };
    assert_eq!((0..5).map(visible).collect::<Vec<_>>(), [0, 0, 0, 1, 2]);
}

/// A decode step sees the keys that its token's row of a full pass sees, if the cache still holds them.
#[test]
fn cached_steps_see_what_the_full_pass_sees() {
    /// Length of the full pass.
    const TOKENS: usize = 9;
    for rule in rules_up_to(5) {
        let full = plan_positions(rule, true, false, TOKENS, TOKENS, 0).unwrap();
        for token in 0..TOKENS {
            for dropped in 0..=token {
                let step =
                    plan_positions(rule, true, false, 1, token + 1 - dropped, dropped).unwrap();
                for key in dropped..=token {
                    assert_eq!(
                        hides(
                            step.rule,
                            true,
                            (token - dropped) as i64,
                            (key - dropped) as i64
                        ),
                        hides(full.rule, true, token as i64, key as i64),
                        "{rule:?} token={token} key={key} dropped={dropped}"
                    );
                }
            }
        }
    }
}

proptest::proptest! {
    /// Padding takes no room in a window, and valid tokens never see a later one under causality.
    #[test]
    fn windows_count_only_valid_tokens(
        valid in proptest::collection::vec(proptest::bool::ANY, 1..14),
        window in 1usize..6,
        causal in proptest::bool::ANY,
    ) {
        let ordinals = token_ordinals(&valid);
        let rule = AttentionConnectivity::SlidingWindow { window };
        let plan = plan_positions(rule, causal, true, 1, valid.len(), 0).unwrap();
        for query in (0..valid.len()).filter(|&column| valid[column]) {
            for key in (0..valid.len()).filter(|&column| valid[column]) {
                let between = if key < query {
                    valid[key..query].iter().filter(|&&valid| valid).count()
                } else {
                    0
                };
                proptest::prop_assert_eq!(
                    hides(plan.rule, causal, ordinals[query] as i64, ordinals[key] as i64),
                    (causal && key > query) || between >= window
                );
            }
        }
    }

    /// Host ordinals number the valid tokens of a row from zero and are zero at padding.
    #[test]
    fn host_ordinals_number_the_valid_tokens(
        valid in proptest::collection::vec(proptest::bool::ANY, 0..20),
    ) {
        let ordinals = token_ordinals(&valid);
        proptest::prop_assert_eq!(ordinals.len(), valid.len());
        for (column, &ordinal) in ordinals.iter().enumerate() {
            let earlier = valid[..column].iter().filter(|&&valid| valid).count();
            proptest::prop_assert_eq!(ordinal, if valid[column] { earlier } else { 0 });
        }
    }
}
