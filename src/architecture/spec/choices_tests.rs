//! The specification choices against plain lists of checks over every combination of options,
//! and the matrix bounds against every parameter shape of a mixer.

use proptest::prelude::*;

use super::*;

/// All 128 combinations of the seven option facts.
fn all_facts() -> impl Iterator<Item = OptionFacts> {
    (0..128_u8).map(|bits| {
        let bit = |index: u8| (bits >> index) & 1 == 1;
        OptionFacts {
            softcap: bit(0),
            softcap_in_range: bit(1),
            sinks: bit(2),
            full_width_norm: bit(3),
            query_key_norm: bit(4),
            silu_gate: bit(5),
            output_gate: bit(6),
        }
    })
}

/// The first violated option rule equals a search through the rules in their documented order.
#[test]
fn option_faults_follow_the_check_order() {
    let mut accepted = 0;
    for facts in all_facts() {
        let expected = [
            (
                facts.softcap && !facts.softcap_in_range,
                OptionFault::SoftcapRange,
            ),
            (facts.sinks && facts.softcap, OptionFault::CappedSinks),
            (
                facts.full_width_norm && !facts.query_key_norm,
                OptionFault::UnusedNormScope,
            ),
            (
                facts.silu_gate && !facts.output_gate,
                OptionFault::UnusedGateActivation,
            ),
        ]
        .into_iter()
        .find_map(|(violated, fault)| violated.then_some(fault));
        assert_eq!(option_fault(facts), expected, "{facts:?}");
        accepted += usize::from(expected.is_none());
    }
    // Five of eight cap and sink combinations, three of four norms, three of four gates.
    assert_eq!(accepted, 5 * 3 * 3);
}

/// With accepted options, the built gate is SiLU exactly when SiLU is selected.
#[test]
fn accepted_gate_activations_take_effect() {
    for facts in all_facts() {
        let gate = gate_choice(facts.output_gate, facts.silu_gate);
        assert_eq!(gate == GateChoice::None, !facts.output_gate);
        if option_fault(facts).is_none() {
            assert_eq!(gate == GateChoice::Silu, facts.silu_gate, "{facts:?}");
        }
    }
}

/// A capped encoder is reported before stacks of different widths.
#[test]
fn stack_pairs_need_an_uncapped_encoder_of_equal_width() {
    assert_eq!(stack_pair_fault(false, 8, 8), None);
    for decoder in [7, 9] {
        assert_eq!(
            stack_pair_fault(false, 8, decoder),
            Some(StackPairFault::WidthMismatch)
        );
    }
    for decoder in [7, 8, 9] {
        assert_eq!(
            stack_pair_fault(true, 8, decoder),
            Some(StackPairFault::CappedEncoder)
        );
    }
}

/// Only the legacy scale depends on the position encoding; `None` keeps the kernel's scale.
#[test]
fn stated_scales_ignore_the_position_encoding() {
    for (scale, with_t5_bias, without) in [
        (ScoreScale::Auto, Some(1.0), None),
        (ScoreScale::InverseSqrtHeadDim, None, None),
        (ScoreScale::Unscaled, Some(1.0), Some(1.0)),
        (ScoreScale::Fixed { value: 0.25 }, Some(0.25), Some(0.25)),
    ] {
        assert_eq!(scale.grouped_query_scale(true), with_t5_bias, "{scale:?}");
        assert_eq!(scale.grouped_query_scale(false), without, "{scale:?}");
    }
    assert_eq!(ScoreScale::default(), ScoreScale::Auto);
}

/// A matrix fits up to its last countable element.
#[test]
fn matrices_fit_up_to_the_last_countable_element() {
    let half = 1_usize << (usize::BITS / 2);
    for (rows, columns, fits) in [
        (usize::MAX, 1, true),
        (usize::MAX, 2, false),
        (usize::MAX / 32, 32, true),
        (usize::MAX / 32 + 1, 32, false),
        (half, half - 1, true),
        (half, half, false),
        (0, usize::MAX, true),
    ] {
        assert_eq!(matrix_fits(rows, columns), fits, "{rows} by {columns}");
        assert_eq!(matrix_fits(columns, rows), fits, "{columns} by {rows}");
    }
}

/// Whether `usize` counts the elements of every `[rows, columns]` matrix, multiplied without wrapping.
fn all_fit(shapes: &[[u128; 2]]) -> bool {
    shapes
        .iter()
        .all(|[rows, columns]| rows.saturating_mul(*columns) <= usize::MAX as u128)
}

/// Positive extents: small ones, ones whose pairwise products lie around `usize::MAX`, and huge ones.
fn extent() -> impl Strategy<Value = usize> {
    let root = 1_usize << (usize::BITS / 2);
    prop_oneof![
        4 => 1..9_usize,
        3 => root / 8..root,
        1 => usize::MAX / 64..=usize::MAX,
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4096))]

    /// A recurrent mixer is accepted exactly when each of its parameter matrices can be counted.
    ///
    /// The shapes are those that `GatedDeltaNetConfig::init` and
    /// `Mamba2Config::init` create.
    #[test]
    fn recurrent_mixers_fit_exactly_when_every_parameter_matrix_does(
        hidden in extent(),
        first in extent(),
        second in extent(),
        third in extent(),
        fourth in extent(),
        kernel in extent(),
    ) {
        let product = |a: usize, b: usize| (a as u128).saturating_mul(b as u128);
        let [width, window] = [hidden as u128, kernel as u128];

        let (key_heads, value_heads, key_head_dim, value_head_dim) = (first, second, third, fourth);
        let values = product(value_heads, value_head_dim);
        let channels = product(key_heads, key_head_dim).saturating_mul(2).saturating_add(values);
        prop_assert_eq!(
            delta_net_matrices_fit(hidden, key_heads, value_heads, key_head_dim, value_head_dim, kernel),
            all_fit(&[
                [channels, width],
                [values, width],
                [value_heads as u128, width],
                [channels, window],
                [width, values],
            ])
        );

        let (heads, head_dim, state_dim, group_size) = (first, second, third, fourth);
        let inner = product(heads, head_dim);
        let state = product(heads / group_size, state_dim).saturating_mul(2);
        let convolved = inner.saturating_add(state);
        let projected = inner.saturating_add(convolved).saturating_add(heads as u128);
        prop_assert_eq!(
            mamba2_matrices_fit(hidden, heads, head_dim, state_dim, group_size, kernel),
            all_fit(&[[projected, width], [convolved, window], [width, inner]])
        );
    }
}

/// The last accepted widths and kernels, and the first refused ones.
#[test]
fn recurrent_mixers_fit_up_to_the_last_countable_element() {
    // One key and one value head: two key channels and `value_head_dim` value channels.
    let delta = |value_head_dim, kernel| delta_net_matrices_fit(8, 1, 1, 1, value_head_dim, kernel);
    let last = usize::MAX / 8 - 2;
    assert!(delta(last, 1));
    assert!(!delta(last + 1, 1));
    assert!(delta(2, usize::MAX / 4));
    assert!(!delta(2, usize::MAX / 4 + 1));
    // The key width, its double, and the sum of all widths may each overflow.
    assert!(!delta_net_matrices_fit(1, usize::MAX, 1, 2, 1, 1));
    assert!(!delta_net_matrices_fit(1, usize::MAX / 2 + 1, 1, 1, 1, 1));
    assert!(!delta_net_matrices_fit(1, usize::MAX / 2, 1, 1, 2, 1));

    // One head with one state channel: `2 * head_dim + 3` projected and `head_dim + 2` convolved.
    let mamba = |head_dim, kernel| mamba2_matrices_fit(8, 1, head_dim, 1, 1, kernel);
    let last = (usize::MAX / 8 - 3) / 2;
    assert!(mamba(last, 1));
    assert!(!mamba(last + 1, 1));
    assert!(mamba(2, usize::MAX / 4));
    assert!(!mamba(2, usize::MAX / 4 + 1));
    // A group size of zero describes no mixer, and one above the heads leaves no group.
    assert!(!mamba2_matrices_fit(8, 4, 4, 4, 0, 4));
    assert!(mamba2_matrices_fit(8, 4, 4, usize::MAX, 5, 4));
    assert!(!mamba2_matrices_fit(8, 4, 4, usize::MAX, 4, 4));
}
