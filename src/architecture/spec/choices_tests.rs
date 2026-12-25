//! The specification choices against plain lists of checks over every combination of options.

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
