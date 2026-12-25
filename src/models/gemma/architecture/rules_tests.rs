//! The Gemma family's translation rules against direct lists of checks, plus
//! boundary values and what an accepted configuration guarantees.

use proptest::prelude::*;

use super::*;

/// Both variants, for exhaustive tables.
const VARIANTS: [GemmaVariant; 2] = GemmaVariant::ALL;

/// Directives that both references honor.
const NOTHING: Directives = Directives {
    dropout: false,
    quantization: false,
    bidirectional: false,
    rope_parameters: false,
    rope_scaling: false,
    local_rope_base: false,
    attention_softcap: false,
    period: None,
};

/// Every combination of four flags, in counting order.
fn flags(bits: usize) -> [bool; 4] {
    [0, 1, 2, 3].map(|bit| bits >> bit & 1 == 1)
}

/// The first `null` in document order is reported, for every combination of fields.
#[test]
fn required_nulls_are_reported_in_field_order() {
    let order = [
        RequiredField::KeyValueHeads,
        RequiredField::HeadDim,
        RequiredField::QueryPreAttnScalar,
        RequiredField::SlidingWindow,
    ];
    for bits in 0..16 {
        let null = flags(bits);
        let [
            key_value_heads,
            head_dim,
            query_pre_attn_scalar,
            sliding_window,
        ] = null;
        let expected = null.iter().position(|&null| null).map(|first| order[first]);
        assert_eq!(
            required_null(RequiredNulls {
                key_value_heads,
                head_dim,
                query_pre_attn_scalar,
                sliding_window,
            }),
            expected,
            "{null:?}"
        );
    }
}

/// Each variant refuses exactly the fields that its own reference never reads.
#[test]
fn unread_fields_are_refused_by_their_own_variant_only() {
    let unread = |variant, directives| unsupported_directive(variant, directives);
    let [gemma2, gemma3] = VARIANTS;
    let period = |period| Directives {
        period: Some(period),
        ..NOTHING
    };
    assert_eq!(unread(gemma2, NOTHING), None);
    assert_eq!(unread(gemma3, NOTHING), None);
    // Gemma 2 refuses any period, Gemma 3 only a zero one.
    for any in [0, 1, 6] {
        assert_eq!(
            unread(gemma2, period(any)),
            Some(UnsupportedDirective::UnreadPeriod)
        );
    }
    assert_eq!(
        unread(gemma3, period(0)),
        Some(UnsupportedDirective::ZeroPeriod)
    );
    assert_eq!(unread(gemma3, period(1)), None);
    let local = Directives {
        local_rope_base: true,
        ..NOTHING
    };
    assert_eq!(
        unread(gemma2, local),
        Some(UnsupportedDirective::UnreadLocalRopeBase)
    );
    assert_eq!(unread(gemma3, local), None);
    let softcap = Directives {
        attention_softcap: true,
        ..NOTHING
    };
    assert_eq!(unread(gemma2, softcap), None);
    assert_eq!(
        unread(gemma3, softcap),
        Some(UnsupportedDirective::UnreadAttentionSoftcap)
    );
}

/// One RoPE source is accepted under either name, two are not.
#[test]
fn exactly_one_rope_source_may_be_present() {
    for variant in VARIANTS {
        for (rope_parameters, rope_scaling) in [(true, false), (false, true), (true, true)] {
            let directives = Directives {
                rope_parameters,
                rope_scaling,
                ..NOTHING
            };
            let expected =
                (rope_parameters && rope_scaling).then_some(UnsupportedDirective::TwoRopeSources);
            assert_eq!(unsupported_directive(variant, directives), expected);
        }
    }
}

/// Listed kinds win over the period; the length is checked before the names.
#[test]
fn explicit_schedules_are_taken_as_listed() {
    for variant in VARIANTS {
        let schedule = |layers, listed: &[Option<bool>]| {
            sliding_layers(variant, layers, Some(listed), Some(0))
        };
        assert_eq!(
            schedule(3, &[Some(false), Some(true), Some(false)]),
            Ok(vec![false, true, false])
        );
        assert_eq!(schedule(0, &[]), Ok(vec![]));
        assert_eq!(schedule(1, &[None, None]), Err(LayerTypesFault::Length));
        assert_eq!(schedule(1, &[]), Err(LayerTypesFault::Length));
        assert_eq!(
            schedule(4, &[Some(true), Some(false), None, None]),
            Err(LayerTypesFault::UnknownLayerType { layer: 2 })
        );
    }
}

/// Without a list, Gemma 2 alternates and Gemma 3 follows its period, six by default.
#[test]
fn default_schedules_follow_the_variant_period() {
    let [gemma2, gemma3] = VARIANTS;
    let sliding = |variant, period| sliding_layers(variant, 7, None, period);
    let every = |period: usize| Ok((1..=7).map(|layer| layer % period != 0).collect());
    assert_eq!(sliding(gemma2, None), every(2));
    // Gemma 2 never reads the field, not even a zero.
    assert_eq!(sliding(gemma2, Some(0)), every(2));
    assert_eq!(sliding(gemma3, None), every(6));
    assert_eq!(sliding(gemma3, Some(3)), every(3));
    assert_eq!(sliding(gemma3, Some(1)), Ok(vec![false; 7]));
    assert_eq!(sliding(gemma3, Some(0)), Err(LayerTypesFault::ZeroPeriod));
}

/// The first directive of a direct list of checks, in the documented order.
fn first_listed(variant: GemmaVariant, directives: Directives) -> Option<UnsupportedDirective> {
    let gemma2 = variant == GemmaVariant::Gemma2;
    [
        (directives.dropout, UnsupportedDirective::Dropout),
        (directives.quantization, UnsupportedDirective::Quantization),
        (
            directives.bidirectional,
            UnsupportedDirective::Bidirectional,
        ),
        (
            directives.rope_parameters && directives.rope_scaling,
            UnsupportedDirective::TwoRopeSources,
        ),
        (
            gemma2 && directives.period.is_some(),
            UnsupportedDirective::UnreadPeriod,
        ),
        (
            gemma2 && directives.local_rope_base,
            UnsupportedDirective::UnreadLocalRopeBase,
        ),
        (
            !gemma2 && directives.attention_softcap,
            UnsupportedDirective::UnreadAttentionSoftcap,
        ),
        (
            !gemma2 && directives.period == Some(0),
            UnsupportedDirective::ZeroPeriod,
        ),
    ]
    .into_iter()
    .find_map(|(present, directive)| present.then_some(directive))
}

/// Every form in which a configuration can state RoPE parameters.
const STATED: [StatedRope; 5] = [
    StatedRope::Absent,
    StatedRope::Uniform { is_default: false },
    StatedRope::Uniform { is_default: true },
    StatedRope::ByLayerType,
    StatedRope::Legacy,
];

/// Gemma 2 reads its one mapping in every layer and refuses one per layer type.
#[test]
fn gemma_2_layers_share_the_stated_rope() {
    for sliding in [false, true] {
        assert_eq!(
            STATED.map(|stated| rope_source(GemmaVariant::Gemma2, stated, sliding)),
            [
                Some(RopeSource::Default),
                Some(RopeSource::Stated),
                Some(RopeSource::Stated),
                None,
                Some(RopeSource::Stated),
            ]
        );
    }
}

/// Gemma 3 reads one mapping per kind, and the legacy scaling in global layers only.
#[test]
fn gemma_3_layers_read_the_rope_of_their_kind() {
    let sources =
        |sliding| STATED.map(|stated| rope_source(GemmaVariant::Gemma3Text, stated, sliding));
    let expected = |legacy| {
        [
            Some(RopeSource::Default),
            None,
            Some(RopeSource::Default),
            Some(RopeSource::OwnEntry),
            Some(legacy),
        ]
    };
    assert_eq!(sources(true), expected(RopeSource::Default));
    assert_eq!(sources(false), expected(RopeSource::Stated));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2048))]

    /// The reported directive is the first of the documented list, and an accepted
    /// configuration always has a default schedule.
    #[test]
    fn unsupported_directives_equal_the_first_of_the_list(
        variant in proptest::sample::select(&VARIANTS[..]),
        // Mostly absent, so that the later checks are reached as well.
        present in proptest::array::uniform7(proptest::bool::weighted(0.2)),
        period in proptest::option::of(0usize..4),
        layers in 0usize..20,
    ) {
        let directives = Directives {
            dropout: present[0],
            quantization: present[1],
            bidirectional: present[2],
            rope_parameters: present[3],
            rope_scaling: present[4],
            local_rope_base: present[5],
            attention_softcap: present[6],
            period,
        };
        let first = unsupported_directive(variant, directives);
        prop_assert_eq!(first, first_listed(variant, directives));
        if first.is_none() {
            let flags = sliding_layers(variant, layers, None, period);
            prop_assert_eq!(flags.map(|flags| flags.len()), Ok(layers));
        }
    }

    /// Listed schedules equal a direct parse: length first, then the first unknown name.
    #[test]
    fn listed_schedules_equal_a_direct_parse(
        variant in proptest::sample::select(&VARIANTS[..]),
        layers in 0usize..6,
        listed in proptest::collection::vec(
            prop_oneof![5 => Just(Some(false)), 5 => Just(Some(true)), 1 => Just(None)],
            0..6,
        ),
        period in proptest::option::of(0usize..4),
    ) {
        let expected = if listed.len() != layers {
            Err(LayerTypesFault::Length)
        } else {
            match listed.iter().position(Option::is_none) {
                Some(layer) => Err(LayerTypesFault::UnknownLayerType { layer }),
                None => Ok(listed.iter().map(|&kind| kind == Some(true)).collect()),
            }
        };
        prop_assert_eq!(
            sliding_layers(variant, layers, Some(&listed), period),
            expected
        );
    }
}
