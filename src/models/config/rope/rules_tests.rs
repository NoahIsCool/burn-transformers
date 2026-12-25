//! The RoPE rules against direct tables, transcriptions of both references, and
//! plain lists of checks, plus what an accepted mapping guarantees.

use proptest::prelude::*;

use super::*;

/// All algorithms in schema order.
const ALGORITHMS: [RopeType; 7] = [
    RopeType::Default,
    RopeType::Linear,
    RopeType::Dynamic,
    RopeType::Yarn,
    RopeType::LongRope,
    RopeType::Llama3,
    RopeType::Proportional,
];

/// Both softmax conventions.
const SOFTMAX: [SoftmaxMscale; 2] = [SoftmaxMscale::Unscaled, SoftmaxMscale::MscaleAllDimSquared];

/// Every way to state a magnitude key.
const KEYS: [MagnitudeKey; 3] = [
    MagnitudeKey::Absent,
    MagnitudeKey::Zero,
    MagnitudeKey::Nonzero,
];

/// A value is taken from the only place that states it, and a conflict follows the policy.
#[test]
fn duplicated_sources_resolve_by_the_policy() {
    let policies = [
        OnConflict::Report,
        OnConflict::KeepFirst,
        OnConflict::KeepSecond,
    ];
    let resolve = |first: Option<u8>, second: Option<u8>, policy| {
        resolve_sources(first, second, first == second, policy)
    };
    for policy in policies {
        assert_eq!(resolve(None, None, policy), Ok(None));
        assert_eq!(resolve(Some(1), None, policy), Ok(Some(1)));
        assert_eq!(resolve(None, Some(2), policy), Ok(Some(2)));
        assert_eq!(resolve(Some(3), Some(3), policy), Ok(Some(3)));
    }
    assert_eq!(
        policies.map(|policy| resolve(Some(1), Some(2), policy)),
        [
            Err(Disagreement {
                first: 1,
                second: 2
            }),
            Ok(Some(1)),
            Ok(Some(2)),
        ]
    );
}

/// The `fields read` column of the module table, written out per algorithm.
fn table_row(algorithm: RopeType) -> &'static [AlgorithmField] {
    use AlgorithmField as Field;
    match algorithm {
        RopeType::Default => &[],
        RopeType::Linear | RopeType::Proportional => &[Field::Factor],
        RopeType::Dynamic => &[Field::Factor, Field::OriginalMaxPositionEmbeddings],
        RopeType::Yarn => &[
            Field::Factor,
            Field::OriginalMaxPositionEmbeddings,
            Field::AttentionFactor,
            Field::BetaFast,
            Field::BetaSlow,
            Field::Mscale,
            Field::MscaleAllDim,
            Field::Truncate,
        ],
        RopeType::LongRope => &[
            Field::ShortFactor,
            Field::LongFactor,
            Field::Factor,
            Field::OriginalMaxPositionEmbeddings,
            Field::AttentionFactor,
        ],
        RopeType::Llama3 => &[
            Field::Factor,
            Field::LowFreqFactor,
            Field::HighFreqFactor,
            Field::OriginalMaxPositionEmbeddings,
        ],
    }
}

/// Every field in the order in which `field_at` visits them.
fn all_fields() -> [AlgorithmField; FIELD_COUNT] {
    std::array::from_fn(field_at)
}

/// The readers equal the module's table; the softmax correction adds one key to scaled algorithms.
#[test]
fn readers_equal_the_module_table() {
    for algorithm in ALGORITHMS {
        for field in all_fields() {
            let listed = table_row(algorithm).contains(&field);
            assert_eq!(
                field.is_read_by(algorithm, SoftmaxMscale::Unscaled),
                listed,
                "{algorithm:?} {field:?}"
            );
            let corrected = field == AlgorithmField::MscaleAllDim && algorithm != RopeType::Default;
            assert_eq!(
                field.is_read_by(algorithm, SoftmaxMscale::MscaleAllDimSquared),
                listed || corrected,
                "{algorithm:?} {field:?}"
            );
        }
    }
}

/// The verified order is the declared order of the translator's list, without repetition.
#[test]
fn fields_are_visited_in_schema_order() {
    assert_eq!(all_fields(), AlgorithmField::ALL);
    for (rank, field) in all_fields().into_iter().enumerate() {
        assert_eq!(
            all_fields().iter().position(|&other| other == field),
            Some(rank)
        );
    }
}

/// The section is reported before the interleaving, and neither to a caller that consumes them.
#[test]
fn multimodal_fields_are_unread_unless_consumed() {
    for section in [false, true] {
        for interleaved in [false, true] {
            assert_eq!(first_unread_mrope_field(section, interleaved, true), None);
            let expected = [
                (section, MropeField::Section),
                (interleaved, MropeField::Interleaved),
            ]
            .into_iter()
            .find_map(|(stated, field)| stated.then_some(field));
            assert_eq!(
                first_unread_mrope_field(section, interleaved, false),
                expected
            );
        }
    }
}

/// Only a whole-head family leaves a partial factor unread, and proportional RoPE never does.
#[test]
fn whole_head_families_leave_other_factors_unread() {
    for algorithm in ALGORITHMS {
        let rotation = |whole, one| head_rotation(algorithm, whole, one);
        if algorithm == RopeType::Proportional {
            for (whole, one) in [(false, false), (false, true), (true, false), (true, true)] {
                assert_eq!(
                    rotation(whole, one),
                    HeadRotation::Whole {
                        unread_factor: false
                    }
                );
            }
            continue;
        }
        assert_eq!(rotation(false, false), HeadRotation::Selected);
        assert_eq!(rotation(false, true), HeadRotation::Selected);
        assert_eq!(rotation(true, true), HeadRotation::Selected);
        assert_eq!(
            rotation(true, false),
            HeadRotation::Whole {
                unread_factor: true
            }
        );
    }
}

/// Dynamic NTK leaves exactly a trained context other than the maximum unread.
#[test]
fn only_a_different_trained_context_conflicts() {
    assert_eq!(conflicting_original(None, 8), None);
    assert_eq!(conflicting_original(Some(8), 8), None);
    for other in [0, 7, 9, usize::MAX] {
        assert_eq!(conflicting_original(Some(other), 8), Some(other));
    }
}

/// `_compute_yarn_parameters` of Transformers 5.2, with the keys that its result reads.
fn hugging_face_amplitude(stated: AmplitudeFields) -> (AmplitudeSource, Vec<AmplitudeField>) {
    // attention_factor = rope_parameters.get("attention_factor", None)
    if stated.attention_factor {
        return (
            AmplitudeSource::AttentionFactor,
            vec![AmplitudeField::AttentionFactor],
        );
    }
    // if mscale and mscale_all_dim: ratio, else get_mscale(factor)
    if stated.mscale == MagnitudeKey::Nonzero && stated.mscale_all_dim == MagnitudeKey::Nonzero {
        (
            AmplitudeSource::MagnitudeRatio,
            vec![AmplitudeField::Mscale, AmplitudeField::MscaleAllDim],
        )
    } else {
        (AmplitudeSource::Default, vec![])
    }
}

/// DeepSeek's rotary embedding: the ratio with defaults 1 and 0, or the crate's explicit factor.
fn deepseek_amplitude(stated: AmplitudeFields) -> (AmplitudeSource, Vec<AmplitudeField>) {
    if stated.mscale != MagnitudeKey::Absent || stated.mscale_all_dim != MagnitudeKey::Absent {
        (
            AmplitudeSource::MagnitudeRatio,
            vec![AmplitudeField::Mscale, AmplitudeField::MscaleAllDim],
        )
    } else if stated.attention_factor {
        (
            AmplitudeSource::AttentionFactor,
            vec![AmplitudeField::AttentionFactor],
        )
    } else {
        (AmplitudeSource::Default, vec![])
    }
}

/// The amplitude follows each reference, and the first stated key that nothing reads is found.
#[test]
fn yarn_amplitudes_follow_both_references() {
    for convention in [
        YarnMscaleConvention::HuggingFace,
        YarnMscaleConvention::DeepSeekReference,
    ] {
        for softmax in SOFTMAX {
            for attention_factor in [false, true] {
                for mscale in KEYS {
                    for mscale_all_dim in KEYS {
                        let stated = AmplitudeFields {
                            attention_factor,
                            mscale,
                            mscale_all_dim,
                        };
                        let (source, mut read) = match convention {
                            YarnMscaleConvention::HuggingFace => hugging_face_amplitude(stated),
                            YarnMscaleConvention::DeepSeekReference => deepseek_amplitude(stated),
                        };
                        if softmax == SoftmaxMscale::MscaleAllDimSquared {
                            read.push(AmplitudeField::MscaleAllDim);
                        }
                        let unread = [
                            (mscale != MagnitudeKey::Absent, AmplitudeField::Mscale),
                            (
                                mscale_all_dim != MagnitudeKey::Absent,
                                AmplitudeField::MscaleAllDim,
                            ),
                            (attention_factor, AmplitudeField::AttentionFactor),
                        ]
                        .into_iter()
                        .find(|(stated, field)| *stated && !read.contains(field))
                        .map(|(_, field)| field);
                        assert_eq!(
                            yarn_amplitude_source(convention, stated, softmax),
                            (source, unread),
                            "{convention:?} {softmax:?} {stated:?}"
                        );
                    }
                }
            }
        }
    }
}

/// Only a mapping shared by every layer can switch the rounding off.
#[test]
fn per_layer_mappings_cannot_disable_rounding() {
    for (stated, per_layer_type, truncate, unread) in [
        (None, false, true, false),
        (Some(true), false, true, false),
        (Some(false), false, false, false),
        (None, true, true, false),
        (Some(true), true, true, false),
        (Some(false), true, true, true),
    ] {
        assert_eq!(
            yarn_truncation(stated, per_layer_type),
            YarnTruncation { truncate, unread },
            "{stated:?} {per_layer_type}"
        );
    }
}

/// The softmax is corrected for a nonzero key of a scaled algorithm in a declaring family only.
#[test]
fn softmax_corrections_need_a_family_an_algorithm_and_a_key() {
    let mut corrected = 0;
    for softmax in SOFTMAX {
        for algorithm in ALGORITHMS {
            for key in KEYS {
                let corrects = corrects_softmax(softmax, algorithm, key);
                assert_eq!(
                    corrects,
                    (softmax, key) == (SoftmaxMscale::MscaleAllDimSquared, MagnitudeKey::Nonzero)
                        && algorithm != RopeType::Default
                );
                corrected += usize::from(corrects);
            }
        }
    }
    assert_eq!(corrected, 6);
}

/// An object is per layer type only when it has entries and all of them are objects.
#[test]
fn mapping_shapes_follow_the_number_of_objects() {
    assert_eq!(mapping_shape(0, 0), MappingShape::Uniform);
    assert_eq!(mapping_shape(3, 0), MappingShape::Uniform);
    assert_eq!(mapping_shape(3, 1), MappingShape::Mixed);
    assert_eq!(mapping_shape(3, 2), MappingShape::Mixed);
    assert_eq!(mapping_shape(3, 3), MappingShape::ByLayerType);
    assert_eq!(mapping_shape(1, 1), MappingShape::ByLayerType);
}

/// Facts of a mapping that every algorithm accepts, rotating all eight channels.
fn accepted(rope_type: RopeType) -> ParameterFacts<'static> {
    let table = FactorTable::Present {
        entries: 4,
        representable: true,
    };
    ParameterFacts {
        head_dim: 8,
        max_position_embeddings: 128,
        rope_type,
        theta: true,
        partial_factor: true,
        selected: Some(8),
        sections: Some(&[2, 1, 1]),
        factor: Scalar::Accepted,
        original: Some(64),
        beta_fast: true,
        beta_slow: true,
        beta_order: true,
        short_table: table,
        long_table: table,
        low_band: Scalar::Accepted,
        high_band: Scalar::Accepted,
        band_order: true,
    }
}

/// The rotated width is the selected one, or the whole head for proportional RoPE.
#[test]
fn accepted_mappings_report_their_rotated_width() {
    for algorithm in ALGORITHMS {
        assert_eq!(rotary_width(accepted(algorithm)), Ok(8), "{algorithm:?}");
        let half = ParameterFacts {
            selected: Some(4),
            sections: None,
            short_table: FactorTable::Present {
                entries: 2,
                representable: true,
            },
            long_table: FactorTable::Present {
                entries: 2,
                representable: true,
            },
            ..accepted(algorithm)
        };
        let width = if algorithm == RopeType::Proportional {
            8
        } else {
            4
        };
        assert_eq!(rotary_width(half), Ok(width), "{algorithm:?}");
    }
}

/// Widths and trained contexts are accepted up to their bounds and not beyond.
#[test]
fn width_and_context_bounds_are_exact() {
    let selected = |head_dim, selected| {
        rotary_width(ParameterFacts {
            head_dim,
            selected,
            sections: None,
            ..accepted(RopeType::Default)
        })
    };
    assert_eq!(selected(8, Some(2)), Ok(2));
    assert_eq!(selected(2, Some(2)), Ok(2));
    assert_eq!(selected(8, Some(1)), Err(ParameterFault::Selection));
    assert_eq!(selected(8, None), Err(ParameterFault::Selection));
    assert_eq!(selected(8, Some(10)), Err(ParameterFault::Selection));
    assert_eq!(selected(8, Some(3)), Err(ParameterFault::OddPrefix));
    assert_eq!(selected(3, Some(3)), Err(ParameterFault::OddHead));
    // One channel cannot form a pair, whatever selects it.
    assert_eq!(selected(1, Some(1)), Err(ParameterFault::Selection));
    let context = |original| {
        rotary_width(ParameterFacts {
            original,
            ..accepted(RopeType::Yarn)
        })
    };
    assert_eq!(context(Some(1)), Ok(8));
    assert_eq!(context(Some(128)), Ok(8));
    assert_eq!(context(Some(129)), Err(ParameterFault::Original));
    assert_eq!(context(Some(0)), Err(ParameterFault::Original));
    assert_eq!(context(None), Err(ParameterFault::MissingOriginal));
}

/// The first violated rule of a plain list of checks, in the documented order.
fn first_listed(facts: ParameterFacts<'_>) -> Result<usize, ParameterFault> {
    use ParameterFault as Fault;
    let is = |algorithms: &[RopeType]| algorithms.contains(&facts.rope_type);
    let proportional = is(&[RopeType::Proportional]);
    let width = if proportional {
        facts.head_dim
    } else {
        facts.selected.unwrap_or(0)
    };
    let pairs = width / 2;
    // Without sections, one of all pairs covers the width of every mapping.
    let whole = [pairs];
    let sections = facts.sections.unwrap_or(&whole);
    let covered: u128 = sections.iter().map(|&section| 2 * section as u128).sum();
    let needs_factor = is(&[
        RopeType::Linear,
        RopeType::Dynamic,
        RopeType::Yarn,
        RopeType::Llama3,
    ]);
    let needs_original = is(&[RopeType::Yarn, RopeType::LongRope, RopeType::Llama3]);
    let yarn = is(&[RopeType::Yarn]);
    let longrope = is(&[RopeType::LongRope]);
    let llama3 = is(&[RopeType::Llama3]);
    let usable = FactorTable::Present {
        entries: pairs,
        representable: true,
    };
    let checks = [
        (facts.head_dim == 0, Fault::ZeroHead),
        (!facts.theta, Fault::Theta),
        (!facts.partial_factor, Fault::PartialFactor),
        (
            !proportional && !(2..=facts.head_dim).contains(&width),
            Fault::Selection,
        ),
        (width % 2 == 1 && width == facts.head_dim, Fault::OddHead),
        (width % 2 == 1, Fault::OddPrefix),
        (
            facts.sections.is_some() && (sections.is_empty() || sections.contains(&0)),
            Fault::Sections(MropeSectionFault::EmptyOrZero),
        ),
        (
            covered != width as u128,
            Fault::Sections(MropeSectionFault::WidthMismatch),
        ),
        (
            needs_factor && facts.factor == Scalar::Absent,
            Fault::MissingFactor,
        ),
        (
            (needs_factor || proportional) && facts.factor == Scalar::Rejected,
            Fault::Factor,
        ),
        (
            needs_original && facts.original.is_none(),
            Fault::MissingOriginal,
        ),
        (
            needs_original
                && !(1..=facts.max_position_embeddings).contains(&facts.original.unwrap_or(0)),
            Fault::Original,
        ),
        (yarn && !facts.beta_fast, Fault::BetaFast),
        (yarn && !facts.beta_slow, Fault::BetaSlow),
        (yarn && !facts.beta_order, Fault::BetaOrder),
        (
            longrope && facts.short_table == FactorTable::Absent,
            Fault::MissingShortTable,
        ),
        (
            longrope && facts.short_table != usable,
            Fault::ShortTable { pairs },
        ),
        (
            longrope && facts.long_table == FactorTable::Absent,
            Fault::MissingLongTable,
        ),
        (
            longrope && facts.long_table != usable,
            Fault::LongTable { pairs },
        ),
        (
            llama3 && facts.low_band == Scalar::Absent,
            Fault::MissingLowBand,
        ),
        (
            llama3 && facts.high_band == Scalar::Absent,
            Fault::MissingHighBand,
        ),
        (llama3 && facts.low_band == Scalar::Rejected, Fault::LowBand),
        (
            llama3 && facts.high_band == Scalar::Rejected,
            Fault::HighBand,
        ),
        (llama3 && !facts.band_order, Fault::BandOrder),
    ];
    match checks.into_iter().find(|(violated, _)| *violated) {
        Some((_, fault)) => Err(fault),
        None => Ok(width),
    }
}

/// An optional field that is mostly accepted, so that later checks are reached.
fn scalar() -> impl Strategy<Value = Scalar> {
    prop_oneof![
        1 => Just(Scalar::Absent),
        1 => Just(Scalar::Rejected),
        6 => Just(Scalar::Accepted),
    ]
}

/// A factor table that mostly serves four pairs.
fn factor_table() -> impl Strategy<Value = FactorTable> {
    prop_oneof![
        1 => Just(FactorTable::Absent),
        2 => (0usize..6, any::<bool>()).prop_map(|(entries, representable)| FactorTable::Present {
            entries,
            representable,
        }),
        6 => Just(FactorTable::Present { entries: 4, representable: true }),
    ]
}

/// A verdict that is mostly favorable.
fn verdict() -> impl Strategy<Value = bool> {
    proptest::bool::weighted(0.93)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4096))]

    /// The first unread field equals a search through the table in schema order.
    #[test]
    fn unread_fields_equal_a_search_in_schema_order(
        stated in proptest::array::uniform12(proptest::bool::weighted(0.3)),
        algorithm in proptest::sample::select(&ALGORITHMS[..]),
        softmax in proptest::sample::select(&SOFTMAX[..]),
    ) {
        let mut read = table_row(algorithm).to_vec();
        if softmax == SoftmaxMscale::MscaleAllDimSquared && algorithm != RopeType::Default {
            read.push(AlgorithmField::MscaleAllDim);
        }
        let expected = all_fields()
            .into_iter()
            .zip(stated)
            .find(|(field, stated)| *stated && !read.contains(field))
            .map(|(field, _)| field);
        prop_assert_eq!(first_unread_field(&stated, algorithm, softmax), expected);
    }

    /// The verdict equals a plain list of checks for every algorithm and mixture of faults.
    #[test]
    fn range_checks_equal_a_plain_list(
        algorithm in proptest::sample::select(&ALGORITHMS[..]),
        (head_dim, selected) in prop_oneof![
            6 => Just((8, Some(8))),
            2 => (0usize..10, proptest::option::of(0usize..12)),
        ],
        sections in prop_oneof![
            3 => Just(None),
            3 => Just(Some(vec![2, 1, 1])),
            1 => proptest::collection::vec(0usize..4, 0..4).prop_map(Some),
            1 => Just(Some(vec![usize::MAX, usize::MAX])),
        ],
        (theta, partial_factor) in (verdict(), verdict()),
        factor in scalar(),
        original in prop_oneof![1 => Just(None), 6 => (0usize..20).prop_map(Some)],
        (beta_fast, beta_slow, beta_order, band_order) in
            (verdict(), verdict(), verdict(), verdict()),
        (short_table, long_table) in (factor_table(), factor_table()),
        (low_band, high_band) in (scalar(), scalar()),
    ) {
        let facts = ParameterFacts {
            head_dim,
            max_position_embeddings: 16,
            rope_type: algorithm,
            theta,
            partial_factor,
            selected,
            sections: sections.as_deref(),
            factor,
            original,
            beta_fast,
            beta_slow,
            beta_order,
            short_table,
            long_table,
            low_band,
            high_band,
            band_order,
        };
        prop_assert_eq!(rotary_width(facts), first_listed(facts));
    }
}
