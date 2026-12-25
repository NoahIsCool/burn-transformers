//! The Llama family's translation rules against a direct reading of the
//! references, plus boundary values, fault order, and cache storability.

use proptest::prelude::*;

use super::*;
use crate::models::llama::plan::{LayerReach, plan_ring};

/// Every variant, for exhaustive tables.
const VARIANTS: [LlamaVariant; 6] = LlamaVariant::ALL;

/// Four layers with a window of five keys and SmolLM3's default period; nothing explicit.
fn fields() -> ScheduleFields<'static> {
    ScheduleFields {
        layers: 4,
        sliding_window: Some(5),
        use_sliding_window: true,
        max_window_layers: None,
        layer_types: None,
        no_rope_layers: None,
        no_rope_layer_interval: Some(4),
    }
}

/// The schedule as the references read, one check after the other.
///
/// This is the straightforward translation that the verified rules replaced:
/// parse the NoPE fields, then the layer types or the default rule, then
/// require a positive window for the sliding layers.
fn reference(
    variant: LlamaVariant,
    fields: ScheduleFields<'_>,
) -> Result<LayerRules, ScheduleFault> {
    let layers = fields.layers;
    let smollm3 = variant == LlamaVariant::SmolLm3;
    let rotary: Vec<bool> = match (fields.no_rope_layers, fields.no_rope_layer_interval) {
        (Some(listed), _) => {
            if listed.len() != layers || listed.iter().any(|&flag| flag > 1) {
                return Err(ScheduleFault::MalformedRotaryList);
            }
            if !smollm3 && listed.contains(&0) {
                return Err(ScheduleFault::UnreadNopeLayer);
            }
            listed.iter().map(|&flag| flag == 1).collect()
        }
        (None, None | Some(0)) if smollm3 => return Err(ScheduleFault::MissingInterval),
        (None, Some(interval)) if smollm3 => (1..=layers).map(|l| l % interval != 0).collect(),
        (None, _) => vec![true; layers],
    };
    let window = match variant {
        LlamaVariant::Mistral | LlamaVariant::SmolLm3 => fields.sliding_window,
        LlamaVariant::Qwen2 | LlamaVariant::Qwen3 => {
            fields.sliding_window.filter(|_| fields.use_sliding_window)
        }
        LlamaVariant::Llama | LlamaVariant::Olmo2 => None,
    };
    let sliding: Vec<bool> = if let Some(listed) = fields.layer_types {
        if variant == LlamaVariant::Mistral {
            return Err(ScheduleFault::UnreadLayerTypes);
        }
        if listed.len() != layers {
            return Err(ScheduleFault::LayerTypesLength);
        }
        if let Some(layer) = listed.iter().position(Option::is_none) {
            return Err(ScheduleFault::UnknownLayerType { layer });
        }
        if matches!(variant, LlamaVariant::Llama | LlamaVariant::Olmo2)
            && listed.contains(&Some(true))
        {
            return Err(ScheduleFault::UnreadSlidingLayer);
        }
        listed.iter().map(|&kind| kind == Some(true)).collect()
    } else {
        (0..layers)
            .map(|layer| {
                window.is_some()
                    && match variant {
                        LlamaVariant::Llama | LlamaVariant::Olmo2 => false,
                        LlamaVariant::Mistral => true,
                        LlamaVariant::Qwen2 | LlamaVariant::Qwen3 => {
                            layer >= fields.max_window_layers.unwrap_or(layers)
                        }
                        LlamaVariant::SmolLm3 => fields.use_sliding_window && !rotary[layer],
                    }
            })
            .collect()
    };
    if window == Some(0) {
        return Err(ScheduleFault::ZeroWindow);
    }
    if let (None, Some(layer)) = (window, sliding.iter().position(|&slides| slides)) {
        return Err(ScheduleFault::MissingWindow { layer });
    }
    let windows = sliding
        .iter()
        .map(|&slides| window.filter(|_| slides))
        .collect();
    Ok(LayerRules { rotary, windows })
}

/// Only Mistral and Qwen2 hard-code their attention biases, and only a contradiction is refused.
#[test]
fn attention_biases_follow_the_reference_or_refuse_a_contradiction() {
    for variant in VARIANTS {
        for serialized in [None, Some(false), Some(true)] {
            let expected = match (variant, serialized) {
                (LlamaVariant::Mistral, Some(true)) | (LlamaVariant::Qwen2, Some(false)) => None,
                (LlamaVariant::Mistral, _) => Some(AttentionBias::Uniform(false)),
                (LlamaVariant::Qwen2, _) => Some(AttentionBias::QueryKeyValue),
                (_, flag) => Some(AttentionBias::Uniform(flag == Some(true))),
            };
            assert_eq!(
                attention_bias(variant, serialized),
                expected,
                "{variant:?} {serialized:?}"
            );
        }
    }
}

/// MLP biases are read by Llama and SmolLM3 alone; elsewhere only `true` is refused.
#[test]
fn mlp_biases_are_refused_where_the_reference_ignores_them() {
    for variant in VARIANTS {
        let reads = matches!(variant, LlamaVariant::Llama | LlamaVariant::SmolLm3);
        assert_eq!(mlp_bias(variant, None), Some(false), "{variant:?}");
        assert_eq!(mlp_bias(variant, Some(false)), Some(false), "{variant:?}");
        assert_eq!(
            mlp_bias(variant, Some(true)),
            reads.then_some(true),
            "{variant:?}"
        );
    }
}

/// Repairing one violated rule after the other walks through the documented order.
#[test]
fn schedule_faults_follow_the_check_order() {
    let unknown = [Some(false), None, Some(true), None];
    let sliding = [Some(false), Some(false), Some(true), Some(true)];
    let global = [Some(false); 4];
    let broken = ScheduleFields {
        sliding_window: Some(0),
        layer_types: Some(&unknown[..3]),
        no_rope_layers: Some(&[1, 0, 2, 1]),
        ..fields()
    };
    let qwen = LlamaVariant::Qwen3;
    assert_eq!(
        layer_schedule(qwen, broken),
        Err(ScheduleFault::MalformedRotaryList)
    );
    let broken = ScheduleFields {
        no_rope_layers: Some(&[1, 0, 1, 1]),
        ..broken
    };
    assert_eq!(
        layer_schedule(qwen, broken),
        Err(ScheduleFault::UnreadNopeLayer)
    );
    let broken = ScheduleFields {
        no_rope_layers: Some(&[1; 4]),
        ..broken
    };
    assert_eq!(
        layer_schedule(LlamaVariant::Mistral, broken),
        Err(ScheduleFault::UnreadLayerTypes)
    );
    assert_eq!(
        layer_schedule(qwen, broken),
        Err(ScheduleFault::LayerTypesLength)
    );
    let broken = ScheduleFields {
        layer_types: Some(&unknown),
        ..broken
    };
    assert_eq!(
        layer_schedule(qwen, broken),
        Err(ScheduleFault::UnknownLayerType { layer: 1 })
    );
    let broken = ScheduleFields {
        layer_types: Some(&sliding),
        ..broken
    };
    assert_eq!(
        layer_schedule(LlamaVariant::Llama, broken),
        Err(ScheduleFault::UnreadSlidingLayer)
    );
    assert_eq!(layer_schedule(qwen, broken), Err(ScheduleFault::ZeroWindow));
    // A zero window is refused even when no layer uses it.
    assert_eq!(
        layer_schedule(
            qwen,
            ScheduleFields {
                layer_types: Some(&global),
                ..broken
            }
        ),
        Err(ScheduleFault::ZeroWindow)
    );
    let broken = ScheduleFields {
        sliding_window: None,
        ..broken
    };
    assert_eq!(
        layer_schedule(qwen, broken),
        Err(ScheduleFault::MissingWindow { layer: 2 })
    );
    let repaired = ScheduleFields {
        sliding_window: Some(1),
        ..broken
    };
    assert_eq!(
        layer_schedule(qwen, repaired),
        Ok(LayerRules {
            rotary: vec![true; 4],
            windows: vec![None, None, Some(1), Some(1)],
        })
    );
}

/// SmolLM3 needs a positive period only when no explicit list decides.
#[test]
fn a_nope_period_is_required_exactly_without_an_explicit_list() {
    for interval in [None, Some(0)] {
        let without = ScheduleFields {
            no_rope_layer_interval: interval,
            ..fields()
        };
        assert_eq!(
            layer_schedule(LlamaVariant::SmolLm3, without),
            Err(ScheduleFault::MissingInterval)
        );
        let listed = ScheduleFields {
            no_rope_layers: Some(&[0, 1, 0, 1]),
            ..without
        };
        assert_eq!(
            layer_schedule(LlamaVariant::SmolLm3, listed)
                .unwrap()
                .rotary,
            [false, true, false, true]
        );
        // The other references rotate every layer and never read the period.
        for variant in VARIANTS {
            if variant != LlamaVariant::SmolLm3 {
                assert_eq!(layer_schedule(variant, without).unwrap().rotary, [true; 4]);
            }
        }
    }
}

/// Without lists, each variant's default rule decides which layers slide.
#[test]
fn default_windows_follow_each_reference() {
    let windows = |variant, fields| layer_schedule(variant, fields).unwrap().windows;
    let w = Some(5);
    for variant in [LlamaVariant::Llama, LlamaVariant::Olmo2] {
        assert_eq!(windows(variant, fields()), [None; 4]);
    }
    assert_eq!(windows(LlamaVariant::Mistral, fields()), [w; 4]);
    for variant in [LlamaVariant::Qwen2, LlamaVariant::Qwen3] {
        // Absent, the first sliding layer lies past the last one.
        assert_eq!(windows(variant, fields()), [None; 4]);
        for (first, expected) in [
            (0, [w; 4]),
            (3, [None, None, None, w]),
            (4, [None; 4]),
            (usize::MAX, [None; 4]),
        ] {
            let suffix = ScheduleFields {
                max_window_layers: Some(first),
                ..fields()
            };
            assert_eq!(windows(variant, suffix), expected);
            let gated = ScheduleFields {
                use_sliding_window: false,
                ..suffix
            };
            assert_eq!(windows(variant, gated), [None; 4]);
        }
    }
    assert_eq!(
        windows(LlamaVariant::SmolLm3, fields()),
        [None, None, None, w]
    );
    // SmolLM3's gate guards the default rule, Mistral reads the window directly.
    let gated = ScheduleFields {
        use_sliding_window: false,
        ..fields()
    };
    assert_eq!(windows(LlamaVariant::SmolLm3, gated), [None; 4]);
    assert_eq!(windows(LlamaVariant::Mistral, gated), [w; 4]);
}

/// A model without layers has an empty schedule rather than a fault.
#[test]
fn an_empty_model_has_an_empty_schedule() {
    let empty = ScheduleFields {
        layers: 0,
        layer_types: Some(&[]),
        no_rope_layers: Some(&[]),
        ..fields()
    };
    assert_eq!(
        layer_schedule(LlamaVariant::SmolLm3, empty),
        Ok(LayerRules {
            rotary: vec![],
            windows: vec![],
        })
    );
}

prop_compose! {
    /// Serialized schedule fields with lists that mostly, but not always, fit the depth.
    fn serialized()(
        layers in 0usize..6,
    )(
        layers in Just(layers),
        sliding_window in proptest::option::of(0usize..4),
        use_sliding_window in any::<bool>(),
        max_window_layers in proptest::option::of(0usize..8),
        layer_types in proptest::option::of(proptest::collection::vec(
            prop_oneof![6 => Just(Some(false)), 6 => Just(Some(true)), 1 => Just(None)],
            layers..layers + 2,
        )),
        no_rope_layers in proptest::option::of(proptest::collection::vec(
            prop_oneof![3 => Just(0usize), 12 => Just(1usize), 1 => Just(2usize)],
            layers..layers + 2,
        )),
        no_rope_layer_interval in proptest::option::of(0usize..5),
    ) -> (ScheduleFields<'static>, Option<Vec<Option<bool>>>, Option<Vec<usize>>) {
        (
            ScheduleFields {
                layers,
                sliding_window,
                use_sliding_window,
                max_window_layers,
                layer_types: None,
                no_rope_layers: None,
                no_rope_layer_interval,
            },
            layer_types,
            no_rope_layers,
        )
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4096))]

    /// Every outcome, fault included, equals the direct reading of the reference.
    #[test]
    fn schedules_equal_a_direct_reading_of_the_references(
        variant in proptest::sample::select(&VARIANTS[..]),
        (scalars, layer_types, no_rope_layers) in serialized(),
    ) {
        let fields = ScheduleFields {
            layer_types: layer_types.as_deref(),
            no_rope_layers: no_rope_layers.as_deref(),
            ..scalars
        };
        prop_assert_eq!(layer_schedule(variant, fields), reference(variant, fields));
    }

    /// The decode cache finds a layout for every accepted schedule at every capacity.
    #[test]
    fn accepted_schedules_fit_one_ring_at_every_capacity(
        variant in proptest::sample::select(&VARIANTS[..]),
        (scalars, layer_types, no_rope_layers) in serialized(),
        capacity in 0usize..8,
    ) {
        let fields = ScheduleFields {
            layer_types: layer_types.as_deref(),
            no_rope_layers: no_rope_layers.as_deref(),
            ..scalars
        };
        if let Ok(rules) = layer_schedule(variant, fields) {
            let reach = rules
                .windows
                .iter()
                .map(|window| window.map_or(LayerReach::Global, LayerReach::Sliding))
                .collect::<Vec<_>>();
            let plan = plan_ring(&reach, capacity);
            prop_assert!(plan.is_ok(), "{plan:?}");
        }
    }
}
