//! Stated, absent, and `null` extents against a direct reading of the three
//! forms, and the bounds that derived heads keep.

use proptest::prelude::*;

use super::*;

/// Defaults that differ from each other, with a default for both nullable fields.
const DEFAULTS: ExtentDefaults = ExtentDefaults {
    vocab_size: 11,
    hidden_size: 96,
    intermediate_size: 13,
    layers: 14,
    query_heads: 12,
    key_value_heads: Some(3),
    head_dim: Some(17),
    max_positions: 18,
};

/// A document that states no extent at all.
const NOTHING: StatedExtents = StatedExtents {
    vocab_size: None,
    hidden_size: None,
    intermediate_size: None,
    layers: None,
    query_heads: None,
    key_value_heads: None,
    head_dim: None,
    max_positions: None,
};

/// An empty document takes every default, including those of the nullable fields.
#[test]
fn absent_extents_take_the_constructor_defaults() {
    assert_eq!(
        resolve_extents(NOTHING, DEFAULTS),
        ModelExtents {
            vocab_size: 11,
            hidden_size: 96,
            intermediate_size: 13,
            layers: 14,
            query_heads: 12,
            key_value_heads: 3,
            head_dim: 17,
            max_positions: 18,
        }
    );
}

/// A stated zero is kept for validation to report; no default hides it.
#[test]
fn stated_zeros_are_never_replaced_by_defaults() {
    let zeros = StatedExtents {
        vocab_size: Some(0),
        hidden_size: Some(0),
        intermediate_size: Some(0),
        layers: Some(0),
        query_heads: Some(0),
        key_value_heads: Some(Some(0)),
        head_dim: Some(Some(0)),
        max_positions: Some(0),
    };
    assert_eq!(
        resolve_extents(zeros, DEFAULTS),
        ModelExtents {
            vocab_size: 0,
            hidden_size: 0,
            intermediate_size: 0,
            layers: 0,
            query_heads: 0,
            key_value_heads: 0,
            head_dim: 0,
            max_positions: 0,
        }
    );
}

/// An explicit `null` derives even where the constructor has a default.
#[test]
fn null_heads_derive_from_the_resolved_extents() {
    let null = StatedExtents {
        hidden_size: Some(100),
        key_value_heads: Some(None),
        head_dim: Some(None),
        ..NOTHING
    };
    let extents = resolve_extents(null, DEFAULTS);
    assert_eq!((extents.key_value_heads, extents.head_dim), (12, 8));
    // Without heads the width is zero instead of a division by zero.
    let headless = resolve_extents(
        StatedExtents {
            query_heads: Some(0),
            ..null
        },
        DEFAULTS,
    );
    assert_eq!((headless.key_value_heads, headless.head_dim), (0, 0));
}

/// Without a constructor default an absent key derives, exactly like a `null`.
#[test]
fn absent_heads_without_a_default_derive_too() {
    let defaults = ExtentDefaults {
        key_value_heads: None,
        head_dim: None,
        ..DEFAULTS
    };
    let null = StatedExtents {
        key_value_heads: Some(None),
        head_dim: Some(None),
        ..NOTHING
    };
    assert_eq!(
        resolve_extents(NOTHING, defaults),
        resolve_extents(null, defaults)
    );
    assert_eq!(resolve_extents(NOTHING, defaults).head_dim, 8);
}

proptest! {
    /// Every field equals its three-form rule, whatever the other fields state.
    #[test]
    fn extents_equal_their_rule_for_every_form(
        plain in proptest::array::uniform6(proptest::option::of(0usize..200)),
        nullable in proptest::array::uniform2(
            proptest::option::of(proptest::option::of(0usize..200)),
        ),
        default_heads in proptest::option::of(1usize..9),
        default_width in proptest::option::of(1usize..9),
    ) {
        let [vocab_size, hidden_size, intermediate_size, layers, query_heads, max_positions] = plain;
        let [key_value_heads, head_dim] = nullable;
        let defaults = ExtentDefaults {
            key_value_heads: default_heads,
            head_dim: default_width,
            ..DEFAULTS
        };
        let extents = resolve_extents(
            StatedExtents {
                vocab_size,
                hidden_size,
                intermediate_size,
                layers,
                query_heads,
                key_value_heads,
                head_dim,
                max_positions,
            },
            defaults,
        );
        let hidden = hidden_size.unwrap_or(96);
        let heads = query_heads.unwrap_or(12);
        let nullable_or = |stated: Option<Option<usize>>, default: Option<usize>, derived| {
            match (stated, default) {
                (Some(Some(value)), _) | (None, Some(value)) => value,
                (Some(None), _) | (None, None) => derived,
            }
        };
        prop_assert_eq!(
            extents,
            ModelExtents {
                vocab_size: vocab_size.unwrap_or(11),
                hidden_size: hidden,
                intermediate_size: intermediate_size.unwrap_or(13),
                layers: layers.unwrap_or(14),
                query_heads: heads,
                key_value_heads: nullable_or(key_value_heads, default_heads, heads),
                head_dim: nullable_or(
                    head_dim,
                    default_width,
                    hidden.checked_div(heads).unwrap_or(0),
                ),
                max_positions: max_positions.unwrap_or(18),
            }
        );
    }

    /// Derived heads divide evenly and never span more channels than the residual stream.
    #[test]
    fn derived_heads_fit_the_residual_width(hidden in any::<usize>(), heads in 1usize..1 << 40) {
        let extents = resolve_extents(
            StatedExtents {
                hidden_size: Some(hidden),
                query_heads: Some(heads),
                key_value_heads: Some(None),
                head_dim: Some(None),
                ..NOTHING
            },
            DEFAULTS,
        );
        prop_assert_eq!(extents.key_value_heads, heads);
        let span = heads.checked_mul(extents.head_dim);
        prop_assert!(span.is_some_and(|span| span <= hidden && hidden - span < heads));
        prop_assert_eq!(extents.head_dim == 0, hidden < heads);
    }
}
