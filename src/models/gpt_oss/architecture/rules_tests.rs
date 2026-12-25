//! gpt-oss's translation rules against direct lists of checks, plus boundary
//! values and what an accepted schedule guarantees.

use proptest::prelude::*;

use super::*;

/// The first setting in document order is reported, for every combination.
#[test]
fn unsupported_settings_are_reported_in_order() {
    let order = [
        UnsupportedSetting::Dropout,
        UnsupportedSetting::Activation,
        UnsupportedSetting::ClampLimit,
    ];
    for bits in 0..8 {
        let present = [0, 1, 2].map(|bit| bits >> bit & 1 == 1);
        let expected = present
            .iter()
            .position(|&present| present)
            .map(|first| order[first]);
        let [dropout, activation, limit] = present;
        assert_eq!(
            unsupported_setting(dropout, activation, limit),
            expected,
            "{present:?}"
        );
    }
}

/// Sliding layers get the window and global layers none; the window may be absent
/// only when no layer slides.
#[test]
fn listed_kinds_select_the_window_per_layer() {
    let kinds = [Some(true), Some(false), Some(true)];
    assert_eq!(
        layer_windows(3, Some(128), &kinds),
        Ok(vec![Some(128), None, Some(128)])
    );
    assert_eq!(
        layer_windows(3, None, &kinds),
        Err(ScheduleFault::MissingWindow { layer: 0 })
    );
    let global = [Some(false); 3];
    assert_eq!(layer_windows(3, None, &global), Ok(vec![None; 3]));
    assert_eq!(layer_windows(3, Some(1), &global), Ok(vec![None; 3]));
    assert_eq!(layer_windows(0, None, &[]), Ok(vec![]));
}

/// The length comes before the zero window, and both before any single layer.
#[test]
fn whole_schedule_faults_precede_the_layers() {
    let broken = [None, Some(true)];
    assert_eq!(
        layer_windows(3, Some(0), &broken),
        Err(ScheduleFault::LayerTypesLength)
    );
    assert_eq!(
        layer_windows(2, Some(0), &broken),
        Err(ScheduleFault::ZeroWindow)
    );
    // A zero window is refused even when no layer slides.
    assert_eq!(
        layer_windows(1, Some(0), &[Some(false)]),
        Err(ScheduleFault::ZeroWindow)
    );
}

/// The first layer that cannot be served decides which of its two faults is reported.
#[test]
fn the_first_unservable_layer_is_reported() {
    assert_eq!(
        layer_windows(3, None, &[Some(false), None, Some(true)]),
        Err(ScheduleFault::UnknownLayerType { layer: 1 })
    );
    assert_eq!(
        layer_windows(3, None, &[Some(false), Some(true), None]),
        Err(ScheduleFault::MissingWindow { layer: 1 })
    );
    assert_eq!(
        layer_windows(3, Some(4), &[Some(false), Some(true), None]),
        Err(ScheduleFault::UnknownLayerType { layer: 2 })
    );
}

/// The default schedule covers every supported depth and allocates nothing beyond it.
#[test]
fn default_schedules_stop_at_the_supported_depth() {
    assert!(bounded_default_schedule(0, 4).is_empty());
    assert_eq!(
        bounded_default_schedule(4, 4),
        [true, false, true, false],
        "the bound itself is supported"
    );
    assert!(bounded_default_schedule(5, 4).is_empty());
    assert!(bounded_default_schedule(usize::MAX, 4).is_empty());
}

/// The reference's parse of `layer_types` as a direct list of checks.
fn parsed(
    layers: usize,
    window: Option<usize>,
    kinds: &[Option<bool>],
) -> Result<Vec<Option<usize>>, ScheduleFault> {
    if kinds.len() != layers {
        return Err(ScheduleFault::LayerTypesLength);
    }
    if window == Some(0) {
        return Err(ScheduleFault::ZeroWindow);
    }
    kinds
        .iter()
        .enumerate()
        .map(|(layer, kind)| match kind {
            Some(false) => Ok(None),
            Some(true) => window
                .map(Some)
                .ok_or(ScheduleFault::MissingWindow { layer }),
            None => Err(ScheduleFault::UnknownLayerType { layer }),
        })
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2048))]

    /// The schedule equals a direct parse, for every mixture of kinds and windows.
    #[test]
    fn schedules_equal_a_direct_parse(
        layers in 0usize..6,
        window in proptest::option::of(0usize..5),
        kinds in proptest::collection::vec(
            prop_oneof![5 => Just(Some(false)), 5 => Just(Some(true)), 1 => Just(None)],
            0..6,
        ),
        matching in proptest::bool::weighted(0.8),
    ) {
        // Mostly lists of the right length, so that the later checks are reached.
        let layers = if matching { kinds.len() } else { layers };
        prop_assert_eq!(
            layer_windows(layers, window, &kinds),
            parsed(layers, window, &kinds)
        );
    }

    /// Every default schedule is accepted with every positive window.
    #[test]
    fn default_schedules_are_always_served(layers in 0usize..200, window in 1usize..5) {
        let kinds: Vec<Option<bool>> = bounded_default_schedule(layers, 199)
            .into_iter()
            .map(Some)
            .collect();
        let windows = layer_windows(layers, Some(window), &kinds).unwrap();
        prop_assert_eq!(windows.len(), layers);
        for (layer, found) in windows.into_iter().enumerate() {
            prop_assert_eq!(found, (layer % 2 == 0).then_some(window));
        }
    }
}
