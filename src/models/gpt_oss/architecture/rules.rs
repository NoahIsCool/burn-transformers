//! Verified translation rules of gpt-oss.
//!
//! [`super`] turns a serialized configuration into an executable topology. These
//! decisions of that translation need no floating point, no strings, and no
//! tensor types, and are made here:
//!
//! * [`unsupported_setting`]: the first setting that the reference would ignore
//!   or that this graph cannot honor;
//! * [`layer_windows`]: the sliding window of each layer, or the first reason
//!   why `layer_types` and `sliding_window` describe no schedule;
//! * [`bounded_default_schedule`]: the reference's default `layer_types`, never
//!   longer than the supported depth.
//!
//! # Verified properties
//!
//! Verus checks this file through `verus/gpt_oss.rs`. A schedule is returned
//! exactly when `layer_types` lists one known kind per layer, the window is not
//! zero, and every sliding layer has a window; it then gives each sliding layer
//! that one positive window and every other layer none. Otherwise the fault is
//! the first in check order: the length, the zero window, and then the first
//! layer that cannot be served. The default schedule alternates from a sliding
//! layer, always describes a valid schedule when a window is configured
//! (`lemma_default_schedule_is_served`), and has no entry at all beyond the
//! supported depth, so an absurd layer count allocates nothing. The decode
//! cache keeps every layer of an accepted schedule with its own window at every
//! capacity (`lemma_cache_keeps_every_window`).

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

use crate::models::gpt_oss::plan::default_schedule;
#[cfg(verus_keep_ghost)]
use crate::models::gpt_oss::plan::{RingAssignment, assigns_ring};

// Settings that the reference hard-codes.

/// A setting that cannot be honored, in check order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnsupportedSetting {
    /// Attention dropout is not implemented.
    Dropout,
    /// The experts hard-code the clamped SwiGLU and never read `hidden_act`.
    Activation,
    /// The experts hard-code their clamp and never read `swiglu_limit`.
    ClampLimit,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Whether the configuration carries the setting that `fault` names.
pub(crate) open spec fn carries(
    dropout: bool,
    other_activation: bool,
    other_limit: bool,
    fault: UnsupportedSetting,
) -> bool {
    match fault {
        UnsupportedSetting::Dropout => dropout,
        UnsupportedSetting::Activation => other_activation,
        UnsupportedSetting::ClampLimit => other_limit,
    }
}

/// Position of a setting in the check order.
pub(crate) open spec fn setting_rank(fault: UnsupportedSetting) -> int {
    match fault {
        UnsupportedSetting::Dropout => 0,
        UnsupportedSetting::Activation => 1,
        UnsupportedSetting::ClampLimit => 2,
    }
}

} // verus!

/// Returns the first setting that differs from what the reference hard-codes.
///
/// `dropout` says that `attention_dropout` is not zero, `other_activation` that
/// `hidden_act` is not `silu`, and `other_limit` that a `swiglu_limit` other
/// than the hard-coded clamp is present.
///
/// Verified: `None` exactly when all three are false; otherwise the first one
/// in the order of [`UnsupportedSetting`].
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(first =>
    ensures
        match first {
            None => forall|fault: UnsupportedSetting|
                !#[trigger] carries(dropout, other_activation, other_limit, fault),
            Some(first) => {
                &&& carries(dropout, other_activation, other_limit, first)
                &&& forall|fault: UnsupportedSetting| setting_rank(fault) < setting_rank(first)
                    ==> !#[trigger] carries(dropout, other_activation, other_limit, fault)
            },
        },
))]
pub(crate) fn unsupported_setting(
    dropout: bool,
    other_activation: bool,
    other_limit: bool,
) -> Option<UnsupportedSetting> {
    if dropout {
        Some(UnsupportedSetting::Dropout)
    } else if other_activation {
        Some(UnsupportedSetting::Activation)
    } else if other_limit {
        Some(UnsupportedSetting::ClampLimit)
    } else {
        None
    }
}

// Layer schedule.

/// Why the serialized fields describe no layer schedule, in check order.
///
/// The last two concern one layer each; the first layer with either is
/// reported.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScheduleFault {
    /// `layer_types` does not list one entry per layer.
    LayerTypesLength,
    /// The window holds no token.
    ZeroWindow,
    /// A layer has an unknown attention kind.
    UnknownLayerType {
        /// The first layer that cannot be served.
        layer: usize,
    },
    /// A layer slides, but no window is configured.
    MissingWindow {
        /// The first layer that cannot be served.
        layer: usize,
    },
}

#[cfg(verus_keep_ghost)]
verus! {

/// A layer of serialized kind `kind` can be built: global, or sliding with a window.
pub(crate) open spec fn servable(kind: Option<bool>, window: Option<usize>) -> bool {
    match kind {
        Some(slides) => slides ==> window is Some,
        None => false,
    }
}

/// The window of a layer of kind `kind`: the configured one exactly when it slides.
pub(crate) open spec fn window_of(kind: Option<bool>, window: Option<usize>) -> Option<usize> {
    if kind == Some(true) {
        window
    } else {
        None
    }
}

/// The fields describe a schedule of `layers` layers.
pub(crate) open spec fn describes_schedule(
    layers: usize,
    window: Option<usize>,
    layer_types: Seq<Option<bool>>,
) -> bool {
    &&& layer_types.len() == layers
    &&& window != Some(0usize)
    &&& forall|l: int| 0 <= l < layer_types.len() ==> servable(#[trigger] layer_types[l], window)
}

/// `layer` is the first layer that cannot be served.
pub(crate) open spec fn first_unservable(
    layer_types: Seq<Option<bool>>,
    window: Option<usize>,
    layer: int,
) -> bool {
    &&& 0 <= layer < layer_types.len()
    &&& !servable(layer_types[layer], window)
    &&& forall|l: int| 0 <= l < layer ==> servable(#[trigger] layer_types[l], window)
}

/// The default schedule describes a valid one whenever a positive window is configured.
///
/// `flags` is what `bounded_default_schedule` returns for a supported depth;
/// `layer_types` are the kinds that its flags are serialized as.
pub(crate) proof fn lemma_default_schedule_is_served(
    flags: Seq<bool>,
    layer_types: Seq<Option<bool>>,
    layers: usize,
    window: usize,
)
    requires
        flags.len() == layers,
        layer_types.len() == flags.len(),
        forall|l: int| 0 <= l < flags.len() ==> #[trigger] layer_types[l] == Some(flags[l]),
        window > 0,
    ensures
        describes_schedule(layers, Some(window), layer_types),
{
}

/// `shared` is the window of some sliding layer, or `None` when no layer slides.
///
/// This is what a search for the first sliding layer finds.
pub(crate) open spec fn is_shared_window(
    windows: Seq<Option<usize>>,
    shared: Option<usize>,
) -> bool {
    match shared {
        Some(_) => windows.contains(shared),
        None => forall|l: int| 0 <= l < windows.len() ==> #[trigger] windows[l] is None,
    }
}

/// The decode cache keeps every layer of an accepted schedule with its own window.
///
/// `windows` is what `layer_windows` returns for the kinds `layer_types`. The
/// cache plans with the flags `sliding` and with the window of any one sliding
/// layer, because they all share the configured one. A layer that
/// `ring_assignment` puts in the ring then has exactly the ring's window. A
/// layer in full storage is global, or its window is at least the capacity and
/// so never excludes a cached key.
pub(crate) proof fn lemma_cache_keeps_every_window(
    layer_types: Seq<Option<bool>>,
    window: Option<usize>,
    windows: Seq<Option<usize>>,
    sliding: Seq<bool>,
    shared: Option<usize>,
    capacity: usize,
    plan: RingAssignment,
    layer: int,
)
    requires
        windows.len() == layer_types.len(),
        forall|l: int| 0 <= l < windows.len() ==>
            #[trigger] windows[l] == window_of(layer_types[l], window),
        forall|l: int| 0 <= l < windows.len() ==> #[trigger] windows[l] != Some(0usize),
        sliding.len() == windows.len(),
        forall|l: int| 0 <= l < windows.len() ==>
            #[trigger] sliding[l] == (windows[l] is Some),
        is_shared_window(windows, shared),
        assigns_ring(sliding, shared, capacity, plan),
        0 <= layer < windows.len(),
    ensures
        plan.in_ring@[layer] ==> windows[layer] == Some(plan.window),
        !plan.in_ring@[layer] ==> windows[layer] is None || windows[layer]->Some_0 >= capacity,
{
    assert(sliding[layer] == (windows[layer] is Some));
    if windows[layer] is Some {
        // Some layer slides, so the search found one; both have the configured window.
        assert(shared is Some);
        let found = choose|l: int| 0 <= l < windows.len() && windows[l] == shared;
        assert(windows[found] == window_of(layer_types[found], window));
        assert(windows[layer] == window_of(layer_types[layer], window));
        assert(windows[layer] == shared);
    }
}

} // verus!

/// Returns the sliding window of each layer, `None` for a global layer.
///
/// `layer_types` holds `Some(true)` for a sliding layer, `Some(false)` for a
/// global one, and `None` for an unknown name.
///
/// Verified: windows are returned exactly when `describes_schedule` holds, one
/// per layer, each the configured positive window exactly where the layer
/// slides. A wrong length is reported before a zero window, and both before the
/// first layer that cannot be served.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(windows =>
    ensures
        windows is Ok == describes_schedule(layers, window, layer_types@),
        match windows {
            Ok(windows) => {
                &&& windows.len() == layers
                &&& forall|l: int| 0 <= l < layers ==>
                    #[trigger] windows@[l] == window_of(layer_types@[l], window)
                &&& forall|l: int| 0 <= l < layers ==> #[trigger] windows@[l] != Some(0usize)
            },
            Err(ScheduleFault::LayerTypesLength) => layer_types.len() != layers,
            Err(ScheduleFault::ZeroWindow) => {
                &&& layer_types.len() == layers
                &&& window == Some(0usize)
            },
            Err(ScheduleFault::UnknownLayerType { layer }) => {
                &&& layer_types.len() == layers
                &&& window != Some(0usize)
                &&& first_unservable(layer_types@, window, layer as int)
                &&& layer_types@[layer as int] is None
            },
            Err(ScheduleFault::MissingWindow { layer }) => {
                &&& layer_types.len() == layers
                &&& first_unservable(layer_types@, window, layer as int)
                &&& layer_types@[layer as int] == Some(true)
                &&& window is None
            },
        },
))]
pub(crate) fn layer_windows(
    layers: usize,
    window: Option<usize>,
    layer_types: &[Option<bool>],
) -> Result<Vec<Option<usize>>, ScheduleFault> {
    if layer_types.len() != layers {
        return Err(ScheduleFault::LayerTypesLength);
    }
    if let Some(0) = window {
        return Err(ScheduleFault::ZeroWindow);
    }
    let mut windows: Vec<Option<usize>> = Vec::with_capacity(layers);
    let mut layer: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            layer <= layer_types.len(),
            layer_types.len() == layers,
            window != Some(0usize),
            windows.len() == layer,
            forall|l: int| 0 <= l < layer ==> servable(#[trigger] layer_types@[l], window),
            forall|l: int| 0 <= l < layer ==>
                #[trigger] windows@[l] == window_of(layer_types@[l], window),
        decreases layer_types.len() - layer,
    ))]
    while layer < layer_types.len() {
        match (layer_types[layer], window) {
            (Some(false), _) => windows.push(None),
            (Some(true), Some(_)) => windows.push(window),
            (Some(true), None) => return Err(ScheduleFault::MissingWindow { layer }),
            (None, _) => return Err(ScheduleFault::UnknownLayerType { layer }),
        }
        layer += 1;
    }
    Ok(windows)
}

/// Returns the default sliding flag of each layer, or none beyond `maximum` layers.
///
/// Deserialization fills an absent `layer_types` before validation can refuse
/// an absurd depth, so it must not allocate one entry per declared layer.
///
/// Verified: a depth of at most `maximum` gets one flag per layer, layer `l`
/// sliding exactly when `(l + 1) mod 2 != 0`; a larger one gets none. The
/// result therefore never has more than `maximum` entries.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(flags =>
    ensures
        flags.len() == if layers <= maximum { layers as int } else { 0 },
        flags.len() <= maximum,
        forall|l: int| 0 <= l < flags.len() ==> #[trigger] flags@[l] == ((l + 1) % 2 != 0),
))]
pub(crate) fn bounded_default_schedule(layers: usize, maximum: usize) -> Vec<bool> {
    if layers <= maximum {
        default_schedule(layers)
    } else {
        Vec::new()
    }
}

#[cfg(test)]
#[path = "rules_tests.rs"]
mod tests;
