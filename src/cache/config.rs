//! Validated logical capacity and physical retention dimensions.
//!
//! A session tracks `batch > 0` sequences and permits absolute lengths in
//! `0..=capacity`. A sliding ring retains at most `window <= capacity` tokens;
//! eviction changes physical storage, never absolute position numbering. These
//! integer-only checks precede tensor allocation and are independent of dtype.
//!
//! Model families size every layer's retention from their own architecture
//! configuration (a Mistral or Gemma sliding window, for example), so the
//! optional window here never changes what a model remembers; it is the
//! default ring width of raw cache banks built directly from a
//! [`CacheConfig`]. Every family ignores it, so one configuration serves
//! every family.
//!
//! # Verified behavior
//!
//! `verus/cache.rs` proves that a configuration exists exactly for positive
//! sequence counts and capacities and, with a window, for `0 < window <=
//! capacity` (a type invariant); that a rejection names the first violated
//! rule; and that every accessor returns the configured value.

use core::fmt;
use core::num::NonZeroUsize;

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Validated dimensions and retention policy for a decode cache.
///
/// `capacity` is the maximum *logical* length of every sequence. The optional
/// sliding window is the ring width of raw [`TensorCacheBank`] and
/// [`NativeKvCache`] sliding-ring groups that carry no window of their own; it
/// never changes absolute token positions. Model decode states take each
/// layer's window from the architecture instead and ignore this field, so one
/// configuration serves every family.
///
/// [`TensorCacheBank`]: super::TensorCacheBank
/// [`NativeKvCache`]: super::NativeKvCache
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheConfig {
    /// Number of independently tracked sequences, always nonzero.
    sequence_count: NonZeroUsize,
    /// Maximum absolute token count of each sequence, always nonzero.
    capacity: NonZeroUsize,
    /// Optional physical retention width, no greater than logical capacity.
    sliding_window: Option<NonZeroUsize>,
}

#[cfg(verus_keep_ghost)]
verus! {

impl CacheConfig {
    /// A ring never keeps more tokens than a sequence may have.
    #[verifier::type_invariant]
    pub closed spec fn window_fits(&self) -> bool {
        self.sliding_window matches Some(window) ==> window@ <= self.capacity@
    }

    /// Number of independently tracked sequences.
    pub closed spec fn sequences_view(&self) -> usize {
        self.sequence_count@
    }

    /// Maximum absolute token count of each sequence.
    pub closed spec fn capacity_view(&self) -> usize {
        self.capacity@
    }

    /// Width of the default ring, if one is configured.
    pub closed spec fn window_view(&self) -> Option<usize> {
        match self.sliding_window {
            Some(window) => Some(window@),
            None => None,
        }
    }
}

} // verus!

/// Creates a configuration without a window; [`CacheConfig::new`] wraps this verified function.
///
/// Verus cannot attach a contract to an associated function without a receiver.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        match result {
            Ok(config) => {
                &&& sequence_count > 0
                &&& capacity > 0
                &&& config.sequences_view() == sequence_count
                &&& config.capacity_view() == capacity
                &&& config.window_view() is None
            },
            Err(CacheConfigError::ZeroSequences) => sequence_count == 0,
            Err(CacheConfigError::ZeroCapacity) => sequence_count > 0 && capacity == 0,
            Err(_) => false,
        }
))]
fn checked_config(sequence_count: usize, capacity: usize) -> Result<CacheConfig, CacheConfigError> {
    let sequence_count =
        NonZeroUsize::new(sequence_count).ok_or(CacheConfigError::ZeroSequences)?;
    let capacity = NonZeroUsize::new(capacity).ok_or(CacheConfigError::ZeroCapacity)?;

    Ok(CacheConfig {
        sequence_count,
        capacity,
        sliding_window: None,
    })
}

impl CacheConfig {
    /// Creates a cache configuration without sliding-window eviction.
    ///
    /// # Errors
    ///
    /// Returns [`CacheConfigError::ZeroSequences`] or
    /// [`CacheConfigError::ZeroCapacity`] when the corresponding value is zero.
    pub fn new(sequence_count: usize, capacity: usize) -> Result<Self, CacheConfigError> {
        checked_config(sequence_count, capacity)
    }

    /// Sets the default ring width of raw sliding-ring cache groups.
    ///
    /// Groups with their own window keep it, full-storage groups ignore it,
    /// and model families size retention from their architecture, so this
    /// does not make a model forget older tokens.
    ///
    /// # Errors
    ///
    /// Returns [`CacheConfigError::ZeroSlidingWindow`] for zero, or
    /// [`CacheConfigError::SlidingWindowExceedsCapacity`] when the physical
    /// window would be larger than the logical context capacity.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(result =>
        ensures
            match result {
                Ok(config) => {
                    &&& 0 < window <= self.capacity_view()
                    &&& config.sequences_view() == self.sequences_view()
                    &&& config.capacity_view() == self.capacity_view()
                    &&& config.window_view() == Some(window)
                },
                Err(CacheConfigError::ZeroSlidingWindow) => window == 0,
                Err(CacheConfigError::SlidingWindowExceedsCapacity { window: refused, capacity }) => {
                    &&& window > self.capacity_view()
                    &&& refused == window
                    &&& capacity == self.capacity_view()
                },
                Err(_) => false,
            }
    ))]
    pub fn with_sliding_window(self, window: usize) -> Result<Self, CacheConfigError> {
        let window = NonZeroUsize::new(window).ok_or(CacheConfigError::ZeroSlidingWindow)?;
        if window > self.capacity {
            return Err(CacheConfigError::SlidingWindowExceedsCapacity {
                window: window.get(),
                capacity: self.capacity.get(),
            });
        }

        Ok(Self {
            sequence_count: self.sequence_count,
            capacity: self.capacity,
            sliding_window: Some(window),
        })
    }

    /// Returns the number of independently tracked sequences.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(sequences => ensures sequences == self.sequences_view(), sequences > 0))]
    #[must_use]
    pub const fn sequence_count(self) -> usize {
        self.sequence_count.get()
    }

    /// Returns the maximum logical token count for each sequence.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(capacity => ensures capacity == self.capacity_view(), capacity > 0))]
    #[must_use]
    pub const fn capacity(self) -> usize {
        self.capacity.get()
    }

    /// Returns the default ring width for raw sliding-ring groups, when configured.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(result =>
        ensures
            match result {
                Some(window) => {
                    &&& self.window_view() == Some(window@)
                    &&& window@ <= self.capacity_view()
                },
                None => self.window_view() is None,
            }
    ))]
    #[must_use]
    pub const fn sliding_window(self) -> Option<NonZeroUsize> {
        #[cfg(verus_keep_ghost)]
        proof! {
            use_type_invariant(&self);
        }
        self.sliding_window
    }

    /// Returns the window width when one is configured, else the logical capacity.
    ///
    /// This is the slot count of a *standard sliding ring* under this config.
    /// It is not the allocation of every group: full storage allocates the
    /// whole capacity even when a window is configured, a mirrored ring
    /// allocates twice its window, and a group may carry its own window. Use
    /// [`NativeKvCacheSpec::committed_time_slots`] for the exact extent.
    ///
    /// [`NativeKvCacheSpec::committed_time_slots`]: super::NativeKvCacheSpec::committed_time_slots
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(slots =>
        ensures
            slots == match self.window_view() {
                Some(window) => window,
                None => self.capacity_view(),
            },
            0 < slots <= self.capacity_view(),
    ))]
    #[deprecated(
        note = "ambiguous across storage modes; use NativeKvCacheSpec::committed_time_slots"
    )]
    #[must_use]
    pub const fn physical_capacity(self) -> usize {
        #[cfg(verus_keep_ghost)]
        proof! {
            use_type_invariant(&self);
        }
        match self.sliding_window {
            Some(window) => window.get(),
            None => self.capacity.get(),
        }
    }
}

/// Validation failure while constructing a [`CacheConfig`].
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CacheConfigError {
    /// At least one sequence is required.
    ZeroSequences,
    /// Logical context capacity must be non-zero.
    ZeroCapacity,
    /// A present sliding window must be non-zero.
    ZeroSlidingWindow,
    /// The physical window cannot exceed the logical context capacity.
    SlidingWindowExceedsCapacity {
        /// Requested window width.
        window: usize,
        /// Configured logical capacity.
        capacity: usize,
    },
}

impl fmt::Display for CacheConfigError {
    /// Formats the invalid cache dimensions or retention window with their actual values.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroSequences => formatter.write_str("cache must track at least one sequence"),
            Self::ZeroCapacity => formatter.write_str("cache capacity must be non-zero"),
            Self::ZeroSlidingWindow => formatter.write_str("cache sliding window must be non-zero"),
            Self::SlidingWindowExceedsCapacity { window, capacity } => write!(
                formatter,
                "sliding window {window} exceeds logical capacity {capacity}"
            ),
        }
    }
}

impl std::error::Error for CacheConfigError {}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
