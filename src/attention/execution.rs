//! Score-plane execution policies and their verified chunk plans.
//!
//! A score plane holds one element per `[batch, head, query, key]` link.
//! [`AttentionExecutionPolicy`] bounds every such plane by evaluating complete
//! query rows in chunks; [`AttentionExecutionPlan`] is the resulting immutable
//! schedule. Every number comes from the dependency-free modules `schedule`
//! (the policy, its plan, and the rows of each chunk) and `plan` (the
//! arithmetic), which Verus checks through `verus/attention.rs`. This module
//! adds the constructors, asks the backend whether it records gradients, and
//! maps planning failures to contextual errors.

use burn::tensor::backend::Backend;

use super::plan::{ChunkPlanError, limit_fault};
use crate::{Error, Result};

mod schedule;

pub use schedule::{AttentionExecutionPlan, AttentionExecutionPolicy, sliding_window_key_range};
use schedule::{fits_one_call, plan_execution};

impl Default for AttentionExecutionPolicy {
    /// Uses a conservative production bound suitable for 32K Muse inference.
    fn default() -> Self {
        Self::QueryChunked {
            max_query_tokens: 512,
            max_score_elements: 1 << 26,
        }
    }
}

impl AttentionExecutionPolicy {
    /// Constructs a synchronized query-chunked policy.
    #[must_use]
    pub const fn query_chunked(max_query_tokens: usize, max_score_elements: usize) -> Self {
        Self::QueryChunked {
            max_query_tokens,
            max_score_elements,
        }
    }

    /// Returns the policy that a call on `device` actually executes.
    ///
    /// Autodiff backends answer [`Self::Unbounded`]: their tape keeps every
    /// chunk's score, mask, and probability planes alive until backward, so
    /// query chunking would add synchronizations without lowering the peak.
    /// Chunked and unbounded evaluation compute the same rows, so the values
    /// are unchanged. Every other backend executes `self` as given. Call
    /// [`Self::validate`] first: this mapping does not check limits, so an
    /// invalid policy must not be silently replaced.
    #[must_use]
    pub fn effective_on<B: Backend>(self, device: &B::Device) -> Self {
        if B::ad_enabled(device) {
            Self::Unbounded
        } else {
            self
        }
    }

    /// Validates non-zero chunk and workspace limits.
    pub fn validate(self) -> Result<()> {
        match limit_fault(self.limits()) {
            None => Ok(()),
            Some(fault) => Err(chunk_plan_error(fault)),
        }
    }

    /// Plans query chunks for a conservative upper bound on keys per chunk.
    ///
    /// `key_sequence_bound` may be smaller than the physical key tensor when a
    /// caller can prove that each chunk slices a local window first (see
    /// [`sliding_window_key_range`]). The caller remains responsible for
    /// checking every concrete key slice against the resulting score-element
    /// limit. The integer planning is verified with Verus (`verus/attention.rs`).
    pub fn plan(
        self,
        batch: usize,
        heads: usize,
        query_sequence: usize,
        key_sequence_bound: usize,
    ) -> Result<AttentionExecutionPlan> {
        plan_execution(self, batch, heads, query_sequence, key_sequence_bound)
            .map_err(chunk_plan_error)
    }

    /// Checks that one concrete chunk stays within this policy's score bound.
    pub fn validate_chunk(
        self,
        batch: usize,
        heads: usize,
        query_sequence: usize,
        key_sequence: usize,
    ) -> Result<()> {
        if !fits_one_call(self, batch, heads, query_sequence, key_sequence)
            .map_err(chunk_plan_error)?
        {
            return Err(Error::BackendCapability(format!(
                "attention chunk [{batch}, {heads}, {query_sequence}, {key_sequence}] exceeds the configured single-chunk score bound"
            )));
        }
        Ok(())
    }
}

/// Maps a verified planning failure to the crate's contextual error.
fn chunk_plan_error(error: ChunkPlanError) -> Error {
    match error {
        ChunkPlanError::ZeroMaxQueryTokens => Error::configuration(
            "attention.execution.max_query_tokens",
            "must be greater than zero",
        ),
        ChunkPlanError::ZeroMaxScoreElements => Error::configuration(
            "attention.execution.max_score_elements",
            "must be greater than zero",
        ),
        ChunkPlanError::EmptyAxis => Error::configuration(
            "attention.execution_shape",
            "batch, heads, query sequence, and key bound must be non-zero",
        ),
        ChunkPlanError::RowOverflow => Error::configuration(
            "attention.execution_shape",
            "score-plane dimensions overflow usize",
        ),
        ChunkPlanError::RowExceedsLimit {
            row_elements,
            max_score_elements,
        } => Error::BackendCapability(format!(
            "one attention query row requires {row_elements} score elements, exceeding the configured bound of {max_score_elements}"
        )),
        ChunkPlanError::PeakOverflow => Error::configuration(
            "attention.execution_shape",
            "planned score-plane size overflows usize",
        ),
    }
}
