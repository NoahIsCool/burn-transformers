//! The public execution policy and its chunk schedule, checked in place by Verus.
//!
//! The parent module translates failures to errors and asks the backend one
//! question ([`AttentionExecutionPolicy::effective_on`]). Everything that
//! counts, compares, or indexes is here and in `plan`, free of Burn types, so
//! that Verus checks these exact bodies through `verus/attention.rs` (see
//! `verus/README.md`).
//!
//! # Verified properties
//!
//! - A policy hands its two limits to the planner unchanged, and
//!   [`AttentionExecutionPolicy::maximum_query_tokens`] is the row cap that
//!   every planned chunk respects.
//! - [`plan_execution`] succeeds and fails exactly as `chunk_plan_contract`
//!   says: the largest chunk that both limits admit, the exact peak plane, and
//!   enough chunks for all rows. Every [`AttentionExecutionPlan`] keeps this
//!   covering as a type invariant, so its methods need no precondition.
//! - Query row `r` lies in chunk `floor(r / c)` and in no other one
//!   ([`AttentionExecutionPlan::query_range`]), and that chunk exists
//!   (`lemma_every_row_has_a_chunk`): the chunks evaluate every row exactly once.
//! - [`fits_one_call`] accepts a concrete chunk exactly when its rows respect
//!   the token limit and its whole plane respects the element limit, and it
//!   returns the planner's error exactly for a chunk that has no plan.
//! - [`sliding_window_key_range`] is exactly the union of its rows' visible keys.

use core::ops::Range;

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::attention::plan::{
    ChunkGeometry, chunk_plan_contract, chunks_cover, lemma_one_call_iff_within_limits,
    lemma_plans_exist_exactly_when_plannable, plannable, query_cap, query_chunk_range_contract,
    window_key_range_contract, within_limits,
};

use crate::attention::plan::{
    self, ChunkLimits, ChunkPlanError, plan_query_chunks, query_chunk_range,
};

/// Controls the peak score-plane size of an attention operation.
///
/// A score plane contains one element for every
/// `[batch, head, query, key]` pair. Query chunking preserves the mathematical
/// attention rows because every chunk still sees its complete allowed key
/// range, while changing peak temporary storage from `O(query * key)` to
/// `O(query_chunk * key)`. Backends are synchronized between chunks so dropped
/// score, mask, and probability buffers can be reclaimed before the next chunk.
///
/// This policy bounds score-like intermediates, not parameters, Q/K/V storage,
/// the linear-size output, or an autodiff tape. On an autodiff backend the
/// tape retains every chunk's workspace anyway, so chunking cannot lower the
/// training peak. Autodiff backends therefore evaluate one [`Self::Unbounded`]
/// call with the same values. [`Self::effective_on`] states that rule, and all
/// three consumers of this policy call it after validating the policy:
/// [`crate::attention::GroupedQueryAttention::attend_bounded`], which serves
/// custom code, and the two families that execute a policy, Muse Glimmer's
/// attention and DeepSeek-V2's multi-latent attention (MLA). Other families
/// always evaluate unbounded attention. Size training memory for the full
/// `O(query * key)` plane.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    not(verus_keep_ghost),
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum AttentionExecutionPolicy {
    /// Evaluate all query rows together without a score-plane bound.
    ///
    /// This is useful for small golden-oracle calls and explicitly provisioned
    /// training runs. Its peak attention workspace is quadratic for self
    /// attention.
    Unbounded,
    /// Split query rows while retaining the complete key support of every row.
    QueryChunked {
        /// Hard upper bound on query rows submitted in one attention call.
        max_query_tokens: usize,
        /// Hard upper bound on elements in any score-like chunk plane.
        max_score_elements: usize,
    },
}

/// Immutable allocation plan produced by [`AttentionExecutionPolicy`].
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionExecutionPlan {
    /// Complete query length covered by this plan.
    query_sequence: usize,
    /// Conservative maximum key length permitted for each planned chunk.
    key_sequence_bound: usize,
    /// Query rows evaluated in each chunk except possibly the final remainder.
    query_chunk_size: usize,
    /// Number of sequential attention calls.
    chunk_count: usize,
    /// Maximum score elements produced by the planned shape.
    peak_score_elements: usize,
    /// Configured bound, or `None` for unbounded execution.
    score_element_limit: Option<usize>,
}

#[cfg(verus_keep_ghost)]
verus! {

/// The limits that a policy sets, or `None` for unbounded execution.
pub open spec fn policy_limits(policy: AttentionExecutionPolicy) -> Option<ChunkLimits> {
    match policy {
        AttentionExecutionPolicy::Unbounded => None,
        AttentionExecutionPolicy::QueryChunked { max_query_tokens, max_score_elements } => Some(
            ChunkLimits { max_query_tokens, max_score_elements },
        ),
    }
}

/// The bounds of an optional range, as the planning contracts name them.
pub open spec fn bounds(range: Option<Range<usize>>) -> Option<(usize, usize)> {
    match range {
        Some(range) => Some((range.start, range.end)),
        None => None,
    }
}

/// `row` is one of the rows of `range`.
pub open spec fn holds_row(range: Option<Range<usize>>, row: int) -> bool {
    range matches Some(range) && range.start <= row < range.end
}

impl AttentionExecutionPlan {
    /// Every plan covers its query rows with its chunks.
    #[verifier::type_invariant]
    pub closed spec fn covers_the_rows(self) -> bool {
        chunks_cover(self.query_chunk_size as int, self.chunk_count as int, self.query_sequence as int)
    }

    /// The chunks of this plan.
    pub closed spec fn geometry(self) -> ChunkGeometry {
        ChunkGeometry {
            query_chunk_size: self.query_chunk_size,
            chunk_count: self.chunk_count,
            peak_score_elements: self.peak_score_elements,
        }
    }

    /// Query rows that this plan evaluates.
    pub closed spec fn rows(self) -> usize {
        self.query_sequence
    }

    /// Keys that one chunk may have.
    pub closed spec fn key_bound(self) -> usize {
        self.key_sequence_bound
    }

    /// The element limit that the plan was made for.
    pub closed spec fn limit(self) -> Option<usize> {
        self.score_element_limit
    }
}

/// Row `row` belongs to chunk `row / size`, and the plan has that chunk.
pub proof fn lemma_every_row_has_a_chunk(size: int, count: int, rows: int, row: int)
    requires
        chunks_cover(size, count, rows),
        0 <= row < rows,
    ensures
        0 <= row / size < count,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(row, size);
    vstd::arithmetic::div_mod::lemma_mod_pos_bound(row, size);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(row, size);
    assert(row / size < count) by (nonlinear_arith)
        requires
            row == size * (row / size) + row % size,
            0 <= row % size,
            row < rows,
            rows <= count * size,
            size >= 1,
    ;
}

/// Rows `index * size .. (index + 1) * size` are those whose quotient is `index`.
proof fn lemma_chunk_rows_share_a_quotient(size: int, index: int, row: int)
    requires
        size >= 1,
        index >= 0,
        row >= 0,
    ensures
        index * size <= row < index * size + size <==> row / size == index,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(row, size);
    vstd::arithmetic::div_mod::lemma_mod_pos_bound(row, size);
    assert(size * index == index * size) by (nonlinear_arith);
    if index * size <= row < index * size + size {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            row,
            size,
            index,
            row - index * size,
        );
    }
}

} // verus!

impl AttentionExecutionPolicy {
    /// The limits handed to the planner, or `None` for unbounded execution.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(limits =>
        ensures
            limits == policy_limits(self),
    ))]
    pub(super) const fn limits(self) -> Option<ChunkLimits> {
        match self {
            Self::Unbounded => None,
            Self::QueryChunked {
                max_query_tokens,
                max_score_elements,
            } => Some(ChunkLimits {
                max_query_tokens,
                max_score_elements,
            }),
        }
    }

    /// Returns the configured maximum query rows before score-bound reduction.
    ///
    /// This is `min(max_query_tokens, query_sequence)` (verified with Verus);
    /// every planned chunk holds at most this many rows.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(rows =>
        ensures
            rows == query_cap(policy_limits(self), query_sequence),
    ))]
    #[must_use]
    pub const fn maximum_query_tokens(self, query_sequence: usize) -> usize {
        match self {
            Self::Unbounded => query_sequence,
            Self::QueryChunked {
                max_query_tokens, ..
            } => plan::capped_query_rows(max_query_tokens, query_sequence),
        }
    }
}

/// Schedules `query_sequence` rows of at most `key_sequence_bound` keys under `policy`.
///
/// Verified: the outcome is exactly that of `chunk_plan_contract` for the
/// policy's limits, and the plan records the rows, the key bound, and the
/// element limit that it was made for.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        match result {
            Ok(plan) => {
                &&& chunk_plan_contract(
                    batch,
                    heads,
                    query_sequence,
                    key_sequence_bound,
                    policy_limits(policy),
                    Ok(plan.geometry()),
                )
                &&& plan.rows() == query_sequence
                &&& plan.key_bound() == key_sequence_bound
                &&& plan.limit() == match policy_limits(policy) {
                    Some(limits) => Some(limits.max_score_elements),
                    None => None,
                }
            },
            Err(error) => chunk_plan_contract(
                batch,
                heads,
                query_sequence,
                key_sequence_bound,
                policy_limits(policy),
                Err(error),
            ),
        },
))]
pub fn plan_execution(
    policy: AttentionExecutionPolicy,
    batch: usize,
    heads: usize,
    query_sequence: usize,
    key_sequence_bound: usize,
) -> Result<AttentionExecutionPlan, ChunkPlanError> {
    let limits = policy.limits();
    let geometry = plan_query_chunks(batch, heads, query_sequence, key_sequence_bound, limits)?;
    // `Option::map` takes a closure, which the prover does not support.
    #[allow(clippy::manual_map)]
    let score_element_limit = match limits {
        Some(limits) => Some(limits.max_score_elements),
        None => None,
    };
    Ok(AttentionExecutionPlan {
        query_sequence,
        key_sequence_bound,
        query_chunk_size: geometry.query_chunk_size,
        chunk_count: geometry.chunk_count,
        peak_score_elements: geometry.peak_score_elements,
        score_element_limit,
    })
}

/// Whether one call may evaluate `query_sequence` rows of `key_sequence` keys under `policy`.
///
/// Verified: the result is `Ok` exactly for a shape that can be planned, and
/// otherwise the planner's error. It is then `true` exactly when the rows are at
/// most `max_query_tokens` and the whole plane, `batch * heads * keys * rows`,
/// holds at most `max_score_elements`; unbounded execution takes every plane
/// that `usize` can count.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        match result {
            Ok(fits) => {
                &&& plannable(batch, heads, query_sequence, key_sequence, policy_limits(policy))
                &&& fits == within_limits(
                    policy_limits(policy),
                    batch * heads * key_sequence,
                    query_sequence as int,
                )
            },
            Err(error) => chunk_plan_contract(
                batch,
                heads,
                query_sequence,
                key_sequence,
                policy_limits(policy),
                Err(error),
            ),
        },
))]
pub fn fits_one_call(
    policy: AttentionExecutionPolicy,
    batch: usize,
    heads: usize,
    query_sequence: usize,
    key_sequence: usize,
) -> Result<bool, ChunkPlanError> {
    let plan = plan_execution(policy, batch, heads, query_sequence, key_sequence)?;
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_plans_exist_exactly_when_plannable(
            batch,
            heads,
            query_sequence,
            key_sequence,
            policy_limits(policy),
            Ok(plan.geometry()),
        );
        lemma_one_call_iff_within_limits(
            batch,
            heads,
            query_sequence,
            key_sequence,
            policy_limits(policy),
            plan.geometry(),
        );
    }
    Ok(plan.chunk_count == 1)
}

impl AttentionExecutionPlan {
    /// Returns the complete query length covered by this plan.
    #[must_use]
    pub const fn query_sequence(self) -> usize {
        self.query_sequence
    }

    /// Returns the conservative maximum key length permitted for each chunk.
    #[must_use]
    pub const fn key_sequence_bound(self) -> usize {
        self.key_sequence_bound
    }

    /// Returns query rows evaluated per chunk.
    #[must_use]
    pub const fn query_chunk_size(self) -> usize {
        self.query_chunk_size
    }

    /// Returns the number of sequential chunks.
    #[must_use]
    pub const fn chunk_count(self) -> usize {
        self.chunk_count
    }

    /// Returns the maximum number of elements in one score-like plane.
    #[must_use]
    pub const fn peak_score_elements(self) -> usize {
        self.peak_score_elements
    }

    /// Returns the configured score-element limit when execution is bounded.
    #[must_use]
    pub const fn score_element_limit(self) -> Option<usize> {
        self.score_element_limit
    }

    /// Returns the query rows of chunk `index`, or `None` past the last chunk.
    ///
    /// Chunk `i` covers `[i * c, min((i + 1) * c, Q))`; consecutive chunks
    /// share their boundary and together partition `0..Q` (verified with Verus:
    /// row `r` lies in chunk `floor(r / c)` and in no other one).
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(range =>
        ensures
            query_chunk_range_contract(
                self.geometry().query_chunk_size,
                self.geometry().chunk_count,
                self.rows(),
                index,
                bounds(range),
            ),
            forall|row: int| #[trigger] holds_row(range, row) <==> 0 <= row < self.rows() && row
                / (self.geometry().query_chunk_size as int) == index,
    ))]
    #[must_use]
    pub fn query_range(self, index: usize) -> Option<Range<usize>> {
        #[cfg(verus_keep_ghost)]
        proof! {
            use_type_invariant(self);
        }
        let range = query_chunk_range(
            self.query_chunk_size,
            self.chunk_count,
            self.query_sequence,
            index,
        );
        #[cfg(verus_keep_ghost)]
        proof! {
            let size = self.query_chunk_size as int;
            assert forall|row: int| (range matches Some((start, end)) && start <= row < end) <==> 0
                <= row < self.query_sequence && #[trigger] (row / size) == index by {
                if 0 <= row < self.query_sequence {
                    lemma_every_row_has_a_chunk(
                        size,
                        self.chunk_count as int,
                        self.query_sequence as int,
                        row,
                    );
                    lemma_chunk_rows_share_a_quotient(size, index as int, row);
                }
                assert((index + 1) * size == index * size + size) by (nonlinear_arith);
            }
        }
        let (start, end) = range?;
        Some(start..end)
    }

    /// Iterates every chunk's query rows in order.
    pub fn query_ranges(self) -> impl Iterator<Item = Range<usize>> {
        (0..self.chunk_count).filter_map(move |index| self.query_range(index))
    }
}

/// Returns the keys visible to aligned query rows under a causal sliding window.
///
/// Queries are the bottom-right suffix of the keys (`query_sequence <=
/// key_sequence`), so row `t` sits at key position `t + K - Q` and sees keys
/// `(t + K - Q - window, t + K - Q]`. The result is the exact union over
/// `query_rows`, `[max(0, start + K - Q + 1 - window), end + K - Q)`, whose
/// width is at most `query_rows.len() + window - 1`. Returns `None` for an
/// empty or out-of-bounds row range, `query_sequence > key_sequence`, or a
/// zero window. Exactness (the range is the union of the rows' visible keys)
/// is verified with Verus.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(keys =>
    ensures
        window_key_range_contract(
            query_sequence,
            key_sequence,
            query_rows.start,
            query_rows.end,
            window,
            bounds(keys),
        ),
))]
#[must_use]
pub fn sliding_window_key_range(
    query_sequence: usize,
    key_sequence: usize,
    query_rows: Range<usize>,
    window: usize,
) -> Option<Range<usize>> {
    let (start, end) = plan::sliding_window_key_range(
        query_sequence,
        key_sequence,
        query_rows.start,
        query_rows.end,
        window,
    )?;
    Some(start..end)
}

#[cfg(test)]
#[path = "schedule_tests.rs"]
mod tests;
