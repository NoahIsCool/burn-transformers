//! Per-layer key visibility: global, sliding-window, and chunked-local attention.
//!
//! Local attention restricts which keys a query may see by their distance in
//! *token positions*. Positions are bottom-right aligned (query row `t` of `Q`
//! sits at key position `t + K - Q`, so cached prefixes are handled) and, with
//! a token-valid mask, count only real tokens: `ordinal = cumsum(valid) - 1`.
//! Interior padding therefore consumes no window capacity, matching caches
//! that compact each row before appending it. Causal order is unchanged for
//! valid pairs because ordinals increase strictly across real tokens.
//!
//! With query position `p` and key position `j`:
//!
//! | rule | excluded when |
//! | --- | --- |
//! | causal | `j > p` |
//! | sliding window `W` | `j + W <= p` (keeps the `W` newest positions `p - W < j <= p`) |
//! | chunked local `C` | `floor(j / C) != floor(p / C)` |
//!
//! Sliding windows bound only the past; combine them with `causal` for the
//! usual decoder window (Mistral, Gemma 2/3/4, gpt-oss, OLMo 3). Chunked local
//! attention is Llama 4's iRoPE `chunked_attention`. Positions are integer
//! vectors that broadcast in comparisons, so the only materialized plane is
//! one Boolean `[batch or 1, 1, Q, K]` tensor expanded (not copied) across
//! heads; no `[batch, head, Q, K]` integer plane is built.
//!
//! # Absolute positions and integer range
//!
//! Causality and sliding windows depend only on position *differences*, so
//! they are unaffected by where the key timeline starts. Chunk boundaries are
//! absolute: when a cache has dropped earlier keys, [`MaskGeometry::key_start`]
//! gives the absolute position of the first key, and the chunk frame of the
//! `plan` module turns `(chunk, key_start)` into an equivalent local frame.
//! Tensor arithmetic uses only local positions below `K`: windows of at least
//! `K` positions and chunks covering the whole span exclude nothing and are
//! dropped, and the remaining parameters are below `K`. Every value therefore
//! stays below `2 * K` and is checked against the backend's integer dtype
//! (often `i32`) instead of wrapping silently.
//!
//! # Verified integer rules
//!
//! Every decision is made in two dependency-free modules that Verus checks
//! (`verus/attention.rs`). In `links`, the scalar oracle
//! [`AttentionConnectivity::excludes`] equals the table above, and
//! `plan_positions` chooses the comparison of local positions that a mask
//! evaluates: it hides exactly the links that the rule hides, with and without
//! padding, never shows a later token under causality, and forms no number
//! above the peak that is checked against the backend. The module `rules`
//! holds the reductions and the checks of the mask extents, in a fixed order.
//! What remains here is Burn code: slicing the position vectors, evaluating the
//! one comparison, and joining it with the padding planes, which tests compare
//! with the oracle.

use core::{fmt, ops::Range};

use burn::tensor::{Bool, Int, Tensor, backend::Backend};

use super::{
    mask::{
        aligned_query_positions, audit_plane, check_token_mask, ensure_positions_fit, expand_to,
        key_positions, union_exclusions,
    },
    rules::{self, MaskGeometryFault, PositionSource},
};
use crate::{Error, Result, architecture::TokenMask, layout};

mod links;

pub use links::AttentionConnectivity;
use links::{ConnectivityFault, PositionFault, PositionRule, connectivity_fault, plan_positions};

impl AttentionConnectivity {
    /// Rejects zero-width windows and chunks, which would exclude every key.
    ///
    /// The decision is the verified `links::connectivity_fault`: a rule passes
    /// exactly when every token may attend to itself.
    pub fn validate(self) -> Result<()> {
        let field = match connectivity_fault(self) {
            None => return Ok(()),
            Some(ConnectivityFault::ZeroWindow) => "attention.connectivity.window",
            Some(ConnectivityFault::ZeroChunk) => "attention.connectivity.chunk",
        };
        Err(Error::configuration(field, "must be greater than zero"))
    }

    /// Builds padding, causal, and connectivity exclusions for one attention call.
    ///
    /// Returns `[batch, heads, query, key]` (an expanded view of one
    /// `[batch or 1, 1, query, key]` Boolean plane), or `None` when nothing is
    /// excluded. Queries are the bottom-right-aligned suffix of the key
    /// timeline. With a `key_mask`, positions are each row's valid-token
    /// ordinals; otherwise they are column indices. Both are offset by
    /// [`MaskGeometry::key_start`], which only chunked-local rules observe.
    /// `query_mask` and `key_mask` use `true == valid`, must live on `device`,
    /// and exclude invalid query rows and key columns.
    ///
    /// Local rules and ordinal positions require `key >= query`; only unpadded
    /// global causal attention may have more queries than keys (its leading
    /// rows then see nothing). Lengths whose position arithmetic exceeds the
    /// backend integer dtype are rejected rather than wrapped.
    pub fn exclusion_mask<B: Backend>(
        self,
        causal: bool,
        geometry: MaskGeometry,
        query_mask: Option<&TokenMask<B>>,
        key_mask: Option<&TokenMask<B>>,
        device: &B::Device,
    ) -> Result<Option<Tensor<B, 4, Bool>>> {
        ExclusionPlan::new(self, causal, geometry, query_mask, key_mask, device)?.chunk(
            0..geometry.query_sequence,
            0..geometry.key_sequence,
            geometry.heads,
        )
    }
}

/// Precomputed positions and validity from which any query/key chunk's mask is sliced.
///
/// Building positions once (`O(batch * key)` integers) lets bounded execution
/// materialize only one chunk's `[batch, 1, rows, keys]` Boolean plane at a time.
pub(crate) struct ExclusionPlan<B: Backend> {
    /// Visibility rule over local positions.
    rule: PositionRule,
    /// Whether keys after the query position are excluded.
    causal: bool,
    /// Batch rows.
    batch: usize,
    /// Optional `[batch, Q]` query validity (`true == valid`).
    query_valid: Option<Tensor<B, 2, Bool>>,
    /// Optional `[batch, K]` key validity (`true == valid`).
    key_valid: Option<Tensor<B, 2, Bool>>,
    /// Query `[batch or 1, Q]` and key `[batch or 1, K]` positions, when a rule needs them.
    positions: Option<(Tensor<B, 2, Int>, Tensor<B, 2, Int>)>,
}

impl<B: Backend> ExclusionPlan<B> {
    /// Validates the rule, extents, alignment, and token masks, and derives positions.
    ///
    /// Token masks are validated from metadata only; no `[query, key]` plane
    /// is built until [`Self::chunk`] requests one chunk.
    pub(crate) fn new(
        connectivity: AttentionConnectivity,
        causal: bool,
        geometry: MaskGeometry,
        query_mask: Option<&TokenMask<B>>,
        key_mask: Option<&TokenMask<B>>,
        device: &B::Device,
    ) -> Result<Self> {
        connectivity.validate()?;
        geometry.validate()?;
        let MaskGeometry {
            batch,
            query_sequence,
            key_sequence,
            key_start,
            ..
        } = geometry;
        check_token_masks(
            [
                (query_mask, "query_mask", query_sequence),
                (key_mask, "key_mask", key_sequence),
            ],
            batch,
            device,
        )?;
        // Verified: the plan's comparison hides exactly the links that
        // `connectivity` and `causal` hide, for columns and for ordinals.
        let plan = plan_positions(
            connectivity,
            causal,
            key_mask.is_some(),
            query_sequence,
            key_sequence,
            key_start,
        )
        .map_err(|fault| match fault {
            PositionFault::ShortKeys => Error::shape(
                "attention.connectivity",
                "key sequence at least as long as query sequence",
                format!("query={query_sequence}, key={key_sequence}"),
            ),
            PositionFault::Overflow => {
                Error::configuration("attention.positions", "position arithmetic exceeds i64")
            }
        })?;
        let positions = match plan.source {
            PositionSource::Unneeded => None,
            PositionSource::Columns | PositionSource::Ordinals { .. } => {
                ensure_positions_fit::<B>(device, plan.peak)?;
                Some(match (key_mask, plan.source) {
                    (Some(mask), PositionSource::Ordinals { query_offset }) => {
                        let ordinals = valid_token_ordinals(mask);
                        let queries = ordinals.clone().narrow(1, query_offset, query_sequence);
                        (queries, ordinals)
                    }
                    _ => (
                        aligned_query_positions::<B>(query_sequence, key_sequence, device)?,
                        key_positions::<B>(key_sequence, device)?,
                    ),
                })
            }
        };
        Ok(Self {
            rule: plan.rule,
            causal,
            batch,
            query_valid: query_mask.map(|mask| mask.as_tensor().clone()),
            key_valid: key_mask.map(|mask| mask.as_tensor().clone()),
            positions,
        })
    }

    /// Builds the `[batch, heads, rows, keys]` exclusions of one query/key chunk.
    ///
    /// Ranges index the full query and key axes and must lie inside them.
    pub(crate) fn chunk(
        &self,
        query_range: Range<usize>,
        key_range: Range<usize>,
        heads: usize,
    ) -> Result<Option<Tensor<B, 4, Bool>>> {
        let batch = self.batch;
        let rows = query_range.len();
        let keys = key_range.len();
        let plane = [batch, 1, rows, keys];
        let query_invalid = self.query_valid.as_ref().map(|valid| {
            let invalid = valid
                .clone()
                .slice([0..batch, query_range.clone()])
                .bool_not();
            layout::reshape(invalid, [batch, 1, rows, 1]).expand(plane)
        });
        let key_invalid = self.key_valid.as_ref().map(|valid| {
            let invalid = valid
                .clone()
                .slice([0..batch, key_range.clone()])
                .bool_not();
            layout::reshape(invalid, [batch, 1, 1, keys]).expand(plane)
        });
        let positional = self.positions.as_ref().and_then(|(queries, all_keys)| {
            positional_exclusion(
                self.rule,
                self.causal,
                queries.clone().narrow(1, query_range.start, rows),
                all_keys.clone().narrow(1, key_range.start, keys),
            )
        });
        let padding = union_exclusions(query_invalid, key_invalid);
        Ok(union_exclusions(padding, positional)
            .map(|exclusion| exclusion.expand([batch, heads, rows, keys])))
    }
}

impl fmt::Display for AttentionConnectivity {
    /// Formats the rule compactly for diagnostics, e.g. `sliding_window(4096)`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Global => formatter.write_str("global"),
            Self::SlidingWindow { window } => write!(formatter, "sliding_window({window})"),
            Self::ChunkedLocal { chunk } => write!(formatter, "chunked_local({chunk})"),
        }
    }
}

/// Extents of one `[batch, head, query, key]` exclusion mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskGeometry {
    /// Batch rows.
    pub batch: usize,
    /// Attention heads sharing the mask.
    pub heads: usize,
    /// Query tokens, the suffix of the key timeline.
    pub query_sequence: usize,
    /// Key tokens, including any cached prefix.
    pub key_sequence: usize,
    /// Absolute position of the first key (zero unless a cache dropped earlier keys).
    ///
    /// Only chunked-local rules depend on it. With a key mask it counts the
    /// valid tokens dropped before the first key and must be the same for
    /// every row.
    pub key_start: usize,
}

impl MaskGeometry {
    /// Describes one attention call's score-plane extents, with keys starting at position zero.
    #[must_use]
    pub const fn new(
        batch: usize,
        heads: usize,
        query_sequence: usize,
        key_sequence: usize,
    ) -> Self {
        Self {
            batch,
            heads,
            query_sequence,
            key_sequence,
            key_start: 0,
        }
    }

    /// Sets the absolute position of the first key, e.g. the tokens a ring cache evicted.
    #[must_use]
    pub const fn with_key_start(mut self, key_start: usize) -> Self {
        self.key_start = key_start;
        self
    }

    /// Rejects empty axes and lengths that do not fit position arithmetic.
    ///
    /// The checks run in a fixed, verified order (`rules::mask_geometry_fault`):
    /// non-empty axes, sequences within `i64`, then `key_start + K` within `usize`.
    fn validate(self) -> Result<()> {
        let fault = rules::mask_geometry_fault(
            self.batch,
            self.heads,
            self.query_sequence,
            self.key_sequence,
            self.key_start,
        );
        match fault {
            None => Ok(()),
            Some(MaskGeometryFault::EmptyAxis) => Err(Error::configuration(
                "attention.mask_shape",
                "batch, heads, query sequence, and key sequence must be non-zero",
            )),
            Some(MaskGeometryFault::QueryTooLong) => Err(Error::configuration(
                "attention.causal_mask",
                "query length exceeds i64",
            )),
            Some(MaskGeometryFault::KeyTooLong) => Err(Error::configuration(
                "attention.causal_mask",
                "key length exceeds i64",
            )),
            Some(MaskGeometryFault::KeyStartOverflow) => Err(Error::configuration(
                "attention.mask_shape.key_start",
                "absolute key positions must fit usize",
            )),
        }
    }
}

/// Validates optional `[batch, length]` token masks from metadata, including their device.
fn check_token_masks<B: Backend, const N: usize>(
    masks: [(Option<&TokenMask<B>>, &str, usize); N],
    batch: usize,
    device: &B::Device,
) -> Result<()> {
    for (mask, name, length) in masks {
        let Some(mask) = mask else { continue };
        check_token_mask(mask, name, batch, length)?;
        if mask.as_tensor().device() != *device {
            return Err(Error::configuration(
                name,
                "token mask must share the attention device",
            ));
        }
    }
    Ok(())
}

/// Returns valid-token ordinals `cumsum(valid) - 1` per row, with padding set to zero.
///
/// The value at a padded position is irrelevant because padding exclusions
/// remove it; zero keeps every ordinal non-negative for chunk division.
pub fn valid_token_ordinals<B: Backend>(mask: &TokenMask<B>) -> Tensor<B, 2, Int> {
    let valid = mask.as_tensor().clone();
    (valid.clone().int().cumsum(1) - 1).mask_fill(valid.bool_not(), 0)
}

/// Compares local query and key positions under causality and one reduced rule.
///
/// `query_positions` is `[batch or 1, Q]` and `key_positions` is
/// `[batch or 1, K]`; the result is one `[batch or 1, 1, Q, K]` plane, or `None`
/// when neither causality nor the rule excludes anything.
fn positional_exclusion<B: Backend>(
    rule: PositionRule,
    causal: bool,
    query_positions: Tensor<B, 2, Int>,
    key_positions: Tensor<B, 2, Int>,
) -> Option<Tensor<B, 4, Bool>> {
    let [query_batch, query_sequence] = query_positions.dims();
    let [key_batch, key_sequence] = key_positions.dims();
    let plane = [query_batch.max(key_batch), 1, query_sequence, key_sequence];
    // A position column against a position row: each comparison broadcasts to
    // one Boolean plane without materializing integer planes.
    let query = layout::reshape(query_positions, [query_batch, 1, query_sequence, 1]);
    let key = layout::reshape(key_positions, [key_batch, 1, 1, key_sequence]);
    let causal_exclusion = causal.then(|| {
        audit_plane(plane);
        key.clone().greater(query.clone())
    });
    let rule_exclusion = match rule {
        PositionRule::Unrestricted => None,
        PositionRule::Window(window) => {
            audit_plane(plane);
            Some((key + window).lower_equal(query))
        }
        PositionRule::Chunk { width, phase } => {
            // Positions and phase are non-negative, so truncating division is floor division.
            let chunk_index = |positions: Tensor<B, 4, Int>| {
                if phase == 0 {
                    positions.div_scalar(width)
                } else {
                    (positions + phase).div_scalar(width)
                }
            };
            audit_plane(plane);
            Some(chunk_index(key).not_equal(chunk_index(query)))
        }
    };
    union_exclusions(causal_exclusion, rule_exclusion).map(|mask| expand_to(mask, plane))
}

#[cfg(test)]
#[path = "connectivity_tests.rs"]
mod tests;
