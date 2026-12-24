//! Sparse features on the host, and edits of individual features.
//!
//! # Why a host representation
//!
//! A dense feature tensor of a million-feature dictionary holds 4 MB per token
//! in F32, of which a few hundred bytes are nonzero. [`SparseFeatures`] stores
//! only the active entries. They are values to read, rank, and report, so they
//! live on the host and carry no gradient; use the dense methods for
//! differentiable work.
//!
//! # Edits
//!
//! Every edit is an affine map of one feature's activation, `f' = s·f + o`:
//!
//! | edit | `s` | `o` |
//! | --- | --- | --- |
//! | ablate | 0 | 0 |
//! | scale by `a` | `a` | 0 |
//! | set to `v` | 0 | `v` |
//! | add `v` (steer) | 1 | `v` |
//!
//! Affine maps compose, so several edits of one feature reduce to one map, in
//! the order they are listed. Because a dictionary decodes linearly, the
//! output changes by `Σ_j ((s_j − 1) f_j + o_j) · d_j` whatever the other
//! features are, where `d_j` is the feature's decoder row.

use std::collections::BTreeMap;

use burn::tensor::{DType, Tensor, TensorData, backend::Backend};

use crate::{Error, Result, TokenMask};

use super::{
    activation::{indices_tensor, read},
    input::{TokenGrid, read_included},
};

// Active features.

/// One active feature of one token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActiveFeature {
    /// Index of the feature in the dictionary.
    pub feature: usize,
    /// Its activation; nonzero.
    pub value: f64,
}

/// Active features of every token of a `[batch, token, feature]` tensor, on the host.
///
/// Entries of a token are ordered by feature index. Values are F64, which
/// represents every activation of a narrower dictionary exactly. Tokens
/// excluded by a mask have no entries and do not count in averages.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseFeatures {
    /// `[batch, token, feature]` extents of the dense tensor this stands for.
    shape: [usize; 3],
    /// Start of each row's entries, then the total; `batch · token + 1` values.
    offsets: Vec<usize>,
    /// Active entries, row by row.
    entries: Vec<ActiveFeature>,
    /// Whether each flattened token takes part.
    included: Vec<bool>,
}

impl SparseFeatures {
    /// Collects the nonzero values of dense `[batch, token, feature]` activations.
    ///
    /// The built-in dictionaries never hold the dense tensor of a large
    /// dictionary; this is for your own
    /// [`ActivationDictionary`](super::ActivationDictionary). Tokens that
    /// `mask` excludes get no entries.
    ///
    /// # Errors
    ///
    /// Returns an error for a mask of another `[batch, token]` shape, and if
    /// the values cannot be read from the device.
    pub fn from_dense<B: Backend>(
        activations: Tensor<B, 3>,
        mask: Option<&TokenMask<B>>,
    ) -> Result<Self> {
        let shape = activations.dims();
        let [batch, tokens, features] = shape;
        let included = read_included(mask, TokenGrid { batch, tokens })?;
        let data = read(activations)?;
        let mut values = data.iter::<f64>();
        let mut sparse = Self::with_capacity(shape, included);
        for _ in 0..batch * tokens {
            sparse.push_dense_row(values.by_ref().take(features));
        }
        Ok(sparse)
    }

    /// Starts an empty collection for the given extents and token mask.
    ///
    /// `included` holds one flag per flattened token.
    pub(super) fn with_capacity(shape: [usize; 3], included: Vec<bool>) -> Self {
        let mut offsets = Vec::with_capacity(included.len() + 1);
        offsets.push(0);
        Self {
            shape,
            offsets,
            entries: Vec::new(),
            included,
        }
    }

    /// Appends the next token's nonzero values from a dense row.
    pub(super) fn push_dense_row(&mut self, values: impl Iterator<Item = f64>) {
        self.push_selected_row(values.enumerate());
    }

    /// Appends the next token's nonzero values from (feature, value) pairs in any order.
    ///
    /// Always takes every pair, also those of an excluded token, because
    /// callers pass consecutive rows of one iterator.
    pub(super) fn push_selected_row(&mut self, pairs: impl Iterator<Item = (usize, f64)>) {
        let included = self.next_row_is_included();
        let start = self.entries.len();
        self.entries.extend(
            pairs
                .filter(|(_, value)| included && *value != 0.0)
                .map(|(feature, value)| ActiveFeature { feature, value }),
        );
        self.entries[start..].sort_unstable_by_key(|entry| entry.feature);
        self.offsets.push(self.entries.len());
    }

    /// Whether the row about to be appended takes part.
    fn next_row_is_included(&self) -> bool {
        self.included
            .get(self.offsets.len() - 1)
            .copied()
            .unwrap_or(false)
    }

    /// `[batch, token, feature]` extents of the dense tensor this stands for.
    #[must_use]
    pub const fn shape(&self) -> [usize; 3] {
        self.shape
    }

    /// Active features of one token in feature order, or `None` outside the extents.
    #[must_use]
    pub fn token(&self, batch: usize, token: usize) -> Option<&[ActiveFeature]> {
        let [batches, tokens, _] = self.shape;
        if batch >= batches || token >= tokens {
            return None;
        }
        let row = batch * tokens + token;
        self.entries
            .get(*self.offsets.get(row)?..*self.offsets.get(row + 1)?)
    }

    /// The `count` most active features of one token, by decreasing value and then index.
    ///
    /// Returns an empty list outside the extents.
    #[must_use]
    pub fn top(&self, batch: usize, token: usize, count: usize) -> Vec<ActiveFeature> {
        let mut entries = self
            .token(batch, token)
            .map(<[ActiveFeature]>::to_vec)
            .unwrap_or_default();
        entries.sort_by(|left, right| {
            right
                .value
                .total_cmp(&left.value)
                .then(left.feature.cmp(&right.feature))
        });
        entries.truncate(count);
        entries
    }

    /// Number of active entries over all tokens.
    #[must_use]
    pub fn active(&self) -> usize {
        self.entries.len()
    }

    /// Number of tokens that take part.
    #[must_use]
    pub fn included_tokens(&self) -> usize {
        self.included.iter().filter(|included| **included).count()
    }

    /// Mean number of active features per included token, usually written `L0`.
    ///
    /// Zero when no token is included.
    #[must_use]
    pub fn mean_active(&self) -> f64 {
        match self.included_tokens() {
            0 => 0.0,
            tokens => self.entries.len() as f64 / tokens as f64,
        }
    }

    /// Number of tokens on which each feature is active, indexed by feature.
    #[must_use]
    pub fn firing_counts(&self) -> Vec<usize> {
        let mut counts = vec![0; self.shape[2]];
        for entry in &self.entries {
            counts[entry.feature] += 1;
        }
        counts
    }

    /// The `[batch, token, feature]` tensor with zeros restored.
    ///
    /// Allocates the full dense size on the host and on the device.
    #[must_use]
    pub fn to_dense<B: Backend>(&self, device: &B::Device) -> Tensor<B, 3> {
        let [batch, tokens, features] = self.shape;
        let mut values = vec![0.0_f64; batch * tokens * features];
        for (row, bounds) in self.offsets.windows(2).enumerate() {
            for entry in &self.entries[bounds[0]..bounds[1]] {
                values[row * features + entry.feature] = entry.value;
            }
        }
        Tensor::from_data(TensorData::new(values, self.shape), device)
    }

    /// Uploads a range of entries as (row, feature, value) columns of equal length.
    pub(super) fn upload<B: Backend>(
        &self,
        range: core::ops::Range<usize>,
        device: &B::Device,
        dtype: DType,
    ) -> Result<EntryColumns<B>> {
        let entries = &self.entries[range.clone()];
        let count = entries.len();
        // Rows of consecutive entries, found once and then advanced.
        let mut row = self
            .offsets
            .partition_point(|offset| *offset <= range.start)
            - 1;
        let mut rows = Vec::with_capacity(count);
        for position in range {
            while position >= self.offsets[row + 1] {
                row += 1;
            }
            rows.push(row);
        }
        let values = entries.iter().map(|entry| entry.value).collect::<Vec<_>>();
        Ok(EntryColumns {
            rows: indices_tensor(rows, [count], device)?,
            features: indices_tensor(
                entries.iter().map(|entry| entry.feature).collect(),
                [count],
                device,
            )?,
            values: Tensor::from_data(TensorData::new(values, [count]), (device, dtype)),
        })
    }
}

/// Coordinate form of a range of sparse entries on a device.
pub(super) struct EntryColumns<B: Backend> {
    /// Flattened token index of each entry.
    pub(super) rows: Tensor<B, 1, burn::tensor::Int>,
    /// Feature index of each entry.
    pub(super) features: Tensor<B, 1, burn::tensor::Int>,
    /// Activation of each entry.
    pub(super) values: Tensor<B, 1>,
}

/// Reads a small tensor as F64 values in row-major order.
pub(super) fn host_values<B: Backend, const D: usize>(tensor: Tensor<B, D>) -> Result<Vec<f64>> {
    Ok(read(tensor)?.iter::<f64>().collect())
}

// Edits of features.

/// What to do with one feature's activation.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureOperation {
    /// Replace the activation by zero.
    Ablate,
    /// Multiply the activation by a factor.
    Scale(
        /// Finite factor; one leaves the feature unchanged.
        f64,
    ),
    /// Replace the activation by a constant on every token in scope.
    Set(
        /// Finite activation value.
        f64,
    ),
    /// Add a constant on every token in scope, active or not: steering.
    Add(
        /// Finite addend, in units of the feature's activation.
        f64,
    ),
}

impl FeatureOperation {
    /// Coefficients `(s, o)` of `f' = s·f + o`.
    const fn coefficients(self) -> (f64, f64) {
        match self {
            Self::Ablate => (0.0, 0.0),
            Self::Scale(factor) => (factor, 0.0),
            Self::Set(value) => (0.0, value),
            Self::Add(value) => (1.0, value),
        }
    }
}

/// One change to one dictionary feature.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FeatureEdit {
    /// Feature index.
    pub feature: usize,
    /// Change applied to its activation.
    pub operation: FeatureOperation,
}

impl FeatureEdit {
    /// Removes a feature: `f' = 0`.
    #[must_use]
    pub const fn ablate(feature: usize) -> Self {
        Self {
            feature,
            operation: FeatureOperation::Ablate,
        }
    }

    /// Multiplies a feature by `factor`.
    #[must_use]
    pub const fn scale(feature: usize, factor: f64) -> Self {
        Self {
            feature,
            operation: FeatureOperation::Scale(factor),
        }
    }

    /// Sets a feature to `value` on every token in scope.
    #[must_use]
    pub const fn set(feature: usize, value: f64) -> Self {
        Self {
            feature,
            operation: FeatureOperation::Set(value),
        }
    }

    /// Adds `value` to a feature on every token in scope, which moves the
    /// output by `value` times the feature's decoder direction.
    #[must_use]
    pub const fn add(feature: usize, value: f64) -> Self {
        Self {
            feature,
            operation: FeatureOperation::Add(value),
        }
    }

    /// Applies `edits` in order to dense `[batch, token, feature]` activations.
    ///
    /// Computes `f' = s ⊙ f + o` with the coefficients of the composed edits.
    /// The built-in dictionaries touch only the edited features; this is for
    /// your own [`ActivationDictionary`](super::ActivationDictionary).
    ///
    /// # Errors
    ///
    /// Returns a configuration error for a feature outside the last axis or a
    /// coefficient that is not finite.
    pub fn apply_all<B: Backend>(
        edits: &[Self],
        activations: Tensor<B, 3>,
    ) -> Result<Tensor<B, 3>> {
        let [_, _, features] = activations.dims();
        let maps = compose(edits, features)?;
        if maps.is_empty() {
            return Ok(activations);
        }
        let (mut scales, mut offsets) = (vec![1.0; features], vec![0.0; features]);
        for (feature, (scale, offset)) in maps {
            scales[feature] = scale;
            offsets[feature] = offset;
        }
        let options = (&activations.device(), activations.dtype());
        let row = |values| {
            let data = TensorData::new::<f64, _>(values, [1, 1, features]);
            Tensor::<B, 3>::from_data(data, options)
        };
        let (scales, offsets) = (row(scales), row(offsets));
        Ok(activations * scales + offsets)
    }
}

/// Checks edits and composes those of the same feature into coefficients `(s, o)`.
///
/// # Errors
///
/// Returns a configuration error for a feature outside the dictionary or a
/// coefficient that is not finite, also after composition.
fn compose(edits: &[FeatureEdit], features: usize) -> Result<BTreeMap<usize, (f64, f64)>> {
    let mut maps = BTreeMap::new();
    for edit in edits {
        check_feature(edit.feature, features)?;
        let (scale, offset) = edit.operation.coefficients();
        let (old_scale, old_offset) = maps.get(&edit.feature).copied().unwrap_or((1.0, 0.0));
        let composed: (f64, f64) = (scale * old_scale, scale * old_offset + offset);
        if !composed.0.is_finite() || !composed.1.is_finite() {
            return Err(Error::configuration(
                "dictionary.edit",
                format!(
                    "the edit of feature {} needs finite values, found {:?}",
                    edit.feature, edit.operation
                ),
            ));
        }
        maps.insert(edit.feature, composed);
    }
    Ok(maps)
}

/// Edits reduced to one affine map per distinct feature, in feature order.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct ResolvedEdits {
    /// Distinct edited features.
    pub(super) features: Vec<usize>,
    /// `s − 1` for each edited feature.
    slopes: Vec<f64>,
    /// `o` for each edited feature.
    offsets: Vec<f64>,
}

impl ResolvedEdits {
    /// Checks and composes edits for a dictionary of `features` features.
    ///
    /// # Errors
    ///
    /// As [`compose`].
    pub(super) fn new(edits: &[FeatureEdit], features: usize) -> Result<Self> {
        let mut resolved = Self::default();
        for (feature, (scale, offset)) in compose(edits, features)? {
            resolved.features.push(feature);
            resolved.slopes.push(scale - 1.0);
            resolved.offsets.push(offset);
        }
        Ok(resolved)
    }

    /// Whether nothing is edited.
    pub(super) fn is_empty(&self) -> bool {
        self.features.is_empty()
    }

    /// Activation changes `(s − 1) f + o` for the edited features' values `f: [n, edited]`.
    pub(super) fn changes<B: Backend>(&self, activations: Tensor<B, 2>) -> Tensor<B, 2> {
        let device = activations.device();
        let row = |values: &Vec<f64>| {
            Tensor::<B, 2>::from_data(
                TensorData::new(values.clone(), [1, values.len()]),
                (&device, activations.dtype()),
            )
        };
        let (slopes, offsets) = (row(&self.slopes), row(&self.offsets));
        activations * slopes + offsets
    }
}

impl ResolvedEdits {
    /// Rows of the edited features from decoder rows `W: [F, output]`, `[edited, output]`.
    pub(super) fn select_rows<B: Backend>(&self, weight: Tensor<B, 2>) -> Result<Tensor<B, 2>> {
        let device = weight.device();
        let indices = indices_tensor(self.features.clone(), [self.features.len()], &device)?;
        Ok(weight.select(0, indices))
    }
}

/// Rejects a feature index outside the dictionary.
pub(super) fn check_feature(feature: usize, features: usize) -> Result<()> {
    if feature >= features {
        return Err(Error::configuration(
            "dictionary.feature",
            format!("feature {feature} does not exist; the dictionary has {features}"),
        ));
    }
    Ok(())
}

/// Rejects an empty list or an index outside the dictionary.
pub(super) fn check_features(wanted: &[usize], features: usize) -> Result<()> {
    if wanted.is_empty() {
        return Err(Error::configuration(
            "dictionary.feature",
            "select at least one feature",
        ));
    }
    wanted
        .iter()
        .try_for_each(|feature| check_feature(*feature, features))
}

#[cfg(test)]
#[path = "features_tests.rs"]
mod tests;
