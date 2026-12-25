//! Adding an adapter to the dense weights, and taking it out again.
//!
//! Merging replaces `W` by `W' = W + s g D U` and detaches the adapter. A merged
//! model computes the same function with one product per projection, so it runs at
//! the speed of the base model, but the adapter can no longer be switched off or
//! differ between the rows of a batch.
//!
//! # Precision
//!
//! The sum is formed in F32 (F64 for F64 weights) and rounded once to the dtype of
//! `W`. The merged model then rounds differently from the attached one: it adds
//! before the product with the activations instead of after it. In F16 an update
//! smaller than half a unit in the last place of `W` is lost entirely, entry by
//! entry.
//!
//! # Undoing a merge
//!
//! Subtracting the update from `W'` does not restore `W` exactly, because `W'` was
//! rounded. Every entry may be off by half a unit in the last place of `W'` and
//! another half of its own, in F16 up to one part in a thousand of the larger of the
//! two values. An entry much smaller than its update thus loses most of its digits,
//! and repeated merging and unmerging adds up the errors. For an exact restore the
//! caller asks for a copy of `W` when merging ([`BaseWeights::Keep`]), which costs as
//! much memory as the adapted matrices.
//!
//! # Packed weights
//!
//! A packed Q4 or Q8 matrix cannot take an update: it would have to be quantized
//! again, with new scales and another rounding error for every entry. Merging into
//! one is an error. Keep the adapter attached, which leaves the packed product as it
//! is, or merge into the dense checkpoint and quantize the result.

use burn::tensor::{DType, Tensor, backend::Backend};

use super::{
    AdapterTargets, ModulePath,
    attach::{FiniteCheck, not_attached},
};
use crate::{
    Error, Result,
    checkpoint::keeps_transposed_storage,
    projection::{LowRank, Projection},
};

/// Whether merging keeps the weights from before the merge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BaseWeights {
    /// Keep nothing: unmerging subtracts the update and is approximate.
    #[default]
    Discard,
    /// Keep the replaced matrices: unmerging restores them exactly.
    Keep,
}

/// An adapter that was merged into a model, with what is needed to undo that.
///
/// [`AdapterTargets::merge`] returns it and [`AdapterTargets::unmerge`] takes it.
/// Dropping it makes the merge final.
#[derive(Clone, Debug)]
pub struct MergedAdapter<B: Backend> {
    /// Name of the adapter.
    name: String,
    /// The merged terms in the order of the model's projections.
    terms: Vec<MergedTerm<B>>,
}

/// One merged term.
#[derive(Clone, Debug)]
struct MergedTerm<B: Backend> {
    /// Path of its projection.
    path: String,
    /// The adapter as it was attached.
    adapter: LowRank<B>,
    /// The matrices before and after the merge, if the former was kept.
    replaced: Option<Replaced<B>>,
}

/// A weight before and after a merge.
#[derive(Clone, Debug)]
struct Replaced<B: Backend> {
    /// The matrix `W` of the base model.
    base: Tensor<B, 2>,
    /// The merged matrix `W'`, shared with the model until that changes again.
    merged: Tensor<B, 2>,
}

impl<B: Backend> MergedAdapter<B> {
    /// Returns the name of the adapter.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the number of projections whose weights changed.
    #[must_use]
    pub fn projections(&self) -> usize {
        self.terms.len()
    }

    /// Returns whether unmerging restores the weights exactly.
    #[must_use]
    pub fn is_exact(&self) -> bool {
        self.terms.iter().all(|term| term.replaced.is_some())
    }
}

/// Merges the adapter `name` into the weights of `model` and detaches it.
///
/// See [`AdapterTargets::merge`].
pub(super) fn merge<B: Backend>(
    model: &mut (impl AdapterTargets<B> + ?Sized),
    name: &str,
    base: BaseWeights,
) -> Result<MergedAdapter<B>> {
    // Everything that can fail comes first, so that a refusal changes nothing. The
    // merged weights are formed twice rather than held in memory for the whole model.
    let mut finite = FiniteCheck::default();
    let mut found = false;
    model.visit_projections(&ModulePath::root(), &mut |path, projection| {
        let mut terms = projection
            .adapters
            .iter()
            .filter(|adapter| adapter.name == name);
        let Some(adapter) = terms.next() else {
            return Ok(());
        };
        if terms.next().is_some() {
            return Err(Error::configuration(
                format!("adapter.{name}"),
                format!("{path} has two terms of this name"),
            ));
        }
        found = true;
        let dtype = projection.weight.val().dtype();
        if !dtype.is_float() {
            return Err(Error::BackendCapability(format!(
                "adapter {name} cannot be merged into {path}, whose weight is packed as {dtype:?}: the sum would have to be quantized again; keep the adapter attached, or merge it into the dense checkpoint and quantize that"
            )));
        }
        adapter.validate(projection.widths(), &projection.weight.lazy_device())?;
        adapter.validate_range(sum_dtype(dtype))?;
        adapter.require_uniform()?;
        finite.push(&path.to_string(), &updated(projection, adapter, 1.0));
        Ok(())
    })?;
    if !found {
        return Err(not_attached(name));
    }
    finite.finish(|path| {
        Error::configuration(
            format!("adapter.{name}"),
            format!(
                "merging into {path} gives entries that are not finite in the dtype of its weight"
            ),
        )
    })?;

    let mut terms = Vec::new();
    model.visit_projections_mut(&ModulePath::root(), &mut |path, projection| {
        let Some(index) = position(projection, name) else {
            return Ok(());
        };
        let adapter = projection.adapters.remove(index);
        let before = projection.weight.val();
        let merged = updated(projection, &adapter, 1.0);
        install(projection, merged.clone());
        terms.push(MergedTerm {
            path: path.to_string(),
            adapter,
            replaced: (base == BaseWeights::Keep).then_some(Replaced {
                base: before,
                merged,
            }),
        });
        Ok(())
    })?;
    Ok(MergedAdapter {
        name: name.to_owned(),
        terms,
    })
}

/// Takes a merged adapter out of the weights of `model` and attaches it again.
///
/// See [`AdapterTargets::unmerge`].
pub(super) fn unmerge<B: Backend>(
    model: &mut (impl AdapterTargets<B> + ?Sized),
    merged: &MergedAdapter<B>,
) -> Result<()> {
    let mut unchanged = FiniteCheck::default();
    let mut remaining = merged.terms.iter().peekable();
    model.visit_projections(&ModulePath::root(), &mut |path, projection| {
        if position(projection, &merged.name).is_some() {
            return Err(Error::configuration(
                "adapter.name",
                format!("{} is already attached to {path}", merged.name),
            ));
        }
        // Rendering a path allocates, but only this walk needs all of them.
        let path = path.to_string();
        let Some(term) = remaining.next_if(|term| term.path == path) else {
            return Ok(());
        };
        let weight = projection.weight.val();
        let device = projection.weight.lazy_device();
        if !weight.dtype().is_float() {
            return Err(changed(&merged.name, &path));
        }
        term.adapter.validate(weight.dims(), &device)?;
        if let Some(Replaced { merged: after, .. }) = &term.replaced {
            if after.dtype() != weight.dtype() || after.device() != device {
                return Err(changed(&merged.name, &path));
            }
            unchanged.flag(&path, weight.equal(after.clone()).all());
        }
        Ok(())
    })?;
    if let Some(term) = remaining.next() {
        return Err(Error::configuration(
            format!("adapter.{}", merged.name),
            format!("the model has no projection {}", term.path),
        ));
    }
    unchanged.finish(|path| changed(&merged.name, path))?;

    let mut remaining = merged.terms.iter().peekable();
    model.visit_projections_mut(&ModulePath::root(), &mut |path, projection| {
        let path = path.to_string();
        if let Some(term) = remaining.next_if(|term| term.path == path) {
            let weight = match &term.replaced {
                Some(replaced) => replaced.base.clone(),
                None => updated(projection, &term.adapter, -1.0),
            };
            install(projection, weight);
            projection.adapters.push(term.adapter.clone());
        }
        Ok(())
    })
}

/// Returns the error for an exact unmerge of weights that changed after the merge.
fn changed(name: &str, path: &str) -> Error {
    Error::configuration(
        format!("adapter.{name}"),
        format!(
            "the weight of {path} is no longer the merged one; undo later merges first, in reverse order"
        ),
    )
}

/// Returns the position of the adapter `name` on a projection.
fn position<B: Backend>(projection: &Projection<B>, name: &str) -> Option<usize> {
    projection
        .adapters
        .iter()
        .position(|adapter| adapter.name == name)
}

/// Returns the dtype in which weights of `dtype` and an update are added.
fn sum_dtype(dtype: DType) -> DType {
    if dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    }
}

/// Returns `W + sign · s g D U`, summed in F32 or wider and rounded once.
///
/// The result has the storage order that the checkpoint loader chose for `W`.
fn updated<B: Backend>(
    projection: &Projection<B>,
    adapter: &LowRank<B>,
    sign: f64,
) -> Tensor<B, 2> {
    let weight = projection.weight.val();
    let dtype = weight.dtype();
    let wide = sum_dtype(dtype);
    let update = adapter.delta(wide) * sign;
    if keeps_transposed_storage(&projection.weight) {
        // Backends that keep `[output, input]` storage get the sum in that order.
        (weight.transpose().cast(wide) + update.transpose())
            .cast(dtype)
            .transpose()
    } else {
        (weight.cast(wide) + update).cast(dtype)
    }
}

/// Replaces the matrix but keeps the parameter's identity, mapper and gradient policy.
fn install<B: Backend>(projection: &mut Projection<B>, weight: Tensor<B, 2>) {
    let trainable = projection.weight.is_require_grad();
    let parameter = projection.weight.clone();
    projection.weight =
        parameter.map(|_| weight.set_require_grad(false).set_require_grad(trainable));
}

#[cfg(test)]
#[path = "merge_tests.rs"]
mod tests;
