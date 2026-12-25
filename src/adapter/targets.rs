//! Attaching adapters to a model and changing them while it runs.

use std::{collections::BTreeMap, sync::Arc};

use burn::{
    module::Module,
    tensor::{
        DType,
        backend::{AutodiffBackend, Backend},
    },
};

use super::{
    AdapterLayout, AdapterSet, AttachReport, BaseWeights, MergedAdapter, ModulePath,
    ProjectionTree, RowScales,
    attach::{collect, not_attached, place, resolve},
    merge,
};
use crate::{
    Error, Result,
    projection::{LowRank, rows::RowWeights},
};

/// An adapter that is attached to a model.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct AttachedAdapter {
    /// Name of the adapter.
    pub name: String,
    /// Strength `g` that [`AdapterTargets::set_scale`] chose, one by default.
    pub strength: f64,
    /// Number of projections that have a term of the adapter.
    pub projections: usize,
}

/// Models that adapters can be attached to by the module names of checkpoints.
///
/// Every model of this crate implements the trait. For a model of your own,
/// implement [`ProjectionTree`] and [`Self::activation_dtype`]; its modules are then
/// addressed by their field paths, or by other names if you also override
/// [`Self::adapter_layout`].
///
/// All changes happen completely or not at all: a method that returns an error has
/// left the model as it was.
///
/// # Caches
///
/// A decode cache holds keys and values that were computed with the adapters in
/// force at that time. Changing an adapter does not recompute them. Reset the cache
/// of a sequence, or keep its adapter, to get what the changed model would generate
/// from the start.
pub trait AdapterTargets<B: Backend>: ProjectionTree<B> {
    /// Returns the dtype of the hidden states, in which attached factors are stored.
    ///
    /// Only packed projections need it; beside a dense matrix, factors have the dtype
    /// of the matrix.
    fn activation_dtype(&self) -> DType;

    /// Returns the names by which adapters address this model's projections.
    ///
    /// The default names every projection by its field path.
    ///
    /// # Errors
    ///
    /// Returns an error if the model's configuration describes no valid checkpoint.
    fn adapter_layout(&self) -> Result<AdapterLayout> {
        AdapterLayout::of(self)
    }

    /// Attaches an adapter beside those that are already attached.
    ///
    /// Its factors are copied into the projections that hold the modules of the set,
    /// split for fused modules, moved to the device of the model and converted to its
    /// activation dtype; the report lists the conversions. The adapter is active at
    /// once with strength one. The exception is a model with
    /// [row scales](Self::set_row_scales), where it stays off in every row until the
    /// scales are set again; the report says so.
    ///
    /// # Errors
    ///
    /// Returns an error naming the adapter or the module if the set is empty, an
    /// adapter of the same name is attached, a module is unknown or cannot carry an
    /// adapter, factors do not fit, or an entry is not finite in the activation dtype.
    fn attach(&mut self, set: &AdapterSet<B>) -> Result<AttachReport> {
        let (placements, report) = resolve(self, set, None)?;
        place(self, None, placements)?;
        Ok(report)
    }

    /// Removes the adapter `name` and returns how many projections had it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] if no such adapter is attached.
    fn detach(&mut self, name: &str) -> Result<usize> {
        let mut removed = 0;
        self.visit_projections_mut(&ModulePath::root(), &mut |_, projection| {
            let before = projection.adapters.len();
            projection.adapters.retain(|adapter| adapter.name != name);
            removed += usize::from(projection.adapters.len() < before);
            Ok(())
        })?;
        if removed == 0 {
            return Err(not_attached(name));
        }
        Ok(removed)
    }

    /// Replaces the adapter `old` by another set.
    ///
    /// The new set may have the same name. It starts like any [attached](Self::attach)
    /// one: with strength one, or off in every row of a model with row scales, even if
    /// `old` was in use there. If it cannot be attached, `old` stays.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] if `old` is not attached, and the errors of
    /// [`Self::attach`].
    fn swap(&mut self, old: &str, set: &AdapterSet<B>) -> Result<AttachReport> {
        if !self.adapters()?.iter().any(|adapter| adapter.name == old) {
            return Err(not_attached(old));
        }
        let (placements, report) = resolve(self, set, Some(old))?;
        place(self, Some(old), placements)?;
        Ok(report)
    }

    /// Sets the strength of an attached adapter, relative to its own scales.
    ///
    /// One is the adapter as trained, `0.5` half of its effect, and zero switches it
    /// off without detaching it: its products are then not computed at all. Row
    /// scales stay in force and multiply the strength.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] if the strength is not finite or no such
    /// adapter is attached.
    fn set_scale(&mut self, name: &str, strength: f64) -> Result<()> {
        if !strength.is_finite() {
            return Err(Error::configuration(
                format!("adapter.{name}.strength"),
                format!("must be finite, found {strength}"),
            ));
        }
        // The reading walk makes every upload, so the changing one cannot fail.
        let mut uploads = Uploads::default();
        let mut found = false;
        self.visit_projections(&ModulePath::root(), &mut |_, projection| {
            for adapter in &projection.adapters {
                if adapter.name == name {
                    found = true;
                    if let Some(rows) = &adapter.rows {
                        uploads.weights(adapter, strength, rows.weights())?;
                    }
                }
            }
            Ok(())
        })?;
        if !found {
            return Err(not_attached(name));
        }
        self.visit_projections_mut(&ModulePath::root(), &mut |_, projection| {
            for adapter in &mut projection.adapters {
                if adapter.name == name {
                    if let Some(rows) = &adapter.rows {
                        let rows = uploads.weights(adapter, strength, rows.weights())?;
                        adapter.rows = Some(rows);
                    }
                    adapter.strength = strength;
                }
            }
            Ok(())
        })
    }

    /// Gives every row of the following batches its own adapters.
    ///
    /// Row `b` then uses adapter `a` with the weight `scales.weight(b, a)` on top of
    /// its scale and strength. Attached adapters that the table does not mention are
    /// off in all rows. The scales stay in force until they are set again,
    /// [cleared](Self::clear_row_scales), or lost with the last attached adapter, so a
    /// server calls this only when the batch changes; it uploads at most two short
    /// vectors per adapter in use and scale, whatever the size of the model, and nothing
    /// for adapters without a row.
    ///
    /// The following forward passes must have exactly `scales.rows()` rows. A pass
    /// over another number of rows is an error, never a guess. Beam search over an
    /// encoder-decoder model has two numbers of rows, one per source in the encoder and
    /// one per beam in the decoder, so it takes these scales with a single beam only.
    ///
    /// A cached sequence keeps the keys and values of its earlier tokens, so a row
    /// must keep its adapter until its cache is reset.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a batch without rows and for a table that
    /// mentions an adapter that is not attached.
    fn set_row_scales(&mut self, scales: &RowScales) -> Result<()> {
        if scales.rows() == 0 {
            return Err(Error::configuration(
                "adapter.row_scales",
                "a batch needs at least one row",
            ));
        }
        let attached = self.adapters()?;
        for name in scales.adapters() {
            if !attached.iter().any(|adapter| adapter.name == name) {
                return Err(not_attached(name));
            }
        }
        // All projections of an adapter share its host list and its uploads. The
        // reading walk makes every upload, so the changing one cannot fail.
        let mut tables: BTreeMap<String, (Arc<[f64]>, Uploads<B>)> = attached
            .into_iter()
            .map(|adapter| {
                let weights = scales.row_weights(&adapter.name);
                (adapter.name, (weights, Uploads::default()))
            })
            .collect();
        self.visit_projections(&ModulePath::root(), &mut |_, projection| {
            for adapter in &projection.adapters {
                if let Some((weights, uploads)) = tables.get_mut(&adapter.name) {
                    uploads.weights(adapter, adapter.strength, weights)?;
                }
            }
            Ok(())
        })?;
        self.visit_projections_mut(&ModulePath::root(), &mut |_, projection| {
            for adapter in &mut projection.adapters {
                if let Some((weights, uploads)) = tables.get_mut(&adapter.name) {
                    let rows = uploads.weights(adapter, adapter.strength, weights)?;
                    adapter.rows = Some(rows);
                }
            }
            Ok(())
        })
    }

    /// Treats all rows alike again: every attached adapter acts at its strength.
    ///
    /// # Errors
    ///
    /// Returns the errors of the walk over the model, which has none of its own.
    fn clear_row_scales(&mut self) -> Result<()> {
        self.visit_projections_mut(&ModulePath::root(), &mut |_, projection| {
            for adapter in &mut projection.adapters {
                adapter.clear_row_weights();
            }
            Ok(())
        })
    }

    /// Lists the attached adapters in the order in which a walk first meets them.
    ///
    /// # Errors
    ///
    /// Returns the errors of the walk over the model, which has none of its own.
    fn adapters(&self) -> Result<Vec<AttachedAdapter>> {
        let mut adapters: Vec<AttachedAdapter> = Vec::new();
        self.visit_projections(&ModulePath::root(), &mut |_, projection| {
            for adapter in &projection.adapters {
                match adapters.iter_mut().find(|known| known.name == adapter.name) {
                    Some(known) => known.projections += 1,
                    None => adapters.push(AttachedAdapter {
                        name: adapter.name.clone(),
                        strength: adapter.strength,
                        projections: 1,
                    }),
                }
            }
            Ok(())
        })?;
        Ok(adapters)
    }

    /// Reads an attached adapter back as a set, for example to save it after training.
    ///
    /// Modules have the names of the model's checkpoints. The projections of a fused
    /// module are put together again: with the original rank if their down-projections
    /// are still equal, else with the sum of their ranks, which is exact as well.
    /// Factors have the dtype in which they are attached. The strength and row scales
    /// are choices of the running model and are not part of the set.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] if no such adapter is attached.
    fn adapter_set(&self, name: &str) -> Result<AdapterSet<B>> {
        self.adapter_set_named(name, &self.adapter_layout()?)
    }

    /// Reads an attached adapter back with the module names of another layout.
    ///
    /// [`AdapterLayout::naming`] selects one of the other names that a family accepts,
    /// for example those of Transformers 5 for stacked experts.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::adapter_set`], and [`Error::Configuration`] if the
    /// layout has no name for a projection that has the adapter.
    fn adapter_set_named(&self, name: &str, layout: &AdapterLayout) -> Result<AdapterSet<B>> {
        collect(self, layout, name)
    }

    /// Adds an adapter to the dense weights, `W += s g D U`, and detaches it.
    ///
    /// The merged model runs at the speed of the base model. The sum is formed in F32
    /// and rounded once to the dtype of the weights.
    ///
    /// # Errors
    ///
    /// Returns an error if no such adapter is attached, if it adapts a packed Q4/Q8
    /// weight, which would have to be quantized again, if its rows have scales of
    /// their own, or if its scale or a merged weight is too large for the dtype. The
    /// model is then unchanged.
    fn merge(&mut self, name: &str, base: BaseWeights) -> Result<MergedAdapter<B>> {
        merge::merge(self, name, base)
    }

    /// Takes a merged adapter out of the weights and attaches it again.
    ///
    /// With [`BaseWeights::Keep`] the weights from before the merge return exactly.
    /// Otherwise the update is subtracted in F32 and rounded. Every entry may then
    /// differ from the original by about one unit in the last place of the larger of
    /// the merged and the original value, which for F16 is up to one part in a
    /// thousand of that.
    ///
    /// The adapter still acts in every row of a batch, as it did in the weights, even
    /// if other adapters have [row scales](Self::set_row_scales) by now. Set those
    /// again to choose its rows.
    ///
    /// # Errors
    ///
    /// Returns an error if the model lacks one of the projections, if an adapter of
    /// the same name is attached, or if exact weights would overwrite a change made
    /// after the merge, such as a later merge that has not been undone.
    fn unmerge(&mut self, merged: &MergedAdapter<B>) -> Result<()> {
        merge::unmerge(self, merged)
    }
}

/// Row weights that were already uploaded for one adapter.
///
/// Projections with the same scale and dtype on one device share them.
struct Uploads<B: Backend> {
    /// Uploads with the multiplier, dtype and device that they belong to.
    known: Vec<(u64, DType, B::Device, RowWeights<B>)>,
}

impl<B: Backend> Default for Uploads<B> {
    /// Starts without uploads.
    fn default() -> Self {
        Self { known: Vec::new() }
    }
}

impl<B: Backend> Uploads<B> {
    /// Returns the weights times the adapter's scale and `strength`, uploaded once.
    fn weights(
        &mut self,
        adapter: &LowRank<B>,
        strength: f64,
        weights: &Arc<[f64]>,
    ) -> Result<RowWeights<B>> {
        let multiplier = adapter.scale * strength;
        let dtype = adapter.down.val().dtype();
        let device = adapter.down.lazy_device();
        let key = multiplier.to_bits();
        let known = self
            .known
            .iter()
            .find(|(bits, known_dtype, known_device, _)| {
                *bits == key && *known_dtype == dtype && *known_device == device
            });
        if let Some((.., weights)) = known {
            return Ok(weights.clone());
        }
        let uploaded = RowWeights::new(Arc::clone(weights), multiplier, dtype, &device)?;
        self.known.push((key, dtype, device, uploaded.clone()));
        Ok(uploaded)
    }
}

/// Freezes a model except for the factors of the adapters that `select` accepts.
///
/// This is the usual setup for training an adapter: gradients pass through the base
/// weights, but only the factors `D` and `U` are updated. Attach the adapter first; a
/// new one comes from [`LoraConfig::init`](super::LoraConfig::init). `select` gets the
/// name of each attached adapter, so `|_| true` trains all of them.
///
/// The base weights must be dense, because Burn 0.21 cannot differentiate through
/// packed ones.
///
/// # Errors
///
/// Returns [`Error::Configuration`] if `select` accepts no attached adapter.
pub fn train_only_adapters<B, M>(model: M, select: impl Fn(&str) -> bool) -> Result<M>
where
    B: AutodiffBackend,
    M: Module<B> + ProjectionTree<B>,
{
    let mut model = model.no_grad();
    let mut found = false;
    model.visit_projections_mut(&ModulePath::root(), &mut |_, projection| {
        for adapter in &mut projection.adapters {
            if select(&adapter.name) {
                found = true;
                for factor in [&mut adapter.down, &mut adapter.up] {
                    *factor = factor.clone().set_require_grad(true);
                }
            }
        }
        Ok(())
    })?;
    if !found {
        return Err(Error::configuration(
            "adapter.name",
            "no attached adapter was selected for training",
        ));
    }
    Ok(model)
}

#[cfg(test)]
#[path = "targets_tests.rs"]
mod tests;
