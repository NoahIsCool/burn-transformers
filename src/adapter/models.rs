//! Adapter targets of automatically selected models, loaded bundles and extended models.
//!
//! All of them only pass calls on to the parameter graph inside, so paths and module
//! names are those of the family.

use burn::{
    module::Module,
    tensor::{DType, backend::Backend},
};

use super::{
    AdapterLayout, AdapterTargets, ModulePath, ProjectionTree, ProjectionVisitor,
    ProjectionVisitorMut,
};
use crate::{
    Result,
    extension::ExtendedModel,
    loaded::LoadedModel,
    models::{AutoCausalLm, AutoSeq2SeqLm},
};

/// Evaluates an expression for the parameter graph inside an [`AutoCausalLm`].
///
/// The match has no wildcard, so a new family cannot be forgotten here.
macro_rules! with_family {
    ($auto:expr, $model:ident => $value:expr) => {
        match $auto {
            AutoCausalLm::DeepseekV2($model) => $value,
            AutoCausalLm::MuseGlimmer($model) => $value,
            AutoCausalLm::NemotronH($model) => $value,
            AutoCausalLm::Qwen3_5($model) => $value,
            AutoCausalLm::Qwen3Moe($model) => $value,
            AutoCausalLm::GptOss($model) => $value,
            AutoCausalLm::Llama($model) => $value,
            AutoCausalLm::Gemma($model) => $value,
        }
    };
}

impl<B: Backend> ProjectionTree<B> for AutoCausalLm<B> {
    /// Visits the projections of the selected family.
    fn visit_projections(
        &self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitor<'_, B>,
    ) -> Result<()> {
        with_family!(self, model => model.visit_projections(path, visit))
    }

    /// Visits the projections of the selected family.
    fn visit_projections_mut(
        &mut self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitorMut<'_, B>,
    ) -> Result<()> {
        with_family!(self, model => model.visit_projections_mut(path, visit))
    }
}

impl<B: Backend> AdapterTargets<B> for AutoCausalLm<B> {
    /// Returns the activation dtype of the selected family.
    fn activation_dtype(&self) -> DType {
        with_family!(self, model => model.activation_dtype())
    }

    /// Returns the module names of the selected family.
    fn adapter_layout(&self) -> Result<AdapterLayout> {
        with_family!(self, model => model.adapter_layout())
    }
}

impl<B: Backend> ProjectionTree<B> for AutoSeq2SeqLm<B> {
    /// Visits the projections of the selected family.
    fn visit_projections(
        &self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitor<'_, B>,
    ) -> Result<()> {
        match self {
            Self::T5(model) => model.visit_projections(path, visit),
        }
    }

    /// Visits the projections of the selected family.
    fn visit_projections_mut(
        &mut self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitorMut<'_, B>,
    ) -> Result<()> {
        match self {
            Self::T5(model) => model.visit_projections_mut(path, visit),
        }
    }
}

impl<B: Backend> AdapterTargets<B> for AutoSeq2SeqLm<B> {
    /// Returns the activation dtype of the selected family.
    fn activation_dtype(&self) -> DType {
        match self {
            Self::T5(model) => model.activation_dtype(),
        }
    }

    /// Returns the module names of the selected family.
    fn adapter_layout(&self) -> Result<AdapterLayout> {
        match self {
            Self::T5(model) => model.adapter_layout(),
        }
    }
}

impl<B: Backend, M: ProjectionTree<B>> ProjectionTree<B> for LoadedModel<M> {
    /// Visits the projections of the loaded model.
    fn visit_projections(
        &self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitor<'_, B>,
    ) -> Result<()> {
        self.model().visit_projections(path, visit)
    }

    /// Visits the projections of the loaded model.
    fn visit_projections_mut(
        &mut self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitorMut<'_, B>,
    ) -> Result<()> {
        self.model_mut().visit_projections_mut(path, visit)
    }
}

impl<B: Backend, M: AdapterTargets<B>> AdapterTargets<B> for LoadedModel<M> {
    /// Returns the activation dtype of the loaded model.
    fn activation_dtype(&self) -> DType {
        self.model().activation_dtype()
    }

    /// Returns the module names of the loaded model.
    fn adapter_layout(&self) -> Result<AdapterLayout> {
        self.model().adapter_layout()
    }
}

/// The projections of the original model, under the paths that they have without layers.
///
/// Adapter files name the modules of the original model, so its walk starts there. The
/// added layers are not visited: [`train_only_adapters`](super::train_only_adapters)
/// freezes them, and layers that hold adapters of their own are reached through
/// [`ExtendedModel::layers_mut`].
impl<B, M, L> ProjectionTree<B> for ExtendedModel<B, M, L>
where
    B: Backend,
    M: Module<B> + ProjectionTree<B>,
    L: Module<B>,
{
    /// Visits the projections of the original model.
    fn visit_projections(
        &self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitor<'_, B>,
    ) -> Result<()> {
        self.model().visit_projections(path, visit)
    }

    /// Visits the projections of the original model.
    fn visit_projections_mut(
        &mut self,
        path: &ModulePath<'_>,
        visit: &mut ProjectionVisitorMut<'_, B>,
    ) -> Result<()> {
        self.model_mut().visit_projections_mut(path, visit)
    }
}

impl<B, M, L> AdapterTargets<B> for ExtendedModel<B, M, L>
where
    B: Backend,
    M: Module<B> + AdapterTargets<B>,
    L: Module<B>,
{
    /// Returns the activation dtype of the original model.
    fn activation_dtype(&self) -> DType {
        self.model().activation_dtype()
    }

    /// Returns the module names of the original model.
    fn adapter_layout(&self) -> Result<AdapterLayout> {
        self.model().adapter_layout()
    }
}
