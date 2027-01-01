//! Low-rank adapters for whole models: attach, combine, merge, train, load and save.
//!
//! LoRA (Hu et al., 2021, arXiv:2106.09685) adapts a frozen model by adding a thin
//! product beside each of its matrices,
//!
//! `y = x W + b + Σ_a s_a g_a w_{a,b} (x D_a) U_a`,
//!
//! where adapter `a` has the factors `D_a: [input, r]` and `U_a: [r, output]` and the
//! scale `s_a`, usually `alpha / r`. The strength `g_a` and the weight `w_{a,b}` of
//! batch row `b` are chosen while the model runs. One projection evaluates this sum in
//! [`crate::projection`]; this module applies it to all projections of a model by
//! name.
//!
//! # Life cycle
//!
//! | Step | Call |
//! | --- | --- |
//! | Draw a new adapter | [`LoraConfig::init`] |
//! | Add it to a model | [`AdapterTargets::attach`] |
//! | Weaken, strengthen, switch off | [`AdapterTargets::set_scale`] |
//! | Use another one per batch row | [`AdapterTargets::set_row_scales`] |
//! | Replace or remove it | [`AdapterTargets::swap`], [`AdapterTargets::detach`] |
//! | Add it to the weights and undo that | [`AdapterTargets::merge`], [`AdapterTargets::unmerge`] |
//! | Train only the adapter | [`train_only_adapters`] |
//! | Read it back | [`AdapterTargets::adapter_set`] |
//! | Load and save files | [`PeftAdapter::load`], [`save_peft`] |
//!
//! # Orientation
//!
//! The paper and PEFT write column vectors, `ΔW = s B A` with `A: [r, input]` and
//! `B: [output, r]`. This crate multiplies activations from the left, so `D = Aᵀ` and
//! `U = Bᵀ`. Loading and saving transpose; nothing else has to.
//!
//! # Names
//!
//! An [`AdapterSet`] addresses modules by the names of the family's checkpoints. The
//! model's [`AdapterLayout`] translates them to projections and splits modules that a
//! checkpoint stores as one matrix, such as GPT-2's `c_attn`.
//!
//! # Precision
//!
//! Factors are stored in the dtype of the activations, so a product never converts
//! them. Attaching converts once and reports it. Beside a packed Q4/Q8 matrix they are
//! dense, and the packed product is unchanged.
//!
//! # Hooks
//!
//! An adapter is part of its projection. [Hooks](crate::intervention) see and change
//! activations that already include it, in stateless and in cached passes. For the
//! effect of an adapter on an activation, compare captures at strength one and zero.

mod attach;
mod fuse;
#[cfg(test)]
mod hooks_tests;
mod layout;
mod merge;
mod models;
pub mod peft;
mod scales;
mod set;
mod targets;
#[cfg(test)]
/// Tiny models of every family for tests of whole-model adapters.
pub(crate) mod test_support;
mod tree;

pub use attach::{AttachReport, ConvertedModule};
pub use layout::{
    AdapterLayout, ExpertStack, ModulePart, ModuleTarget, OutputColumns, StackAxes, fused_column,
};
pub(crate) use layout::{GATED_EXPERTS, UNGATED_EXPERTS, module_name, projection_shapes};
pub use merge::{BaseWeights, MergedAdapter};
pub use peft::{PeftAdapter, PeftOrigin, save_peft};
pub use scales::RowScales;
pub use set::{AdapterFactors, AdapterModule, AdapterSet, LoraConfig};
pub use targets::{AdapterTargets, AttachedAdapter, train_only_adapters};
pub use tree::{ModulePath, ProjectionTree, ProjectionVisitor, ProjectionVisitorMut};
