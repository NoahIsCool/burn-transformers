//! Adapters in the file layout of PEFT, Hugging Face's adapter library for Python.
//!
//! A folder holds two files, as `PeftModel.save_pretrained` writes them:
//!
//! | File | Content |
//! | --- | --- |
//! | `adapter_config.json` | rank, scale and the rules that chose the modules |
//! | `adapter_model.safetensors` | the factors `lora_A: [r, input]` and `lora_B: [output, r]` of every module |
//!
//! [`PeftAdapter::load`] turns them into an [`AdapterSet`] with `D = lora_Aᵀ`,
//! `U = lora_Bᵀ` and `s = alpha / r` (or `alpha / √r` with `use_rslora`), and
//! [`save_peft`] writes a set that PEFT can load. The names, options and conventions
//! are those of PEFT 0.18.1.
//!
//! # Nothing is ignored silently
//!
//! * An option that would change the meaning of the factors is refused by name: other
//!   adapter types, DoRA, QALoRA, aLoRA, trained biases, `modules_to_save`, trained
//!   token embeddings, replicated layers, and initializations such as PiSSA that also
//!   change the base weights.
//! * A tensor that is no factor of a matrix is an error, and so is a rank that differs
//!   from the configuration.
//! * The configuration may select modules that the file or the model does not have, and
//!   the file may have tensors of modules that the configuration does not select. PEFT
//!   then warns or stays silent, and it drops the tensors of unselected modules. Here
//!   the tensors decide: all of them are attached, and [`PeftAdapter::attach_to`]
//!   reports every difference.
//!
//! Adapters of the token embedding, and of a vocabulary head that shares its matrix,
//! are refused as well: such a model has no projection to add them to.
//!
//! # Names
//!
//! PEFT addresses modules as Transformers builds them, which is almost always how
//! checkpoints name them. The exception is mixture-of-experts models in Transformers 5,
//! which stack all experts of a layer. [`AdapterLayout`] knows both forms.

mod config;
mod load;
mod names;
mod pattern;
mod save;

use core::fmt;
use std::{collections::BTreeMap, path::Path};

use burn::tensor::backend::Backend;

use self::config::PeftConfig;
pub use self::save::{PeftOrigin, save_peft};
use super::{
    AdapterFactors, AdapterLayout, AdapterModule, AdapterSet, AdapterTargets, AttachReport,
    ModuleTarget,
};
use crate::{Result, checkpoint::ArtifactLimits};

/// File with the options of an adapter.
const CONFIG_FILE: &str = "adapter_config.json";

/// File with the factors of an adapter.
const WEIGHTS_FILE: &str = "adapter_model.safetensors";

/// An adapter that was read from a PEFT folder.
#[derive(Clone, Debug)]
pub struct PeftAdapter<B: Backend> {
    /// The factors by module.
    set: AdapterSet<B>,
    /// The options of the file, which say what it should contain.
    config: PeftConfig,
}

impl<B: Backend> PeftAdapter<B> {
    /// Reads the adapter in `folder` and calls it `name`.
    ///
    /// Factors keep the dtype of the file, or become F32 if `device` cannot hold it.
    /// Attaching converts them to the dtype of the model.
    ///
    /// ```no_run
    /// use burn::backend::Flex;
    /// use transformers::adapter::{AdapterTargets, PeftAdapter};
    ///
    /// /// Prints what attaching did and which modules the adapter leaves out.
    /// fn attach(model: &mut impl AdapterTargets<Flex>) -> transformers::Result<()> {
    ///     let adapter = PeftAdapter::load("adapters/pirate", "pirate", &Default::default())?;
    ///     println!("{}", adapter.attach_to(model)?);
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error naming the file, option or tensor if a file is missing or
    /// malformed, an option is not supported, a tensor is not a factor or has no
    /// partner, ranks disagree, or an entry is not finite.
    pub fn load(
        folder: impl AsRef<Path>,
        name: impl Into<String>,
        device: &B::Device,
    ) -> Result<Self> {
        Self::load_with(folder, name, device, &ArtifactLimits::default())
    }

    /// Reads an adapter with other bounds for the header of its weights file.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::load`].
    pub fn load_with(
        folder: impl AsRef<Path>,
        name: impl Into<String>,
        device: &B::Device,
        limits: &ArtifactLimits,
    ) -> Result<Self> {
        load::load(folder.as_ref(), name.into(), device, limits)
    }

    /// Returns the factors.
    #[must_use]
    pub const fn set(&self) -> &AdapterSet<B> {
        &self.set
    }

    /// Returns the factors, for example to rename the adapter or its modules.
    #[must_use]
    pub fn into_set(self) -> AdapterSet<B> {
        self.set
    }

    /// Returns the name or path of the model that the adapter was trained on.
    ///
    /// The file may not have one, and nothing checks that the model it is attached to
    /// is the same.
    #[must_use]
    pub fn base_model(&self) -> Option<&str> {
        self.config.base_model()
    }

    /// Attaches every module of the file and reports where its configuration differs.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`AdapterTargets::attach`]; the model is then unchanged.
    pub fn attach_to(&self, model: &mut (impl AdapterTargets<B> + ?Sized)) -> Result<PeftReport> {
        let coverage = self.coverage(&model.adapter_layout()?);
        Ok(PeftReport {
            attached: model.attach(&self.set)?,
            coverage,
        })
    }

    /// Compares the modules of the file with those that its configuration selects.
    ///
    /// If the model accepts several kinds of names, the kind that fits most modules of
    /// the file tells which ones are missing.
    #[must_use]
    pub fn coverage(&self, layout: &AdapterLayout) -> PeftCoverage {
        let modules: Vec<&str> = self.set.modules().map(|(module, _)| module).collect();
        let known = |scheme: &BTreeMap<String, ModuleTarget>| {
            let modules = modules.iter();
            modules
                .filter(|module| scheme.contains_key(**module))
                .count()
        };
        // The first scheme wins a tie, as it does when names are written.
        let scheme = layout
            .schemes()
            .iter()
            .rev()
            .max_by_key(|scheme| known(scheme));
        let is_missing = |module: &str, target: &ModuleTarget| {
            self.set.module(module).is_none()
                && self.config.adapts(module, target.stack().is_some()) == Some(true)
        };
        let is_unselected = |module: &str, update: &AdapterModule<B>| {
            let stacked = matches!(update.factors, AdapterFactors::Stacked { .. });
            self.config.adapts(module, stacked) == Some(false)
        };
        let layers = self.set.modules().filter(|(_, update)| !update.parameter);
        let layers: Vec<&str> = layers.map(|(module, _)| module).collect();
        PeftCoverage {
            unused_targets: self.config.unused_targets(&modules, &layers),
            missing_modules: scheme
                .into_iter()
                .flatten()
                .filter(|(module, target)| is_missing(module, target))
                .map(|(module, _)| module.clone())
                .collect(),
            unselected_modules: self
                .set
                .modules()
                .filter(|(module, update)| is_unselected(module, update))
                .map(|(module, _)| module.to_owned())
                .collect(),
            remarks: self.config.remarks(&layers),
        }
    }
}

/// What attaching an adapter from a PEFT folder did.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PeftReport {
    /// What was attached and converted.
    pub attached: AttachReport,
    /// Where the configuration says something else than the tensors.
    pub coverage: PeftCoverage,
}

/// How the configuration of an adapter differs from its tensors.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct PeftCoverage {
    /// Entries of `target_modules` and `target_parameters` without any tensor.
    pub unused_targets: Vec<String>,
    /// Modules of the model that the configuration selects but the file lacks.
    pub missing_modules: Vec<String>,
    /// Modules of the file that the configuration does not select.
    ///
    /// They are attached like all others. PEFT ignores their tensors without a word, so
    /// it computes something else with this file.
    pub unselected_modules: Vec<String>,
    /// Options that were not understood, in words.
    pub remarks: Vec<String>,
}

impl PeftCoverage {
    /// Returns whether the file has exactly what its configuration describes.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        *self == Self::default()
    }
}

impl fmt::Display for PeftReport {
    /// Writes one line for a log.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.attached)?;
        if !self.coverage.is_complete() {
            write!(formatter, "; {}", self.coverage)?;
        }
        Ok(())
    }
}

impl fmt::Display for PeftCoverage {
    /// Writes the differences, long lists shortened to their first entry.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_complete() {
            return formatter
                .write_str("the file has exactly the modules that its configuration selects");
        }
        let mut parts = Vec::new();
        if !self.unused_targets.is_empty() {
            let targets = self.unused_targets.join(", ");
            parts.push(format!("the file has no tensors for the targets {targets}"));
        }
        if let Some(first) = self.missing_modules.first() {
            let count = self.missing_modules.len();
            parts.push(format!(
                "its configuration selects {count} modules that it has no tensors for, the first one is {first}"
            ));
        }
        if let Some(first) = self.unselected_modules.first() {
            let count = self.unselected_modules.len();
            parts.push(format!(
                "it has tensors for {count} modules that its configuration does not select, which PEFT would ignore, the first one is {first}"
            ));
        }
        parts.extend(self.remarks.iter().cloned());
        formatter.write_str(&parts.join("; "))
    }
}

#[cfg(test)]
#[path = "peft_tests.rs"]
mod tests;
