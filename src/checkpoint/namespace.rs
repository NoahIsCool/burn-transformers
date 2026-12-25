//! Detection of the language-model namespace of checkpoints published in two layouts.
//!
//! Several families ship the same language weights in two parameter layouts:
//! inside a multimodal checkpoint, where every language tensor lives below
//! `model.language_model.`, and as a standalone text checkpoint, whose token
//! embedding is `model.embed_tokens.weight`. Loaders choose the matching
//! architecture contract from the tensor names alone, so the classification
//! must be total and exclusive: a name set with only wrapped names is
//! [`LanguageNamespace::Wrapped`], one with only the text-only embedding is
//! [`LanguageNamespace::TextOnly`], and a name set with neither or both is an
//! error. No filename or configuration heuristics are involved.
//!
//! The comparison of each name and the decision live in the Verus-checked
//! [`sightings`] module.
//!
//! Families whose official releases use more namespaces (Gemma's original
//! multimodal release, for example) keep their own detector.

mod sightings;

use super::{CheckpointError, CheckpointManifest, Result};
pub(crate) use sightings::LanguageNamespace;
use sightings::{NONE_SEEN, NamespaceFault, observe, verdict};

/// Prefix of every language tensor in a multimodal (wrapped) checkpoint.
const WRAPPED_PREFIX: &str = "model.language_model.";

/// Token embedding that identifies a standalone text checkpoint.
const TEXT_ONLY_EMBEDDING: &str = "model.embed_tokens.weight";

impl LanguageNamespace {
    /// Classifies a validated tensor-name set into exactly one language namespace.
    ///
    /// `family` names the model family in diagnostics, such as `Qwen`.
    ///
    /// # Errors
    ///
    /// [`CheckpointError::LanguageNamespaceNotFound`] when no name has the
    /// wrapped prefix and none is the text-only embedding, and
    /// [`CheckpointError::AmbiguousLanguageNamespace`] when both kinds occur.
    pub(crate) fn classify<'a>(
        names: impl IntoIterator<Item = &'a str>,
        family: &'static str,
    ) -> Result<Self> {
        // Verified: after the loop, `seen` says exactly which layouts occur in `names`.
        let mut seen = NONE_SEEN;
        for name in names {
            seen = observe(
                seen,
                name.as_bytes(),
                WRAPPED_PREFIX.as_bytes(),
                TEXT_ONLY_EMBEDDING.as_bytes(),
            );
        }
        verdict(seen).map_err(|fault| match fault {
            NamespaceFault::Neither => CheckpointError::LanguageNamespaceNotFound { family },
            NamespaceFault::Both => CheckpointError::AmbiguousLanguageNamespace { family },
        })
    }

    /// Classifies the complete tensor inventory of a discovered checkpoint.
    ///
    /// # Errors
    ///
    /// As [`Self::classify`].
    pub(crate) fn of_manifest(manifest: &CheckpointManifest, family: &'static str) -> Result<Self> {
        Self::classify(manifest.tensors.keys().map(String::as_str), family)
    }
}

#[cfg(test)]
#[path = "namespace_tests.rs"]
mod tests;
