//! Which of the two language layouts a set of tensor names belongs to.
//!
//! The loader reads the names of a checkpoint once, in any order, and remembers only
//! whether it has seen a name of each layout. The names come from an untrusted file.
//! They are compared as bytes, so Verus can check this file in place through
//! `verus/checkpoint.rs`.
//!
//! # Verified properties
//!
//! - [`observe`] adds exactly one name to what was seen before. By induction
//!   (`lemma_observe_extends`), a pass over all names ends with flags that say whether
//!   some name has the wrapped prefix and whether some name is the text-only embedding,
//!   whatever the order.
//! - [`verdict`] decides for a layout exactly when names of only that layout were seen,
//!   and tells a checkpoint with neither from one with both.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::checkpoint::lexical::begins_with;
use crate::checkpoint::lexical::{equals, starts_with};

/// Parameter namespace holding a checkpoint's language model.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LanguageNamespace {
    /// Released multimodal layout: `model.language_model.*`.
    Wrapped,
    /// Standalone text layout: `model.embed_tokens.weight` and siblings.
    TextOnly,
}

/// Which layouts the names read so far belong to.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Sightings {
    /// Some name has the wrapped prefix.
    pub(super) wrapped: bool,
    /// Some name is the text-only embedding.
    pub(super) text_only: bool,
}

/// Nothing has been read yet.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(super) const NONE_SEEN: Sightings = Sightings {
    wrapped: false,
    text_only: false,
};

/// Why the names do not decide for one layout.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NamespaceFault {
    /// No name of either layout occurred.
    Neither,
    /// Names of both layouts occurred.
    Both,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: `seen` says exactly which layouts occur among `names`.
pub(super) open spec fn describes(
    seen: Sightings,
    names: Seq<Seq<u8>>,
    prefix: Seq<u8>,
    embedding: Seq<u8>,
) -> bool {
    &&& seen.wrapped == exists|i: int| 0 <= i < names.len() && begins_with(#[trigger] names[i], prefix)
    &&& seen.text_only == exists|i: int| 0 <= i < names.len() && #[trigger] names[i] == embedding
}

/// Observing one more name keeps the flags exact for all names read so far.
pub(super) proof fn lemma_observe_extends(
    seen: Sightings,
    next: Sightings,
    names: Seq<Seq<u8>>,
    name: Seq<u8>,
    prefix: Seq<u8>,
    embedding: Seq<u8>,
)
    requires
        describes(seen, names, prefix, embedding),
        next.wrapped == (seen.wrapped || begins_with(name, prefix)),
        next.text_only == (seen.text_only || name == embedding),
    ensures
        describes(next, names.push(name), prefix, embedding),
{
    let longer = names.push(name);
    let last = names.len() as int;
    assert(longer[last] == name);
    assert forall|i: int| 0 <= i < names.len() implies #[trigger] longer[i] == names[i] by {}
    if seen.wrapped {
        let i = choose|i: int| 0 <= i < names.len() && begins_with(#[trigger] names[i], prefix);
        assert(begins_with(longer[i], prefix));
    }
    if seen.text_only {
        let i = choose|i: int| 0 <= i < names.len() && #[trigger] names[i] == embedding;
        assert(longer[i] == embedding);
    }
    if exists|i: int| 0 <= i < longer.len() && begins_with(#[trigger] longer[i], prefix) {
        let i = choose|i: int| 0 <= i < longer.len() && begins_with(#[trigger] longer[i], prefix);
        assert(i == last || begins_with(names[i], prefix));
    }
    if exists|i: int| 0 <= i < longer.len() && #[trigger] longer[i] == embedding {
        let i = choose|i: int| 0 <= i < longer.len() && #[trigger] longer[i] == embedding;
        assert(i == last || names[i] == embedding);
    }
}

/// Before any name is read, the empty flags are exact.
pub(super) proof fn lemma_nothing_seen(prefix: Seq<u8>, embedding: Seq<u8>)
    ensures
        describes(NONE_SEEN, Seq::empty(), prefix, embedding),
{
}

} // verus!

/// Adds one tensor name to the layouts seen so far.
///
/// `prefix` begins every name of the wrapped layout, and `embedding` is the name that
/// only the text layout has.
///
/// Verified: each flag is set exactly when it was set before or this name sets it.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(next =>
    ensures
        next.wrapped == (seen.wrapped || begins_with(name@, prefix@)),
        next.text_only == (seen.text_only || name@ == embedding@),
))]
pub(super) fn observe(seen: Sightings, name: &[u8], prefix: &[u8], embedding: &[u8]) -> Sightings {
    Sightings {
        wrapped: seen.wrapped || starts_with(name, prefix),
        text_only: seen.text_only || equals(name, embedding),
    }
}

/// Decides for one layout, or reports that neither or both occurred.
///
/// Verified: a layout is returned exactly when it occurred and the other did not.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(verdict =>
    ensures
        match verdict {
            Ok(LanguageNamespace::Wrapped) => seen.wrapped && !seen.text_only,
            Ok(LanguageNamespace::TextOnly) => !seen.wrapped && seen.text_only,
            Err(NamespaceFault::Neither) => !seen.wrapped && !seen.text_only,
            Err(NamespaceFault::Both) => seen.wrapped && seen.text_only,
        }
))]
pub(super) fn verdict(seen: Sightings) -> Result<LanguageNamespace, NamespaceFault> {
    match (seen.wrapped, seen.text_only) {
        (true, false) => Ok(LanguageNamespace::Wrapped),
        (false, true) => Ok(LanguageNamespace::TextOnly),
        (false, false) => Err(NamespaceFault::Neither),
        (true, true) => Err(NamespaceFault::Both),
    }
}

#[cfg(test)]
#[path = "sightings_tests.rs"]
mod tests;
