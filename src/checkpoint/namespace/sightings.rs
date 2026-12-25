//! Which of the two language layouts a set of tensor names belongs to.
//!
//! The names come from an untrusted file, in any order. They are compared as bytes, so
//! Verus can check this file in place through `verus/checkpoint.rs`.
//!
//! # Verified properties
//!
//! [`layout_of`] reads every name once and decides for a layout exactly when some name
//! belongs to it and no name belongs to the other. Otherwise it tells a checkpoint with
//! neither layout from one with both. These are statements about which names occur, so
//! neither their order nor a repeated name changes the decision.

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

/// Specification: one of the first `count` names has the wrapped layout's prefix.
pub(super) open spec fn some_wrapped(names: Seq<&[u8]>, count: int, prefix: Seq<u8>) -> bool {
    exists|i: int| 0 <= i < count && begins_with(#[trigger] names[i]@, prefix)
}

/// Specification: one of the first `count` names is the text layout's embedding.
pub(super) open spec fn some_embedding(names: Seq<&[u8]>, count: int, embedding: Seq<u8>) -> bool {
    exists|i: int| 0 <= i < count && #[trigger] names[i]@ == embedding
}

} // verus!

/// Decides which layout the `names` of a checkpoint belong to.
///
/// `prefix` begins every name of the wrapped layout, and `embedding` is the name that
/// only the text layout has.
///
/// Verified: `Wrapped` exactly when some name has the prefix and none is the embedding,
/// and `TextOnly` exactly when some name is the embedding and none has the prefix. The
/// fault tells names without either layout from names with both.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(layout =>
    ensures
        ({
            let wrapped = some_wrapped(names@, names@.len() as int, prefix@);
            let text_only = some_embedding(names@, names@.len() as int, embedding@);
            match layout {
                Ok(LanguageNamespace::Wrapped) => wrapped && !text_only,
                Ok(LanguageNamespace::TextOnly) => !wrapped && text_only,
                Err(NamespaceFault::Neither) => !wrapped && !text_only,
                Err(NamespaceFault::Both) => wrapped && text_only,
            }
        }),
))]
pub(super) fn layout_of(
    names: &[&[u8]],
    prefix: &[u8],
    embedding: &[u8],
) -> Result<LanguageNamespace, NamespaceFault> {
    let mut wrapped = false;
    let mut text_only = false;
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= names@.len(),
            wrapped == some_wrapped(names@, index as int, prefix@),
            text_only == some_embedding(names@, index as int, embedding@),
        decreases names@.len() - index,
    ))]
    while index < names.len() {
        let name = names[index];
        wrapped = wrapped || starts_with(name, prefix);
        text_only = text_only || equals(name, embedding);
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(name@ == names@[index as int]@);
        }
        index += 1;
    }
    match (wrapped, text_only) {
        (true, false) => Ok(LanguageNamespace::Wrapped),
        (false, true) => Ok(LanguageNamespace::TextOnly),
        (false, false) => Err(NamespaceFault::Neither),
        (true, true) => Err(NamespaceFault::Both),
    }
}

#[cfg(test)]
#[path = "sightings_tests.rs"]
mod tests;
