//! Whether an artifact stores exactly the tensors that its manifest records.
//!
//! Every quantized payload is one tensor of the file, under the name that the manifest
//! records for it. One further, reserved name holds the manifest itself. Both lists come
//! from an untrusted file, and either may name a tensor that the other lacks.
//!
//! The names are compared as bytes. Both lists are in byte order, which is also the order
//! of `String`. The names of one list are therefore looked up in the other one in a single
//! pass over both, each search going on where the previous one ended. Verus checks this
//! exact file through `verus/checkpoint.rs`.
//!
//! # Verified properties
//!
//! - [`seek`] finds a name exactly when the list contains it, although it looks only at
//!   the names from its start on.
//! - [`key_fault`] accepts exactly the files that store every recorded tensor and nothing
//!   else but the reserved name. It reports the first recorded name that the file lacks
//!   before the first stored name that the manifest lacks.
//! - In an accepted artifact the stored names are the recorded ones and possibly the
//!   reserved one (`lemma_accepted_names_agree`): no payload is unaccounted for, and no
//!   manifest entry describes a payload that is not there.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

use crate::checkpoint::lexical::{comes_before, equals};
#[cfg(verus_keep_ghost)]
use crate::checkpoint::lexical::{
    lemma_byte_order_is_strict, lemma_byte_order_is_transitive, precedes,
};

/// First name by which the stored and the recorded tensors of an artifact differ.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum KeyFault {
    /// The file lacks a tensor that the manifest records.
    Missing {
        /// Position of the name among the recorded names.
        index: usize,
    },
    /// The file has a tensor that the manifest does not record.
    Unexpected {
        /// Position of the name among the stored names.
        index: usize,
    },
}

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: the names are in byte order; equal names may repeat.
pub(super) open spec fn in_order(names: Seq<&[u8]>) -> bool {
    forall|i: int, j: int| 0 <= i < j < names.len()
        ==> (#[trigger] names[i])@ == (#[trigger] names[j])@ || precedes(names[i]@, names[j]@)
}

/// Specification: `name` is one of `names`.
pub(super) open spec fn occurs(names: Seq<&[u8]>, name: Seq<u8>) -> bool {
    exists|i: int| 0 <= i < names.len() && (#[trigger] names[i])@ == name
}

/// Specification: the first `count` recorded names are stored.
pub(super) open spec fn all_stored(
    stored: Seq<&[u8]>,
    recorded: Seq<&[u8]>,
    count: int,
) -> bool {
    forall|i: int| 0 <= i < count ==> occurs(stored, (#[trigger] recorded[i])@)
}

/// Specification: the first `count` stored names are recorded or reserved.
pub(super) open spec fn all_expected(
    stored: Seq<&[u8]>,
    recorded: Seq<&[u8]>,
    reserved: Seq<u8>,
    count: int,
) -> bool {
    forall|i: int| 0 <= i < count
        ==> (#[trigger] stored[i])@ == reserved || occurs(recorded, stored[i]@)
}

/// Specification: the first `count` of `names` come before the name at `index` of `wanted`.
///
/// This lets the search for that name start at `count`. Past the end of `wanted` there is
/// nothing left to look for.
pub(super) open spec fn all_before(
    names: Seq<&[u8]>,
    count: int,
    wanted: Seq<&[u8]>,
    index: int,
) -> bool {
    index < wanted.len()
        ==> forall|i: int| 0 <= i < count ==> precedes((#[trigger] names[i])@, wanted[index]@)
}

/// A search that starts where the one for the previous name ended misses nothing.
proof fn lemma_later_names_keep_the_start(
    names: Seq<&[u8]>,
    count: int,
    wanted: Seq<&[u8]>,
    index: int,
)
    requires
        in_order(wanted),
        0 <= index < wanted.len(),
        all_before(names, count, wanted, index),
    ensures
        all_before(names, count, wanted, index + 1),
{
    if index + 1 < wanted.len() {
        let (name, later) = (wanted[index]@, wanted[index + 1]@);
        assert forall|i: int| 0 <= i < count implies precedes((#[trigger] names[i])@, later) by {
            if name != later {
                lemma_byte_order_is_transitive(names[i]@, name, later);
            }
        }
    }
}

/// The stored names of an accepted artifact are the recorded ones and maybe the reserved one.
///
/// The premises are the postcondition of [`key_fault`] for `None`.
pub(super) proof fn lemma_accepted_names_agree(
    stored: Seq<&[u8]>,
    recorded: Seq<&[u8]>,
    reserved: Seq<u8>,
    name: Seq<u8>,
)
    requires
        all_stored(stored, recorded, recorded.len() as int),
        all_expected(stored, recorded, reserved, stored.len() as int),
    ensures
        occurs(recorded, name) ==> occurs(stored, name),
        name != reserved ==> occurs(stored, name) == occurs(recorded, name),
{
    if occurs(recorded, name) {
        let index = choose|i: int| 0 <= i < recorded.len() && (#[trigger] recorded[i])@ == name;
        assert(occurs(stored, recorded[index]@));
    }
    if occurs(stored, name) {
        let index = choose|i: int| 0 <= i < stored.len() && (#[trigger] stored[i])@ == name;
        assert(stored[index]@ == reserved || occurs(recorded, stored[index]@));
    }
}

} // verus!

/// Looks for `wanted` in `names` from position `start` on.
///
/// The names must be in byte order, and those before `start` must all come before `wanted`.
/// Returns the first position whose name does not come before `wanted`, and whether the
/// name there is `wanted`. A search for the same or a later name can start at that position.
///
/// Verified: the position is as described, and the flag is true exactly when some name of
/// the whole list equals `wanted`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires
        in_order(names@),
        start <= names@.len(),
        forall|i: int| 0 <= i < start ==> precedes((#[trigger] names@[i])@, wanted@),
    ensures
        start <= result.0 <= names@.len(),
        forall|i: int| 0 <= i < result.0 ==> precedes((#[trigger] names@[i])@, wanted@),
        result.0 < names@.len() ==> !precedes(names@[result.0 as int]@, wanted@),
        result.1 == occurs(names@, wanted@),
))]
fn seek(names: &[&[u8]], start: usize, wanted: &[u8]) -> (usize, bool) {
    let mut at = start;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            start <= at <= names@.len(),
            forall|i: int| 0 <= i < at ==> precedes((#[trigger] names@[i])@, wanted@),
        decreases names@.len() - at,
    ))]
    while at < names.len() && comes_before(names[at], wanted) {
        at += 1;
    }
    let found = at < names.len() && equals(names[at], wanted);
    #[cfg(verus_keep_ghost)]
    proof! {
        if found {
            assert(names@[at as int]@ == wanted@);
        } else {
            assert forall|i: int| 0 <= i < names@.len()
                implies (#[trigger] names@[i])@ != wanted@ by {
                if i < at {
                    lemma_byte_order_is_strict(names@[i]@, wanted@);
                } else {
                    let next = names@[at as int]@;
                    if i > at && next != names@[i]@ {
                        lemma_byte_order_is_transitive(wanted@, next, names@[i]@);
                    }
                    lemma_byte_order_is_strict(wanted@, names@[i]@);
                }
            }
        }
    }
    (at, found)
}

/// Returns the first difference between the `stored` and the `recorded` tensor names.
///
/// Both lists must be in byte order. The `reserved` name may be stored without being
/// recorded.
///
/// Verified: `None` exactly when every recorded name is stored and every stored name is
/// recorded or reserved. Otherwise the fault names the first recorded name that is not
/// stored, or, if all are, the first stored name that is neither.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fault =>
    requires
        in_order(stored@),
        in_order(recorded@),
    ensures
        match fault {
            None => {
                &&& all_stored(stored@, recorded@, recorded@.len() as int)
                &&& all_expected(stored@, recorded@, reserved@, stored@.len() as int)
            },
            Some(KeyFault::Missing { index }) => {
                &&& index < recorded@.len()
                &&& all_stored(stored@, recorded@, index as int)
                &&& !occurs(stored@, recorded@[index as int]@)
            },
            Some(KeyFault::Unexpected { index }) => {
                &&& all_stored(stored@, recorded@, recorded@.len() as int)
                &&& index < stored@.len()
                &&& all_expected(stored@, recorded@, reserved@, index as int)
                &&& stored@[index as int]@ != reserved@
                &&& !occurs(recorded@, stored@[index as int]@)
            },
        }
))]
pub(super) fn key_fault(stored: &[&[u8]], recorded: &[&[u8]], reserved: &[u8]) -> Option<KeyFault> {
    let mut index = 0;
    let mut at = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= recorded@.len(),
            at <= stored@.len(),
            in_order(stored@),
            in_order(recorded@),
            all_stored(stored@, recorded@, index as int),
            all_before(stored@, at as int, recorded@, index as int),
        decreases recorded@.len() - index,
    ))]
    while index < recorded.len() {
        let (next, found) = seek(stored, at, recorded[index]);
        if !found {
            return Some(KeyFault::Missing { index });
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_later_names_keep_the_start(stored@, next as int, recorded@, index as int);
        }
        at = next;
        index += 1;
    }
    let mut index = 0;
    let mut at = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= stored@.len(),
            at <= recorded@.len(),
            in_order(stored@),
            in_order(recorded@),
            all_stored(stored@, recorded@, recorded@.len() as int),
            all_expected(stored@, recorded@, reserved@, index as int),
            all_before(recorded@, at as int, stored@, index as int),
        decreases stored@.len() - index,
    ))]
    while index < stored.len() {
        let (next, found) = seek(recorded, at, stored[index]);
        if !found && !equals(stored[index], reserved) {
            return Some(KeyFault::Unexpected { index });
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_later_names_keep_the_start(recorded@, next as int, stored@, index as int);
        }
        at = next;
        index += 1;
    }
    None
}

#[cfg(test)]
#[path = "inventory_tests.rs"]
mod tests;
