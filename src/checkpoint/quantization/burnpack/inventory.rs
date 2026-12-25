//! Whether an artifact stores exactly the tensors that its manifest records.
//!
//! Every quantized payload is one tensor of the file, under the name that the manifest
//! records for it. One further, reserved name holds the manifest itself. Both lists come
//! from an untrusted file, and either may name a tensor that the other lacks.
//!
//! The names are compared as bytes. Both lists are in byte order, which is also the order
//! of `String`, so each lookup is a binary search. Verus checks this exact file through
//! `verus/checkpoint.rs`.
//!
//! # Verified properties
//!
//! - [`holds`] finds a name exactly when the list contains it.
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

/// Returns whether `names`, which must be in byte order, contains `wanted`.
///
/// Verified: true exactly when some name equals `wanted`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(found =>
    requires
        in_order(names@),
    ensures
        found == occurs(names@, wanted@),
))]
fn holds(names: &[&[u8]], wanted: &[u8]) -> bool {
    let mut low = 0;
    let mut high = names.len();
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            low <= high <= names@.len(),
            in_order(names@),
            forall|i: int| 0 <= i < low ==> precedes((#[trigger] names@[i])@, wanted@),
            forall|i: int| high <= i < names@.len()
                ==> precedes(wanted@, (#[trigger] names@[i])@),
        decreases high - low,
    ))]
    while low < high {
        let middle = low + (high - low) / 2;
        let name = names[middle];
        if equals(name, wanted) {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(names@[middle as int]@ == wanted@);
            }
            return true;
        }
        if comes_before(name, wanted) {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert forall|i: int| 0 <= i <= middle implies precedes(
                    (#[trigger] names@[i])@,
                    wanted@,
                ) by {
                    if i < middle && names@[i]@ != names@[middle as int]@ {
                        lemma_byte_order_is_transitive(
                            names@[i]@,
                            names@[middle as int]@,
                            wanted@,
                        );
                    }
                }
            }
            low = middle + 1;
        } else {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert forall|i: int| middle <= i < names@.len() implies precedes(
                    wanted@,
                    (#[trigger] names@[i])@,
                ) by {
                    if middle < i && names@[middle as int]@ != names@[i]@ {
                        lemma_byte_order_is_transitive(
                            wanted@,
                            names@[middle as int]@,
                            names@[i]@,
                        );
                    }
                }
            }
            high = middle;
        }
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|i: int| 0 <= i < names@.len() implies (#[trigger] names@[i])@ != wanted@ by {
            if i < low {
                lemma_byte_order_is_strict(names@[i]@, wanted@);
            } else {
                lemma_byte_order_is_strict(wanted@, names@[i]@);
            }
        }
    }
    false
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
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= recorded@.len(),
            in_order(stored@),
            all_stored(stored@, recorded@, index as int),
        decreases recorded@.len() - index,
    ))]
    while index < recorded.len() {
        if !holds(stored, recorded[index]) {
            return Some(KeyFault::Missing { index });
        }
        index += 1;
    }
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= stored@.len(),
            in_order(recorded@),
            all_stored(stored@, recorded@, recorded@.len() as int),
            all_expected(stored@, recorded@, reserved@, index as int),
        decreases stored@.len() - index,
    ))]
    while index < stored.len() {
        if !equals(stored[index], reserved) && !holds(recorded, stored[index]) {
            return Some(KeyFault::Unexpected { index });
        }
        index += 1;
    }
    None
}

#[cfg(test)]
#[path = "inventory_tests.rs"]
mod tests;
