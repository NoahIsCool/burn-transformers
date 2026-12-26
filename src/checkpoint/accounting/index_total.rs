//! Which total size an index may declare for the tensors that it lists.
//!
//! `metadata.total_size` is normally the number of bytes that the tensors occupy. The
//! indexes of DeepSeek-V3, V3.1, V3.2 and R1 declare another number: two bytes for every
//! element of every tensor, which is the size of the same weights in BF16. DeepSeek-V3
//! occupies 688,574,839,360 bytes and declares 1,369,062,772,000, twice the number of its
//! elements, although each of its FP8 codes takes one byte and each scale takes four.
//!
//! Both numbers follow from the tensor headers, so either of them shows that the index
//! belongs to these files. The second one is accepted only for a checkpoint that stores
//! FP8 matrices; every other checkpoint must declare its stored bytes.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: `declared` is a total that an index may state.
///
/// The product is one of integers, so it does not wrap.
pub(super) open spec fn describes(declared: u64, stored: u64, elements: Option<u64>) -> bool {
    declared == stored || (elements is Some && declared == 2 * elements->0)
}

/// Without FP8 matrices, nothing but the stored bytes is accepted.
pub(super) proof fn lemma_only_fp8_relaxes_the_total(declared: u64, stored: u64)
    ensures
        describes(declared, stored, None) <==> declared == stored,
{
}

} // verus!

/// Whether an index may declare `declared` for tensors that occupy `stored` bytes.
///
/// `elements` is the number of elements of these tensors if the checkpoint stores FP8
/// matrices, and `None` if it does not.
///
/// Verified: exactly the stored bytes are accepted and, given the elements, two bytes for
/// each of them. The product is compared as an integer, so one that leaves 64 bits equals no
/// declared total.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(accepted =>
    ensures
        accepted == describes(declared, stored, elements),
))]
pub(super) fn total_describes(declared: u64, stored: u64, elements: Option<u64>) -> bool {
    if declared == stored {
        return true;
    }
    let Some(elements) = elements else {
        return false;
    };
    match elements.checked_mul(2) {
        Some(bytes) => bytes == declared,
        None => false,
    }
}

#[cfg(test)]
#[path = "index_total_tests.rs"]
mod tests;
