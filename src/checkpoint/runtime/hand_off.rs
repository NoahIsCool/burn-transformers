//! Hands finished host buffers to Burn without copying them.
//!
//! The planner promises how many bytes an operation holds at once
//! ([`LoadPlan::required_host_staging_bytes`](crate::checkpoint::LoadPlan::required_host_staging_bytes)),
//! so the last step, which turns the finished buffer into a [`TensorData`], must not
//! allocate a second one.
//!
//! [`TensorData::from_bytes_vec`] of Burn 0.21 does. Burn's [`Bytes`] keep the alignment
//! with which their memory was requested. That is one for a `Vec<u8>`, wherever the memory
//! lies, and the constructor moves everything to a new allocation unless it is 16. A tensor
//! that was converted in place, to save an allocation, was in memory twice after all.
//!
//! What a backend needs is a suitable *address*: the CPU backends read the elements through
//! casts that test the pointer, and the device backends copy plain bytes. The system
//! allocators of 64-bit platforms return blocks of 16 bytes and more at multiples of 16, also
//! when less is requested. [`tensor_data`] tests the address of the buffer, keeps it if it
//! suits every element type, and otherwise leaves the copy to Burn.

use burn::tensor::{Bytes, DType, Shape, TensorData};

/// Alignment of the largest element type that Burn's [`Bytes`] support.
const LARGEST_ALIGNMENT: usize = align_of::<u128>();

/// Makes tensor data from the native-endian elements in `bytes`.
///
/// The buffer itself becomes the storage, unless its address does not suit every element
/// type. Neither the length nor the content is checked.
pub(crate) fn tensor_data(bytes: Vec<u8>, shape: impl Into<Shape>, dtype: DType) -> TensorData {
    if suits_every_element(bytes.as_ptr().addr()) {
        TensorData::from_bytes(Bytes::from_elems(bytes), shape, dtype)
    } else {
        // An empty vector, too: it owns no memory, and its address is one.
        TensorData::from_bytes_vec(bytes, shape, dtype)
    }
}

/// Whether elements of every type may begin at `address`.
const fn suits_every_element(address: usize) -> bool {
    address.is_multiple_of(LARGEST_ALIGNMENT)
}

#[cfg(test)]
#[path = "hand_off_tests.rs"]
mod tests;
