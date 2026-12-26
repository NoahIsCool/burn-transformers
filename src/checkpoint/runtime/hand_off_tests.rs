//! Tests that buffers reach Burn without a copy, and stay readable in every case.

use burn::tensor::{DType, bf16};

use super::*;

/// The buffer that was filled is the storage of the tensor, whatever its length is.
#[test]
fn aligned_buffers_become_the_storage() {
    for length in [16, 18, 4096, 3 << 20] {
        let mut bytes = Vec::with_capacity(length + 5);
        bytes.resize(length, 7_u8);
        let address = bytes.as_ptr().addr();
        let data = tensor_data(bytes, [length / 2], DType::BF16);
        // An allocator may return another address, and then the buffer has to be moved.
        if suits_every_element(address) {
            assert_eq!(data.bytes.as_ptr().addr(), address, "{length} bytes");
        }
        assert_eq!(data.shape.as_slice(), [length / 2]);
        assert_eq!(data.dtype, DType::BF16);
        let expected = vec![bf16::from_bits(0x0707); length / 2];
        assert_eq!(data.as_slice::<bf16>().unwrap(), expected);
    }
}

/// The allocators of the tested platforms never need the copy, so the fast way is really used.
#[test]
#[cfg(target_pointer_width = "64")]
fn large_buffers_are_never_copied() {
    for length in (1 << 12..1 << 22).step_by(262_147) {
        let bytes = vec![0_u8; length];
        let address = bytes.as_ptr().addr();
        let data = tensor_data(bytes, [length], DType::U8);
        assert_eq!(data.bytes.as_ptr().addr(), address, "{length} bytes");
    }
}

/// Only multiples of 16 suit every element type.
#[test]
fn addresses_are_tested_for_the_largest_element() {
    for address in [1, 2, 4, 8, 24, 4097] {
        assert!(!suits_every_element(address), "{address}");
    }
    for address in [16, 32, 4096] {
        assert!(suits_every_element(address), "{address}");
    }
}

/// An empty buffer has the address one, and its tensor can be read like any other.
#[test]
fn empty_buffers_can_be_read() {
    let data = tensor_data(Vec::new(), [0, 3], DType::F64);
    assert!(data.as_slice::<f64>().unwrap().is_empty());
}

/// Copies of the tensor and vectors made of it hold its elements.
#[test]
fn copies_hold_the_same_elements() {
    let values = [1.5_f64, -0.0, f64::MAX];
    let bytes = values.map(f64::to_ne_bytes).concat();
    let data = tensor_data(bytes, [3], DType::F64);
    let copy = data.clone();
    assert_eq!(copy, data);
    assert_eq!(copy.as_slice::<f64>().unwrap(), values);
    assert_eq!(data.into_vec::<f64>().unwrap(), values);
}
