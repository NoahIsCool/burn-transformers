//! Checks of the staging bound against its definition in 128 bits.

use proptest::prelude::*;

use super::*;

/// The bounds of ordinary operations are those of one payload and the output.
#[test]
fn plain_sources_count_once() {
    // A transfer in place, a transposition, and one source of a concatenation.
    let staged = |output, buffer| staged_bytes(8, 8, output, buffer);
    assert_eq!(staged(8, OutputBuffer::Payload), Some(8));
    assert_eq!(staged(16, OutputBuffer::AfterPayload), Some(24));
    assert_eq!(staged(32, OutputBuffer::BeforeSources), Some(40));
}

/// Decoding counts all that it reads and writes, and a transformation both of its copies.
#[test]
fn fp8_sources_count_in_both_phases() {
    // 16,384 codes, one F32 scale, and BF16 values.
    let reading = decoding_bytes(16_384, 4, 4, 32_768).unwrap();
    assert_eq!(reading, 49_160);
    let staged = |buffer| staged_bytes(reading, 32_768, 32_768, buffer);
    assert_eq!(staged(OutputBuffer::Payload), Some(49_160));
    assert_eq!(staged(OutputBuffer::AfterPayload), Some(65_536));
    assert_eq!(staged(OutputBuffer::BeforeSources), Some(81_928));
}

/// Sums that leave 64 bits are reported instead of wrapping around.
#[test]
fn sums_beyond_64_bits_are_none() {
    let most = u64::MAX;
    let in_place = OutputBuffer::Payload;
    assert_eq!(staged_bytes(most, most, most, in_place), Some(most));
    let after = OutputBuffer::AfterPayload;
    assert_eq!(staged_bytes(most, 0, 1, after), Some(most));
    assert_eq!(staged_bytes(0, most, 1, after), None);
    let before = OutputBuffer::BeforeSources;
    assert_eq!(staged_bytes(most, 0, 1, before), None);
    for position in 0..4 {
        let mut sizes = [0; 4];
        sizes[position] = most;
        let sum = |[codes, scales, widened, decoded]: [u64; 4]| {
            decoding_bytes(codes, scales, widened, decoded)
        };
        assert_eq!(sum(sizes), Some(most));
        sizes[(position + 1) % 4] = 1;
        assert_eq!(sum(sizes), None);
    }
}

/// Sizes anywhere and near both ends of the range.
fn size() -> impl Strategy<Value = u64> {
    prop_oneof![any::<u64>(), 0_u64..100, u64::MAX - 100..=u64::MAX]
}

/// Any time at which an output can be allocated.
fn buffer() -> impl Strategy<Value = OutputBuffer> {
    prop_oneof![
        Just(OutputBuffer::Payload),
        Just(OutputBuffer::AfterPayload),
        Just(OutputBuffer::BeforeSources),
    ]
}

proptest! {
    /// The bound is the larger phase, computed in 128 bits, and `None` if that does not fit.
    #[test]
    fn bounds_are_exact_maxima(
        sizes in [size(), size(), size()],
        buffer in buffer(),
    ) {
        let [reading, payload, output] = sizes.map(u128::from);
        let while_reading = if buffer == OutputBuffer::BeforeSources { output } else { 0 };
        let afterwards = if buffer == OutputBuffer::Payload { 0 } else { output };
        let expected = (reading + while_reading).max(payload + afterwards);
        let staged = staged_bytes(sizes[0], sizes[1], sizes[2], buffer);
        prop_assert_eq!(staged, u64::try_from(expected).ok());
    }

    /// Decoding holds the sum of its four buffers.
    #[test]
    fn decoding_is_an_exact_sum(sizes in [size(), size(), size(), size()]) {
        let expected: u128 = sizes.map(u128::from).iter().sum();
        let held = decoding_bytes(sizes[0], sizes[1], sizes[2], sizes[3]);
        prop_assert_eq!(held, u64::try_from(expected).ok());
    }
}
