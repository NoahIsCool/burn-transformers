//! Tests of NumPy array headers.

use proptest::prelude::*;

use super::{super::test_support::npy_header, *};

/// Header of an array around a Python literal.
fn header(literal: &str) -> Result<ArrayHeader, String> {
    read_header(npy_header(literal).as_slice()).unwrap()
}

/// Text that NumPy writes for a matrix.
const MATRIX: &str = "{'descr': '<f4', 'fortran_order': False, 'shape': (16384, 2304), }";

/// Element type, shape, and start of the elements for a matrix, a vector, and a scalar.
#[test]
fn headers_of_published_arrays_are_read() {
    assert_eq!(
        header(MATRIX),
        Ok(ArrayHeader {
            dtype: TensorDType::F32,
            shape: vec![16_384, 2304],
            length: 128,
        })
    );
    let vector = header("{'descr': '<f2', 'fortran_order': False, 'shape': (5,), }").unwrap();
    assert_eq!((vector.dtype, vector.shape), (TensorDType::F16, vec![5]));
    let scalar = header("{'descr': '<f8', 'fortran_order': False, 'shape': (), }").unwrap();
    assert_eq!((scalar.dtype, scalar.shape), (TensorDType::F64, vec![]));
}

/// The header is a Python literal, so spacing and order are free.
#[test]
fn keys_may_come_in_any_order_and_without_a_last_comma() {
    let reference = header(MATRIX).unwrap();
    for literal in [
        "{'shape': (16384, 2304), 'descr': '<f4', 'fortran_order': False}",
        "{ 'fortran_order' : False , 'shape' : ( 16384 , 2304 , ) , 'descr' : '<f4' }",
    ] {
        assert_eq!(header(literal).unwrap().shape, reference.shape);
    }
}

/// Versions 2 and 3 store the header length in four bytes.
#[test]
fn later_format_versions_have_a_wider_length() {
    let text = format!("{MATRIX}\n");
    for major in [2, 3] {
        let length = (text.len() as u32).to_le_bytes();
        let start = [
            b"\x93NUMPY".as_slice(),
            &[major, 0],
            &length,
            text.as_bytes(),
        ]
        .concat();
        let header = read_header(start.as_slice()).unwrap().unwrap();
        assert_eq!(header.length, 12 + text.len() as u64);
    }
}

/// Column-major matrices would be read transposed, so they are refused; vectors have one order.
#[test]
fn a_vector_has_no_memory_order_but_a_matrix_must_be_row_major() {
    let vector = "{'descr': '<f4', 'fortran_order': True, 'shape': (5,), }";
    assert_eq!(header(vector).unwrap().shape, [5]);
    let matrix = MATRIX.replace("False", "True");
    let message = header(&matrix).unwrap_err();
    assert!(
        message.contains("save `numpy.ascontiguousarray(array)` instead"),
        "{message}"
    );
}

/// Integers, big-endian floats, and Python objects are named and refused.
#[test]
fn other_element_types_are_refused() {
    for descr in ["<i8", ">f4", "|V2", "|b1", "<c8", "|O", ""] {
        let message = header(&MATRIX.replace("<f4", descr)).unwrap_err();
        assert!(
            message.contains(&format!("element type `{descr}`")),
            "{message}"
        );
    }
}

/// Everything but the literal that NumPy writes is refused.
#[test]
fn malformed_headers_are_refused() {
    for literal in [
        "",
        "{",
        "{}",
        "[]",
        "{'descr': '<f4', 'fortran_order': False, }",
        "{'descr': '<f4', 'fortran_order': False, 'shape': (5), }",
        "{'descr': '<f4', 'fortran_order': False, 'shape': (-5,), }",
        "{'descr': '<f4', 'fortran_order': False, 'shape': (5 5), }",
        "{'descr': '<f4', 'fortran_order': False, 'shape': (5,",
        "{'descr': '<f4', 'fortran_order': False, 'shape': (99999999999999999999,), }",
        "{'descr': '<f4', 'fortran_order': 0, 'shape': (5,), }",
        "{'descr': \"<f4\", 'fortran_order': False, 'shape': (5,), }",
        "{'descr': '\\x3cf4', 'fortran_order': False, 'shape': (5,), }",
        "{'descr': [('x', '<f4')], 'fortran_order': False, 'shape': (5,), }",
        "{'descr': '<f4', 'descr': '<f4', 'fortran_order': False, 'shape': (5,), }",
        "{'descr': '<f4', 'fortran_order': False, 'shape': (5,), 'more': 1, }",
        "{'descr': '<f4' 'fortran_order': False, 'shape': (5,), }",
        "{'descr': '<f4', 'fortran_order': False, 'shape': (5,), } # comment",
    ] {
        assert_eq!(
            header(literal),
            Err("its header is malformed".to_owned()),
            "{literal}"
        );
    }
    let binary = [b"\x93NUMPY\x01\x00\x02\x00".as_slice(), &[0xFF, b'\n']].concat();
    let refused = read_header(binary.as_slice()).unwrap();
    assert_eq!(refused, Err("its header is malformed".to_owned()));
}

/// Pickles, unknown versions, and headers beyond the bound are refused before they are read.
#[test]
fn other_files_versions_and_long_headers_are_refused() {
    let read = |bytes: &[u8]| read_header(bytes).unwrap().unwrap_err();
    assert!(read(b"\x80\x04\x95 a pickle").contains("not a NumPy array"));
    assert!(read(b"\x93NUMPY\x01\x07rest").contains("not a NumPy array"));
    assert!(read(b"\x93NUMPY\x09\x00rest").contains("version 9 is unknown"));
    let long = [b"\x93NUMPY\x02\x00".as_slice(), &10_001_u32.to_le_bytes()].concat();
    assert!(read(&long).contains("10001 bytes; at most 10000"));
}

proptest! {
    /// Any shape survives, and the header length is where the elements start.
    #[test]
    fn shapes_are_read_back(shape in prop::collection::vec(any::<u64>(), 0..7)) {
        let extents: String = shape.iter().map(|extent| format!("{extent}, ")).collect();
        let literal =
            format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({extents}), }}");
        // A tuple is never written with a lone comma.
        prop_assume!(!shape.is_empty());
        let bytes = npy_header(&literal);
        let header = read_header(bytes.as_slice()).unwrap().unwrap();
        prop_assert_eq!(header.shape, shape);
        prop_assert_eq!(header.length, bytes.len() as u64);
    }

    /// Truncated or damaged headers give an error, never a panic.
    #[test]
    fn damaged_headers_never_panic(
        length in 0..128_usize,
        at in 0..128_usize,
        value in any::<u8>(),
    ) {
        let mut bytes = npy_header(MATRIX);
        prop_assert!(read_header(&bytes[..length]).is_err());
        bytes[at] = value;
        let _ = read_header(bytes.as_slice());
    }
}
