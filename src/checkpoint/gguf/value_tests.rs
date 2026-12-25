//! Tests for typed metadata values.

use super::*;

/// Every type number maps to one type and back to one name.
#[test]
fn type_numbers_cover_the_format() {
    let names: Vec<_> = (0..13)
        .map(|id| GgufValueType::from_id(id).unwrap().to_string())
        .collect();
    assert_eq!(
        names,
        [
            "u8", "i8", "u16", "i16", "u32", "i32", "f32", "bool", "string", "array", "u64", "i64",
            "f64"
        ]
    );
    assert_eq!(GgufValueType::from_id(13), None);
}

/// Integers convert only when the value fits, and never from other kinds.
#[test]
fn integer_accessors_check_ranges() {
    let cases = [
        (GgufValue::U8(5), Some(5), Some(5)),
        (GgufValue::I8(-5), None, Some(-5)),
        (GgufValue::U16(6), Some(6), Some(6)),
        (GgufValue::I16(6), Some(6), Some(6)),
        (GgufValue::U32(7), Some(7), Some(7)),
        (GgufValue::I32(-7), None, Some(-7)),
        (GgufValue::U64(u64::MAX), Some(u64::MAX), None),
        (GgufValue::I64(8), Some(8), Some(8)),
        (GgufValue::F32(1.0), None, None),
        (GgufValue::Bool(true), None, None),
    ];
    for (value, unsigned, signed) in cases {
        assert_eq!(value.as_u64(), unsigned, "{value:?}");
        assert_eq!(value.as_i64(), signed, "{value:?}");
    }
}

/// Floats widen exactly, and strings stay bytes until text is requested.
#[test]
fn other_accessors_check_kinds() {
    assert_eq!(GgufValue::F32(0.1).as_f64(), Some(f64::from(0.1_f32)));
    assert_eq!(GgufValue::F64(0.1).as_f64(), Some(0.1));
    assert_eq!(GgufValue::U32(1).as_f64(), None);
    assert_eq!(GgufValue::Bool(true).as_bool(), Some(true));
    assert_eq!(GgufValue::U8(1).as_bool(), None);
    let raw = GgufValue::String(GgufString(vec![0xFF]));
    assert_eq!(raw.as_str(), None);
    assert_eq!(raw.value_type(), GgufValueType::String);
    let GgufValue::String(string) = &raw else {
        unreachable!()
    };
    assert_eq!(string.as_bytes(), [0xFF]);
    assert_eq!(format!("{string:?}"), "\"\u{FFFD}\"");
    assert!(raw.as_array().is_none());
}

/// Arrays report their length and elements for scalars and strings.
#[test]
fn arrays_index_packed_elements() {
    let scalars = GgufArray::scalars(GgufValueType::I16, vec![1, 0, 0xFF, 0xFF]);
    assert_eq!((scalars.len(), scalars.is_empty()), (2, false));
    assert_eq!(scalars.get(1), Some(GgufValue::I16(-1)));
    assert_eq!(scalars.get(2), None);
    assert_eq!(scalars.get(usize::MAX), None);
    assert_eq!(scalars.string(0), None);
    let strings = GgufArray::strings(b"abc".to_vec(), vec![1, 1, 3]);
    assert_eq!(strings.element_type(), GgufValueType::String);
    let all: Vec<_> = (0..4).map(|index| strings.string(index)).collect();
    assert_eq!(all, [Some(&b"a"[..]), Some(b""), Some(b"bc"), None]);
    assert_eq!(strings.iter().count(), 3);
    assert_eq!(
        format!("{strings:?}"),
        "[string; 3][String(\"a\"), String(\"\"), String(\"bc\")]"
    );
    let long = GgufArray::scalars(GgufValueType::U8, vec![0; 20]);
    assert!(format!("{long:?}").ends_with("..]"));
}
