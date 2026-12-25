//! Exhaustive checks of the source format names and widths.

use super::*;

/// Every source format.
const FORMATS: [SourceFloatDType; 5] = [
    SourceFloatDType::F16,
    SourceFloatDType::Bf16,
    SourceFloatDType::F32,
    SourceFloatDType::Flex32,
    SourceFloatDType::F64,
];

/// Every SafeTensors dtype.
const DTYPES: [TensorDType; 20] = [
    TensorDType::BOOL,
    TensorDType::F4,
    TensorDType::F6_E2M3,
    TensorDType::F6_E3M2,
    TensorDType::U8,
    TensorDType::I8,
    TensorDType::F8_E5M2,
    TensorDType::F8_E4M3,
    TensorDType::F8_E8M0,
    TensorDType::I16,
    TensorDType::U16,
    TensorDType::F16,
    TensorDType::BF16,
    TensorDType::I32,
    TensorDType::U32,
    TensorDType::F32,
    TensorDType::C64,
    TensorDType::F64,
    TensorDType::I64,
    TensorDType::U64,
];

/// A recorded dtype is read back as itself, and only castable dtypes are recorded.
#[test]
fn recorded_formats_return_the_planned_dtype() {
    for dtype in DTYPES {
        let format = source_float_dtype(dtype);
        assert_eq!(format.is_some(), dtype.is_castable_float(), "{dtype}");
        if let Some(format) = format {
            assert_eq!(source_tensor_dtype(format), Some(dtype), "{dtype}");
            assert_eq!(8 * format.byte_width() as u64, dtype.bits(), "{dtype}");
        }
    }
}

/// Every format but Flex32 has its own name, spelled the same way, and the same Burn width.
#[test]
fn formats_have_distinct_names_and_their_own_width() {
    for format in FORMATS {
        assert_eq!(
            format.byte_width(),
            format.burn_dtype().size(),
            "{format:?}"
        );
        match source_tensor_dtype(format) {
            None => assert_eq!(format, SourceFloatDType::Flex32),
            Some(dtype) => {
                assert_eq!(source_float_dtype(dtype), Some(format));
                assert_eq!(
                    dtype.as_str().to_lowercase(),
                    format!("{format:?}").to_lowercase()
                );
            }
        }
    }
}
