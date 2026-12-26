//! Exhaustive checks of the conversion table over all pairs of dtypes.

use super::*;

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

/// Whether the crate casts between a dtype and other dtypes, spelled out independently.
fn is_plain_float(dtype: TensorDType) -> bool {
    ["F16", "BF16", "F32", "F64"].contains(&dtype.as_str())
}

/// Equal whole-byte dtypes keep their bits, and only distinct plain floats are cast.
#[test]
fn every_pair_has_the_documented_conversion() {
    for source in DTYPES {
        for target in DTYPES {
            let selected = conversion(source, target);
            if source != target {
                if is_plain_float(source) && is_plain_float(target) {
                    // The variant spells the pair, as in `F16ToBf16`.
                    let name = format!("{source}To{target}").to_lowercase();
                    assert_eq!(format!("{:?}", selected.unwrap()).to_lowercase(), name);
                } else {
                    assert_eq!(selected, Err(ConversionFault::Reinterpretation));
                }
            } else if source.bits() < 8 {
                assert_eq!(selected, Err(ConversionFault::SubByte), "{source}");
            } else {
                let name = format!("Keep{}", source.bits() / 8);
                assert_eq!(format!("{:?}", selected.unwrap()), name, "{source}");
            }
        }
    }
}

/// Validation accepts every pair with a kernel, and besides them only equal sub-byte dtypes.
#[test]
fn validated_pairs_always_have_a_kernel() {
    for source in DTYPES {
        for target in DTYPES {
            let accepted = accepts_cast(source, target);
            assert_eq!(
                accepted,
                source == target || (is_plain_float(source) && is_plain_float(target)),
                "{source} -> {target}"
            );
            let has_kernel = conversion(source, target).is_ok();
            let sub_byte = source == target && source.bits() < 8;
            assert_eq!(accepted, has_kernel || sub_byte, "{source} -> {target}");
        }
    }
}

/// Only U8 blocks with U8 or F8_E8M0 scales decode, into any plain float.
#[test]
fn mxfp4_needs_byte_blocks_and_exponent_scales() {
    for blocks in DTYPES {
        for scales in DTYPES {
            for target in DTYPES {
                let expected = blocks == TensorDType::U8
                    && (scales == TensorDType::U8 || scales == TensorDType::F8_E8M0)
                    && is_plain_float(target);
                assert_eq!(decodes_mxfp4(blocks, scales, target), expected);
            }
        }
    }
}

/// Only F8_E4M3 codes with scales that F32 can hold exactly decode, into any plain float.
#[test]
fn fp8_needs_e4m3_codes_and_scales_that_widen_exactly() {
    for codes in DTYPES {
        for scales in DTYPES {
            for target in DTYPES {
                let expected = codes == TensorDType::F8_E4M3
                    && ["F32", "BF16", "F16", "F8_E8M0"].contains(&scales.as_str())
                    && is_plain_float(target);
                assert_eq!(decodes_fp8(codes, scales, target), expected);
            }
        }
    }
}
