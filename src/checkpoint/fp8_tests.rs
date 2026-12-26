//! FP8 decoding: parity with PyTorch and Transformers, the host's `f32`, and a naive decoder.
//!
//! `fp8_goldens.json` records PyTorch 2.10.0 and Transformers 5.2.0:
//!
//! * the value of every `torch.float8_e4m3fn` code as an F32 pattern;
//! * matrices with scales in F32, BF16, and F16, decoded by Transformers' `Fp8Dequantize`.
//!   The F32 product is also recorded as BF16 and F16, which is what DeepSeek's converter
//!   and a cast of the loaded parameter give;
//! * a matrix whose last blocks are cut off. Transformers refuses those, and DeepSeek's
//!   kernel decodes them by masking the missing weights, as the script does.
//!
//! Regenerate from the repository root:
//!
//! ```text
//! script=$(mktemp -d)/gen_fp8_goldens.py
//! sed -n '/^\/\/! ```python$/,/^\/\/! ```$/p' src/checkpoint/fp8_tests.rs \
//!   | sed -e '1d' -e '$d' -e 's|^//! \{0,1\}||' > "$script"
//! python3 -I "$script" > src/checkpoint/fp8_goldens.json
//! ```
//!
//! ```python
//! import json, sys, types
//!
//! import torch
//! import transformers
//!
//! # The module also defines CUDA kernels and compiles them when it is imported. The decoder
//! # does not use them, so the names that only they need stand for nothing here.
//! language = types.ModuleType("triton.language")
//! language.constexpr = None
//! triton = types.ModuleType("triton")
//! triton.jit = torch.compile = lambda function: function
//! triton.language = language
//! sys.modules.update({"triton": triton, "triton.language": language})
//! from transformers.integrations.finegrained_fp8 import Fp8Dequantize
//!
//! FP8 = torch.float8_e4m3fn
//! NAMES = {torch.float32: "float32", torch.bfloat16: "bfloat16", torch.float16: "float16"}
//!
//!
//! def bits(tensor):
//!     """Raw bit patterns of a float tensor, as unsigned integers."""
//!     wide = tensor.dtype == torch.float32
//!     integers = tensor.contiguous().view(torch.int32 if wide else torch.int16).flatten()
//!     return [value & (0xFFFFFFFF if wide else 0xFFFF) for value in integers.tolist()]
//!
//!
//! def transformers_decoding(codes, scales, block):
//!     """What `Fp8Dequantize` returns, in the dtype of the scales."""
//!     config = types.SimpleNamespace(weight_block_size=block)
//!     decoder = Fp8Dequantize(types.SimpleNamespace(quantization_config=config))
//!     pair = {"weight$": [codes], "weight_scale_inv": [scales]}
//!     return decoder.convert(pair, full_layer_name="weight")["weight"]
//!
//!
//! def masked_decoding(codes, scales, block):
//!     """DeepSeek's kernel: every weight times the scale of its block, in F32."""
//!     rows, columns = codes.shape
//!     grid = scales.repeat_interleave(block[0], 0)[:rows].repeat_interleave(block[1], 1)
//!     return codes.to(torch.float32) * grid[:, :columns]
//!
//!
//! def matrix(name, shape, block, scales, decoding=transformers_decoding):
//!     """One seeded matrix with every code but the NaN ones, and its decodings."""
//!     raw = torch.randint(0, 254, shape, generator=generator).to(torch.uint8)
//!     raw = raw + (raw >= 0x7F).to(torch.uint8)  # 0x7F and 0xFF are NaN
//!     decoded = decoding(raw.view(FP8), scales, block)
//!     targets = NAMES if decoded.dtype == torch.float32 else [decoded.dtype]
//!     return {
//!         "name": name,
//!         "shape": list(shape),
//!         "block": block,
//!         "codes": raw.flatten().tolist(),
//!         "scales_dtype": NAMES[scales.dtype],
//!         "scales_shape": list(scales.shape),
//!         "scales": bits(scales),
//!         "decoded": {NAMES[dtype]: bits(decoded.to(dtype)) for dtype in targets},
//!     }
//!
//!
//! generator = torch.Generator().manual_seed(20251225)
//! grid = lambda *shape: torch.rand(shape, generator=generator, dtype=torch.float32) * 1e-3
//! extreme = torch.tensor([[1e-40, 7.5e35, 0.0], [1.4e-45, 3e-7, 1.0]], dtype=torch.float32)
//! matrices = [
//!     matrix("published scales", (8, 24), [4, 8], grid(2, 3)),
//!     matrix("extreme scales", (8, 12), [4, 4], extreme),
//!     matrix("one scale", (6, 5), None, grid(1, 1)),
//!     matrix("BF16 scales", (8, 24), [4, 8], grid(2, 3).to(torch.bfloat16)),
//!     matrix("F16 scales", (8, 24), [4, 8], grid(2, 3).to(torch.float16)),
//!     matrix("cut blocks", (7, 13), [4, 5], grid(2, 3), masked_decoding),
//! ]
//! every_code = torch.arange(256, dtype=torch.int64).to(torch.uint8).view(FP8)
//! golden = {
//!     "transformers": transformers.__version__,
//!     "torch": torch.__version__,
//!     "codes": bits(every_code.to(torch.float32)),
//!     "matrices": matrices,
//! }
//! json.dump(golden, sys.stdout, separators=(",", ":"))
//! sys.stdout.write("\n")
//! ```

use burn::tensor::{bf16, f16};
use proptest::prelude::*;
use serde_json::Value;

use super::*;

/// Parses the committed goldens.
fn goldens() -> Value {
    serde_json::from_str(include_str!("fp8_goldens.json")).expect("valid golden JSON")
}

/// Reads a JSON array of unsigned integers that fit 32 bits.
fn patterns(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|entry| u32::try_from(entry.as_u64().expect("integer")).expect("32 bits"))
        .collect()
}

/// Encodes an F32 pattern as F32.
fn to_f32(bits: u32) -> [u8; 4] {
    bits.to_ne_bytes()
}

/// Encodes an F32 pattern as BF16, to nearest with ties to even.
fn to_bf16(bits: u32) -> [u8; 2] {
    bf16::from_f32(f32::from_bits(bits)).to_ne_bytes()
}

/// Encodes an F32 pattern as F16, to nearest with ties to even.
fn to_f16(bits: u32) -> [u8; 2] {
    f16::from_f32(f32::from_bits(bits)).to_ne_bytes()
}

/// Returns the F32 value of a number code from the format's formula.
fn code_value(code: u8) -> f32 {
    let (field, fraction) = (i32::from(code >> 3 & 15), f32::from(code & 7));
    let magnitude = if field == 0 {
        2.0_f32.powi(-6) * (fraction / 8.0)
    } else {
        2.0_f32.powi(field - 7) * (1.0 + fraction / 8.0)
    };
    if code >= 128 { -magnitude } else { magnitude }
}

/// Decodes one weight after another with floating-point arithmetic and no blocks of loops.
fn naive_decoding(codes: &[u8], scales: &[u32], shape: [usize; 2], block: [usize; 2]) -> Vec<u32> {
    let grid_columns = shape[1].div_ceil(block[1]);
    let mut weights = Vec::with_capacity(codes.len());
    for row in 0..shape[0] {
        for column in 0..shape[1] {
            let scale = scales[row / block[0] * grid_columns + column / block[1]];
            let code = codes[row * shape[1] + column];
            weights.push((code_value(code) * f32::from_bits(scale)).to_bits());
        }
    }
    weights
}

/// Decodes to F32 patterns with the production function.
fn decode_to_f32(
    codes: &[u8],
    scales: &[u32],
    geometry: Fp8Geometry,
) -> Result<Vec<u32>, Fp8Fault> {
    let mut output = vec![[0_u8; 4]; codes.len()];
    decode(codes, scales, geometry, to_f32, &mut output)?;
    Ok(output.into_iter().map(u32::from_ne_bytes).collect())
}

/// Decodes to 16-bit patterns with the production function.
fn decode_to_half(
    codes: &[u8],
    scales: &[u32],
    geometry: Fp8Geometry,
    encode: fn(u32) -> [u8; 2],
) -> Vec<u32> {
    let mut output = vec![[0_u8; 2]; codes.len()];
    decode(codes, scales, geometry, encode, &mut output).expect("valid payloads");
    output
        .into_iter()
        .map(|bytes| u32::from(u16::from_ne_bytes(bytes)))
        .collect()
}

/// Returns codes without NaN from a small deterministic generator.
fn number_codes(count: usize, seed: u64) -> Vec<u8> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
            let code = (state >> 56) as u8;
            if code & 0x7F == 0x7F { code - 1 } else { code }
        })
        .collect()
}

/// Returns scales like those of published files, a few parts in ten thousand.
fn ordinary_scales(count: usize) -> Vec<u32> {
    (0..count)
        .map(|index| (1.5e-4_f32 + index as f32 * 1.0e-6).to_bits())
        .collect()
}

/// Builds a geometry from extents that must be valid.
fn geometry(shape: [usize; 2], block: [usize; 2]) -> Fp8Geometry {
    let grid = [shape[0].div_ceil(block[0]), shape[1].div_ceil(block[1])];
    fp8_geometry(
        &shape.map(|extent| extent as u64),
        &grid.map(|extent| extent as u64),
        Some(block.map(|extent| extent as u64)),
    )
    .expect("valid shapes")
}

// Values.

/// Every code has the value that PyTorch gives `float8_e4m3fn`; the two NaN codes give NaN.
#[test]
fn every_code_has_the_value_of_pytorch() {
    let values = patterns(&goldens()["codes"]);
    assert_eq!(values.len(), CODES);
    for (code, &expected) in (0..=u8::MAX).zip(&values) {
        let bits = product_bits(code, 1.0_f32.to_bits());
        if f32::from_bits(expected).is_nan() {
            assert_eq!(code & 0x7F, 0x7F);
            assert_eq!(bits & !SIGN_BIT, QUIET_NAN);
        } else {
            assert_eq!(bits, expected, "code {code:#04x}");
            assert_eq!(code_value(code).to_bits(), expected, "code {code:#04x}");
        }
        assert_eq!(bits >> 31, u32::from(code >> 7), "sign of code {code:#04x}");
    }
}

/// Products equal `f32` multiplication for all codes and scales in every binade.
///
/// The fractions include the smallest and largest of a binade and those around the points
/// where a product of four and 24 bits becomes an exact tie.
#[test]
fn products_equal_f32_multiplication_for_every_code_and_binade() {
    let fractions = [
        0, 1, 2, 3, 0x12_4924, 0x2A_AAAA, 0x3F_FFFF, 0x40_0000, 0x7F_FFFE, 0x7F_FFFF,
    ];
    for field in 0..255_u32 {
        for fraction in fractions {
            let scale = field * BINADE + fraction;
            for code in (0..=u8::MAX).filter(|code| code & 0x7F != 0x7F) {
                let expected = code_value(code) * f32::from_bits(scale);
                assert_eq!(
                    product_bits(code, scale),
                    expected.to_bits(),
                    "code {code:#04x}, scale {scale:#010x}"
                );
            }
        }
    }
}

/// `LARGEST_SCALE` is the last scale with which 448, the largest code, stays finite.
#[test]
fn the_largest_usable_scale_is_the_last_one_with_finite_products() {
    let largest = f32::from_bits(LARGEST_SCALE);
    let next = f32::from_bits(LARGEST_SCALE + 1);
    assert!((448.0 * largest).is_finite());
    assert!((448.0 * next).is_infinite());
    assert_eq!(
        product_bits(0x7E, LARGEST_SCALE),
        (448.0 * largest).to_bits()
    );
    assert_eq!(product_bits(0x7E, LARGEST_SCALE + 1), INFINITY);
    assert_eq!(product_bits(0xFE, LARGEST_SCALE + 1), SIGN_BIT + INFINITY);
    assert_eq!(scale_fault(LARGEST_SCALE), None);
    assert_eq!(scale_fault(LARGEST_SCALE + 1), Some(ScaleFault::TooLarge));
}

/// Each kind of unusable scale has its own fault, and zero and subnormal scales are usable.
#[test]
fn scale_faults_name_the_broken_rule() {
    let cases = [
        (f32::NAN, Some(ScaleFault::NotANumber)),
        (-f32::NAN, Some(ScaleFault::NotANumber)),
        (f32::from_bits(INFINITY + 1), Some(ScaleFault::NotANumber)),
        (-1.0, Some(ScaleFault::Negative)),
        (-0.0, Some(ScaleFault::Negative)),
        (f32::NEG_INFINITY, Some(ScaleFault::Negative)),
        (f32::INFINITY, Some(ScaleFault::Infinite)),
        (f32::MAX, Some(ScaleFault::TooLarge)),
        (1.0e36, Some(ScaleFault::TooLarge)),
        (0.0, None),
        (f32::from_bits(1), None),
        (1.0e-4, None),
        (7.5e35, None),
    ];
    for (scale, expected) in cases {
        assert_eq!(scale_fault(scale.to_bits()), expected, "scale {scale}");
    }
    let texts = [
        (ScaleFault::NotANumber, "is NaN"),
        (ScaleFault::Negative, "has a minus sign"),
        (ScaleFault::Infinite, "is infinite"),
        (
            ScaleFault::TooLarge,
            "is too large: its product with the largest code, 448, exceeds F32",
        ),
    ];
    for (fault, text) in texts {
        assert_eq!(fault.to_string(), text);
    }
}

/// The first unusable scale is reported, not a later one.
#[test]
fn the_first_unusable_scale_is_found() {
    let one = 1.0_f32.to_bits();
    assert_eq!(first_scale_fault(&[]), None);
    assert_eq!(first_scale_fault(&[one, 0, one]), None);
    assert_eq!(
        first_scale_fault(&[one, INFINITY, SIGN_BIT]),
        Some((1, ScaleFault::Infinite))
    );
    assert_eq!(
        first_scale_fault(&[one, one, QUIET_NAN]),
        Some((2, ScaleFault::NotANumber))
    );
}

/// An `F8_E8M0` scale is `2^(code - 127)`, and code 255 is a NaN that no decoder accepts.
#[test]
fn e8m0_scales_are_powers_of_two() {
    for code in 0..255_u8 {
        let expected = 2.0_f64.powi(i32::from(code) - 127) as f32;
        assert_eq!(e8m0_scale(code), expected.to_bits(), "code {code}");
    }
    assert!(f32::from_bits(e8m0_scale(255)).is_nan());
    assert_eq!(scale_fault(e8m0_scale(255)), Some(ScaleFault::NotANumber));
}

/// The first NaN code is found, and all other codes are numbers.
#[test]
fn the_first_nan_code_is_found() {
    let numbers: Vec<u8> = (0..=u8::MAX).filter(|code| code & 0x7F != 0x7F).collect();
    assert_eq!(first_nan(&numbers), None);
    assert_eq!(first_nan(&[]), None);
    assert_eq!(first_nan(&[0, 0x7F, 0xFF]), Some(1));
    assert_eq!(first_nan(&[0x7E, 0xFE, 0xFF, 0x7F]), Some(2));
}

// Shapes.

/// Grids match with whole blocks, cut blocks, and blocks larger than the matrix.
#[test]
fn geometry_accepts_the_grid_of_every_block_size() {
    let whole = fp8_geometry(&[256, 384], &[2, 3], Some([128, 128])).unwrap();
    assert_eq!((whole.block_rows, whole.block_columns), (128, 128));
    assert_eq!((whole.values(), whole.scale_count()), (256 * 384, 6));

    let cut = fp8_geometry(&[257, 100], &[3, 1], Some([128, 128])).unwrap();
    assert_eq!((cut.grid_rows, cut.grid_columns), (3, 1));
    // A block that is larger than an axis is limited to it.
    assert_eq!((cut.block_rows, cut.block_columns), (128, 100));

    let huge = fp8_geometry(&[3, 5], &[1, 1], Some([u64::MAX, u64::MAX])).unwrap();
    assert_eq!((huge.block_rows, huge.block_columns), (3, 5));
}

/// Without a block size exactly one scale is accepted, in each of its stored shapes.
#[test]
fn geometry_without_blocks_needs_one_scale() {
    for scales in [&[][..], &[1], &[1, 1]] {
        let geometry = fp8_geometry(&[3, 5], scales, None).unwrap();
        assert_eq!((geometry.block_rows, geometry.block_columns), (3, 5));
        assert_eq!(geometry.scale_count(), 1);
    }
    for scales in [&[2][..], &[1, 2], &[2, 1], &[1, 1, 1], &[0]] {
        assert_eq!(
            fp8_geometry(&[3, 5], scales, None),
            Err(Fp8ShapeError::Grid),
            "{scales:?}"
        );
    }
}

/// Every broken shape is refused, and the first broken rule is named.
#[test]
fn geometry_names_the_first_broken_rule() {
    let block = Some([2, 2]);
    let cases: [(&[u64], &[u64], _, _); 11] = [
        (&[4], &[2], block, Fp8ShapeError::Rank),
        (&[2, 4, 4], &[2, 2, 2], block, Fp8ShapeError::Rank),
        (&[], &[], None, Fp8ShapeError::Rank),
        (&[0, 4], &[0, 2], block, Fp8ShapeError::Empty),
        (&[4, 0], &[2, 0], Some([0, 0]), Fp8ShapeError::Empty),
        (&[4, 4], &[2, 2], Some([0, 2]), Fp8ShapeError::Block),
        (&[4, 4], &[2, 2], Some([2, 0]), Fp8ShapeError::Block),
        (&[u64::MAX, 2], &[1, 1], block, Fp8ShapeError::Overflow),
        (&[4, 6], &[3, 2], block, Fp8ShapeError::Grid),
        (&[4, 6], &[2, 3, 1], block, Fp8ShapeError::Grid),
        (&[5, 6], &[2, 3], block, Fp8ShapeError::Grid),
    ];
    for (matrix, scales, block, expected) in cases {
        assert_eq!(
            fp8_geometry(matrix, scales, block),
            Err(expected),
            "{matrix:?} {scales:?} {block:?}"
        );
    }
    let texts = [
        (Fp8ShapeError::Rank, "FP8 codes must form a matrix"),
        (Fp8ShapeError::Empty, "the matrix has an empty axis"),
        (
            Fp8ShapeError::Block,
            "a block needs at least one row and one column",
        ),
        (
            Fp8ShapeError::Overflow,
            "the matrix has more weights than this host can address",
        ),
        (
            Fp8ShapeError::Grid,
            "the scales must have one entry for every block",
        ),
    ];
    for (error, text) in texts {
        assert_eq!(error.to_string(), text);
    }
}

// Whole matrices.

/// Decoding equals Transformers and DeepSeek's converter bit for bit in every recorded dtype.
#[test]
fn matrices_decode_like_the_references() {
    let goldens = goldens();
    let mut compared = 0;
    for matrix in goldens["matrices"].as_array().expect("array") {
        let name = matrix["name"].as_str().expect("name");
        let extents =
            |key: &str| -> Vec<u64> { patterns(&matrix[key]).into_iter().map(u64::from).collect() };
        let block = matrix["block"]
            .as_array()
            .map(|_| <[u64; 2]>::try_from(extents("block")).expect("two extents"));
        let geometry = fp8_geometry(&extents("shape"), &extents("scales_shape"), block)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let codes: Vec<u8> = patterns(&matrix["codes"])
            .into_iter()
            .map(|code| u8::try_from(code).expect("one byte"))
            .collect();
        // The loader widens BF16 and F16 scales the same way; both conversions are exact.
        let scales: Vec<u32> = patterns(&matrix["scales"])
            .into_iter()
            .map(|bits| match matrix["scales_dtype"].as_str() {
                Some("bfloat16") => bf16::from_bits(bits as u16).to_f32().to_bits(),
                Some("float16") => f16::from_bits(bits as u16).to_f32().to_bits(),
                _ => bits,
            })
            .collect();
        for (dtype, expected) in matrix["decoded"].as_object().expect("object") {
            let decoded = match dtype.as_str() {
                "float32" => decode_to_f32(&codes, &scales, geometry).unwrap(),
                "bfloat16" => decode_to_half(&codes, &scales, geometry, to_bf16),
                _ => decode_to_half(&codes, &scales, geometry, to_f16),
            };
            assert_eq!(decoded, patterns(expected), "{name} in {dtype}");
            compared += 1;
        }
    }
    // Four matrices with F32 scales in three dtypes, one with BF16, and one with F16 scales.
    assert_eq!(compared, 14);
}

/// A matrix that several threads decode equals the naive decoding, cut blocks included.
#[test]
fn large_matrices_decode_on_several_threads() {
    let (shape, block) = ([1027, 1033], [128, 100]);
    let codes = number_codes(shape[0] * shape[1], 7);
    assert!(codes.len() >= PARALLEL_MIN_VALUES);
    let geometry = geometry(shape, block);
    let scales = ordinary_scales(geometry.scale_count());
    let decoded = decode_to_f32(&codes, &scales, geometry).unwrap();
    assert_eq!(decoded, naive_decoding(&codes, &scales, shape, block));

    // The same codes with a single scale still use every thread.
    let whole = fp8_geometry(&shape.map(|extent| extent as u64), &[], None).unwrap();
    let decoded = decode_to_f32(&codes, &scales[..1], whole).unwrap();
    assert_eq!(decoded, naive_decoding(&codes, &scales[..1], shape, shape));
}

/// The first NaN code of the whole matrix is reported, whichever thread finds one first.
#[test]
fn the_first_nan_of_a_large_matrix_is_reported() {
    let shape = [1024, 1025];
    let geometry = geometry(shape, [128, 128]);
    let scales = ordinary_scales(geometry.scale_count());
    let mut codes = number_codes(shape[0] * shape[1], 11);
    for place in [[1023, 1024], [700, 3], [700, 2], [512, 1000]] {
        codes[place[0] * shape[1] + place[1]] = if place[0] == 700 { 0x7F } else { 0xFF };
        assert_eq!(
            decode_to_f32(&codes, &scales, geometry),
            Err(Fp8Fault::Code {
                row: place[0],
                column: place[1]
            })
        );
    }
    // Now every thread finds NaN codes in several of its chunks.
    for row in codes.chunks_exact_mut(shape[1]).skip(300) {
        row[7] = 0x7F;
    }
    assert_eq!(
        decode_to_f32(&codes, &scales, geometry),
        Err(Fp8Fault::Code {
            row: 300,
            column: 7
        })
    );
}

/// Unusable scales are reported before NaN codes, with their place in the grid.
#[test]
fn faults_name_the_place_and_scales_come_first() {
    let geometry = geometry([4, 6], [2, 2]);
    let mut scales = ordinary_scales(6);
    scales[4] = (-2.0_f32).to_bits();
    let mut codes = vec![0x38; 24];
    codes[8] = 0x7F;
    let fault = decode_to_f32(&codes, &scales, geometry).unwrap_err();
    assert_eq!(
        fault,
        Fp8Fault::Scale {
            row: 1,
            column: 1,
            fault: ScaleFault::Negative
        }
    );
    assert_eq!(
        fault.to_string(),
        "the scale of block [1, 1] has a minus sign"
    );
    scales[4] = 0;
    let fault = decode_to_f32(&codes, &scales, geometry).unwrap_err();
    assert_eq!(fault, Fp8Fault::Code { row: 1, column: 2 });
    assert_eq!(fault.to_string(), "the FP8 code at [1, 2] is NaN");
}

/// Payloads or outputs of another length are refused before anything is written.
#[test]
fn payloads_of_other_lengths_are_refused() {
    let geometry = geometry([4, 6], [2, 2]);
    let (codes, scales) = (vec![0x38; 24], ordinary_scales(6));
    let mut output = [[7_u8; 4]; 24];
    let mut run = |codes: &[u8], scales: &[u32], length: usize| {
        decode(codes, scales, geometry, to_f32, &mut output[..length])
    };
    assert_eq!(run(&codes[1..], &scales, 24), Err(Fp8Fault::Length));
    assert_eq!(run(&codes, &scales[1..], 24), Err(Fp8Fault::Length));
    assert_eq!(run(&codes, &scales, 23), Err(Fp8Fault::Length));
    assert_eq!(output, [[7_u8; 4]; 24]);
    assert_eq!(
        Fp8Fault::Length.to_string(),
        "the FP8 payloads do not have their shapes' lengths"
    );
}

// Threads.

/// Small matrices stay on one thread; large ones use every thread or every row.
#[test]
fn partitions_use_the_threads_that_large_matrices_can_feed() {
    let small = decode_partition(geometry([1023, 1024], [128, 128]), 14);
    assert_eq!((small.threads, small.chunk_rows), (1, 1023));
    assert_eq!(small.chunk_values, 1023 * 1024);

    // 18,432 rows on 14 threads: 1,317 rows per thread, in eight chunks of 165.
    let large = decode_partition(geometry([18_432, 7_168], [128, 128]), 14);
    assert_eq!((large.threads, large.chunk_rows), (14, 165));
    assert_eq!(large.chunk_values, 165 * 7_168);

    let alone = decode_partition(geometry([18_432, 7_168], [128, 128]), 1);
    assert_eq!((alone.threads, alone.chunk_rows), (1, 18_432));

    let flat = decode_partition(geometry([3, PARALLEL_MIN_VALUES], [128, 128]), 14);
    assert_eq!((flat.threads, flat.chunk_rows), (3, 1));
}

proptest! {
    /// Products equal `f32` multiplication for arbitrary finite scales.
    #[test]
    fn products_equal_f32_multiplication(code in 0..=u8::MAX, scale in 0..INFINITY) {
        prop_assume!(code & 0x7F != 0x7F);
        let expected = code_value(code) * f32::from_bits(scale);
        prop_assert_eq!(product_bits(code, scale), expected.to_bits());
    }

    /// Arbitrary matrices decode like the naive decoder in every target dtype.
    #[test]
    fn matrices_decode_like_the_naive_decoder(
        shape in [1..40_usize, 1..40_usize],
        block in [1..50_usize, 1..50_usize],
        seed in any::<u64>(),
        exponents in prop::collection::vec(0..INFINITY / BINADE - 9, 1..8),
    ) {
        let geometry = geometry(shape, block);
        let codes = number_codes(shape[0] * shape[1], seed);
        let scales: Vec<u32> = (0..geometry.scale_count())
            .map(|index| exponents[index % exponents.len()] * BINADE + index as u32 * 12_345)
            .collect();
        let expected = naive_decoding(&codes, &scales, shape, block);
        prop_assert_eq!(decode_to_f32(&codes, &scales, geometry).unwrap(), expected.clone());
        for encode in [to_bf16, to_f16] {
            let halves: Vec<u32> = expected
                .iter()
                .map(|&bits| u32::from(u16::from_ne_bytes(encode(bits))))
                .collect();
            prop_assert_eq!(decode_to_half(&codes, &scales, geometry, encode), halves);
        }
    }

    /// Chunks of any height, each decoded from its own first row, form the matrix.
    ///
    /// This is what the threads do with a large matrix. A chunk may start and end inside a
    /// block, and it reports the first NaN code of its own rows.
    #[test]
    fn chunks_of_any_height_form_the_matrix(
        shape in [1..24_usize, 1..24_usize],
        block in [1..30_usize, 1..30_usize],
        chunk_rows in 1..30_usize,
        seed in any::<u64>(),
        fault in prop::option::of(any::<prop::sample::Index>()),
    ) {
        let geometry = geometry(shape, block);
        let mut codes = number_codes(shape[0] * shape[1], seed);
        let scales = ordinary_scales(geometry.scale_count());
        let expected = naive_decoding(&codes, &scales, shape, block);
        let fault = fault.map(|index| index.index(codes.len()));
        if let Some(index) = fault {
            codes[index] = 0xFF;
        }
        let mut output = vec![[0_u8; 4]; codes.len()];
        for (chunk, part) in output.chunks_mut(chunk_rows * shape[1]).enumerate() {
            let first_row = chunk * chunk_rows;
            let rows = first_row * shape[1]..first_row * shape[1] + part.len();
            let found = decode_rows(&codes, &scales, geometry, first_row, to_f32, part);
            prop_assert_eq!(found, fault.filter(|index| rows.contains(index)));
            if found.is_none() {
                let decoded: Vec<u32> = part.iter().copied().map(u32::from_ne_bytes).collect();
                prop_assert_eq!(&decoded, &expected[rows]);
            }
        }
    }

    /// Every partition gives each thread work and covers the rows with its chunks.
    #[test]
    fn partitions_cover_every_row(
        rows in 1..5_000_usize,
        columns in 1..5_000_usize,
        available in 1..300_usize,
    ) {
        let partition = decode_partition(geometry([rows, columns], [128, 128]), available);
        prop_assert!(partition.threads <= available);
        prop_assert_eq!(partition.chunk_values, partition.chunk_rows * columns);
        let chunks = rows.div_ceil(partition.chunk_rows);
        prop_assert!(partition.threads <= chunks);
        prop_assert!(chunks <= partition.threads * CHUNKS_PER_THREAD);
    }
}

/// Decoding speed of a matrix the size of DeepSeek-V3's largest.
///
/// Run with `cargo test --release --lib fp8_decoding_speed -- --ignored --nocapture`.
#[test]
#[ignore = "release-mode timing benchmark"]
fn fp8_decoding_speed() {
    let shape = [18_432, 7_168];
    let geometry = geometry(shape, [128, 128]);
    let codes = number_codes(shape[0] * shape[1], 3);
    let scales = ordinary_scales(geometry.scale_count());
    let mut seconds: Vec<f64> = (0..7)
        .map(|_| {
            let start = std::time::Instant::now();
            let mut output = vec![[0_u8; 2]; codes.len()];
            decode(&codes, &scales, geometry, to_bf16, &mut output).unwrap();
            std::hint::black_box(&output);
            start.elapsed().as_secs_f64()
        })
        .collect();
    seconds.sort_by(f64::total_cmp);
    println!(
        "FP8 to BF16, {} x {}: {:.1} GB of codes per second (median of 7), {:.1} at best",
        shape[0],
        shape[1],
        codes.len() as f64 / seconds[3] / 1e9,
        codes.len() as f64 / seconds[0] / 1e9,
    );
}
