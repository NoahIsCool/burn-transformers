//! Correctly rounded narrowing of IEEE binary64 values to 16-bit floats.
//!
//! A finite, nonzero binary64 value with sign `s`, biased exponent `e` in
//! `1..=2046`, and fraction `f` is exactly `(-1)^s * m * 2^(e - 1075)` with
//! integer significand `m = 2^52 + f`. A 16-bit target format with `E` exponent
//! and `M` fraction bits stores a normal value `(2^M + t) * 2^(x - b - M)` for
//! biased exponent `x` in `1..2^E - 1` and bias `b = 2^(E - 1) - 1`; exponent
//! field zero holds subnormals `t * 2^(1 - b - M)`.
//!
//! Narrowing therefore keeps the top `M + 1` significand bits of a normal result
//! (shift `52 - M`) or fewer bits for a subnormal one (shift `52 - M + 1 - x`),
//! then applies IEEE 754 round-to-nearest, ties-to-even **once** to the exact
//! remainder: increment the kept quotient when the remainder exceeds half an
//! output unit, or equals it while the quotient is odd. Writing a normal result
//! as `((x - 1) << M) + quotient` lets a rounding carry propagate naturally into
//! the exponent field, including the carry from the largest finite value to
//! infinity and from the largest subnormal to the smallest normal.
//!
//! Binary64 subnormals (`e = 0`) lie below `2^-1022`, which is far less than half
//! of the smallest BF16 or F16 subnormal, so they round to a signed zero. NaNs stay
//! NaN: the result is quiet and keeps the top `M - 1` payload bits, matching
//! hardware conversion and the `half` crate's NaN propagation.
//!
//! This module is deliberately free of crate and Burn dependencies. Unlike the
//! `half` crate's `from_f64`, which discards the low 32 binary64 fraction bits
//! (or double-rounds through `f32` on some targets), every discarded bit
//! participates in the sticky remainder here.
//!
//! # Verified properties
//!
//! Verus proves the whole conversion in place (harness `verus/checkpoint.rs`).
//! The proof measures magnitudes in units of `2^-1074`, the smallest binary64
//! subnormal, so every binary64 value and every 16-bit value is an integer
//! (`f64_units` and `pattern_units`):
//!
//! - [`round_f64_bits`] keeps the sign, maps infinity to infinity, maps a NaN to
//!   the quiet NaN with the same top payload bits, and maps every finite value to
//!   the 16-bit pattern whose value is nearest, an exact tie going to the even
//!   pattern (`correctly_rounded`). The pattern of infinity stands for the next
//!   power of two after the largest finite value, which is the overflow rule of
//!   IEEE 754;
//! - this determines the result: `lemma_nearest_pattern_is_unique` proves that
//!   at most one pattern qualifies, `lemma_nearest_pattern_is_closest` that no
//!   other pattern is closer, and `lemma_representable_magnitude_is_exact` that a
//!   value the format can represent is returned unchanged;
//! - [`round_shifted`], its rounding step, returns the integer nearest to
//!   `significand / 2^shift` with ties to even, without overflow.
//!
//! The same definitions and lemmas also cover IEEE 754 binary32 (`binary32`), which has the
//! exponent range of BF16 and more fraction bits. The FP8 decoder (`checkpoint/fp8.rs`) uses
//! them, and [`round_shifted`], to round an exact product to F32.
//!
//! The tests additionally compare the function with the host's floating-point
//! conversions, which is what links the integer model above to real `f64` values.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: `2^exponent`.
pub open spec fn power_of_two(exponent: nat) -> nat {
    vstd::arithmetic::power2::pow2(exponent)
}

/// Specification: one of the two 16-bit formats that [`round_f64_bits`] narrows to.
///
/// The fields of [`FloatFormat`] are private, so [`BINARY16`] and
/// [`BFLOAT16`], which both satisfy this, are the only formats a caller can pass.
pub(crate) closed spec fn half_width_format(format: FloatFormat) -> bool {
    ||| format.exponent_bits == 5 && format.fraction_bits == 10
    ||| format.exponent_bits == 8 && format.fraction_bits == 7
}

/// Specification: a format whose values and nearest patterns this module describes.
///
/// These are the two 16-bit formats and binary32.
pub(crate) closed spec fn known_format(format: FloatFormat) -> bool {
    ||| half_width_format(format)
    ||| format.exponent_bits == 8 && format.fraction_bits == 23
}

/// Specification: IEEE 754 binary32, with eight exponent bits, 23 fraction bits, and bias 127.
///
/// Only proofs name it: `checkpoint/fp8.rs` states with it what the nearest F32 value of an
/// exact product is.
pub(crate) closed spec fn binary32() -> FloatFormat {
    FloatFormat { exponent_bits: 8, fraction_bits: 23 }
}

/// Specification: `2^M`, the number of patterns that share one exponent field.
pub(crate) closed spec fn binade(format: FloatFormat) -> nat {
    power_of_two(format.fraction_bits as nat)
}

/// Specification: the exponent field `2^E - 1` of infinity and NaN.
pub(crate) closed spec fn largest_exponent_field(format: FloatFormat) -> nat {
    (power_of_two(format.exponent_bits as nat) - 1) as nat
}

/// Specification: the magnitude pattern of infinity, `(2^E - 1) * 2^M`.
pub(crate) closed spec fn infinity_pattern(format: FloatFormat) -> nat {
    ((power_of_two(format.exponent_bits as nat) - 1) * binade(format)) as nat
}

/// Specification: the exponent bias `b = 2^(E - 1) - 1`.
pub(crate) closed spec fn exponent_bias(format: FloatFormat) -> int {
    power_of_two((format.exponent_bits - 1) as nat) - 1
}

/// Specification: the format's smallest subnormal `2^(1 - b - M)` in units of `2^-1074`.
pub(crate) closed spec fn subnormal_unit(format: FloatFormat) -> nat {
    power_of_two((1075 - exponent_bias(format) - format.fraction_bits) as nat)
}

/// Specification: the magnitude a pattern without its sign stores, in units of `2^-1074`.
///
/// With exponent field `x = pattern / 2^M` and fraction `t = pattern % 2^M` this is
/// `t` subnormal units for `x = 0` and `(2^M + t) * 2^(x - 1)` of them otherwise.
/// The pattern of infinity thereby stands for the power of two after the largest
/// finite value, the value IEEE 754 compares with to decide an overflow.
pub(crate) closed spec fn pattern_units(pattern: nat, format: FloatFormat) -> nat {
    let exponent = pattern / binade(format);
    let fraction = pattern % binade(format);
    if exponent == 0 {
        fraction * subnormal_unit(format)
    } else {
        (binade(format) + fraction) * power_of_two((exponent - 1) as nat) * subnormal_unit(format)
    }
}

/// Specification: the biased exponent field of a binary64 pattern.
pub(crate) open spec fn f64_exponent(bits: u64) -> nat {
    (bits as nat / 0x10_0000_0000_0000) % 0x800
}

/// Specification: the fraction field of a binary64 pattern.
pub(crate) open spec fn f64_fraction(bits: u64) -> nat {
    bits as nat % 0x10_0000_0000_0000
}

/// Specification: the magnitude of a finite binary64 value in units of `2^-1074`.
///
/// Field `e = 0` holds the subnormals `f * 2^-1074`; every other field below
/// 2047 holds `(2^52 + f) * 2^(e - 1075)`.
pub(crate) open spec fn f64_units(bits: u64) -> nat {
    if f64_exponent(bits) == 0 {
        f64_fraction(bits)
    } else {
        (0x10_0000_0000_0000 + f64_fraction(bits))
            * power_of_two((f64_exponent(bits) - 1) as nat)
    }
}

/// Specification: `pattern` is `units` rounded to nearest with ties to even.
///
/// Twice the magnitude lies between the sums `value(pattern - 1) + value(pattern)`
/// and `value(pattern) + value(pattern + 1)`, that is, between the midpoints to
/// both neighbours, and reaches a midpoint only when `pattern` is even. Infinity
/// has no upper neighbour and zero no lower one.
pub(crate) open spec fn nearest_even_pattern(
    units: nat,
    pattern: nat,
    format: FloatFormat,
) -> bool {
    &&& pattern <= infinity_pattern(format)
    &&& pattern > 0 ==> {
        let twice_midpoint =
            pattern_units((pattern - 1) as nat, format) + pattern_units(pattern, format);
        2 * units > twice_midpoint || (2 * units == twice_midpoint && pattern % 2 == 0)
    }
    &&& pattern < infinity_pattern(format) ==> {
        let twice_midpoint = pattern_units(pattern, format) + pattern_units(pattern + 1, format);
        2 * units < twice_midpoint || (2 * units == twice_midpoint && pattern % 2 == 0)
    }
}

/// Specification: the magnitude pattern of a quiet NaN with the top `M` bits of `fraction`.
///
/// The quiet bit `2^(M - 1)` is set if it is not already, so the pattern is always
/// above infinity's and the result is a NaN whatever the payload was.
pub(crate) closed spec fn quiet_nan_pattern(fraction: nat, format: FloatFormat) -> nat {
    let quiet = power_of_two((format.fraction_bits - 1) as nat);
    let payload = fraction / power_of_two((52 - format.fraction_bits) as nat);
    infinity_pattern(format) + if payload >= quiet { payload } else { payload + quiet }
}

/// Specification: the complete meaning of a narrowed magnitude pattern.
pub(crate) open spec fn correctly_rounded(
    bits: u64,
    pattern: nat,
    format: FloatFormat,
) -> bool {
    if f64_exponent(bits) < 0x7ff {
        nearest_even_pattern(f64_units(bits), pattern, format)
    } else if f64_fraction(bits) == 0 {
        pattern == infinity_pattern(format)
    } else {
        pattern == quiet_nan_pattern(f64_fraction(bits), format)
    }
}

/// Specification: the round-to-nearest, ties-to-even quotient of `value / 2^shift`.
pub open spec fn nearest_even_quotient(value: nat, shift: nat) -> nat {
    let unit = power_of_two(shift);
    let half = power_of_two((shift - 1) as nat);
    let quotient = value / unit;
    let remainder = value % unit;
    if remainder > half || (remainder == half && quotient % 2 == 1) {
        quotient + 1
    } else {
        quotient
    }
}

} // verus!

/// Bit layout of a binary floating-point storage format.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FloatFormat {
    /// Exponent-field width `E`; the field value `2^E - 1` encodes infinity and NaN.
    exponent_bits: u32,
    /// Stored fraction width `M`, excluding the implicit leading significand bit.
    fraction_bits: u32,
}

/// IEEE 754 binary16: five exponent bits, ten fraction bits, bias 15.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(ensures half_width_format(BINARY16)))]
pub(crate) const BINARY16: FloatFormat = FloatFormat {
    exponent_bits: 5,
    fraction_bits: 10,
};

/// Brain floating point: eight exponent bits, seven fraction bits, bias 127.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(ensures half_width_format(BFLOAT16)))]
pub(crate) const BFLOAT16: FloatFormat = FloatFormat {
    exponent_bits: 8,
    fraction_bits: 7,
};

/// Number of stored fraction bits in IEEE binary64.
#[cfg_attr(verus_keep_ghost, verus_verify)]
const F64_FRACTION_BITS: u32 = 52;
/// Exponent bias of IEEE binary64.
#[cfg_attr(verus_keep_ghost, verus_verify)]
const F64_EXPONENT_BIAS: i32 = 1023;
/// Biased binary64 exponent field reserved for infinity and NaN.
#[cfg_attr(verus_keep_ghost, verus_verify)]
const F64_SPECIAL_EXPONENT: u64 = 0x7ff;

/// Rounds one binary64 bit pattern to a 16-bit format with ties to even.
///
/// The result is a raw bit pattern in `format`; for example
/// `round_f64_bits(0x3FF0_1000_0010_0000, BFLOAT16)`, the binary64 value
/// `1 + 2^-8 + 2^-40`, lies just above a BF16 midpoint and returns `0x3F81`.
///
/// Verified: the sign bit is kept and the remaining bits are `correctly_rounded`,
/// that is, the unique nearest pattern (ties to even, overflow to infinity) of a
/// finite value, infinity for infinity, and the quiet NaN with the same top
/// payload bits for a NaN. No intermediate shift or sum overflows.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires
        half_width_format(format),
    ensures
        result as nat / 0x8000 == bits as nat / 0x8000_0000_0000_0000,
        correctly_rounded(bits, result as nat % 0x8000, format),
))]
pub(crate) fn round_f64_bits(bits: u64, format: FloatFormat) -> u16 {
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_half_width_constants(format);
        lemma_f64_fields(bits);
        lemma_format_shifts();
    }
    let fraction_bits = format.fraction_bits;
    let sign = ((bits >> 63) as u16) << 15;
    let biased_exponent = (bits >> F64_FRACTION_BITS) & F64_SPECIAL_EXPONENT;
    let fraction = bits & ((1_u64 << F64_FRACTION_BITS) - 1);
    let special_exponent = (1_u32 << format.exponent_bits) - 1;
    let infinity = (special_exponent << fraction_bits) as u16;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(infinity as nat == infinity_pattern(format));
        lemma_sign_and_magnitude(sign, 0);
        lemma_sign_and_magnitude(sign, infinity);
    }

    if biased_exponent == F64_SPECIAL_EXPONENT {
        if fraction == 0 {
            return sign | infinity;
        }
        // Quiet the NaN and keep its most significant payload bits.
        let quiet_bit = 1_u16 << (fraction_bits - 1);
        let payload = (fraction >> (F64_FRACTION_BITS - fraction_bits)) as u16;
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_quiet_payload(sign, fraction, format);
        }
        return sign | infinity | quiet_bit | payload;
    }
    if biased_exponent == 0 {
        // Zero or a binary64 subnormal: below half of every target subnormal.
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_f64_subnormal_rounds_to_zero(fraction as nat, format);
        }
        return sign;
    }

    let target_bias = (1_i32 << (format.exponent_bits - 1)) - 1;
    let target_exponent = biased_exponent as i32 - F64_EXPONENT_BIAS + target_bias;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(target_exponent == target_field(biased_exponent as nat, format));
    }
    if target_exponent >= special_exponent as i32 {
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_overflowing_exponent(
                biased_exponent as nat, 0x10_0000_0000_0000 + fraction as nat, format);
        }
        return sign | infinity;
    }

    let significand = fraction | (1_u64 << F64_FRACTION_BITS);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(fraction < 0x10_0000_0000_0000 ==>
            fraction | 0x10_0000_0000_0000 == 0x10_0000_0000_0000 + fraction) by (bit_vector);
        assert(f64_units(bits)
            == significand as nat * power_of_two((biased_exponent - 1) as nat));
    }
    let normal_shift = F64_FRACTION_BITS - fraction_bits;
    let shift = if target_exponent >= 1 {
        normal_shift
    } else {
        // Each exponent step below the normal range discards one more bit.
        normal_shift + (1 - target_exponent) as u32
    };
    #[cfg(verus_keep_ghost)]
    proof! {
        if target_exponent >= 1 {
            lemma_normal_alignment(biased_exponent as nat, significand as nat, format);
        } else {
            lemma_subnormal_alignment(
                biased_exponent as nat, significand as nat, shift as nat, format);
        }
    }
    if shift > F64_FRACTION_BITS + 1 {
        // `significand < 2^53 <= 2^(shift - 1)`: strictly below half the
        // smallest subnormal, so the nearest value is a signed zero.
        return sign;
    }

    let rounded = round_shifted(significand, shift);
    let magnitude = if target_exponent >= 1 {
        // `rounded` includes the implicit bit, so a carry to `2^(M + 1)` moves
        // into the exponent field (and reaches exactly `infinity` at the top).
        (((target_exponent - 1) as u64) << fraction_bits) + rounded
    } else {
        rounded
    };
    #[cfg(verus_keep_ghost)]
    proof! {
        let base = if target_exponent >= 1 { (target_exponent - 1) as nat } else { 0nat };
        lemma_rounded_pattern_is_in_range(base, rounded as nat, format);
        lemma_quotient_gives_nearest_pattern(
            significand as nat,
            shift as nat,
            power_of_two((biased_exponent - 1) as nat),
            base,
            rounded as nat,
            format,
        );
        lemma_sign_and_magnitude(sign, magnitude as u16);
    }
    sign | magnitude as u16
}

/// Rounds `significand / 2^shift` to the nearest integer, ties to even.
///
/// The kept quotient is incremented when the discarded remainder exceeds half
/// an output unit `2^(shift - 1)`, or equals it while the quotient is odd.
///
/// Verified: the result is exactly `nearest_even_quotient`; it lies within
/// half a unit of the exact quotient (`|r · 2^shift - significand| <= 2^(shift
/// - 1)`), an exact tie rounds to an even result, and the result never exceeds
/// `2^(53 - shift)`, so the caller's exponent arithmetic cannot overflow.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(rounded =>
    requires
        1 <= shift <= 53,
        significand < 0x20_0000_0000_0000,
    ensures
        rounded as nat == nearest_even_quotient(significand as nat, shift as nat),
        significand as nat <= rounded as nat * power_of_two(shift as nat)
            + power_of_two((shift - 1) as nat),
        rounded as nat * power_of_two(shift as nat)
            <= significand as nat + power_of_two((shift - 1) as nat),
        rounded as nat * power_of_two(shift as nat) + power_of_two((shift - 1) as nat)
            == significand as nat
            || rounded as nat * power_of_two(shift as nat)
                == significand as nat + power_of_two((shift - 1) as nat)
            ==> rounded % 2 == 0,
        rounded as nat <= power_of_two((53 - shift) as nat),
))]
pub(crate) fn round_shifted(significand: u64, shift: u32) -> u64 {
    #[cfg(verus_keep_ghost)]
    proof! {
        vstd::bits::lemma_u64_shr_is_div(significand, shift as u64);
        vstd::bits::lemma_u64_pow2_no_overflow(shift as nat);
        vstd::bits::lemma_u64_pow2_no_overflow((shift - 1) as nat);
        vstd::bits::lemma_u64_shl_is_mul(1, shift as u64);
        vstd::bits::lemma_u64_shl_is_mul(1, (shift - 1) as u64);
        vstd::bits::lemma_u64_low_bits_mask_is_mod(significand, shift as nat);
        vstd::bits::lemma_low_bits_mask_values();
    }
    let quotient = significand >> shift;
    let remainder = significand & ((1_u64 << shift) - 1);
    let halfway = 1_u64 << (shift - 1);
    #[cfg(verus_keep_ghost)]
    proof! {
        let unit = power_of_two(shift as nat);
        let half = power_of_two((shift - 1) as nat);
        assert(quotient as nat == significand as nat / unit);
        assert(halfway as nat == half);
        assert((1_u64 << shift) as nat == unit);
        assert(((1_u64 << shift) - 1) as nat == vstd::bits::low_bits_mask(shift as nat));
        assert(remainder as nat == significand as nat % unit);
        assert(quotient & 1 == quotient % 2) by (bit_vector);
        lemma_round_shifted_bounds(significand as nat, shift as nat);
    }
    let round_up = remainder > halfway || (remainder == halfway && quotient & 1 == 1);
    quotient + if round_up { 1 } else { 0 }
}

#[cfg(verus_keep_ghost)]
verus! {

/// The nearest-even quotient is within half a unit, even on ties, and at most `2^(53 - shift)`.
proof fn lemma_round_shifted_bounds(value: nat, shift: nat)
    requires
        1 <= shift <= 53,
        value < 0x20_0000_0000_0000,
    ensures
        ({
            let unit = power_of_two(shift);
            let half = power_of_two((shift - 1) as nat);
            let rounded = nearest_even_quotient(value, shift);
            &&& unit == 2 * half
            &&& half >= 1
            &&& value / unit < 0x20_0000_0000_0000
            &&& value <= rounded * unit + half
            &&& rounded * unit <= value + half
            &&& (rounded * unit + half == value || rounded * unit == value + half)
                ==> rounded % 2 == 0
            &&& rounded <= power_of_two((53 - shift) as nat)
        }),
{
    let unit = power_of_two(shift);
    let half = power_of_two((shift - 1) as nat);
    vstd::arithmetic::power2::lemma_pow2_unfold(shift);
    vstd::arithmetic::power2::lemma_pow2_pos((shift - 1) as nat);
    vstd::arithmetic::power2::lemma_pow2_adds(shift, (53 - shift) as nat);
    vstd::arithmetic::power2::lemma2_to64();
    vstd::arithmetic::power2::lemma2_to64_rest();
    assert(unit == 2 * half);
    let quotient = value / unit;
    let remainder = value % unit;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(value as int, unit as int);
    assert(value == unit * quotient + remainder);
    assert(remainder < unit);
    let top = power_of_two((53 - shift) as nat);
    assert(unit * top == 0x20_0000_0000_0000);
    // value < unit * top, so quotient < top.
    assert(quotient < top) by (nonlinear_arith)
        requires
            value == unit * quotient + remainder,
            remainder >= 0,
            value < unit * top,
            unit >= 1,
    ;
    assert(quotient < 0x20_0000_0000_0000) by (nonlinear_arith)
        requires quotient < top, unit * top == 0x20_0000_0000_0000, unit >= 1;
    let rounded = nearest_even_quotient(value, shift);
    if remainder > half || (remainder == half && quotient % 2 == 1) {
        assert(rounded == quotient + 1);
        assert(rounded * unit == quotient * unit + unit) by (nonlinear_arith)
            requires rounded == quotient + 1;
        assert(quotient * unit == unit * quotient) by (nonlinear_arith);
    } else {
        assert(rounded == quotient);
        assert(quotient * unit == unit * quotient) by (nonlinear_arith);
    }
}

/// The derived constants of the two 16-bit formats as literals.
proof fn lemma_half_width_constants(format: FloatFormat)
    requires
        half_width_format(format),
    ensures
        format.fraction_bits == 10 ==> {
            &&& format.exponent_bits == 5
            &&& exponent_bias(format) == 15
            &&& binade(format) == 0x400
            &&& infinity_pattern(format) == 0x7c00
            &&& subnormal_unit(format) == power_of_two(1050)
        },
        format.fraction_bits != 10 ==> {
            &&& format.fraction_bits == 7
            &&& format.exponent_bits == 8
            &&& exponent_bias(format) == 127
            &&& binade(format) == 0x80
            &&& infinity_pattern(format) == 0x7f80
            &&& subnormal_unit(format) == power_of_two(941)
        },
        power_of_two(format.exponent_bits as nat)
            == if format.fraction_bits == 10 { 0x20nat } else { 0x100nat },
        subnormal_unit(format) >= 1,
{
    lemma_format_constants(format);
}

/// The derived constants of the three formats as literals.
proof fn lemma_format_constants(format: FloatFormat)
    requires
        known_format(format),
    ensures
        format.fraction_bits == 10 ==> {
            &&& format.exponent_bits == 5
            &&& exponent_bias(format) == 15
            &&& binade(format) == 0x400
            &&& infinity_pattern(format) == 0x7c00
            &&& subnormal_unit(format) == power_of_two(1050)
        },
        format.fraction_bits == 7 ==> {
            &&& format.exponent_bits == 8
            &&& exponent_bias(format) == 127
            &&& binade(format) == 0x80
            &&& infinity_pattern(format) == 0x7f80
            &&& subnormal_unit(format) == power_of_two(941)
        },
        format.fraction_bits == 23 ==> {
            &&& format.exponent_bits == 8
            &&& exponent_bias(format) == 127
            &&& binade(format) == 0x80_0000
            &&& infinity_pattern(format) == 0x7f80_0000
            &&& subnormal_unit(format) == power_of_two(925)
        },
        format.fraction_bits == 10 || format.fraction_bits == 7 || format.fraction_bits == 23,
        power_of_two(format.exponent_bits as nat)
            == if format.fraction_bits == 10 { 0x20nat } else { 0x100nat },
        subnormal_unit(format) >= 1,
{
    vstd::arithmetic::power2::lemma2_to64();
    vstd::arithmetic::power2::lemma_pow2_pos(1050);
    vstd::arithmetic::power2::lemma_pow2_pos(941);
    vstd::arithmetic::power2::lemma_pow2_pos(925);
    if format.fraction_bits == 7 {
        assert(power_of_two(8) == 0x100 && power_of_two(7) == 0x80);
        assert(binade(format) == 0x80 && exponent_bias(format) == 127);
        assert((0x100 - 1) * 0x80 == 0x7f80);
        assert(infinity_pattern(format) == 0x7f80);
    } else if format.fraction_bits == 23 {
        assert(power_of_two(8) == 0x100 && power_of_two(7) == 0x80);
        assert(power_of_two(23) == 0x80_0000);
        assert(binade(format) == 0x80_0000 && exponent_bias(format) == 127);
        assert((0x100 - 1) * 0x80_0000 == 0x7f80_0000);
        assert(infinity_pattern(format) == 0x7f80_0000);
    }
}

/// The derived constants of binary32 as literals.
pub(crate) proof fn lemma_binary32_constants()
    ensures
        known_format(binary32()),
        binade(binary32()) == 0x80_0000,
        infinity_pattern(binary32()) == 0x7f80_0000,
        largest_exponent_field(binary32()) == 0xff,
        subnormal_unit(binary32()) == power_of_two(925),
{
    lemma_format_constants(binary32());
}

/// The magnitude that a binary32 pattern stores, in terms of its two fields.
///
/// `2^925` units are `2^-149`, the smallest F32 subnormal.
pub(crate) proof fn lemma_binary32_magnitude(pattern: nat)
    ensures
        pattern < 0x80_0000 ==>
            pattern_units(pattern, binary32()) == pattern * power_of_two(925),
        pattern >= 0x80_0000 ==> pattern_units(pattern, binary32())
            == (0x80_0000 + pattern % 0x80_0000)
                * power_of_two((pattern / 0x80_0000 - 1) as nat) * power_of_two(925),
{
    lemma_binary32_constants();
    if pattern < 0x80_0000 {
        lemma_subnormal_pattern_units(pattern, binary32());
    }
}

/// The encoder's masks and shifts read exactly the fields of a binary64 pattern.
proof fn lemma_f64_fields(bits: u64)
    ensures
        (1_u64 << 52) == 0x10_0000_0000_0000_u64,
        (bits >> 63) == bits / 0x8000_0000_0000_0000,
        (((bits >> 63) as u16) << 15) as nat == 0x8000 * (bits as nat / 0x8000_0000_0000_0000),
        ((bits >> 52) & 0x7ff) as nat == f64_exponent(bits),
        (bits & 0xf_ffff_ffff_ffff) as nat == f64_fraction(bits),
{
    assert((1_u64 << 52) == 0x10_0000_0000_0000_u64) by (bit_vector);
    assert((bits >> 63) == bits / 0x8000_0000_0000_0000) by (bit_vector);
    assert((bits >> 63) <= 1) by (bit_vector);
    let sign = (bits >> 63) as u16;
    assert(sign <= 1 ==> sign << 15 == 0x8000_u16 * sign) by (bit_vector);
    assert(((bits >> 52) & 0x7ff) == (bits / 0x10_0000_0000_0000) % 0x800) by (bit_vector);
    assert((bits & 0xf_ffff_ffff_ffff) == bits % 0x10_0000_0000_0000) by (bit_vector);
}

/// The shifts by a format's field widths are the products they stand for.
proof fn lemma_format_shifts()
    ensures
        (1_u32 << 5) == 0x20_u32,
        (1_u32 << 8) == 0x100_u32,
        (0x1f_u32 << 10) == 0x7c00_u32,
        (0xff_u32 << 7) == 0x7f80_u32,
        (1_i32 << 4) == 0x10_i32,
        (1_i32 << 7) == 0x80_i32,
        forall|field: u64| #![trigger (field << 10_u32)]
            field < 0x800 ==> (field << 10_u32) == field * 0x400,
        forall|field: u64| #![trigger (field << 7_u32)]
            field < 0x800 ==> (field << 7_u32) == field * 0x80,
{
    assert((1_u32 << 5) == 0x20_u32) by (bit_vector);
    assert((1_u32 << 8) == 0x100_u32) by (bit_vector);
    assert((0x1f_u32 << 10) == 0x7c00_u32) by (bit_vector);
    assert((0xff_u32 << 7) == 0x7f80_u32) by (bit_vector);
    assert((1_i32 << 4) == 0x10_i32) by (bit_vector);
    assert((1_i32 << 7) == 0x80_i32) by (bit_vector);
    assert forall|field: u64| #![trigger (field << 10_u32)] field < 0x800
        implies (field << 10_u32) == field * 0x400 by {
        assert(field < 0x800 ==> (field << 10_u32) == field * 0x400) by (bit_vector);
    }
    assert forall|field: u64| #![trigger (field << 7_u32)] field < 0x800
        implies (field << 7_u32) == field * 0x80 by {
        assert(field < 0x800 ==> (field << 7_u32) == field * 0x80) by (bit_vector);
    }
}

/// Joining a sign bit and a magnitude below it keeps both.
proof fn lemma_sign_and_magnitude(sign: u16, magnitude: u16)
    requires
        sign == 0 || sign == 0x8000,
        magnitude < 0x8000,
    ensures
        (sign | magnitude) as nat / 0x8000 == sign as nat / 0x8000,
        (sign | magnitude) as nat % 0x8000 == magnitude as nat,
{
    assert(magnitude < 0x8000 ==> (0_u16 | magnitude) == magnitude) by (bit_vector);
    assert(magnitude < 0x8000 ==> (0x8000_u16 | magnitude) == 0x8000 + magnitude) by (bit_vector);
}

/// The assembled NaN is the quiet NaN with the top payload bits of the fraction.
proof fn lemma_quiet_payload(sign: u16, fraction: u64, format: FloatFormat)
    requires
        half_width_format(format),
        sign == 0 || sign == 0x8000,
        fraction < 0x10_0000_0000_0000,
    ensures
        ({
            let infinity = infinity_pattern(format) as u16;
            let quiet = 1_u16 << ((format.fraction_bits - 1) as u32);
            let payload = (fraction >> ((52 - format.fraction_bits) as u32)) as u16;
            let result = sign | infinity | quiet | payload;
            &&& result as nat / 0x8000 == sign as nat / 0x8000
            &&& result as nat % 0x8000 == quiet_nan_pattern(fraction as nat, format)
        }),
{
    lemma_half_width_constants(format);
    vstd::arithmetic::power2::lemma2_to64();
    vstd::arithmetic::power2::lemma2_to64_rest();
    if format.fraction_bits == 10 {
        assert(fraction < 0x10_0000_0000_0000 ==>
            (fraction >> 42) == fraction / 0x400_0000_0000 && (fraction >> 42) < 0x400)
            by (bit_vector);
        let payload = (fraction >> 42) as u16;
        assert((1_u16 << 9) == 0x200_u16) by (bit_vector);
        assert(payload < 0x400 && (sign == 0 || sign == 0x8000) ==>
            sign | 0x7c00 | 0x200 | payload
                == sign + 0x7c00 + if payload >= 0x200 { payload as int } else { payload + 0x200 })
            by (bit_vector);
    } else {
        assert(fraction < 0x10_0000_0000_0000 ==>
            (fraction >> 45) == fraction / 0x2000_0000_0000 && (fraction >> 45) < 0x80)
            by (bit_vector);
        let payload = (fraction >> 45) as u16;
        assert((1_u16 << 6) == 0x40_u16) by (bit_vector);
        assert(payload < 0x80 && (sign == 0 || sign == 0x8000) ==>
            sign | 0x7f80 | 0x40 | payload
                == sign + 0x7f80 + if payload >= 0x40 { payload as int } else { payload + 0x40 })
            by (bit_vector);
    }
}

/// Zero and every binary64 subnormal lie below half of the target's smallest subnormal.
proof fn lemma_f64_subnormal_rounds_to_zero(fraction: nat, format: FloatFormat)
    requires
        known_format(format),
        fraction < 0x10_0000_0000_0000,
    ensures
        nearest_even_pattern(fraction, 0, format),
{
    use vstd::arithmetic::power2::{lemma_pow2_adds, lemma_pow2_pos};
    lemma_format_constants(format);
    vstd::arithmetic::power2::lemma2_to64_rest();
    let exponent = (1075 - exponent_bias(format) - format.fraction_bits) as nat;
    lemma_pow2_adds(54, (exponent - 54) as nat);
    lemma_pow2_pos((exponent - 54) as nat);
    assert(2 * fraction < subnormal_unit(format)) by (nonlinear_arith)
        requires
            fraction < 0x10_0000_0000_0000,
            subnormal_unit(format)
                == 0x40_0000_0000_0000 * power_of_two((exponent - 54) as nat),
            power_of_two((exponent - 54) as nat) >= 1;
    lemma_tiny_magnitude_rounds_to_zero(fraction, format);
}

/// Patterns up to `2^M` store that many subnormal units.
proof fn lemma_subnormal_pattern_units(pattern: nat, format: FloatFormat)
    requires
        known_format(format),
        pattern <= binade(format),
    ensures
        pattern_units(pattern, format) == pattern * subnormal_unit(format),
{
    lemma_format_constants(format);
    vstd::arithmetic::power2::lemma2_to64();
    if pattern == binade(format) {
        assert(pattern / binade(format) == 1 && pattern % binade(format) == 0);
        assert((binade(format) + 0) * power_of_two(0) == binade(format)) by (nonlinear_arith)
            requires power_of_two(0) == 1;
    } else {
        vstd::arithmetic::div_mod::lemma_small_mod(pattern, binade(format));
        vstd::arithmetic::div_mod::lemma_basic_div(pattern as int, binade(format) as int);
    }
}

/// Pattern `base * 2^M + significand` stores `significand * 2^base` subnormal units.
///
/// The significand includes the implicit leading bit, `2^M <= significand`, and may
/// be `2^(M + 1)`: a carry out of the fraction moves into the exponent field and
/// still stores the same product.
proof fn lemma_normal_pattern_units(base: nat, significand: nat, format: FloatFormat)
    requires
        known_format(format),
        binade(format) <= significand <= 2 * binade(format),
    ensures
        pattern_units(base * binade(format) + significand, format)
            == significand * (power_of_two(base) * subnormal_unit(format)),
{
    lemma_format_constants(format);
    let width = binade(format);
    let scale = subnormal_unit(format);
    let pattern = base * width + significand;
    vstd::arithmetic::power2::lemma_pow2_unfold(base + 1);
    if significand < 2 * width {
        assert(pattern == (base + 1) * width + (significand - width)) by (nonlinear_arith)
            requires pattern == base * width + significand;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            pattern as int, width as int, (base + 1) as int, significand - width);
        assert(pattern / width == base + 1 && pattern % width == significand - width);
        assert(significand * power_of_two(base) * scale
            == significand * (power_of_two(base) * scale)) by (nonlinear_arith);
    } else {
        assert(pattern == (base + 2) * width + 0) by (nonlinear_arith)
            requires pattern == base * width + significand, significand == 2 * width;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            pattern as int, width as int, (base + 2) as int, 0);
        assert(pattern / width == base + 2 && pattern % width == 0);
        assert((width + 0) * power_of_two(base + 1) * scale
            == significand * (power_of_two(base) * scale)) by (nonlinear_arith)
            requires
                significand == 2 * width,
                power_of_two(base + 1) == 2 * power_of_two(base);
    }
}

/// Neighbouring patterns store strictly increasing magnitudes.
proof fn lemma_next_pattern_is_larger(pattern: nat, format: FloatFormat)
    requires
        known_format(format),
    ensures
        pattern_units(pattern, format) < pattern_units(pattern + 1, format),
{
    lemma_format_constants(format);
    let width = binade(format);
    let scale = subnormal_unit(format);
    if pattern < width {
        lemma_subnormal_pattern_units(pattern, format);
        lemma_subnormal_pattern_units(pattern + 1, format);
        assert(pattern * scale < (pattern + 1) * scale) by (nonlinear_arith)
            requires scale >= 1;
    } else {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(pattern as int, width as int);
        assert(pattern / width >= 1) by (nonlinear_arith)
            requires
                pattern == width * (pattern / width) + pattern % width,
                pattern % width < width,
                pattern >= width,
                width >= 1;
        let base = (pattern / width - 1) as nat;
        let significand = pattern % width + width;
        assert(pattern == base * width + significand) by (nonlinear_arith)
            requires
                pattern == width * (pattern / width) + pattern % width,
                pattern / width >= 1,
                base == pattern / width - 1,
                significand == pattern % width + width;
        lemma_normal_pattern_units(base, significand, format);
        lemma_normal_pattern_units(base, significand + 1, format);
        vstd::arithmetic::power2::lemma_pow2_pos(base);
        let unit = power_of_two(base) * scale;
        assert(unit >= 1) by (nonlinear_arith)
            requires unit == power_of_two(base) * scale, power_of_two(base) >= 1, scale >= 1;
        assert(significand * unit < (significand + 1) * unit) by (nonlinear_arith)
            requires unit >= 1;
    }
}

/// Larger patterns store strictly larger magnitudes.
pub(crate) proof fn lemma_patterns_increase(lower: nat, upper: nat, format: FloatFormat)
    requires
        known_format(format),
        lower < upper,
    ensures
        pattern_units(lower, format) < pattern_units(upper, format),
    decreases upper - lower,
{
    lemma_next_pattern_is_larger((upper - 1) as nat, format);
    if lower < upper - 1 {
        lemma_patterns_increase(lower, (upper - 1) as nat, format);
    }
}

/// At most one pattern is the nearest one with ties to even.
pub(crate) proof fn lemma_nearest_pattern_is_unique(
    units: nat,
    first: nat,
    second: nat,
    format: FloatFormat,
)
    requires
        known_format(format),
        nearest_even_pattern(units, first, format),
        nearest_even_pattern(units, second, format),
    ensures
        first == second,
    decreases (if first > second { 1nat } else { 0nat }),
{
    if first > second {
        lemma_nearest_pattern_is_unique(units, second, first, format);
    } else if first < second {
        // `first` bounds the magnitude by its upper midpoint and `second` by its
        // lower one; these coincide only for neighbours, where a tie would need
        // both patterns to be even.
        if first + 1 < second {
            lemma_patterns_increase(first, (second - 1) as nat, format);
            lemma_patterns_increase(first + 1, second, format);
        }
    }
}

/// No pattern up to infinity's stores a magnitude closer than the nearest pattern does.
pub(crate) proof fn lemma_nearest_pattern_is_closest(
    units: nat,
    nearest: nat,
    other: nat,
    format: FloatFormat,
)
    requires
        known_format(format),
        nearest_even_pattern(units, nearest, format),
        other <= infinity_pattern(format),
    ensures
        ({
            let distance = pattern_units(nearest, format) - units;
            let alternative = pattern_units(other, format) - units;
            (if distance < 0 { -distance } else { distance })
                <= (if alternative < 0 { -alternative } else { alternative })
        }),
{
    if other > nearest {
        if other > nearest + 1 {
            lemma_patterns_increase(nearest + 1, other, format);
        }
        lemma_patterns_increase(nearest, nearest + 1, format);
    } else if other < nearest {
        if other + 1 < nearest {
            lemma_patterns_increase(other, (nearest - 1) as nat, format);
        }
        lemma_patterns_increase((nearest - 1) as nat, nearest, format);
    }
}

/// A magnitude the format stores exactly is its own nearest pattern.
///
/// With the uniqueness lemma this proves that [`round_f64_bits`] returns every
/// representable value unchanged.
pub(crate) proof fn lemma_representable_magnitude_is_exact(pattern: nat, format: FloatFormat)
    requires
        known_format(format),
        pattern < infinity_pattern(format),
    ensures
        nearest_even_pattern(pattern_units(pattern, format), pattern, format),
{
    lemma_next_pattern_is_larger(pattern, format);
    if pattern > 0 {
        lemma_next_pattern_is_larger((pattern - 1) as nat, format);
    }
}

/// A magnitude below half the smallest subnormal rounds to zero.
pub(crate) proof fn lemma_tiny_magnitude_rounds_to_zero(units: nat, format: FloatFormat)
    requires
        known_format(format),
        2 * units < subnormal_unit(format),
    ensures
        nearest_even_pattern(units, 0, format),
{
    lemma_format_constants(format);
    lemma_subnormal_pattern_units(0, format);
    lemma_subnormal_pattern_units(1, format);
}

/// A magnitude at or above the power of two after the largest finite value overflows.
pub(crate) proof fn lemma_huge_magnitude_rounds_to_infinity(units: nat, format: FloatFormat)
    requires
        known_format(format),
        units >= pattern_units(infinity_pattern(format), format),
    ensures
        nearest_even_pattern(units, infinity_pattern(format), format),
{
    lemma_format_constants(format);
    lemma_next_pattern_is_larger((infinity_pattern(format) - 1) as nat, format);
}

/// The nearest pattern is infinity exactly from the midpoint above the largest finite value on.
pub(crate) proof fn lemma_overflow_threshold(units: nat, pattern: nat, format: FloatFormat)
    requires
        known_format(format),
        nearest_even_pattern(units, pattern, format),
    ensures
        pattern == infinity_pattern(format) <==> 2 * units
            >= pattern_units((infinity_pattern(format) - 1) as nat, format)
                + pattern_units(infinity_pattern(format), format),
{
    lemma_format_constants(format);
    let top = infinity_pattern(format);
    assert(top % 2 == 0);
    if pattern < top {
        // `pattern` bounds the magnitude by a midpoint that is not above the last one, and
        // it could reach that one only as an even pattern, which `top - 1` is not.
        if pattern + 1 < top {
            lemma_patterns_increase(pattern, (top - 1) as nat, format);
            lemma_patterns_increase(pattern + 1, top, format);
        }
    }
}

/// Specification: the exponent field a normal binary64 value would have in the target format.
///
/// Field `e` of binary64 means `2^(e - 1023)`, which the target writes as
/// `e - 1023 + b`. The value overflows from `2^E - 1` on and is subnormal below one.
pub(crate) closed spec fn target_field(exponent: nat, format: FloatFormat) -> int {
    exponent - 1023 + exponent_bias(format)
}

/// A normal result drops `52 - M` bits, which span one spacing of the target's values.
proof fn lemma_normal_alignment(exponent: nat, significand: nat, format: FloatFormat)
    requires
        known_format(format),
        target_field(exponent, format) >= 1,
        0x10_0000_0000_0000 <= significand,
    ensures
        power_of_two((exponent - 1) as nat) >= 1,
        power_of_two((target_field(exponent, format) - 1) as nat) * subnormal_unit(format)
            == power_of_two((52 - format.fraction_bits) as nat)
                * power_of_two((exponent - 1) as nat),
        significand >= binade(format) * power_of_two((52 - format.fraction_bits) as nat),
        power_of_two((format.fraction_bits + 1) as nat) == 2 * binade(format),
{
    use vstd::arithmetic::power2::{lemma_pow2_adds, lemma_pow2_pos, lemma_pow2_unfold};
    lemma_format_constants(format);
    vstd::arithmetic::power2::lemma2_to64_rest();
    lemma_pow2_pos((exponent - 1) as nat);
    let below = (target_field(exponent, format) - 1) as nat;
    let dropped = (52 - format.fraction_bits) as nat;
    let unit_exponent = (1075 - exponent_bias(format) - format.fraction_bits) as nat;
    lemma_pow2_adds(below, unit_exponent);
    lemma_pow2_adds(dropped, (exponent - 1) as nat);
    assert(below + unit_exponent == dropped + (exponent - 1));
    lemma_pow2_adds(format.fraction_bits as nat, dropped);
    lemma_pow2_unfold((format.fraction_bits + 1) as nat);
}

/// A value whose exponent field would be the target's special one or more overflows.
proof fn lemma_overflowing_exponent(exponent: nat, significand: nat, format: FloatFormat)
    requires
        known_format(format),
        target_field(exponent, format) >= power_of_two(format.exponent_bits as nat) - 1,
        0x10_0000_0000_0000 <= significand,
    ensures
        nearest_even_pattern(
            significand * power_of_two((exponent - 1) as nat),
            infinity_pattern(format),
            format,
        ),
{
    use vstd::arithmetic::power2::{lemma_pow2_adds, lemma_pow2_pos};
    lemma_format_constants(format);
    vstd::arithmetic::power2::lemma2_to64();
    vstd::arithmetic::power2::lemma2_to64_rest();
    // The pattern of infinity is `(2^E - 2) * 2^M + 2^M`.
    let top = (power_of_two(format.exponent_bits as nat) - 2) as nat;
    let width = binade(format);
    let scale = power_of_two((exponent - 1) as nat);
    let unit_exponent = (1075 - exponent_bias(format) - format.fraction_bits) as nat;
    let threshold = format.fraction_bits as nat + top + unit_exponent;
    let excess = (52 + (exponent - 1) - threshold) as nat;
    assert(infinity_pattern(format) == top * width + width) by (nonlinear_arith)
        requires infinity_pattern(format) == (top + 1) * width;
    lemma_normal_pattern_units(top, width, format);
    lemma_pow2_adds(top, unit_exponent);
    lemma_pow2_adds(format.fraction_bits as nat, top + unit_exponent);
    lemma_pow2_adds(52, (exponent - 1) as nat);
    lemma_pow2_adds(threshold, excess);
    lemma_pow2_pos(excess);
    assert(significand * scale >= power_of_two(threshold)) by (nonlinear_arith)
        requires
            significand >= power_of_two(52),
            power_of_two(52) * scale == power_of_two(threshold) * power_of_two(excess),
            power_of_two(excess) >= 1;
    lemma_huge_magnitude_rounds_to_infinity(significand * scale, format);
}

/// A subnormal result drops `53 - M - x` bits, which span one subnormal unit.
///
/// `x <= 0` is the exponent field it would need. With more than 53 dropped bits
/// the whole value is below half a unit.
proof fn lemma_subnormal_alignment(
    exponent: nat,
    significand: nat,
    shift: nat,
    format: FloatFormat,
)
    requires
        known_format(format),
        1 <= exponent,
        target_field(exponent, format) <= 0,
        shift == 53 - format.fraction_bits - target_field(exponent, format),
        significand < 0x20_0000_0000_0000,
    ensures
        power_of_two((exponent - 1) as nat) >= 1,
        power_of_two(0) * subnormal_unit(format)
            == power_of_two(shift) * power_of_two((exponent - 1) as nat),
        shift > 53 ==> nearest_even_pattern(
            significand * power_of_two((exponent - 1) as nat), 0, format),
        shift <= 53 ==> power_of_two((53 - shift) as nat) <= binade(format),
{
    use vstd::arithmetic::power2::{lemma_pow2_adds, lemma_pow2_pos};
    lemma_format_constants(format);
    vstd::arithmetic::power2::lemma2_to64();
    vstd::arithmetic::power2::lemma2_to64_rest();
    assert(power_of_two(0) * subnormal_unit(format) == subnormal_unit(format))
        by (nonlinear_arith)
        requires power_of_two(0) == 1;
    let scale = power_of_two((exponent - 1) as nat);
    lemma_pow2_pos((exponent - 1) as nat);
    lemma_pow2_adds(shift, (exponent - 1) as nat);
    if shift > 53 {
        let excess = power_of_two((shift - 54) as nat);
        lemma_pow2_adds(54, (shift - 54) as nat);
        lemma_pow2_pos((shift - 54) as nat);
        assert(2 * (significand * scale) < power_of_two(shift) * scale) by (nonlinear_arith)
            requires
                significand < 0x20_0000_0000_0000,
                power_of_two(shift) == 0x40_0000_0000_0000 * excess,
                excess >= 1,
                scale >= 1;
        lemma_tiny_magnitude_rounds_to_zero(significand * scale, format);
    } else {
        let kept = power_of_two((53 - shift) as nat);
        let rest = power_of_two((format.fraction_bits - (53 - shift)) as nat);
        lemma_pow2_adds((53 - shift) as nat, (format.fraction_bits - (53 - shift)) as nat);
        lemma_pow2_pos((format.fraction_bits - (53 - shift)) as nat);
        assert(kept <= binade(format)) by (nonlinear_arith)
            requires binade(format) == kept * rest, rest >= 1;
    }
}

/// Below the special exponent, a rounded quotient gives at most the pattern of infinity.
///
/// The quotient may be `2^(M + 1)`, a carry out of the fraction, which reaches that pattern
/// from the last binade.
pub(crate) proof fn lemma_rounded_pattern_is_in_range(
    base: nat,
    rounded: nat,
    format: FloatFormat,
)
    requires
        known_format(format),
        base + 2 <= largest_exponent_field(format),
        rounded <= 2 * binade(format),
    ensures
        base * binade(format) + rounded <= infinity_pattern(format),
{
    lemma_format_constants(format);
    let width = binade(format);
    let top = largest_exponent_field(format);
    assert(base * width + rounded <= top * width) by (nonlinear_arith)
        requires base + 2 <= top, rounded <= 2 * width, width >= 1;
}

/// The nearest-even quotient of a significand becomes the nearest-even pattern of its value.
///
/// `significand * scale` is the exact magnitude, `2^shift * scale` the spacing
/// `2^base * unit` of the target's values around it, and `rounded` the rounded
/// quotient, so `base * 2^M + rounded` is the pattern that stores the result.
pub(crate) proof fn lemma_quotient_gives_nearest_pattern(
    significand: nat,
    shift: nat,
    scale: nat,
    base: nat,
    rounded: nat,
    format: FloatFormat,
)
    requires
        known_format(format),
        shift >= 1,
        scale >= 1,
        rounded == nearest_even_quotient(significand, shift),
        significand <= rounded * power_of_two(shift) + power_of_two((shift - 1) as nat),
        rounded * power_of_two(shift) <= significand + power_of_two((shift - 1) as nat),
        (rounded * power_of_two(shift) + power_of_two((shift - 1) as nat) == significand
            || rounded * power_of_two(shift)
                == significand + power_of_two((shift - 1) as nat)) ==> rounded % 2 == 0,
        power_of_two(base) * subnormal_unit(format) == power_of_two(shift) * scale,
        rounded <= 2 * binade(format),
        base > 0 ==> significand >= binade(format) * power_of_two(shift),
        base * binade(format) + rounded <= infinity_pattern(format),
    ensures
        nearest_even_pattern(significand * scale, base * binade(format) + rounded, format),
{
    lemma_format_constants(format);
    vstd::arithmetic::power2::lemma2_to64();
    vstd::arithmetic::power2::lemma_pow2_unfold(shift);
    vstd::arithmetic::power2::lemma_pow2_pos((shift - 1) as nat);
    let width = binade(format);
    let step = power_of_two(shift);
    let unit = step * scale;
    let units = significand * scale;
    let pattern = base * width + rounded;
    assert(unit >= 1) by (nonlinear_arith)
        requires unit == step * scale, step >= 1, scale >= 1;
    // The pattern is even exactly when the quotient is, because `2^M` is even.
    assert(pattern % 2 == rounded % 2) by (nonlinear_arith)
        requires
            pattern == base * width + rounded,
            width == 0x400 || width == 0x80 || width == 0x80_0000;
    // Twice the magnitude lies within one spacing of twice the rounded quotient.
    assert(2 * (rounded * step) == 2 * rounded * step) by (nonlinear_arith);
    assert((2 * rounded + 1) * step == 2 * rounded * step + step) by (nonlinear_arith);
    assert((2 * rounded - 1) * step == 2 * rounded * step - step) by (nonlinear_arith);
    assert(2 * units <= (2 * rounded + 1) * unit) by (nonlinear_arith)
        requires
            2 * significand <= (2 * rounded + 1) * step,
            units == significand * scale,
            unit == step * scale;
    assert(2 * units >= (2 * rounded - 1) * unit) by (nonlinear_arith)
        requires
            2 * significand >= (2 * rounded - 1) * step,
            units == significand * scale,
            unit == step * scale;
    assert(2 * units == (2 * rounded + 1) * unit ==> 2 * significand == (2 * rounded + 1) * step)
        by (nonlinear_arith)
        requires units == significand * scale, unit == step * scale, scale >= 1;
    assert(2 * units == (2 * rounded - 1) * unit ==> 2 * significand == (2 * rounded - 1) * step)
        by (nonlinear_arith)
        requires units == significand * scale, unit == step * scale, scale >= 1;
    // The pattern itself stores exactly the rounded quotient times the spacing.
    if base > 0 {
        assert(rounded >= width) by (nonlinear_arith)
            requires
                2 * significand <= (2 * rounded + 1) * step,
                significand >= width * step,
                step >= 1;
    }
    if base == 0 {
        assert(unit == subnormal_unit(format)) by (nonlinear_arith)
            requires unit == power_of_two(0) * subnormal_unit(format), power_of_two(0) == 1;
    }
    if rounded >= width {
        lemma_normal_pattern_units(base, rounded, format);
    } else {
        lemma_subnormal_pattern_units(rounded, format);
    }
    assert(pattern_units(pattern, format) == rounded * unit);
    // The next pattern stores at least one spacing more.
    assert(pattern_units(pattern + 1, format) >= (rounded + 1) * unit) by {
        if rounded < width {
            lemma_subnormal_pattern_units(rounded + 1, format);
        } else if rounded < 2 * width {
            lemma_normal_pattern_units(base, rounded + 1, format);
            assert(pattern + 1 == base * width + (rounded + 1));
        } else {
            // After a carry the next binade's spacing is twice as large.
            assert(pattern + 1 == (base + 1) * width + (width + 1)) by (nonlinear_arith)
                requires pattern == base * width + rounded, rounded == 2 * width;
            lemma_normal_pattern_units(base + 1, width + 1, format);
            vstd::arithmetic::power2::lemma_pow2_unfold(base + 1);
            assert((width + 1) * (power_of_two(base + 1) * subnormal_unit(format))
                >= (rounded + 1) * unit) by (nonlinear_arith)
                requires
                    power_of_two(base + 1) == 2 * power_of_two(base),
                    unit == power_of_two(base) * subnormal_unit(format),
                    rounded == 2 * width;
        }
    }
    assert(rounded * unit + (rounded + 1) * unit == (2 * rounded + 1) * unit)
        by (nonlinear_arith);
    // The previous pattern stores one spacing less, or only half of one below a power
    // of two, where the magnitude is not below the power itself.
    if pattern > 0 {
        let previous = (pattern - 1) as nat;
        if rounded > width || (rounded == width && base == 0) {
            if rounded > width {
                lemma_normal_pattern_units(base, (rounded - 1) as nat, format);
                assert(previous == base * width + (rounded - 1));
            } else {
                lemma_subnormal_pattern_units((rounded - 1) as nat, format);
            }
            assert(pattern_units(previous, format) == (rounded - 1) * unit);
            assert((rounded - 1) * unit + rounded * unit == (2 * rounded - 1) * unit)
                by (nonlinear_arith);
        } else if rounded < width {
            lemma_subnormal_pattern_units((rounded - 1) as nat, format);
            assert(pattern_units(previous, format) == (rounded - 1) * unit);
            assert((rounded - 1) * unit + rounded * unit == (2 * rounded - 1) * unit)
                by (nonlinear_arith);
        } else {
            lemma_next_pattern_is_larger(previous, format);
            assert(units >= rounded * unit) by (nonlinear_arith)
                requires
                    significand >= rounded * step,
                    units == significand * scale,
                    unit == step * scale;
        }
    }
}

} // verus!

#[cfg(test)]
#[path = "rounding_tests.rs"]
mod tests;
