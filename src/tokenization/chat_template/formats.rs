//! The integer parts of the text formats a template uses: printf fields and numbers in dates.
//!
//! # printf fields
//!
//! MiniJinja's `format` filter pads a conversion such as `%999999999s` to its
//! width and writes as many digits as its precision asks for, and a format can
//! repeat a conversion with a key (`%(a)9999d`) any number of times. The
//! sandbox therefore formats one conversion at a time and stops at the limit
//! (`sandbox::bounded_format`). [`next_field`] finds the conversions where
//! MiniJinja's parser does. `%%` is a percent sign; any other `%` starts
//!
//! ```text
//! '%' ['(' key ')'] flag* [width] ['.' [precision]] ['h' | 'l' | 'L'] letter
//! ```
//!
//! with the flags `#`, `0`, `-`, space, and `+`, decimal numbers, and one of
//! the letters `d i o x X e E f F g G c s`. (MiniJinja knows neither `*`
//! widths nor `u`, `r`, or `a`.)
//!
//! # Numbers in dates
//!
//! `strftime` needs the hour of a twelve-hour clock, Python's weekday counted
//! from Sunday, and rows of the tables of names.
//!
//! # Verified behavior
//!
//! `verus/tokenization.rs` checks every function here in place:
//!
//! - [`next_field`] returns exactly the first conversion of that grammar at or
//!   after a position (`conversion_start`, `describes`), all of it inside the
//!   format and past the position, or `None` exactly when there is none or its
//!   key never ends;
//! - [`number`] is exactly the decimal value of a run of digits, saturating;
//! - [`twelve_hour`], [`sunday_first`], and [`name_rows`] are exact, and a row
//!   is inside its table for every input.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// One printf conversion: where its parts are.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Field {
    /// The key's first byte and the `)` after it; `None` takes the next positional argument.
    pub(crate) key: Option<(usize, usize)>,
    /// The width's first digit and the byte after its last; equal without a width.
    pub(crate) width: (usize, usize),
    /// The same for the precision.
    pub(crate) precision: (usize, usize),
    /// The byte after the conversion's letter; `None` without a letter MiniJinja knows.
    pub(crate) end: Option<usize>,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Whether `byte` is a printf flag: `#`, `0`, `-`, space, or `+`.
pub(crate) open spec fn flag(byte: u8) -> bool {
    byte == 0x23 || byte == 0x30 || byte == 0x2d || byte == 0x20 || byte == 0x2b
}

/// Whether `byte` is a decimal digit.
pub(crate) open spec fn digit(byte: u8) -> bool {
    0x30 <= byte <= 0x39
}

/// Whether `byte` is one of the letters `d i o x X e E f F g G c s`.
pub(crate) open spec fn letter(byte: u8) -> bool {
    ||| byte == 0x64 || byte == 0x69 || byte == 0x6f || byte == 0x78 || byte == 0x58
    ||| byte == 0x65 || byte == 0x45 || byte == 0x66 || byte == 0x46 || byte == 0x67
    ||| byte == 0x47 || byte == 0x63 || byte == 0x73
}

/// Whether `byte` is a length modifier, which Python ignores: `h`, `l`, or `L`.
pub(crate) open spec fn modifier(byte: u8) -> bool {
    byte == 0x68 || byte == 0x6c || byte == 0x4c
}

/// Whether `bytes` holds `byte` at `index`.
pub(crate) open spec fn holds(bytes: Seq<u8>, index: int, byte: u8) -> bool {
    0 <= index < bytes.len() && bytes[index] == byte
}

/// The first byte at or after `index` that is no flag.
pub(crate) open spec fn after_flags(bytes: Seq<u8>, index: int) -> int
    decreases bytes.len() - index,
{
    if 0 <= index < bytes.len() && flag(bytes[index]) {
        after_flags(bytes, index + 1)
    } else {
        index
    }
}

/// The first byte at or after `index` that is no digit.
pub(crate) open spec fn after_digits(bytes: Seq<u8>, index: int) -> int
    decreases bytes.len() - index,
{
    if 0 <= index < bytes.len() && digit(bytes[index]) {
        after_digits(bytes, index + 1)
    } else {
        index
    }
}

/// The first `)` at or after `index`.
pub(crate) open spec fn key_end(bytes: Seq<u8>, index: int) -> Option<int>
    decreases bytes.len() - index,
{
    if index >= bytes.len() {
        None
    } else if bytes[index] == 0x29 {
        Some(index)
    } else {
        key_end(bytes, index + 1)
    }
}

/// The first `%` at or after `index` that starts a conversion.
pub(crate) open spec fn conversion_start(bytes: Seq<u8>, index: int) -> Option<int>
    decreases bytes.len() - index,
{
    if index >= bytes.len() {
        None
    } else if bytes[index] != 0x25 {
        conversion_start(bytes, index + 1)
    } else if holds(bytes, index + 1, 0x25) {
        conversion_start(bytes, index + 2)
    } else {
        Some(index)
    }
}

/// Whether `field` is the conversion whose `%` is at `start`.
pub(crate) open spec fn describes(bytes: Seq<u8>, start: int, field: Field) -> bool {
    let flags = match field.key {
        Some((_, last)) => last + 1,
        None => start + 1,
    };
    let after = field.precision.1 + if field.precision.1 < bytes.len() && modifier(
        bytes[field.precision.1 as int],
    ) {
        1int
    } else {
        0
    };
    &&& match field.key {
        Some((first, last)) => {
            &&& holds(bytes, start + 1, 0x28)
            &&& first == start + 2
            &&& key_end(bytes, start + 2) == Some(last as int)
        },
        None => !holds(bytes, start + 1, 0x28),
    }
    &&& field.width.0 == after_flags(bytes, flags)
    &&& field.width.1 == after_digits(bytes, field.width.0 as int)
    &&& if holds(bytes, field.width.1 as int, 0x2e) {
        &&& field.precision.0 == field.width.1 + 1
        &&& field.precision.1 == after_digits(bytes, field.precision.0 as int)
    } else {
        field.precision == (field.width.1, field.width.1)
    }
    &&& match field.end {
        Some(end) => after < bytes.len() && letter(bytes[after]) && end == after + 1,
        None => !(after < bytes.len() && letter(bytes[after])),
    }
}

/// The value of decimal `digits`, most significant first.
pub(crate) open spec fn value(digits: Seq<u8>) -> nat
    decreases digits.len(),
{
    if digits.len() == 0 {
        0
    } else {
        value(digits.drop_last()) * 10 + (digits.last() - 0x30) as nat
    }
}

/// The first digits of a number are at most its value.
proof fn lemma_prefix_value(digits: Seq<u8>, length: int)
    requires
        0 <= length <= digits.len(),
        forall|index: int| 0 <= index < digits.len() ==> digit(#[trigger] digits[index]),
    ensures
        value(digits.take(length)) <= value(digits),
    decreases digits.len(),
{
    if length == digits.len() {
        assert(digits.take(length) =~= digits);
    } else {
        lemma_prefix_value(digits.drop_last(), length);
        assert(digits.drop_last().take(length) =~= digits.take(length));
    }
}

/// What a run of digits holds is digits.
pub(crate) proof fn lemma_digits(bytes: Seq<u8>, index: int)
    requires
        0 <= index <= bytes.len(),
    ensures
        index <= after_digits(bytes, index) <= bytes.len(),
        forall|at: int|
            index <= at < after_digits(bytes, index) ==> digit(#[trigger] bytes[at]),
    decreases bytes.len() - index,
{
    if index < bytes.len() && digit(bytes[index]) {
        lemma_digits(bytes, index + 1);
    }
}

} // verus!

/// The first byte at or after `index` that is no flag.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(after =>
    requires
        index <= bytes.len(),
    ensures
        index <= after <= bytes.len(),
        after == after_flags(bytes@, index as int),
))]
fn skip_flags(bytes: &[u8], index: usize) -> usize {
    let mut after = index;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= after <= bytes.len(),
            after_flags(bytes@, index as int) == after_flags(bytes@, after as int),
        decreases bytes.len() - after,
    ))]
    while after < bytes.len() && matches!(bytes[after], b'#' | b'0' | b'-' | b' ' | b'+') {
        after += 1;
    }
    after
}

/// The first byte at or after `index` that is no digit.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(after =>
    requires
        index <= bytes.len(),
    ensures
        index <= after <= bytes.len(),
        after == after_digits(bytes@, index as int),
))]
// Verus has no specification for `u8::is_ascii_digit`.
#[allow(clippy::manual_is_ascii_check)]
fn skip_digits(bytes: &[u8], index: usize) -> usize {
    let mut after = index;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= after <= bytes.len(),
            after_digits(bytes@, index as int) == after_digits(bytes@, after as int),
        decreases bytes.len() - after,
    ))]
    while after < bytes.len() && matches!(bytes[after], b'0'..=b'9') {
        after += 1;
    }
    after
}

/// The first `)` at or after `index`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(found =>
    requires
        index <= bytes.len(),
    ensures
        match found {
            Some(at) => key_end(bytes@, index as int) == Some(at as int) && index <= at
                < bytes.len(),
            None => key_end(bytes@, index as int) is None,
        },
))]
fn closing_parenthesis(bytes: &[u8], index: usize) -> Option<usize> {
    let mut at = index;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= at <= bytes.len(),
            key_end(bytes@, index as int) == key_end(bytes@, at as int),
        decreases bytes.len() - at,
    ))]
    while at < bytes.len() {
        if bytes[at] == b')' {
            return Some(at);
        }
        at += 1;
    }
    None
}

/// Whether `byte` ends a conversion, as one of the letters MiniJinja knows.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(known =>
    ensures
        known == letter(byte),
))]
fn is_letter(byte: u8) -> bool {
    matches!(
        byte,
        b'd' | b'i' | b'o' | b'x' | b'X' | b'e' | b'E' | b'f' | b'F' | b'g' | b'G' | b'c' | b's'
    )
}

/// The first conversion of a printf format at or after byte `position`.
///
/// `None` if there is none, or if its key never ends, which MiniJinja reports
/// as an error. Verified: exactly the first match of the grammar in the module
/// documentation.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(found =>
    requires
        position <= bytes.len(),
    ensures
        match found {
            Some(field) => conversion_start(bytes@, position as int) matches Some(start)
                && describes(bytes@, start, field),
            None => conversion_start(bytes@, position as int) matches Some(start)
                ==> holds(bytes@, start + 1, 0x28) && key_end(bytes@, start + 2) is None,
        },
        found matches Some(field) ==> {
            &&& position < field.width.0 <= field.width.1 <= field.precision.0
            &&& field.precision.0 <= field.precision.1 <= bytes.len()
            &&& field.key matches Some((first, last)) ==> position < first <= last < bytes.len()
            &&& field.end matches Some(end) ==> field.precision.1 < end <= bytes.len()
        },
))]
pub(crate) fn next_field(bytes: &[u8], position: usize) -> Option<Field> {
    let mut start = position;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            position <= start <= bytes.len(),
            conversion_start(bytes@, position as int) == conversion_start(bytes@, start as int),
        ensures
            start < bytes.len(),
            conversion_start(bytes@, position as int) == Some(start as int),
        decreases bytes.len() - start,
    ))]
    loop {
        if start >= bytes.len() {
            return None;
        }
        if bytes[start] != b'%' {
            start += 1;
        } else if start + 1 < bytes.len() && bytes[start + 1] == b'%' {
            start += 2;
        } else {
            break;
        }
    }
    let keyed = start + 1 < bytes.len() && bytes[start + 1] == b'(';
    let (key, flags) = if keyed {
        let last = closing_parenthesis(bytes, start + 2)?;
        (Some((start + 2, last)), last + 1)
    } else {
        (None, start + 1)
    };
    let first = skip_flags(bytes, flags);
    let width = (first, skip_digits(bytes, first));
    let precision = if width.1 < bytes.len() && bytes[width.1] == b'.' {
        (width.1 + 1, skip_digits(bytes, width.1 + 1))
    } else {
        (width.1, width.1)
    };
    let mut after = precision.1;
    if after < bytes.len() && matches!(bytes[after], b'h' | b'l' | b'L') {
        after += 1;
    }
    let end = if after < bytes.len() && is_letter(bytes[after]) {
        Some(after + 1)
    } else {
        None
    };
    Some(Field {
        key,
        width,
        precision,
        end,
    })
}

/// The number that bytes `digits.0..digits.1` spell, or the largest one if it does not fit.
///
/// Verified: exactly `value`, saturating; no digits are 0.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(number =>
    requires
        digits.0 <= digits.1 <= bytes.len(),
        forall|index: int| digits.0 <= index < digits.1 ==> digit(#[trigger] bytes@[index]),
    ensures
        ({
            let exact = value(bytes@.subrange(digits.0 as int, digits.1 as int));
            number == if exact <= usize::MAX {
                exact
            } else {
                usize::MAX as nat
            }
        }),
))]
pub(crate) fn number(bytes: &[u8], digits: (usize, usize)) -> usize {
    let mut number: usize = 0;
    let mut index = digits.0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            digits.0 <= index <= digits.1 <= bytes.len(),
            forall|index: int| digits.0 <= index < digits.1 ==> digit(#[trigger] bytes@[index]),
            number == value(bytes@.subrange(digits.0 as int, index as int)),
        decreases digits.1 - index,
    ))]
    while index < digits.1 {
        let last = (bytes[index] - b'0') as usize;
        #[cfg(verus_keep_ghost)]
        proof! {
            let all = bytes@.subrange(digits.0 as int, digits.1 as int);
            let read = bytes@.subrange(digits.0 as int, index + 1);
            assert(read.drop_last() =~= bytes@.subrange(digits.0 as int, index as int));
            assert(all.take(index + 1 - digits.0) =~= read);
            lemma_prefix_value(all, index + 1 - digits.0);
        }
        if number > (usize::MAX - last) / 10 {
            return usize::MAX;
        }
        number = number * 10 + last;
        index += 1;
    }
    number
}

/// The hour on a twelve-hour clock: 12, 1, 2, ... 11 for both halves of the day.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(twelve =>
    requires
        0 <= hour < 24,
    ensures
        1 <= twelve <= 12,
        twelve % 12 == hour % 12,
))]
pub(crate) fn twelve_hour(hour: i64) -> i64 {
    let hour = if hour >= 12 { hour - 12 } else { hour };
    if hour == 0 { 12 } else { hour }
}

/// The weekday counted from Sunday as 0, for a `weekday` counted from Monday as 0.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(day =>
    requires
        0 <= weekday < 7,
    ensures
        0 <= day < 7,
        day == (weekday + 1) % 7,
))]
pub(crate) fn sunday_first(weekday: i64) -> i64 {
    if weekday == 6 { 0 } else { weekday + 1 }
}

/// Rows of `weekday` (Monday is 0) and `month` (January is 1) in the tables of their names.
///
/// Verified: the exact rows, and rows inside the tables for every input.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(rows =>
    ensures
        rows.0 < 7,
        rows.1 < 12,
        0 <= weekday < 7 ==> rows.0 == weekday,
        1 <= month <= 12 ==> rows.1 == month - 1,
))]
pub(crate) fn name_rows(weekday: i64, month: i64) -> (usize, usize) {
    let day = if matches!(weekday, 0..=6) {
        weekday as usize
    } else {
        0
    };
    let month = if matches!(month, 1..=12) {
        (month - 1) as usize
    } else {
        0
    };
    (day, month)
}

#[cfg(test)]
#[path = "formats_tests.rs"]
mod tests;
