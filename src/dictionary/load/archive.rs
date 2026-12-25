//! Bounded reading of the ZIP container around NumPy's `.npz` arrays.
//!
//! An archive ends with a directory that names every member and its place:
//!
//! ```text
//! header₀ data₀ | header₁ data₁ | … | directory | [ZIP64 end record, locator] | end record
//! ```
//!
//! ZIP allows far more than `numpy.savez` writes, and most attacks on ZIP
//! readers use the rest: two contradictory directories, overlapping members,
//! false sizes. This module accepts only the layout above, with nothing
//! between the directory and the end records and nothing after them, so that
//! there is one way to read an archive. Sizes above 4 GiB use the ZIP64
//! fields, as in the archives of wide Gemma Scope dictionaries.
//!
//! All functions are pure and work on slices and integers; they read no file
//! and allocate no payload.

use std::collections::BTreeSet;

/// Bytes of an end record without comment.
const END_RECORD: u64 = 22;
/// Bytes of the ZIP64 locator that precedes the end record.
const LOCATOR: u64 = 20;
/// Bytes of the ZIP64 end record that precedes the locator.
const END_RECORD_64: u64 = 56;
/// Bytes of a directory entry before its name.
const ENTRY: usize = 46;
/// Bytes of a member's own header before its name.
pub(super) const LOCAL_HEADER: usize = 30;
/// Bytes from the end of the file that [`locate_directory`] needs.
pub(super) const TAIL: u64 = END_RECORD + LOCATOR + END_RECORD_64;

/// Value of a 16-bit field whose true value is in the ZIP64 record.
const WIDE_16: u64 = 0xFFFF;
/// Value of a 32-bit field whose true value is in the ZIP64 record.
const WIDE_32: u64 = 0xFFFF_FFFF;
/// Identifier of the ZIP64 extra field.
const ZIP64_FIELD: u64 = 0x0001;
/// The only general-purpose flag accepted: names are UTF-8.
const UTF8_NAMES: u64 = 1 << 11;

/// Largest expansion that the deflate format can achieve: 258 bytes from two bits.
const LARGEST_EXPANSION: u64 = 1032;

/// Reason for refusing an archive.
type Refusal = &'static str;

/// Place of the directory inside an archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Directory {
    /// First byte.
    pub(super) offset: u64,
    /// Length in bytes.
    pub(super) size: u64,
    /// Number of members.
    pub(super) entries: u64,
}

/// How a member's bytes are encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Method {
    /// Unchanged (`numpy.savez`).
    Stored,
    /// Deflate (`numpy.savez_compressed`).
    Deflated,
}

/// One archive member as the directory describes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Member {
    /// File name.
    pub(super) name: String,
    /// Encoding of the data.
    pub(super) method: Method,
    /// CRC-32 of the decoded data.
    pub(super) crc32: u32,
    /// Encoded bytes.
    pub(super) compressed: u64,
    /// Decoded bytes.
    pub(super) size: u64,
    /// First byte of the member's own header.
    pub(super) header: u64,
    /// First byte after `header` that belongs to something else.
    pub(super) limit: u64,
}

// Little-endian fields.

/// The `N` bytes at `at`, or `None` beyond the end.
fn field<const N: usize>(bytes: &[u8], at: usize) -> Option<[u8; N]> {
    bytes.get(at..at.checked_add(N)?)?.try_into().ok()
}

/// A 16-bit field.
fn u16_at(bytes: &[u8], at: usize) -> Option<u64> {
    field(bytes, at).map(|bytes| u64::from(u16::from_le_bytes(bytes)))
}

/// A 32-bit field.
fn u32_at(bytes: &[u8], at: usize) -> Option<u64> {
    field(bytes, at).map(|bytes| u64::from(u32::from_le_bytes(bytes)))
}

/// A 64-bit field.
fn u64_at(bytes: &[u8], at: usize) -> Option<u64> {
    field(bytes, at).map(u64::from_le_bytes)
}

// Directory.

/// Finds the directory from the last `min(length, `[`TAIL`]`)` bytes of a file of `length` bytes.
pub(super) fn locate_directory(tail: &[u8], length: u64) -> Result<Directory, Refusal> {
    let (directory, records) = end_record(tail)
        .ok_or("it does not end with the end record of a ZIP file without comment")?;
    let narrow = directory.entries < WIDE_16
        && directory.size < WIDE_32
        && directory.offset < WIDE_32
        && ends_at(directory, length.checked_sub(END_RECORD));
    if narrow {
        return Ok(directory);
    }
    let wide = zip64_record(records, length)
        .filter(|wide| {
            // The narrow fields hold the same values, or the largest they can.
            directory.entries == wide.entries.min(WIDE_16)
                && directory.size == wide.size.min(WIDE_32)
                && directory.offset == wide.offset.min(WIDE_32)
        })
        .ok_or("its directory does not end where the end record begins")?;
    Ok(wide)
}

/// Whether the directory ends exactly at `end`.
fn ends_at(directory: Directory, end: Option<u64>) -> bool {
    end.is_some() && directory.offset.checked_add(directory.size) == end
}

/// Parses the end record and returns it with the bytes before it.
fn end_record(tail: &[u8]) -> Option<(Directory, &[u8])> {
    let (before, record) = tail.split_at_checked(tail.len().checked_sub(END_RECORD as usize)?)?;
    let single_disk = u32_at(record, 4)? == 0 && u16_at(record, 8)? == u16_at(record, 10)?;
    let without_comment = u16_at(record, 20)? == 0;
    let directory = Directory {
        entries: u16_at(record, 10)?,
        size: u32_at(record, 12)?,
        offset: u32_at(record, 16)?,
    };
    (record.starts_with(b"PK\x05\x06") && single_disk && without_comment)
        .then_some((directory, before))
}

/// Parses the ZIP64 end record and its locator from the bytes before the end record.
fn zip64_record(before: &[u8], length: u64) -> Option<Directory> {
    let start = length.checked_sub(TAIL)?;
    let (record, locator) = before.split_at_checked(END_RECORD_64 as usize)?;
    let located = locator.starts_with(b"PK\x06\x07")
        && u32_at(locator, 4)? == 0
        && u64_at(locator, 8)? == start
        && u32_at(locator, 16)? == 1;
    let plain = record.starts_with(b"PK\x06\x06")
        && u64_at(record, 4)? == END_RECORD_64 - 12
        && u64_at(record, 16)? == 0
        && u64_at(record, 24)? == u64_at(record, 32)?;
    let directory = Directory {
        entries: u64_at(record, 32)?,
        size: u64_at(record, 40)?,
        offset: u64_at(record, 48)?,
    };
    (located && plain && ends_at(directory, Some(start))).then_some(directory)
}

/// Parses all directory entries, in the order of their data.
///
/// `bytes` is the complete directory. Members must have unique names and must
/// not overlap each other or the directory.
pub(super) fn parse_directory(bytes: &[u8], directory: Directory) -> Result<Vec<Member>, Refusal> {
    let mut members = Vec::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        let (member, length) =
            parse_entry(rest).ok_or("its directory has a truncated or unsupported entry")?;
        members.push(member?);
        rest = &rest[length..];
    }
    if members.len() as u64 != directory.entries {
        return Err("its directory has another number of entries than the end record says");
    }
    let names: BTreeSet<_> = members.iter().map(|member| &member.name).collect();
    if names.len() != members.len() {
        return Err("two members have the same name");
    }
    members.sort_by_key(|member| member.header);
    let mut limit = directory.offset;
    for member in members.iter_mut().rev() {
        let smallest = (LOCAL_HEADER + member.name.len()) as u64;
        let end = member
            .header
            .checked_add(smallest)
            .and_then(|start| start.checked_add(member.compressed));
        if end.is_none_or(|end| end > limit) {
            return Err("its members overlap");
        }
        member.limit = limit;
        limit = member.header;
    }
    Ok(members)
}

/// Parses the entry at the start of `bytes`, and its length.
///
/// `None` means that the entry is truncated or not an entry.
fn parse_entry(bytes: &[u8]) -> Option<(Result<Member, Refusal>, usize)> {
    if !bytes.starts_with(b"PK\x01\x02") {
        return None;
    }
    let (name_length, extra_length) = (u16_at(bytes, 28)? as usize, u16_at(bytes, 30)? as usize);
    let end = ENTRY + name_length + extra_length;
    let name = bytes.get(ENTRY..ENTRY + name_length)?;
    let extra = bytes.get(ENTRY + name_length..end)?;
    // Comment and first disk, which `zipfile` always leaves empty.
    if u32_at(bytes, 32)? != 0 {
        return None;
    }
    let narrow = [u32_at(bytes, 24)?, u32_at(bytes, 20)?, u32_at(bytes, 42)?];
    let [size, compressed, header] = widen(narrow, extra)?;
    let crc32 = u32::from_le_bytes(field(bytes, 16)?);
    let member = || {
        let method = encoding(u16_at(bytes, 8), u16_at(bytes, 10))?;
        let plausible = match method {
            Method::Stored => size == compressed,
            Method::Deflated => size <= compressed.saturating_mul(LARGEST_EXPANSION),
        };
        if !plausible {
            return Err("a member's size is impossible for its encoding");
        }
        Ok(Member {
            name: std::str::from_utf8(name)
                .map_err(|_| "a member's name is not UTF-8")?
                .to_owned(),
            method,
            crc32,
            compressed,
            size,
            header,
            limit: header,
        })
    };
    Some((member(), end))
}

/// Encoding given by the flags and method fields.
fn encoding(flags: Option<u64>, method: Option<u64>) -> Result<Method, Refusal> {
    if !matches!(flags, Some(0 | UTF8_NAMES)) {
        return Err(
            "it uses ZIP features (such as encryption or streaming) that `numpy.savez` does not",
        );
    }
    match method {
        Some(0) => Ok(Method::Stored),
        Some(8) => Ok(Method::Deflated),
        _ => Err("a member is neither stored nor deflated"),
    }
}

/// Replaces saturated 32-bit fields by the values of the ZIP64 extra field, in order.
///
/// `None` if the extra fields are malformed, or if there is not exactly one
/// value for every saturated field.
fn widen<const N: usize>(mut narrow: [u64; N], extra: &[u8]) -> Option<[u64; N]> {
    let mut wide = None;
    let mut rest = extra;
    while !rest.is_empty() {
        let length = u16_at(rest, 2)? as usize;
        let value = rest.get(4..4 + length)?;
        if u16_at(rest, 0)? == ZIP64_FIELD && wide.replace(value).is_some() {
            return None;
        }
        rest = &rest[4 + length..];
    }
    let mut wide = wide.unwrap_or_default();
    for value in &mut narrow {
        if *value == WIDE_32 {
            *value = u64_at(wide, 0)?;
            wide = &wide[8..];
        }
    }
    wide.is_empty().then_some(narrow)
}

// Members.

/// Length of a member's own header, from its first [`LOCAL_HEADER`] bytes.
pub(super) fn header_length(start: &[u8]) -> Option<usize> {
    Some(LOCAL_HEADER + u16_at(start, 26)? as usize + u16_at(start, 28)? as usize)
}

/// First byte of a member's data, after checking its own header against the directory.
///
/// `header` holds exactly the [`header_length`] bytes from `member.header`.
pub(super) fn data_start(header: &[u8], member: &Member) -> Result<u64, Refusal> {
    let agrees = || {
        let name_end = LOCAL_HEADER + u16_at(header, 26)? as usize;
        let narrow = [u32_at(header, 22)?, u32_at(header, 18)?];
        let sizes = widen(narrow, header.get(name_end..)?)?;
        let method = encoding(u16_at(header, 6), u16_at(header, 8)).ok()?;
        Some(
            header.starts_with(b"PK\x03\x04")
                && header.get(LOCAL_HEADER..name_end)? == member.name.as_bytes()
                && method == member.method
                && u32_at(header, 14)? == u64::from(member.crc32)
                && sizes == [member.size, member.compressed],
        )
    };
    if agrees() != Some(true) {
        return Err("a member's own header contradicts the directory");
    }
    member
        .header
        .checked_add(header.len() as u64)
        .filter(|start| {
            start
                .checked_add(member.compressed)
                .is_some_and(|end| end <= member.limit)
        })
        .ok_or("its members overlap")
}

#[cfg(test)]
#[path = "archive_tests.rs"]
mod tests;
