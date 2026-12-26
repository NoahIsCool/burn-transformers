//! Published indexes whose total size is known to be wrong.
//!
//! A total that differs from the stored bytes usually means that a shard is incomplete or
//! belongs to another checkpoint, so it is an error. The FP8 editions of Qwen3-4B, 8B, 14B,
//! and 32B are complete, and their indexes declare too much nevertheless:
//!
//! | Checkpoint | Revision | Declared bytes | Stored bytes | Rows too many |
//! | --- | --- | ---: | ---: | ---: |
//! | `Qwen/Qwen3-4B-FP8` | `96b30dc13593` | 5,191,286,912 | 5,189,976,192 | 128 |
//! | `Qwen/Qwen3-8B-FP8` | `220b46e3b218` | 9,438,648,320 | 9,436,551,168 | 128 |
//! | `Qwen/Qwen3-14B-FP8` | `9a283b4a5efb` | 16,339,276,800 | 16,326,169,600 | 640 |
//! | `Qwen/Qwen3-32B-FP8` | `aa55da1ecc13` | 34,335,541,248 | 34,322,434,048 | 640 |
//!
//! The excess is the size of that many more rows of the embedding and of the output matrix in
//! BF16. Both are stored with 151,936 rows, so the totals belong to a larger vocabulary.
//!
//! An index is recognized by its content and not by a name: it must have exactly the length
//! and the SHA-256 of the published file, and the tensors beside it must occupy exactly the
//! bytes of the published ones. Everything else about the checkpoint is checked as always.

use super::PinnedControlFile;

/// One published index file that declares a wrong total size.
struct WrongTotal {
    /// Length of the file in bytes.
    bytes: u64,
    /// SHA-256 of the file, in lowercase hexadecimal digits.
    sha256: &'static str,
    /// Total size that the file declares.
    declared: u64,
    /// Bytes that the tensors of the checkpoint occupy.
    stored: u64,
}

/// The known indexes, in the order of the table above.
const WRONG_TOTALS: &[WrongTotal] = &[
    WrongTotal {
        bytes: 55_847,
        sha256: "be5d78efd19058e26d5363a322f148b16ade6dcd85a6f335139595df0e4eb64b",
        declared: 5_191_286_912,
        stored: 5_189_976_192,
    },
    WrongTotal {
        bytes: 55_847,
        sha256: "e7bb72e12dcae27a9968ded73109349d4d7f193c2496533d89ffa7184eeea5ae",
        declared: 9_438_648_320,
        stored: 9_436_551_168,
    },
    WrongTotal {
        bytes: 62_044,
        sha256: "6a9c8e17744118347080916d8f673b881941cf42989ee77266b14dc2062a7151",
        declared: 16_339_276_800,
        stored: 16_326_169_600,
    },
    WrongTotal {
        bytes: 99_220,
        sha256: "c3266800a473bb2c81188ebc7722996797e62e414f8e8d148f1cf73b43e16b62",
        declared: 34_335_541_248,
        stored: 34_322_434_048,
    },
    // The index that the tests write.
    #[cfg(test)]
    tests::TINY,
];

/// The identity of the published index that wrongly declares `declared` for `stored` bytes.
///
/// `None` if none is known. Otherwise the caller compares the file at `relative_path` with
/// the result, and accepts the total only if both the length and the digest agree.
pub(in crate::checkpoint) fn known_wrong_total(
    relative_path: &str,
    declared: u64,
    stored: u64,
) -> Option<PinnedControlFile> {
    let known = WRONG_TOTALS
        .iter()
        .find(|index| index.declared == declared && index.stored == stored)?;
    Some(PinnedControlFile::new(
        relative_path,
        known.bytes,
        known.sha256,
    ))
}

#[cfg(test)]
#[path = "wrong_totals_tests.rs"]
mod tests;
