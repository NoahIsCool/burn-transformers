//! Opening local evidence files without following a final symbolic link.
//!
//! A reference bundle or checkpoint named by an environment variable is
//! trusted only for the bytes whose digest is checked. Opening with
//! `O_NOFOLLOW` refuses a final component that is a symbolic link, and
//! `O_NONBLOCK` keeps a FIFO put in its place from blocking the open. The
//! standard library names neither flag, so their values are written out for
//! the platforms on which the artifact gates run.

use std::{
    fs::{File, OpenOptions},
    io,
    os::unix::fs::OpenOptionsExt,
    path::Path,
};

/// `O_NOFOLLOW | O_NONBLOCK` of Darwin's `<sys/fcntl.h>`, a stable ABI.
#[cfg(target_os = "macos")]
const NO_FOLLOW_NONBLOCK: i32 = 0x100 | 0x4;
/// `O_NOFOLLOW | O_NONBLOCK` of Linux on Arm, which numbers `O_NOFOLLOW` differently.
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
const NO_FOLLOW_NONBLOCK: i32 = 0o100_000 | 0o4_000;
/// `O_NOFOLLOW | O_NONBLOCK` of Linux's `asm-generic/fcntl.h` (x86-64 and others).
#[cfg(all(
    target_os = "linux",
    not(any(target_arch = "aarch64", target_arch = "arm"))
))]
const NO_FOLLOW_NONBLOCK: i32 = 0o400_000 | 0o4_000;

/// Opens `path` for reading and fails if its final component is a symbolic link.
///
/// The caller still checks on the returned descriptor that it is a regular
/// file of the expected length.
pub(crate) fn open(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(NO_FOLLOW_NONBLOCK)
        .open(path)
}
