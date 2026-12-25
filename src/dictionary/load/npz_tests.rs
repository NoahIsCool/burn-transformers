//! Tests of NumPy archives as tensor sources.

use proptest::prelude::*;
use safetensors::Dtype;

use super::{
    super::test_support::{Folder, Packed, Stored, npy_header, refusal, zip},
    *,
};
use crate::{checkpoint::TensorDType, dictionary::test_support::uniform};

/// Arrays of every supported element type.
fn arrays() -> [Stored; 4] {
    [
        Stored::new("W", &[2, 3], &[1.0, -2.0, 0.5, 4.0, 0.0, -0.25]),
        Stored::new("half", &[2], &[0.5, -3.0]).with_dtype(Dtype::F16),
        Stored::new("double", &[1, 2], &[0.1, 1e300]).with_dtype(Dtype::F64),
        Stored::new("empty", &[0, 3], &[]),
    ]
}

/// The arrays as members of an archive.
fn packed(compressed: bool) -> Vec<Packed> {
    let pack = if compressed {
        Packed::deflated
    } else {
        Packed::new
    };
    arrays()
        .iter()
        .map(|array| pack(&format!("{}.npy", array.name), &array.npy()))
        .collect()
}

/// Opens an archive from memory.
fn open(archive: &[u8]) -> Result<(Folder, NpzArchive)> {
    let folder = Folder::new("dictionary");
    folder.write("params.npz", archive);
    let path = folder.path().join("params.npz");
    NpzArchive::open(&path, &ArtifactLimits::default()).map(|archive| (folder, archive))
}

/// Reads one array completely.
fn read(archive: &mut NpzArchive, name: &str) -> crate::checkpoint::Result<SourceTensor> {
    let source = PlannedSource::from(archive.manifest.tensor(name).unwrap());
    archive.read_tensor(&source)
}

/// Arrays of every element type survive both encodings bit for bit.
#[test]
fn stored_and_compressed_arrays_are_read_back() {
    for compressed in [false, true] {
        let (_folder, mut archive) = open(&zip(&packed(compressed))).unwrap();
        for array in arrays() {
            let expected = SourceTensor::new(
                &array.name,
                array
                    .shape
                    .iter()
                    .map(|extent| *extent as u64)
                    .collect::<Vec<_>>(),
                match array.dtype {
                    Dtype::F16 => TensorDType::F16,
                    Dtype::F64 => TensorDType::F64,
                    _ => TensorDType::F32,
                },
                array.bytes(),
            );
            assert_eq!(read(&mut archive, &array.name).unwrap(), expected.unwrap());
        }
    }
}

/// The archive looks to the planner like a SafeTensors file with the same tensors.
#[test]
fn the_inventory_describes_the_arrays_in_file_order() {
    let (folder, archive) = open(&zip(&packed(false))).unwrap();
    let manifest = archive.manifest();
    assert_eq!(manifest.root, folder.path());
    assert_eq!(manifest.tensors.len(), 4);
    assert_eq!(manifest.tensor("W").unwrap().data_offsets, [0, 24]);
    assert_eq!(manifest.tensor("half").unwrap().data_offsets, [24, 28]);
    assert_eq!(manifest.tensor("double").unwrap().data_offsets, [28, 44]);
    assert_eq!(manifest.tensor("empty").unwrap().data_offsets, [44, 44]);
    assert_eq!(manifest.shards[0].relative_path, "params.npz");
    assert_eq!(manifest.tensor_bytes, 44);
}

/// A changed element is an error for its array, and not for the others.
#[test]
fn damaged_elements_are_found_by_the_checksum() {
    let mut members = packed(false);
    let last = members[0].data.len() - 1;
    members[0].data[last] ^= 1;
    let (_folder, mut archive) = open(&zip(&members)).unwrap();
    let message = read(&mut archive, "W").unwrap_err().to_string();
    assert!(message.contains("does not match its checksum"), "{message}");
    assert!(read(&mut archive, "half").is_ok());
}

/// Data that expands to more or fewer bytes, or that is no DEFLATE stream, is an error.
#[test]
fn compressed_data_must_have_the_declared_length() {
    let array = &arrays()[0];
    let complete = array.npy();
    for contents in [
        &complete[..complete.len() - 4],
        &[complete.as_slice(), &[0; 4]].concat(),
    ] {
        let member = Packed {
            size: complete.len() as u64,
            ..Packed::deflated("W.npy", contents)
        };
        let (_folder, mut archive) = open(&zip(&[member])).unwrap();
        let message = read(&mut archive, "W").unwrap_err().to_string();
        assert!(
            message.contains("another length than declared"),
            "{message}"
        );
    }
    let mut garbage = Packed::deflated("W.npy", &complete);
    garbage.data.fill(0xFF);
    let message = refusal(open(&zip(&[garbage])));
    assert!(
        message.contains("array `W`: its header cannot be read"),
        "{message}"
    );
}

/// A small file cannot claim gigabytes, neither for one array nor for all together.
#[test]
fn arrays_that_expand_beyond_measure_are_refused_before_they_are_read() {
    /// F32 elements that are read from a file of any size.
    const HARMLESS: u64 = 1 << 24;
    // Incompressible, so that DEFLATE could have expanded it to the claimed size.
    let noise = Stored::vector("noise", &uniform(520, 25_000)).bytes();
    let array = |name: &str, elements: u64| {
        let header = npy_header(&format!(
            "{{'descr': '<f4', 'fortran_order': False, 'shape': ({elements},), }}"
        ));
        Packed {
            size: header.len() as u64 + 4 * elements,
            ..Packed::deflated(name, &[header, noise.clone()].concat())
        }
    };
    let open = |arrays: &[Packed]| open(&zip(arrays)).map(|_| ());
    let half = HARMLESS / 2;
    open(&[array("a.npy", HARMLESS)]).unwrap();
    open(&[array("a.npy", half), array("b.npy", half)]).unwrap();
    for arrays in [
        vec![array("a.npy", HARMLESS + 1)],
        vec![array("a.npy", half), array("b.npy", half + 1)],
    ] {
        let message = refusal(open(&arrays));
        assert!(
            message.contains("save them with `numpy.savez`"),
            "{message}"
        );
    }
}

/// The limit follows the size of the file once that is large.
#[test]
fn the_largest_payload_grows_with_the_file() {
    /// Bytes of one MiB.
    const MIB: u64 = 1 << 20;
    for (length, expected) in [
        (0, 64 * MIB),
        (4 * MIB, 64 * MIB),
        (4 * MIB + 1, 64 * MIB + 16),
        (u64::MAX, u64::MAX),
    ] {
        assert_eq!(largest_payload(length), expected);
    }
}

/// A plan whose shapes or names differ from the open file is not executed.
#[test]
fn a_plan_for_another_archive_is_refused() {
    let (_folder, mut archive) = open(&zip(&packed(false))).unwrap();
    let mut source = PlannedSource::from(archive.manifest.tensor("W").unwrap());
    source.shape = vec![3, 2];
    assert!(matches!(
        archive.read_tensor(&source),
        Err(CheckpointError::PlanManifestMismatch { .. })
    ));
    source.name = "other".to_owned();
    assert!(matches!(
        archive.read_tensor(&source),
        Err(CheckpointError::PlanManifestMismatch { tensor, .. }) if tensor == "other"
    ));
}

/// Members that are not arrays, arrays of another size or type, and other files are refused.
#[test]
fn archives_of_other_things_are_refused() {
    let array = arrays()[0].npy();
    for (members, expected) in [
        (
            vec![Packed::new("notes.txt", b"hello")],
            "member `notes.txt` is not an array",
        ),
        (
            vec![Packed::new("a.npy", b"PK")],
            "array `a`: its header cannot be read",
        ),
        (
            vec![Packed::new("a.npy", b"\x80\x04 pickle")],
            "array `a`: it is not a NumPy array",
        ),
        (
            vec![Packed::new("a.npy", &array[..array.len() - 1])],
            "array `a`: its shape does not match its size",
        ),
        (
            vec![Packed::new(
                "a.npy",
                &Stored::new("a", &[1], &[1.0]).with_dtype(Dtype::I64).npy(),
            )],
            "array `a`: its element type `<i8`",
        ),
    ] {
        let message = refusal(open(&zip(&members)));
        assert!(message.contains(expected), "{message}");
    }
    let message = refusal(open(
        b"\x80\x04\x95 a pickle that is long enough to have an end record",
    ));
    assert!(message.contains("this is not a NumPy archive"), "{message}");
}

/// A header that claims the bytes of the next member is an error, not an out-of-bounds read.
#[test]
fn a_member_header_longer_than_its_place_is_refused() {
    let mut archive = zip(&[Packed::new("a.npy", &arrays()[0].npy())]);
    archive[28] += 1; // length of the extra field
    let message = refusal(open(&archive));
    assert!(message.contains("contradicts the directory"), "{message}");
    archive[29] = 0xFF; // beyond the next member
    let message = refusal(open(&archive));
    assert!(
        message.contains("array `a`: its header is truncated"),
        "{message}"
    );
}

/// The caller's limits, folders, and missing files are checked before any array is read.
#[test]
fn limits_and_irregular_files_are_checked_first() {
    let folder = Folder::new("dictionary");
    folder.write("params.npz", zip(&packed(false)));
    let path = folder.path().join("params.npz");
    let open = |limits: ArtifactLimits| refusal(NpzArchive::open(&path, &limits));
    let defaults = ArtifactLimits::default;
    let too_many = ArtifactLimits {
        max_tensors: 3,
        ..defaults()
    };
    assert!(open(too_many).contains("exceeds the configured limits"));
    let too_long = ArtifactLimits {
        max_index_bytes: 100,
        ..defaults()
    };
    assert!(open(too_long).contains("exceeds the configured limits"));
    let too_deep = ArtifactLimits {
        max_rank: 1,
        ..defaults()
    };
    assert!(open(too_deep).contains("array `W`: it has too many axes"));
    let message = refusal(NpzArchive::open(folder.path(), &defaults()));
    assert!(message.contains("it is not a regular file"), "{message}");
    assert!(matches!(
        NpzArchive::open(&folder.path().join("other.npz"), &defaults()),
        Err(Error::Io { .. })
    ));
}

/// Every byte of a small archive is checked, or does not matter.
///
/// The bytes that do not matter are times, versions, and file attributes.
#[test]
fn no_single_changed_byte_yields_other_values() {
    let members = [&packed(false)[1], &packed(true)[0]].map(Clone::clone);
    let archive = zip(&members);
    let folder = Folder::new("dictionary");
    let path = folder.path().join("params.npz");
    let contents = || -> Option<Vec<(String, SourceTensor)>> {
        let mut archive = NpzArchive::open(&path, &ArtifactLimits::default()).ok()?;
        let names: Vec<_> = archive.arrays.keys().cloned().collect();
        names
            .into_iter()
            .map(|name| read(&mut archive, &name).ok().map(|tensor| (name, tensor)))
            .collect()
    };
    folder.write("params.npz", &archive);
    let original = contents().unwrap();
    let mut harmless = 0;
    for at in 0..archive.len() {
        for change in [0x01, 0x80] {
            let mut damaged = archive.clone();
            damaged[at] ^= change;
            folder.write("params.npz", &damaged);
            if let Some(found) = contents() {
                assert_eq!(found, original, "byte {at} changed the values unnoticed");
                harmless += 1;
            }
        }
    }
    assert!(harmless > 0, "times and versions are not checked");
}

proptest! {
    /// Any arrays survive both encodings.
    #[test]
    fn arrays_round_trip(
        rows in 0..5_usize,
        columns in 1..5_usize,
        seed in any::<u64>(),
        compressed in any::<bool>(),
    ) {
        let values = uniform(seed, rows * columns);
        let array = Stored::new("a", &[rows, columns], &values);
        let pack = if compressed { Packed::deflated } else { Packed::new };
        let (_folder, mut archive) = open(&zip(&[pack("a.npy", &array.npy())])).unwrap();
        let expected = SourceTensor::new(
            "a",
            vec![rows as u64, columns as u64],
            TensorDType::F32,
            array.bytes(),
        );
        prop_assert_eq!(read(&mut archive, "a").unwrap(), expected.unwrap());
    }
}
