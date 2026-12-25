//! Tests of the ZIP directory parser on complete, very large, and malformed archives.

use proptest::prelude::*;

use super::{
    super::test_support::{Packed, end_records, zip, zip64_extra},
    *,
};

/// Reads the directory of an archive in memory.
fn members(archive: &[u8]) -> Result<Vec<Member>, Refusal> {
    let length = archive.len() as u64;
    let tail = &archive[archive.len().saturating_sub(TAIL as usize)..];
    let directory = locate_directory(tail, length)?;
    let bytes = &archive[directory.offset as usize..][..directory.size as usize];
    parse_directory(bytes, directory)
}

/// Reads one member's data after checking its own header.
fn data<'a>(archive: &'a [u8], member: &Member) -> Result<&'a [u8], Refusal> {
    let place = &archive[member.header as usize..member.limit as usize];
    // As in `NpzArchive::open`, a header must fit into the member's place.
    let header = header_length(place)
        .and_then(|length| place.get(..length))
        .ok_or("truncated")?;
    let start = data_start(header, member)? as usize;
    Ok(&archive[start..][..member.compressed as usize])
}

/// Two members with different encodings.
fn example() -> Vec<Packed> {
    vec![
        Packed::new("weights.npy", b"stored bytes"),
        Packed::deflated("bias.npy", &[7; 300]),
    ]
}

/// An archive whose directory entries were changed after writing it.
fn with_entries(change: impl Fn(usize, &mut Vec<u8>)) -> Vec<u8> {
    let (mut archive, mut directory) = (Vec::new(), Vec::new());
    for (index, member) in example().iter().enumerate() {
        let mut entry = member.entry(archive.len() as u64);
        change(index, &mut entry);
        directory.extend(entry);
        archive.extend(member.header());
        archive.extend(&member.data);
    }
    let place = [2, directory.len() as u64, archive.len() as u64];
    archive.extend(directory);
    archive.extend(end_records(place));
    archive
}

/// Names, encodings, sizes, and places of a stored and a deflated member are read.
#[test]
fn members_are_listed_with_their_places() {
    let archive = zip(&example());
    let members = members(&archive).unwrap();
    assert_eq!(members.len(), 2);
    assert_eq!(members[0].name, "weights.npy");
    assert_eq!(members[0].method, Method::Stored);
    assert_eq!((members[0].size, members[0].compressed), (12, 12));
    assert_eq!(members[0].header, 0);
    assert_eq!(members[0].limit, members[1].header);
    assert_eq!(data(&archive, &members[0]).unwrap(), b"stored bytes");
    assert_eq!(members[1].method, Method::Deflated);
    assert_eq!(members[1].size, 300);
    assert_eq!(data(&archive, &members[1]).unwrap(), example()[1].data);
}

/// An empty archive has an empty directory.
#[test]
fn an_archive_without_members_is_valid() {
    assert_eq!(members(&zip(&[])).unwrap(), []);
}

/// Members are returned in the order of their data, whatever the order of the directory.
#[test]
fn data_may_be_stored_in_another_order_than_listed() {
    // Entries sorted by name, data in the order of writing.
    let [first, second] = example().try_into().unwrap();
    let second_header = (first.header().len() + first.data.len()) as u64;
    let data = [
        first.header(),
        first.data.clone(),
        second.header(),
        second.data.clone(),
    ]
    .concat();
    let directory = [second.entry(second_header), first.entry(0)].concat();
    let records = end_records([2, directory.len() as u64, data.len() as u64]);
    let archive = [data, directory, records].concat();
    let members = members(&archive).unwrap();
    assert_eq!(members[0].name, "weights.npy");
    assert_eq!(members[1].name, "bias.npy");
}

/// The published archive of `gemma-scope-9b-pt-res/layer_20/width_1m` has 30 GB:
/// the first member has large sizes, the last one also a large offset.
#[test]
fn places_beyond_four_gibibytes_come_from_zip64_fields() {
    let huge = 15_032_385_664_u64;
    let entry = |name: &str, size: u64, offset: u64| {
        let packed = Packed {
            size,
            ..Packed::new(name, &[])
        };
        // `Packed` takes the encoded size from its data, so both large values are patched in.
        let mut entry = packed.entry(offset);
        let extra = [
            vec![size, size],
            (offset > 0).then_some(vec![offset]).unwrap_or_default(),
        ];
        let extra = zip64_extra(&extra.concat());
        entry[20..28].fill(0xFF);
        entry[30..32].copy_from_slice(&(extra.len() as u16).to_le_bytes());
        entry.truncate(46 + name.len());
        entry.extend(extra);
        entry
    };
    let second = huge + 100;
    let directory = [
        entry("W_dec.npy", huge, 0),
        entry("W_enc.npy", huge, second),
    ]
    .concat();
    let place = Directory {
        entries: 2,
        size: directory.len() as u64,
        offset: second + huge + 100,
    };
    let length = place.offset + place.size + TAIL;
    let records = end_records([place.entries, place.size, place.offset]);
    assert_eq!(records.len() as u64, TAIL);
    assert_eq!(locate_directory(&records, length), Ok(place));
    let members = parse_directory(&directory, place).unwrap();
    assert_eq!(members[1].header, second);
    assert_eq!((members[1].size, members[1].compressed), (huge, huge));
    assert_eq!(members[1].limit, place.offset);
}

/// Comments, several disks, trailing bytes, and truncated files are not ZIP files of NumPy.
#[test]
fn a_file_that_does_not_end_with_a_plain_end_record_is_refused() {
    let archive = zip(&example());
    let end = archive.len() - 22;
    let changed = |at: usize, value: u8| {
        let mut archive = archive.clone();
        archive[end + at] = value;
        members(&archive).unwrap_err()
    };
    let expected = "it does not end with the end record of a ZIP file without comment";
    // Signature, disk number, disk of the directory, comment length.
    for at in [0, 4, 6, 20] {
        assert_eq!(changed(at, 9), expected, "byte {at}");
    }
    // Entries on this disk differ from all entries.
    assert_eq!(changed(8, 9), expected);
    assert_eq!(members(&archive[..end]).unwrap_err(), expected);
    assert_eq!(members(b"").unwrap_err(), expected);
    assert_eq!(
        members(&[archive.as_slice(), b"\0"].concat()).unwrap_err(),
        expected
    );
}

/// Bytes between the directory and the end record could hide a second directory.
#[test]
fn a_gap_before_the_end_record_is_refused() {
    let archive = zip(&example());
    let end = archive.len() - 22;
    let expected = "its directory does not end where the end record begins";
    let gap = [&archive[..end], b"gap", &archive[end..]].concat();
    assert_eq!(members(&gap).unwrap_err(), expected);
    let mut moved = archive.clone();
    moved[end + 16] += 1;
    assert_eq!(members(&moved).unwrap_err(), expected);
}

/// The number of entries must be the one that the end record states.
#[test]
fn a_directory_that_contradicts_its_end_record_is_refused() {
    let mut archive = zip(&example());
    let end = archive.len() - 22;
    archive[end + 8] = 3;
    archive[end + 10] = 3;
    assert_eq!(
        members(&archive).unwrap_err(),
        "its directory has another number of entries than the end record says"
    );
}

/// Every changed field of an entry that NumPy never writes is refused with its reason.
#[test]
fn unsupported_entries_are_refused() {
    let truncated = "its directory has a truncated or unsupported entry";
    let features =
        "it uses ZIP features (such as encryption or streaming) that `numpy.savez` does not";
    for (at, value, expected) in [
        (0, 0, truncated),    // signature
        (28, 200, truncated), // name beyond the directory
        (32, 1, truncated),   // comment
        (34, 1, truncated),   // another disk
        (8, 1, features),     // encrypted
        (8, 8, features),     // sizes after the data
        (10, 12, "a member is neither stored nor deflated"),
        (20, 13, "a member's size is impossible for its encoding"),
        (46, 0xFF, "a member's name is not UTF-8"),
    ] {
        let archive = with_entries(|index, entry| {
            if index == 0 {
                entry[at] = value;
            }
        });
        assert_eq!(members(&archive).unwrap_err(), expected, "byte {at}");
    }
}

/// A size beyond the largest expansion of DEFLATE is refused before anything is allocated.
#[test]
fn a_deflated_member_cannot_promise_more_than_deflate_can_expand() {
    let archive = with_entries(|index, entry| {
        if index == 1 {
            entry[24..28].copy_from_slice(&u32::MAX.wrapping_sub(1).to_le_bytes());
        }
    });
    assert_eq!(
        members(&archive).unwrap_err(),
        "a member's size is impossible for its encoding"
    );
}

/// Two members may share neither a name nor bytes.
#[test]
fn repeated_names_and_overlapping_members_are_refused() {
    let member = Packed::new("same.npy", b"1");
    assert_eq!(
        members(&zip(&[member.clone(), member])).unwrap_err(),
        "two members have the same name"
    );
    // The second member claims the first one's place.
    let archive = with_entries(|index, entry| {
        if index == 1 {
            entry[42..46].fill(0);
        }
    });
    assert_eq!(members(&archive).unwrap_err(), "its members overlap");
}

/// Members must lie before the directory.
#[test]
fn members_that_reach_into_the_directory_are_refused() {
    let archive = with_entries(|index, entry| {
        if index == 1 {
            entry[44] = 1;
        }
    });
    assert_eq!(members(&archive).unwrap_err(), "its members overlap");
}

/// An extra field replaces the saturated 32-bit values, and nothing else.
#[test]
fn zip64_fields_must_supply_exactly_the_saturated_values() {
    let wide = u64::from(u32::MAX);
    assert_eq!(widen([1, 2], &[]), Some([1, 2]));
    assert_eq!(widen([wide, 2], &zip64_extra(&[7])), Some([7, 2]));
    assert_eq!(widen([wide, wide], &zip64_extra(&[7, 8])), Some([7, 8]));
    // Too few, too many, missing, and two of them.
    assert_eq!(widen([wide, wide], &zip64_extra(&[7])), None);
    assert_eq!(widen([wide, 2], &zip64_extra(&[7, 8])), None);
    assert_eq!(widen([wide], &[]), None);
    let twice = [zip64_extra(&[7]), zip64_extra(&[7])].concat();
    assert_eq!(widen([wide], &twice), None);
    // Other fields are skipped, but must be complete.
    let unknown = [&[0x55, 0x54, 1, 0, 9], zip64_extra(&[7]).as_slice()].concat();
    assert_eq!(widen([wide], &unknown), Some([7]));
    assert_eq!(widen([1], &[0x55, 0x54, 4, 0, 9]), None);
    assert_eq!(widen([1], &[0x55]), None);
}

/// Both descriptions of a member must agree in every field.
#[test]
fn a_member_header_that_contradicts_the_directory_is_refused() {
    let archive = zip(&example());
    let member = members(&archive).unwrap().remove(0);
    let length = header_length(&archive).unwrap();
    let header = &archive[..length];
    assert_eq!(data_start(header, &member), Ok(length as u64));
    // Signature, flags, method, checksum, name, and both sizes.
    for at in [0, 6, 8, 14, 30, 45, 53] {
        let mut changed = header.to_vec();
        changed[at] ^= 1;
        assert_eq!(
            data_start(&changed, &member),
            Err("a member's own header contradicts the directory"),
            "byte {at}"
        );
    }
    assert_eq!(header_length(&header[..20]), None);
}

/// The data must fit between the member's own header and the next member.
#[test]
fn a_member_header_cannot_push_the_data_over_the_next_member() {
    let archive = zip(&example());
    let mut member = members(&archive).unwrap().remove(0);
    let length = header_length(&archive).unwrap();
    member.limit = length as u64 + member.compressed - 1;
    assert_eq!(
        data_start(&archive[..length], &member),
        Err("its members overlap")
    );
}

proptest! {
    /// End records of any size are understood, and only for the right file length.
    #[test]
    fn end_records_locate_directories_of_any_size(
        entries in prop_oneof![0..5_u64, 0xFFFD..0x1_0002_u64],
        size in prop_oneof![0..9_u64, 0xFFFF_FFFD..0x1_0000_0003_u64],
        offset in prop_oneof![0..9_u64, 0xFFFF_FFFD..0x1_0000_0003_u64, Just(1 << 45)],
        shift in 1..200_u64,
    ) {
        let records = end_records([entries, size, offset]);
        // The parser gets the last bytes of the file; the rest is arbitrary.
        let filler = (TAIL as usize - records.len()).min((offset + size) as usize);
        let tail = [vec![0; filler], records.clone()].concat();
        let length = offset + size + records.len() as u64;
        prop_assert_eq!(
            locate_directory(&tail, length),
            Ok(Directory { offset, size, entries })
        );
        prop_assert!(locate_directory(&tail, length + shift).is_err());
    }

    /// Damaged archives give an error or a list, never a panic.
    #[test]
    fn damaged_directories_never_panic(
        changes in prop::collection::vec((any::<prop::sample::Index>(), any::<u8>()), 1..6),
        length in any::<prop::sample::Index>(),
    ) {
        let mut archive = zip(&example());
        for (at, value) in changes {
            let at = at.index(archive.len());
            archive[at] = value;
        }
        let directory = 0..archive.len();
        if let Ok(members) = members_bounded(&archive) {
            for member in members {
                prop_assert!(member.limit <= archive.len() as u64);
                let _ = data(&archive, &member);
            }
        }
        let truncated = &archive[..length.index(directory.end)];
        let _ = members_bounded(truncated);
        let place = Directory { offset: 0, size: truncated.len() as u64, entries: 1 };
        let _ = parse_directory(truncated, place);
        let _ = header_length(truncated);
    }
}

/// [`members`] for archives whose end record may point anywhere.
fn members_bounded(archive: &[u8]) -> Result<Vec<Member>, Refusal> {
    let tail = &archive[archive.len().saturating_sub(TAIL as usize)..];
    let directory = locate_directory(tail, archive.len() as u64)?;
    // Located directories always lie inside the file.
    let start = usize::try_from(directory.offset).unwrap();
    let bytes = &archive[start..][..usize::try_from(directory.size).unwrap()];
    parse_directory(bytes, directory)
}
