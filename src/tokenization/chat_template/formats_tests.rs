//! Tests of the printf field reader and the date numbers.

use proptest::prelude::*;

use super::*;

/// The conversions of `format` as text: key, width, precision, and the whole conversion.
fn fields(format: &str) -> Vec<(Option<&str>, &str, &str, Option<&str>)> {
    let bytes = format.as_bytes();
    let mut found = Vec::new();
    let mut position = 0;
    while let Some(field) = next_field(bytes, position) {
        let part = |(first, last): (usize, usize)| &format[first..last];
        found.push((
            field.key.map(part),
            part(field.width),
            part(field.precision),
            field.end.map(|end| &format[position..end]),
        ));
        position = field.end.unwrap_or(field.precision.1);
    }
    found
}

/// Every part of a conversion is found, and text and `%%` around it are not conversions.
#[test]
fn conversions_are_read_as_minijinja_reads_them() {
    assert_eq!(fields("plain 100%% text"), []);
    assert_eq!(fields("%s"), [(None, "", "", Some("%s"))]);
    assert_eq!(
        fields("a%% %-+ #012.34lf|%%%d"),
        [
            (None, "12", "34", Some("a%% %-+ #012.34lf")),
            (None, "", "", Some("|%%%d")),
        ]
    );
    assert_eq!(
        fields("%(name)5s%(n(1)).2f"),
        [
            (Some("name"), "5", "", Some("%(name)5s")),
            (Some("n(1"), "", "", None),
        ]
    );
    // A flag `0` is no width, a precision may be empty, and `%5%` has no letter.
    assert_eq!(fields("%00s"), [(None, "", "", Some("%00s"))]);
    assert_eq!(fields("%5.d"), [(None, "5", "", Some("%5.d"))]);
    assert_eq!(fields("%5%"), [(None, "5", "", None), (None, "", "", None)]);
    assert_eq!(fields("%"), [(None, "", "", None)]);
    // A key that never ends leaves nothing to format.
    assert_eq!(fields("%(name"), []);
    assert_eq!(fields("%s%(name"), [(None, "", "", Some("%s"))]);
}

/// Numbers are exact up to the largest one and saturate there.
#[test]
fn numbers_saturate() {
    let read = |digits: &str| number(digits.as_bytes(), (0, digits.len()));
    assert_eq!(read(""), 0);
    assert_eq!(read("0"), 0);
    assert_eq!(read("00123"), 123);
    assert_eq!(read(&usize::MAX.to_string()), usize::MAX);
    assert_eq!(read(&(usize::MAX - 1).to_string()), usize::MAX - 1);
    assert_eq!(read(&format!("{}0", usize::MAX)), usize::MAX);
    assert_eq!(read(&(usize::MAX as u128 + 1).to_string()), usize::MAX);
    assert_eq!(number(b"a12b", (1, 3)), 12);
}

/// The clock has two halves, the week starts on Sunday, and names exist for any numbers.
#[test]
fn date_numbers_are_exact() {
    let hours = (0..24).map(twelve_hour).collect::<Vec<_>>();
    let half = [12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    assert_eq!(hours, [half, half].concat());
    let days = (0..7).map(sunday_first).collect::<Vec<_>>();
    assert_eq!(days, [1, 2, 3, 4, 5, 6, 0]);
    assert_eq!(name_rows(6, 12), (6, 11));
    assert_eq!(name_rows(0, 1), (0, 0));
    for (weekday, month) in [(7, 13), (-1, 0), (i64::MIN, i64::MIN), (i64::MAX, i64::MAX)] {
        assert_eq!(name_rows(weekday, month), (0, 0));
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2048))]

    /// A conversion that MiniJinja formats is found, with its parts, wherever it stands.
    #[test]
    fn a_written_conversion_is_read_back(
        before in "([a-z ]|%%){0,8}",
        key in prop::option::of("[a-z(]{0,4}"),
        flags in "[-+ #0]{0,3}",
        width in prop::option::of(1_u32..100_000),
        precision in prop::option::of(prop::option::of(0_u32..100_000)),
        ending in "[hlL]?[dioxXeEfFgGcs]",
        after in "[a-z ]{0,8}",
    ) {
        let width = width.map_or(String::new(), |width| width.to_string());
        let digits = precision.map(|precision| precision.map_or(String::new(), |digits| digits.to_string()));
        let written = format!(
            "%{}{flags}{width}{}{ending}",
            key.as_ref().map_or(String::new(), |key| format!("({key})")),
            digits.as_ref().map_or(String::new(), |digits| format!(".{digits}")),
        );
        let format = format!("{before}{written}{after}");
        let field = next_field(format.as_bytes(), 0).unwrap();
        let part = |(first, last): (usize, usize)| &format[first..last];
        prop_assert_eq!(field.key.map(part), key.as_deref());
        prop_assert_eq!(part(field.width), width);
        prop_assert_eq!(part(field.precision), digits.unwrap_or_default());
        prop_assert_eq!(field.end, Some(before.len() + written.len()));
    }

    /// Any bytes are read to their end, one conversion after another.
    #[test]
    fn reading_always_ends(bytes in prop::collection::vec(prop::sample::select(b"%(). 019sdlh*x".to_vec()), 0..64)) {
        let mut position = 0;
        while let Some(field) = next_field(&bytes, position) {
            prop_assert!(position < field.precision.1 && field.precision.1 <= bytes.len());
            position = field.end.unwrap_or(field.precision.1);
        }
    }
}
