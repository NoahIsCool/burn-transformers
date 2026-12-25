//! Checks of the language layout decision on byte strings.

use proptest::prelude::*;

use super::*;

/// Reads names in order and returns what was seen.
fn read(names: &[Vec<u8>], prefix: &[u8], embedding: &[u8]) -> Sightings {
    names.iter().fold(NONE_SEEN, |seen, name| {
        observe(seen, name, prefix, embedding)
    })
}

/// A name sets only the flag of its own layout, and an old flag is never cleared.
#[test]
fn a_name_only_adds_its_own_layout() {
    let observed = |seen, name: &[u8]| observe(seen, name, b"wrapped.", b"embed");
    let wrapped = observed(NONE_SEEN, b"wrapped.embed");
    assert_eq!((wrapped.wrapped, wrapped.text_only), (true, false));
    let both = observed(wrapped, b"embed");
    assert_eq!((both.wrapped, both.text_only), (true, true));
    assert_eq!(observed(both, b"other"), both);
    // The prefix alone counts as a wrapped name, a shorter name or a longer embedding does not.
    assert!(observed(NONE_SEEN, b"wrapped.").wrapped);
    for near_miss in [&b"wrapped"[..], b"xwrapped.", b"embed.", b"embe", b""] {
        assert_eq!(observed(NONE_SEEN, near_miss), NONE_SEEN);
    }
}

/// Each of the four combinations has its own verdict.
#[test]
fn verdicts_cover_all_four_combinations() {
    let decided = |wrapped, text_only| verdict(Sightings { wrapped, text_only });
    assert_eq!(decided(true, false), Ok(LanguageNamespace::Wrapped));
    assert_eq!(decided(false, true), Ok(LanguageNamespace::TextOnly));
    assert_eq!(decided(false, false), Err(NamespaceFault::Neither));
    assert_eq!(decided(true, true), Err(NamespaceFault::Both));
}

proptest! {
    /// The flags are existence statements over all names, so their order does not matter.
    #[test]
    fn flags_say_which_layouts_occur(
        names in proptest::collection::vec(proptest::collection::vec(0_u8..3, 0..4), 0..8),
        prefix in proptest::collection::vec(0_u8..3, 0..3),
        embedding in proptest::collection::vec(0_u8..3, 0..4),
    ) {
        let seen = read(&names, &prefix, &embedding);
        prop_assert_eq!(seen.wrapped, names.iter().any(|name| name.starts_with(&prefix)));
        prop_assert_eq!(seen.text_only, names.contains(&embedding));
        let mut backwards = names;
        backwards.reverse();
        prop_assert_eq!(read(&backwards, &prefix, &embedding), seen);
    }
}
