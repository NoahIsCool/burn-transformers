//! Checks of the language layout decision on byte strings.

use proptest::prelude::*;

use super::*;

/// Decides for `names` with a short prefix and a short embedding name.
fn decided(names: &[&[u8]]) -> Result<LanguageNamespace, NamespaceFault> {
    layout_of(names, b"wrapped.", b"embed")
}

/// Each of the four combinations has its own answer, wherever the deciding names stand.
#[test]
fn the_decision_covers_all_four_combinations() {
    let wrapped = &b"wrapped.embed"[..];
    let embedding = &b"embed"[..];
    let other = &b"head"[..];
    for names in [vec![wrapped], vec![wrapped, other], vec![other, wrapped]] {
        assert_eq!(decided(&names), Ok(LanguageNamespace::Wrapped));
    }
    for names in [
        vec![embedding],
        vec![embedding, other],
        vec![other, embedding],
    ] {
        assert_eq!(decided(&names), Ok(LanguageNamespace::TextOnly));
    }
    for names in [vec![], vec![other], vec![other, other]] {
        assert_eq!(decided(&names), Err(NamespaceFault::Neither));
    }
    for names in [
        vec![wrapped, embedding],
        vec![embedding, other, wrapped],
        vec![wrapped, wrapped, embedding, other],
    ] {
        assert_eq!(decided(&names), Err(NamespaceFault::Both));
    }
}

/// The prefix alone is a wrapped name; a shorter name or a longer embedding decides nothing.
#[test]
fn near_misses_belong_to_no_layout() {
    assert_eq!(decided(&[b"wrapped."]), Ok(LanguageNamespace::Wrapped));
    for near_miss in [&b"wrapped"[..], b"xwrapped.", b"embed.", b"embe", b""] {
        assert_eq!(decided(&[near_miss]), Err(NamespaceFault::Neither));
    }
}

proptest! {
    /// The decision depends only on which names occur, not on their order.
    #[test]
    fn the_decision_is_about_which_names_occur(
        names in proptest::collection::vec(proptest::collection::vec(0_u8..3, 0..4), 0..8),
        prefix in proptest::collection::vec(0_u8..3, 0..3),
        embedding in proptest::collection::vec(0_u8..3, 0..4),
    ) {
        let wrapped = names.iter().any(|name| name.starts_with(&prefix));
        let text_only = names.contains(&embedding);
        let expected = match (wrapped, text_only) {
            (true, false) => Ok(LanguageNamespace::Wrapped),
            (false, true) => Ok(LanguageNamespace::TextOnly),
            (false, false) => Err(NamespaceFault::Neither),
            (true, true) => Err(NamespaceFault::Both),
        };
        let mut bytes: Vec<_> = names.iter().map(Vec::as_slice).collect();
        prop_assert_eq!(layout_of(&bytes, &prefix, &embedding), expected);
        bytes.reverse();
        prop_assert_eq!(layout_of(&bytes, &prefix, &embedding), expected);
    }
}
