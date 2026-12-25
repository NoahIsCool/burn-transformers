//! The prepared list must select exactly the keys that its matchers select.

use proptest::prelude::*;

use super::*;

/// Exact names select one key and prefixes select every extension of theirs.
#[test]
fn exact_names_and_prefixes_select_their_keys() {
    let matchers = [
        KeyMatcher::exact("model.layers.1.inv_freq"),
        KeyMatcher::prefix("model.layers.61."),
        KeyMatcher::prefix("visual."),
    ];
    let list = Allowlist::new(&matchers);
    for key in [
        "model.layers.1.inv_freq",
        "model.layers.61.enorm.weight",
        "visual.",
        "visual.blocks.0",
    ] {
        assert!(list.contains(key), "{key}");
    }
    for key in [
        "",
        "model.layers.1.inv_freq.weight",
        "model.layers.1.inv",
        "model.layers.610.enorm.weight",
        "model.layers.6",
        "visua",
        "zebra",
    ] {
        assert!(!list.contains(key), "{key}");
    }
}

/// An empty list selects nothing.
#[test]
fn an_empty_list_selects_nothing() {
    assert!(!Allowlist::new(&[]).contains("model.norm.weight"));
}

/// A prefix that extends another one does not hide it.
///
/// Without dropping the longer prefix, `ab` would be the only one compared
/// with `ac`, although `a` selects it.
#[test]
fn nested_prefixes_keep_the_shortest() {
    let matchers = ["ab", "a", "abc", "b", "a"].map(KeyMatcher::prefix);
    let list = Allowlist::new(&matchers);
    assert_eq!(list.prefixes, ["a", "b"]);
    assert!(list.contains("ac"));
}

/// Generates short keys over three letters, so that prefixes meet often.
fn key() -> impl Strategy<Value = String> {
    "[abc]{0,4}"
}

proptest! {
    /// The prepared list agrees with asking every matcher in turn.
    #[test]
    fn lookups_agree_with_every_single_matcher(
        entries in prop::collection::vec((any::<bool>(), key()), 0..8),
        keys in prop::collection::vec(key(), 1..16),
    ) {
        let matchers: Vec<_> = entries
            .into_iter()
            .map(|(exact, key)| if exact { KeyMatcher::exact(key) } else { KeyMatcher::prefix(key) })
            .collect();
        let list = Allowlist::new(&matchers);
        for key in keys {
            let expected = matchers.iter().any(|matcher| matcher.matches(&key));
            prop_assert_eq!(list.contains(&key), expected, "{} in {:?}", key, matchers);
        }
    }
}
