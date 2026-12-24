//! Python patterns over module names, and the constructs that are refused.

use super::*;

/// Names of modules that the patterns below are tried on.
const MODULES: [&str; 5] = [
    "model.layers.0.self_attn.q_proj",
    "model.layers.1.self_attn.v_proj",
    "model.layers.11.mlp.down_proj",
    "q_proj",
    "lm_head",
];

/// Returns the positions in [`MODULES`] that a pattern matches.
fn matched(pattern: Result<Pattern, String>) -> Vec<usize> {
    let pattern = pattern.unwrap();
    (0..MODULES.len())
        .filter(|&module| pattern.matches(MODULES[module]))
        .collect()
}

/// `target_modules` patterns match the whole name.
///
/// The expected positions come from Python's `re.fullmatch`.
#[test]
fn target_patterns_match_whole_names() {
    for (python, expected) in [
        (r".*\.(q|v)_proj", vec![0, 1]),
        (r"model\.layers\.\d+\.self_attn\.[qv]_proj", vec![0, 1]),
        (r"model\.layers\.[0-9]\..*", vec![0, 1]),
        ("q_proj", vec![3]),
        ("lm_head|q_proj", vec![3, 4]),
        (r"(?i).*Q_PROJ", vec![0, 3]),
        (r".*layers\.(?P<index>1)\.\w+\..+", vec![1]),
        ("nothing", vec![]),
    ] {
        assert_eq!(matched(Pattern::whole(python)), expected, "{python}");
    }
}

/// Keys of `rank_pattern` match the end of a name that begins after a dot.
///
/// The expected positions come from Python's `re.match(rf"(.*\.)?({key})$", name)`.
#[test]
fn exception_patterns_match_endings() {
    for (python, expected) in [
        ("q_proj", vec![0, 3]),
        ("_proj", vec![]),
        (r"self_attn\.v_proj", vec![1]),
        (r"layers\.1\..*", vec![1]),
        (r"model.layers.0.self_attn.q_proj", vec![0]),
        // The alternation belongs to the key, not to the whole expression.
        ("q_proj|head", vec![0, 3]),
        (r"^model\.layers\.0\.self_attn\.q_proj", vec![0]),
    ] {
        assert_eq!(matched(Pattern::ending(python)), expected, "{python}");
    }
}

/// Constructs without a faithful translation are refused with a reason.
#[test]
fn different_constructs_are_refused() {
    for (python, reason) in [
        ("[a[b]", "bracket"),
        ("[[:alpha:]]", "bracket"),
        ("[a-z&&[^q]]", "doubled operator"),
        ("[a--b]", "doubled operator"),
        ("[a~~b]", "doubled operator"),
        ("a*+b", "possessive"),
        ("a++", "possessive"),
        ("a?+", "possessive"),
        ("a{2}+", "possessive"),
        (r"\<layers\>", "angle bracket"),
        (r"\b{start}", "word boundary"),
        // These do not compile at all.
        ("(?!lm_head).*", "look-around"),
        ("(?<=q)_proj", "look-around"),
        (r"(q)\1", "backreferences"),
        ("(", "unclosed group"),
    ] {
        for compiled in [Pattern::whole(python), Pattern::ending(python)] {
            let error = compiled.unwrap_err();
            assert!(error.contains(reason), "{python}: {error}");
        }
    }
}

/// Look-alikes of the refused constructs keep their common meaning.
#[test]
fn similar_constructs_are_accepted() {
    for (python, name) in [
        (r"a\++", "a++"),
        (r"\[a\]", "[a]"),
        ("[]a]+", "]a"),
        ("[^]a]", "b"),
        (r"[\[x]", "["),
        ("[+*]+", "*+"),
        ("[a-c]-d", "b-d"),
        ("x&&y", "x&&y"),
        (r"a\\+", r"a\\"),
        (r"\bq\b", "q"),
    ] {
        assert!(Pattern::whole(python).unwrap().matches(name), "{python}");
    }
}
