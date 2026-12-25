//! Python patterns over module names, the constructs that are refused, and their cost.

use proptest::prelude::*;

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
        assert_eq!(
            matched(Compiler::default().whole(python)),
            expected,
            "{python}"
        );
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
        assert_eq!(
            matched(Compiler::default().ending(python)),
            expected,
            "{python}"
        );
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
        ("(?<kind>q|v)_proj", "without P"),
        ("(?x)q_proj # the queries", "verbose"),
        ("(?i-x:q)_proj", "verbose"),
        // These do not compile at all.
        ("(?!lm_head).*", "look-around"),
        ("(?<=q)_proj", "look-around"),
        (r"(q)\1", "backreferences"),
        ("(", "unclosed group"),
        ("(?P<kind", "group"),
        (r"a\", "unclosed group"),
        ("a)|(b", "closing parenthesis"),
        ("(a))", "closing parenthesis"),
    ] {
        let mut compiler = Compiler::default();
        for compiled in [compiler.whole(python), compiler.ending(python)] {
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
        ("(?i:Q)", "q"),
        ("(?P<x>q)", "q"),
        ("[(?x)]+", "(x)"),
        ("[)]", ")"),
        (r"\)", ")"),
    ] {
        let pattern = Compiler::default().whole(python).unwrap();
        assert!(pattern.matches(name), "{python}");
    }
}

/// Groups lose their numbers and names, and nothing else changes.
#[test]
fn groups_do_not_capture() {
    for (python, engine) in [
        ("(q|v)_proj", "(?:q|v)_proj"),
        ("((a)(b))", "(?:(?:a)(?:b))"),
        ("(?P<kind>q|v)_(proj)", "(?:q|v)_(?:proj)"),
        ("(?i:a)(b)", "(?i:a)(?:b)"),
        (r"\(a\)", r"\(a\)"),
        ("[(]a[^](]", "[(]a[^](]"),
        ("é(é)é", "é(?:é)é"),
        ("", ""),
    ] {
        assert_eq!(translated(python).as_deref(), Ok(engine), "{python}");
    }
}

/// The number of a layer is the only group, so the name of its list cannot have one.
#[test]
fn layer_numbers_are_read_behind_the_list() {
    let mut compiler = Compiler::default();
    let layer = compiler.layer("(?:layers|h)").unwrap();
    assert_eq!(layer.number("model.layers.12.mlp"), Some(12));
    assert_eq!(layer.number("model.layers.mlp"), None);
    // The alternatives are `.*\.h` and `layers\.(\d+)\.`, both at the start of the name.
    let layer = compiler.layer("h|layers").unwrap();
    for (name, expected) in [
        ("layers.3.mlp", Some(3)),
        ("model.h.3.mlp", None),
        ("model.layers.3.mlp", None),
    ] {
        assert_eq!(layer.number(name), expected, "{name}");
    }
    assert_eq!(compiler.ending("layers").unwrap().number("layers"), None);
    let error = compiler.layer("(layers|h)").unwrap_err();
    assert!(error.contains("first group"), "{error}");
}

/// The written-out length multiplies all counts, which is never too small.
#[test]
fn repetitions_are_written_out() {
    for (python, length) in [
        ("abc", 3),
        ("a{3}", 12),
        ("a{2,5}", 60),
        ("a{0,}", 5),
        ("(a{10}){20}", 2_200),
        (r"\d{ 7 }", 49),
        // Neither of these is a repetition that the engine accepts.
        ("a{b}", 4),
        ("a{99999999999999999999}", 23),
        ("a{4294967296}{4294967296}", usize::MAX),
    ] {
        assert_eq!(written_out(python), length, "{python}");
    }
}

/// Expressions share one allowance, however short they are written, and paths need none.
#[test]
fn expensive_expressions_are_refused() {
    let mut compiler = Compiler::default();
    let hostile = r"\w{180}";
    let accepted = (0..100)
        .take_while(|_| compiler.ending(hostile).is_ok())
        .count();
    assert_eq!(accepted, MAX_WRITTEN_OUT / written_out(hostile));
    let error = compiler.whole(hostile).unwrap_err();
    assert!(error.contains("8192 characters"), "{error}");
    for layer in 0..10_000 {
        let path = format!(r"^model\.layers\.{layer}\.mlp\.up_proj");
        assert!(matches!(compiler.ending(&path), Ok(Pattern::Plain(_))));
    }
}

proptest! {
    /// Paths compared character by character select what the engine selects.
    #[test]
    fn plain_endings_match_like_the_engine(
        path in r"\^?([ab.]|\\\.){0,6}",
        name in "[ab.\n]{0,8}",
    ) {
        let mut compiler = Compiler::default();
        let plain = compiler.ending(&path).unwrap();
        prop_assert!(matches!(plain, Pattern::Plain(_)));
        let engine = compiler.ending(&format!("({path})")).unwrap();
        prop_assert!(matches!(engine, Pattern::Expression(_)));
        prop_assert_eq!(plain.matches(&name), engine.matches(&name));
    }
}
