//! Operator-guard tests: exact rewrites, MiniJinja precedence, failure policy, and the nesting limit.

use proptest::prelude::*;

use super::lexer::{number_end, string_end};
use super::*;

/// Stack of the threads that must survive every accepted template: half of a spawned thread's.
const SMALL_STACK: usize = 1024 * 1024;

/// Runs `job` on a thread with [`SMALL_STACK`]; an overflow aborts the test process.
pub(super) fn on_small_stack<T: Send + 'static>(job: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new()
        .stack_size(SMALL_STACK)
        .spawn(job)
        .unwrap()
        .join()
        .unwrap()
}

/// Rewrites `source`, panicking on a guard error.
fn guarded(source: &str) -> String {
    guard_operators(source)
        .unwrap_or_else(|error| panic!("{source}: {error}"))
        .into_owned()
}

/// Every guarded operator becomes a bounded filter with MiniJinja's precedence.
#[test]
fn operators_become_bounded_filters_with_minijinja_precedence() {
    let cases = [
        ("{{ a + b }}", "{{ a|__bounded_add(b) }}"),
        ("{{ a ~ b }}", "{{ a|__bounded_concat(b) }}"),
        ("{{ a * b }}", "{{ a|__bounded_mul(b) }}"),
        // Same-precedence chains become left-to-right filter chains.
        (
            "{{ a + b + c }}",
            "{{ a|__bounded_add(b)|__bounded_add(c) }}",
        ),
        // An unguarded operator of the same level is parenthesized first.
        ("{{ a - b + c }}", "{{ (a - b)|__bounded_add(c) }}"),
        ("{{ a + b - c }}", "{{ a|__bounded_add(b) - c }}"),
        ("{{ x ** y * z }}", "{{ (x ** y)|__bounded_mul(z) }}"),
        ("{{ a / b * c }}", "{{ (a / b)|__bounded_mul(c) }}"),
        // Tighter levels nest inside the right operand.
        (
            "{{ a ~ b * c }}",
            "{{ a|__bounded_concat(b|__bounded_mul(c)) }}",
        ),
        (
            "{{ a * b ~ c + d }}",
            "{{ a|__bounded_mul(b)|__bounded_concat(c)|__bounded_add(d) }}",
        ),
        (
            "{{ (a + b) * c }}",
            "{{ (a|__bounded_add(b))|__bounded_mul(c) }}",
        ),
        // Unary minus, postfix, filters, and tests already bind tighter.
        ("{{ -x * 2 }}", "{{ -x|__bounded_mul(2) }}"),
        (
            "{{ a.b[0](c)|upper ~ d }}",
            "{{ a.b[0](c)|upper|__bounded_concat(d) }}",
        ),
        (
            "{{ x is divisibleby 3 * 2 }}",
            "{{ x is divisibleby 3|__bounded_mul(2) }}",
        ),
        // Adjacent string literals are one operand.
        ("{{ 'a' 'b' * 2 }}", "{{ 'a' 'b'|__bounded_mul(2) }}"),
        // Comparisons, logic, and conditionals keep their text around rewritten operands.
        (
            "{{ a + 1 > b and not c ~ d in e if f else g * 2 }}",
            "{{ a|__bounded_add(1) > b and not c|__bounded_concat(d) in e if f else g|__bounded_mul(2) }}",
        ),
        // Containers, subscripts, and call arguments are rewritten inside.
        (
            "{{ [a + b, {'k': c * 2}, (d ~ e, f)] }}",
            "{{ [a|__bounded_add(b), {'k': c|__bounded_mul(2)}, (d|__bounded_concat(e), f)] }}",
        ),
        ("{{ x[a + 1] }}", "{{ x[a|__bounded_add(1)] }}"),
        // Slices become the bounded slice filter, with `none` for omitted bounds.
        (
            "{{ x[a + 1:b * 2:c] }}",
            "{{ x|__bounded_slice(a|__bounded_add(1), b|__bounded_mul(2), c) }}",
        ),
        ("{{ x[1:] }}", "{{ x|__bounded_slice(1, none, none) }}"),
        ("{{ x[:2] }}", "{{ x|__bounded_slice(none, 2, none) }}"),
        ("{{ x[::-1] }}", "{{ x|__bounded_slice(none, none, -1) }}"),
        ("{{ x[:] }}", "{{ x|__bounded_slice(none, none, none) }}"),
        // A filter takes no postfix syntax, so a following one parenthesizes it.
        (
            "{{ x[1:].a[0](b)[::2] }}",
            "{{ (x|__bounded_slice(1, none, none)).a[0](b)|__bounded_slice(none, none, 2) }}",
        ),
        (
            "{{ x[1:][2:] }}",
            "{{ (x|__bounded_slice(1, none, none))|__bounded_slice(2, none, none) }}",
        ),
        // Unary minus applies before postfix syntax, as in MiniJinja.
        ("{{ -x[1:] }}", "{{ -x|__bounded_slice(1, none, none) }}"),
        // A sliced test argument is parenthesized, so the filter binds to it.
        (
            "{{ a is sameas b[1:] }}",
            "{{ a is sameas (b|__bounded_slice(1, none, none)) }}",
        ),
        (
            "{{ x[1:] is string and x[1:] + y }}",
            "{{ x|__bounded_slice(1, none, none) is string and x|__bounded_slice(1, none, none)|__bounded_add(y) }}",
        ),
        // Splatted call arguments are charged.
        (
            "{{ f(a ~ b, *rest, k=c + d, **more) }}",
            "{{ f(a|__bounded_concat(b), *rest|__bounded_splat, k=c|__bounded_add(d), **more|__bounded_splat) }}",
        ),
        (
            "{{ f(*(a if b else c), **m[1:]) }}",
            "{{ f(*(a if b else c)|__bounded_splat, **m|__bounded_slice(1, none, none)|__bounded_splat) }}",
        ),
        // Whitespace markers survive.
        ("{{- a + b -}}", "{{- a|__bounded_add(b) -}}"),
        ("{{+ a * b +}}", "{{+ a|__bounded_mul(b) +}}"),
    ];
    for (source, expected) in cases {
        assert_eq!(guarded(source), expected, "{source}");
    }
}

/// Statements are parsed far enough to rewrite every expression they contain.
#[test]
fn statements_rewrite_their_expressions() {
    let cases = [
        ("{% set x = a + b %}", "{% set x = a|__bounded_add(b) %}"),
        (
            "{% set ns.text = ns.text ~ ns.text %}",
            "{% set ns.text = ns.text|__bounded_concat(ns.text) %}",
        ),
        (
            "{% set a, b = c * 2, d + e %}",
            "{% set a, b = c|__bounded_mul(2), d|__bounded_add(e) %}",
        ),
        (
            "{% set x | replace('a', 'b' * 3) %}",
            "{% set x | replace('a', 'b'|__bounded_mul(3)) %}",
        ),
        (
            "{%- for m in messages + extra if m.role ~ 'x' -%}",
            "{%- for m in messages|__bounded_add(extra) if m.role|__bounded_concat('x') -%}",
        ),
        // Every place is checked in a template with a recursive loop or a call block.
        (
            "{%- for m in messages + extra if m.role ~ 'x' recursive -%}",
            "{%- for m in messages|__bounded_add(extra)|__bounded_nesting \
             if m.role|__bounded_operand|__bounded_concat('x') recursive -%}",
        ),
        (
            "{% for (k, v) in items * 2 %}",
            "{% for (k, v) in items|__bounded_mul(2) %}",
        ),
        ("{% if a * 2 > 3 %}", "{% if a|__bounded_mul(2) > 3 %}"),
        ("{% elif a ~ b %}", "{% elif a|__bounded_concat(b) %}"),
        (
            "{% with a = b + 1, (c, d) = e * 2 %}",
            "{% with a = b|__bounded_add(1), (c, d) = e|__bounded_mul(2) %}",
        ),
        (
            "{% macro m(x, y=1 + 2) %}",
            "{% macro m(x, y=1|__bounded_add(2)) %}",
        ),
        (
            "{% call(u) m(u + 1) %}",
            "{% call(u) m(u|__bounded_add(1)|__bounded_nesting) %}",
        ),
        (
            "{% filter replace('a', 'b' ~ 'c') | upper %}",
            "{% filter replace('a', 'b'|__bounded_concat('c')) | upper %}",
        ),
        (
            "{% do f(a * b) %}",
            "{% if f(a|__bounded_mul(b)) %}{% endif %}",
        ),
        ("{% do f(a) %}", "{% if f(a) %}{% endif %}"),
        (
            "{% do a if b else c %}",
            "{% if (a if b else c) %}{% endif %}",
        ),
        (
            "{%- do x[1:] -%}",
            "{%- if x|__bounded_slice(1, none, none) %}{% endif -%}",
        ),
        ("{% do\n x\n %}", "{% if\n x %}{% endif\n %}"),
        (
            "{% autoescape a + b %}",
            "{% autoescape a|__bounded_add(b) %}",
        ),
    ];
    for (source, expected) in cases {
        assert_eq!(guarded(source), expected, "{source}");
    }
}

/// Text, comments, raw sections, string literals, subscripts, and exponents are never rewritten.
#[test]
fn non_operators_are_left_alone() {
    for source in [
        "a + b ~ c * d",
        "{# a + b #}",
        "{% raw %}{{ a + b }}{% endraw %}",
        "{{ 'a + b ~ c * d' }}",
        "{{ \"it's \\\" + \" }}",
        "{{ x[0] }}{{ m['a'] }}{{ x.0 }}",
        "{{ f(*args|__bounded_splat, **kwargs|__bounded_splat) }}",
        "{{ 1e+5 }}{{ 2E-3 }}",
        "{{ x - y // z % w ** v }}",
        "{% endfor %}{% else %}{% break %}{% endmacro %}",
        "{% block content %}{% endblock content %}",
    ] {
        assert!(
            matches!(guard_operators(source), Ok(Cow::Borrowed(_))),
            "{source}"
        );
    }
    // A statement keyword MiniJinja does not know is kept for it to reject.
    assert!(matches!(
        guard_operators("{% frobnicate a + b %}"),
        Ok(Cow::Borrowed(_))
    ));
}

/// Unreadable tags are refused only when they contain a guarded operator.
#[test]
fn unreadable_tags_with_guarded_operators_are_refused() {
    for source in [
        "{{ a + }}",
        "{{ a * * b }}",
        "{% for x in a + b c %}",
        "{{ a + b c }}",
        "{{ f(a, k=1, 2 ~ 3) b }}",
        "{{ x.1.5 + 1 }}",
        "{{ a ! b + c }}",
        // `not` in operand position is a variable to MiniJinja but would be the
        // operator once the operand is re-read inside filter arguments.
        "{{ 0 * not (0) }}",
        "{{ 1 + not.x * 3 }}",
        // Slices (`:`) and `**` splats are guarded too.
        "{{ a[1: b] c }}",
        "{{ f(**k) b }}",
        "{{ a ! b[1:] }}",
    ] {
        let error = guard_operators(source).expect_err(source);
        assert!(error.to_string().contains("cannot be bounded"), "{error}");
        assert_eq!(error.offset, 0, "{source}");
    }
    // The same mistakes without guarded operators are MiniJinja's to report.
    for source in [
        "{{ a b }}",
        "{{ }}",
        "{% for x in %}",
        "{{ a ! b }}",
        "{{ a[1] b }}",
    ] {
        assert!(
            matches!(guard_operators(source), Ok(Cow::Borrowed(_))),
            "{source}"
        );
    }
    // Errors name the tag's offset and shorten long tags.
    let long = format!("ok {{{{ a + {} }}}}", "b ".repeat(100));
    let error = guard_operators(&long).unwrap_err();
    assert_eq!(error.offset, 3);
    assert!(
        error.tag.ends_with("...") && error.tag.len() <= 83,
        "{}",
        error.tag
    );
}

/// Syntax errors in tags with guarded operators are refused with the parser's exact expectation.
///
/// MiniJinja rejects the same tags at compile time; the guard refuses them
/// first because it cannot rewrite what it cannot parse. `not` after an
/// operand must begin `not in`, and a filter needs a name.
#[test]
fn guarded_syntax_errors_name_the_expected_token() {
    for (source, reason) in [
        ("{{ a + 1 not b }}", "expected `in`, found `b`"),
        ("{{ a + 1 not }}", "expected `in`, found the end of the tag"),
        ("{{ a + 1 | 5 }}", "expected a name, found `5`"),
    ] {
        let error = guard_operators(source).unwrap_err();
        assert_eq!(error.reason, reason, "{source}");
        assert_eq!((error.offset, error.tag.as_str()), (0, source));
    }
}

/// A template that nests or chains one construct a given number of times.
type Form = fn(usize) -> String;

/// `open` `count` times, `core`, and `close` `count` times.
fn nested(open: &str, core: &str, close: &str, count: usize) -> String {
    format!("{}{core}{}", open.repeat(count), close.repeat(count))
}

/// Every recursion a template can start in the guard or in MiniJinja's parser, code generator, or
/// destructor: a name, the deepest count the limit accepts, and the form.
///
/// The counts follow from the weights in `depth`: that many levels and the
/// syntax around them weigh at most 983,040 bytes, one more does not fit.
const NESTING_FORMS: &[(&str, usize, Form)] = &[
    // Brackets.
    ("group", 40, |n| {
        format!("{{{{ {} }}}}", nested("(", "x", ")", n))
    }),
    ("tuple", 40, |n| {
        format!("{{{{ {} }}}}", nested("(1, ", "x", ")", n))
    }),
    ("list", 40, |n| {
        format!("{{{{ {} }}}}", nested("[", "x", "]", n))
    }),
    ("map value", 40, |n| {
        format!("{{{{ {} }}}}", nested("{'a': ", "x", "}", n))
    }),
    ("map key", 40, |n| {
        format!("{{{{ {} }}}}", nested("{", "x", ": 1}", n))
    }),
    ("call", 40, |n| {
        format!("{{{{ {} }}}}", nested("f(", "x", ")", n))
    }),
    ("method call", 40, |n| {
        format!("{{{{ {} }}}}", nested("a.get(", "x", ")", n))
    }),
    ("keyword argument", 40, |n| {
        format!("{{{{ {} }}}}", nested("f(k=", "x", ")", n))
    }),
    ("sequence splat", 36, |n| {
        format!("{{{{ {} }}}}", nested("f(*", "x", ")", n))
    }),
    ("mapping splat", 36, |n| {
        format!("{{{{ {} }}}}", nested("f(**", "x", ")", n))
    }),
    ("subscript", 40, |n| {
        format!("{{{{ {} }}}}", nested("x[", "x", "]", n))
    }),
    ("slice bound", 40, |n| {
        format!("{{{{ {} }}}}", nested("x[", "x", ":]", n))
    }),
    ("filter argument", 40, |n| {
        format!("{{{{ {} }}}}", nested("x|default(", "x", ")", n))
    }),
    ("filter keyword", 40, |n| {
        format!("{{{{ {} }}}}", nested("x|default(k=", "x", ")", n))
    }),
    ("test argument", 40, |n| {
        format!("{{{{ {} }}}}", nested("x is f(", "x", ")", n))
    }),
    ("bare test argument", 36, |n| {
        format!("{{{{ {} }}}}", nested("x is f [", "x", "]", n))
    }),
    // A guarded operator adds a filter call, and sometimes parentheses, to what is written.
    ("guarded right operand", 20, |n| {
        format!("{{{{ {} }}}}", nested("(1 + ", "x", ")", n))
    }),
    ("guarded left operand", 33, |n| {
        format!("{{{{ x{} }}}}", " - 1 + 1".repeat(n))
    }),
    ("repeated slice", 36, |n| {
        format!("{{{{ x{} }}}}", "[1:]".repeat(n))
    }),
    // Chains. One with brackets in every link carries the weight of the first pair along.
    ("minus", 426, |n| format!("{{{{ {}x }}}}", "-".repeat(n))),
    ("not", 426, |n| format!("{{{{ {}x }}}}", "not ".repeat(n))),
    ("else", 426, |n| {
        format!("{{{{ {}x }}}}", "x if x else ".repeat(n))
    }),
    ("if without else", 426, |n| {
        format!("{{{{ x{} }}}}", " if x".repeat(n))
    }),
    ("addition", 417, |n| {
        format!("{{{{ x{} }}}}", " + 1".repeat(n))
    }),
    ("subtraction", 426, |n| {
        format!("{{{{ x{} }}}}", " - 1".repeat(n))
    }),
    ("or", 426, |n| format!("{{{{ x{} }}}}", " or x".repeat(n))),
    ("comparison", 426, |n| {
        format!("{{{{ x{} }}}}", " < 1".repeat(n))
    }),
    ("not in", 213, |n| {
        format!("{{{{ x{} }}}}", " not in x".repeat(n))
    }),
    ("attribute", 426, |n| {
        format!("{{{{ x{} }}}}", ".a".repeat(n))
    }),
    ("index", 417, |n| format!("{{{{ x{} }}}}", "[0]".repeat(n))),
    ("call chain", 417, |n| {
        format!("{{{{ x{} }}}}", "()".repeat(n))
    }),
    ("filter", 426, |n| {
        format!("{{{{ x{} }}}}", "|default".repeat(n))
    }),
    ("test", 426, |n| format!("{{{{ x{} }}}}", " is f".repeat(n))),
    ("negated test", 213, |n| {
        format!("{{{{ x{} }}}}", " is not f".repeat(n))
    }),
    // Statements.
    ("if", 80, |n| nested("{% if x %}", "x", "{% endif %}", n)),
    ("elif", 313, |n| {
        format!("{{% if x %}}{}{{% endif %}}", "{% elif x %}".repeat(n))
    }),
    ("for", 80, |n| {
        nested("{% for x in x %}", "x", "{% endfor %}", n)
    }),
    ("with", 80, |n| {
        nested("{% with a = 1 %}", "x", "{% endwith %}", n)
    }),
    ("set block", 80, |n| {
        nested("{% set a %}", "x", "{% endset %}", n)
    }),
    ("filter block", 79, |n| {
        nested("{% filter upper %}", "x", "{% endfilter %}", n)
    }),
    ("autoescape", 80, |n| {
        nested("{% autoescape true %}", "x", "{% endautoescape %}", n)
    }),
    ("macro", 80, |n| {
        nested("{% macro m(a=1) %}", "x", "{% endmacro %}", n)
    }),
    ("call block", 78, |n| {
        nested("{% call(a) m() %}", "x", "{% endcall %}", n)
    }),
    ("block", 20, |n| {
        let open = |index: usize| format!("{{% block b{index} %}}");
        let opened = (0..n).map(open).collect::<String>();
        format!("{opened}x{}", "{% endblock %}".repeat(n))
    }),
    // Assignment targets and the filter chains of blocks.
    ("set target", 316, |n| {
        format!("{{% set {} = 1 %}}", nested("(", "a", ")", n))
    }),
    ("for target", 316, |n| {
        format!(
            "{{% for {} in x %}}{{% endfor %}}",
            nested("(", "a", ")", n)
        )
    }),
    ("with target", 316, |n| {
        format!(
            "{{% with {} = x %}}{{% endwith %}}",
            nested("(", "a", ")", n)
        )
    }),
    ("dotted target", 421, |n| {
        format!("{{% set a{} = 1 %}}", ".a".repeat(n))
    }),
    ("filter chain", 421, |n| {
        let more = "upper|".repeat(n.saturating_sub(1));
        format!("{{% filter {more}upper %}}x{{% endfilter %}}")
    }),
];

/// The reason every template past the nesting limit is refused with.
const TOO_DEEP: &str =
    "its nesting needs more than 960 KiB of native stack, the limit for one template";

/// Renders `source` with a small context; only the absence of a stack overflow matters.
fn render(source: &str) {
    let context = serde_json::json!({ "x": [1, [2]], "a": { "a": 1 } });
    // Most forms call undefined names, so most renders end in an ordinary error.
    drop(super::super::render_template(source, &context, Some(0)));
}

/// The largest count below `refused` that `accepts` accepts, if it accepts all smaller ones.
fn last_accepted(mut refused: usize, accepts: impl Fn(usize) -> bool) -> usize {
    let mut accepted = 0;
    assert!(accepts(accepted) && !accepts(refused));
    while refused - accepted > 1 {
        let middle = accepted.midpoint(refused);
        if accepts(middle) {
            accepted = middle;
        } else {
            refused = middle;
        }
    }
    accepted
}

/// Each form is accepted exactly up to its limit, and the deepest accepted one runs on 1 MiB.
///
/// Compared with the separate limits this replaces (200 levels of brackets
/// and 1,024 chained operators), the counts are lower because they must hold
/// in unoptimized builds, where 107 parentheses overflowed 2 MiB.
#[test]
fn every_form_runs_up_to_its_limit_and_is_refused_beyond() {
    on_small_stack(|| {
        let limits = NESTING_FORMS.iter().map(|&(name, _, form)| {
            let accepts = |count: usize| guard_operators(&form(count)).is_ok();
            (name, last_accepted(4_096, accepts))
        });
        let expected = NESTING_FORMS
            .iter()
            .map(|&(name, deepest, _)| (name, deepest));
        assert_eq!(limits.collect::<Vec<_>>(), expected.collect::<Vec<_>>());
        for &(name, deepest, form) in NESTING_FORMS {
            render(&form(deepest));
            for count in [deepest + 1, 2 * deepest, 20_000] {
                let error = guard_operators(&form(count)).expect_err(name);
                assert_eq!(error.reason, TOO_DEEP, "{name} at {count}");
            }
        }
    });
}

/// Weights along one path add up across tags, statements, and brackets.
#[test]
fn nesting_adds_up_across_constructs() {
    let accepted = |source: &str| guard_operators(source).is_ok();
    // 40 loops leave room for 20 brackets, 20 brackets for 213 links.
    let loops = |body: &str| nested("{% for x in x %}", body, "{% endfor %}", 40);
    let brackets = |core: &str| nested("(", core, ")", 20);
    assert!(accepted(&loops(&format!("{{{{ {} }}}}", brackets("x")))));
    assert!(!accepted(&loops(&format!("{{{{ {} }}}}", brackets("(x)")))));
    let chain = |links: usize| format!("x{}", ".a".repeat(links));
    assert!(accepted(&format!("{{{{ {} }}}}", brackets(&chain(213)))));
    assert!(!accepted(&format!("{{{{ {} }}}}", brackets(&chain(214)))));
    // A closed statement releases its weight and that of its branches.
    let branches = "{% elif x %}".repeat(313);
    let closed = format!("{{% if x %}}{branches}{{% endif %}}");
    assert!(accepted(&closed.repeat(3)));
    assert!(!accepted(&format!("{{% if x %}}{closed}{{% endif %}}")));
    // An end tag that closes nothing releases nothing.
    let stray = format!(
        "{}{{% endif %}}{{% for x in x %}}",
        "{% for x in x %}".repeat(80)
    );
    assert!(!accepted(&stray));
}

/// Tags MiniJinja rejects are read on a small stack too, or refused before they reach it.
#[test]
fn unreadable_and_unclosed_tags_are_bounded() {
    on_small_stack(|| {
        // Nesting inside a tag without an end, or with an error after it.
        for source in [
            format!("{{{{ {}1", "(".repeat(100_000)),
            format!("{{{{ {}1", "f(k=".repeat(100_000)),
            format!("{{{{ {}1 \\ }}}}", "f(k=".repeat(100_000)),
            format!("{{% set {}", "(".repeat(100_000)),
            format!("{{{{ {}", "-".repeat(100_000)),
        ] {
            let error = guard_operators(&source).unwrap_err();
            assert_eq!(error.reason, TOO_DEEP, "{}", error.tag);
        }
        // Text whose every reading may be too deep is refused with its own mistake.
        let unread = format!("{{{{ a b {}1{} }}}}", "(".repeat(100), ")".repeat(100));
        let error = guard_operators(&unread).unwrap_err();
        assert_eq!(error.reason, "expected the end of the tag, found `b`");
        for rest in ["c ", "f("] {
            let source = format!("ok {{{{ a b {}", rest.repeat(5_000));
            let error = guard_operators(&source).unwrap_err();
            assert_eq!(
                (error.offset, error.reason.as_str()),
                (3, "the tag is not closed")
            );
        }
        // Ordinary mistakes are still MiniJinja's to report.
        for source in [
            "{{ a",
            "{% if a",
            "{{ (a }}",
            "{{ 'a }}",
            "{% for x in",
            "{{",
        ] {
            assert!(
                matches!(guard_operators(source), Ok(Cow::Borrowed(_))),
                "{source}"
            );
            render(source);
        }
    });
}

/// The mistakes that MiniJinja's lexer reports, and the guard's reasons to refuse them.
const MISTAKES: [(&str, &str); 12] = [
    ("{{ $ }}", "unexpected character at byte 0"),
    ("{{ a, \\ }}", "unexpected character at byte 3"),
    ("{{ 12_ }}", "MiniJinja cannot read the number `12_`"),
    ("{{ [1e+] }}", "MiniJinja cannot read the number `1e+`"),
    ("{{ 0x }}", "MiniJinja cannot read the number `0x`"),
    (
        "{{ 340282366920938463463374607431768211456 }}",
        "MiniJinja cannot read the number `340282366920938463463374607431768211456`",
    ),
    ("{{ 'a }}", "the tag is not closed"),
    ("{{ a", "the tag is not closed"),
    ("{% if a %}{{ 'b", "the tag is not closed"),
    ("{# a {{ b }}", "the tag is not closed"),
    ("{% raw %}{{ a }}", "the tag is not closed"),
    ("{% raw %}{{ a }}{% endraw %}{#- b", "the tag is not closed"),
];

/// A mistake in a line of 65,535 characters or more is the guard's to report.
///
/// Found by fuzzing: MiniJinja's lexer adds one to a 16-bit column there,
/// which panics in a build with overflow checks.
#[test]
fn mistakes_in_long_lines_are_refused() {
    let context = serde_json::json!({});
    for (mistake, reason) in MISTAKES {
        let long = "x".repeat(LONGEST_LINE);
        for padding in [
            long.clone(),
            format!("{long}\n"),
            format!("{{# {long} #}}\n{{{{ 1 }}}}"),
        ] {
            let source = format!("{padding}{mistake}");
            let error = guard_operators(&source).expect_err(mistake);
            assert_eq!(error.reason, reason, "{mistake}");
            // The place is that of the tag, comment, or raw section that is wrong.
            let place = ["{{ 'b", "{#- b"]
                .iter()
                .find_map(|part| source.rfind(part))
                .unwrap_or(padding.len());
            assert_eq!(error.offset, place, "{mistake}");
            assert!(source[place..].starts_with(error.tag.trim_end_matches("...")));
        }
        // MiniJinja reports it itself if every line has one character less.
        let source = format!("{}\n{}{mistake}", &long[1..], &long[1 + mistake.len()..]);
        assert!(guard_operators(&source).is_ok(), "{mistake}");
        let error = super::super::render_template(&source, &context, Some(0)).unwrap_err();
        assert!(
            !error.to_string().contains("panicked"),
            "{mistake}: {error}"
        );
    }
    // Rewriting makes a line longer.
    let source = format!("{}{{{{ 1_ }}}}", "{{ a + b }}".repeat(5_000));
    assert!(source.len() < LONGEST_LINE);
    let error = guard_operators(&source).unwrap_err();
    assert_eq!((error.offset, error.tag.as_str()), (55_000, "{{ 1_ }}"));
    // A tag this long is not even tried on its own.
    let spaces = " ".repeat(LONGEST_LINE);
    for mistake in ["$", "a b", "12_"] {
        let source = format!("{{{{{spaces}{mistake} }}}}");
        assert!(guard_operators(&source).is_err(), "{mistake}");
    }
}

/// A line of any length is accepted if everything in it can be read.
#[test]
fn long_lines_without_mistakes_are_accepted() {
    let long = "x".repeat(2 * LONGEST_LINE);
    let zeros = "0".repeat(LONGEST_LINE);
    let source = format!(
        "{{# {long} #}}{{% raw %}}{{{{ $ {{# 'a {{% endraw %}}{{{{ '{long}'|length }}}}{{{{ 0x1_F }}}} \
         {{{{ {zeros}7 }}}} {{{{ 1_0.5_0e+0_1 }}}} {{{{ 0b1_1 + 0o17 }}}}{{# a #}} {{"
    );
    let context = serde_json::json!({});
    let text = super::super::render_template(&source, &context, Some(0)).unwrap();
    assert_eq!(
        text,
        format!("{{{{ $ {{# 'a {}31 7 105.0 18 {{", long.len())
    );
}

/// Blocks cannot evaluate each other through `self`, which nests without a bound of the guard's.
#[test]
fn self_is_refused_inside_blocks() {
    for source in [
        "{% block a %}{{ self.a() }}{% endblock %}",
        "{% block a %}{% if x %}{{ (self).b() }}{% endif %}{% endblock %}",
    ] {
        let error = guard_operators(source).unwrap_err();
        assert!(error.reason.contains("`self` inside"), "{error}");
    }
    let outside = "{% block a %}x{% endblock %}{{ self.a() }}";
    assert!(guard_operators(outside).is_ok());
    let context = serde_json::json!({});
    let text = super::super::render_template(outside, &context, Some(0)).unwrap();
    assert_eq!(text, "xx");
}

/// The reason `source` is refused for; the refusal names its last tag.
fn refused(source: &str) -> String {
    let error = guard_operators(source).expect_err(source);
    let last = source.rfind("{%").max(source.rfind("{{")).unwrap();
    assert_eq!(error.offset, last, "{source}: {error}");
    error.reason
}

/// There is no other template, and an `import` can panic inside MiniJinja or rename a function.
#[test]
fn statements_that_load_templates_are_refused() {
    for source in [
        "{% include 'a' %}",
        "{% include 'a' ~ b ignore missing with context %}",
        "{% include [] %}",
        "{% import 'a' as m without context %}",
        // MiniJinja calls its target unreachable and panics.
        "{% import [] as 1 %}",
        "{% import [] as x[0] %}",
        "{% if false %}{% import 'a' as -x %}",
        // MiniJinja finds no template in an empty list, and then takes the name from this one.
        "{% from [] import dict as d %}",
        "{% from 'a' import x as y, z with context %}",
        "{% extends 'a' %}",
        "{%- extends -%}",
        "{% for i in x %}{% include i %}",
    ] {
        let reason = refused(source);
        assert_eq!(
            reason, "a chat template cannot load other templates",
            "{source}"
        );
    }
    // As names they are ordinary ones.
    let source = "{% set include, extends = 1, 2 %}{{ include + extends }}{# {% import %} #}";
    assert!(guard_operators(source).is_ok());
}

/// A `do` runs its expression and leaves nothing behind for the next call.
#[test]
fn do_runs_its_expression_and_nothing_else() {
    let render = |source: &str| {
        let context = serde_json::json!({ "x": [1, 2] });
        super::super::render_template(source, &context, Some(0)).map_err(|error| error.to_string())
    };
    for (source, text) in [
        ("a {%- do x -%} b", "ab"),
        (
            "{% set ns = namespace(n=0) %}{% macro m() %}{% set ns.n = ns.n + 1 %}{% endmacro %}\
          {% do m() %}{% do m() or m() %}{% do not m() %}{{ ns.n }}",
            "4",
        ),
        (
            "{% for i in x %}{% do i %}{% do [i, i] %}{{ [0, i]|join('-') }}{% endfor %}",
            "0-10-2",
        ),
        ("{% do dict(a=1) if x else 2 %}{{ [3]|first }}", "3"),
        // MiniJinja kept the map, and `m` got it in place of the 0.
        (
            "{% set ns = namespace(n=0) %}{% macro m(p, q) %}{% set ns.n = p %}{{ ns.n }}{% endmacro %}\
             {% for i in x recursive %}{% if i == 'd' %}{% do dict(k=1) %}{% else %}{{ m(0, loop(['d'])) }}{% endif %}{% endfor %}",
            "00",
        ),
        // Jinja2 evaluates any expression, MiniJinja by itself only a call.
        ("{% do 1 + 1 %}{% do 'a' ~ 'b' %}{% do x[1:] %}ok", "ok"),
    ] {
        assert_eq!(render(source).as_deref(), Ok(text), "{source}");
    }
    let error = render("{% do raise_exception('stop') %}").unwrap_err();
    assert!(error.contains("stop"), "{error}");
    // Lines keep their numbers.
    let error = render("{%\n do\n [1,\n 2] -%}\n{{ nothing.a.b }}").unwrap_err();
    assert!(error.contains("<string>:5"), "{error}");
    for source in ["{% do %}", "{% do a b %}", "{% do a = b %}"] {
        let error = render(source).unwrap_err();
        assert!(error.contains("syntax error"), "{source}: {error}");
    }
}

/// `loop.cycle` divides by the number of its arguments, which must not be zero.
#[test]
fn cycle_needs_an_argument() {
    for source in [
        "{% for i in x %}{{ loop.cycle() }}",
        "{% for i in x %}{{ loop.cycle(*y) }}",
        "{% for i in x %}{{ loop.cycle(*y, *y) }}",
        "{% for i in x %}{% set l = loop %}{{ l.cycle() }}",
        "{% for i in x %}{{ [loop][0].cycle(*[]) }}",
        "{% for i in x %}{{ (loop|default(1)).cycle(\n) }}",
    ] {
        let reason = refused(source);
        assert!(
            reason.starts_with("`cycle` needs an argument"),
            "{source}: {reason}"
        );
    }
    for (call, expected) in [
        ("loop.cycle(1)", "111"),
        ("loop.cycle(1, 2)", "121"),
        ("loop.cycle(*x, 1)", "ab1"),
        ("loop.cycle(1, *x)", "1ab"),
        ("loop.cycle(a=1).a", "111"),
        ("loop.cycle(**{})", "{}{}{}"),
        ("loop.cycle", ""),
    ] {
        let source = format!("{{% for i in range(3) %}}{{{{ {call} }}}}{{% endfor %}}");
        let context = serde_json::json!({ "x": ["a", "b"] });
        let rendered = super::super::render_template(&source, &context, Some(0));
        match rendered {
            Ok(text) => assert_eq!(text, expected, "{source}"),
            Err(error) => assert!(expected.is_empty(), "{source}: {error}"),
        }
    }
}

/// A tag MiniJinja reads but this parser does not is refused, never kept.
#[test]
fn tags_only_the_engine_reads_are_refused() {
    let lexed = |body: &'static str| lex(body).unwrap();
    // Accepted by MiniJinja on its own or in its block.
    for (kind, tag, body) in [
        (TagKind::Expression, "{{ a.b }}", "a.b"),
        (TagKind::Statement, "{% set a = 1 %}", "set a = 1"),
        (TagKind::Statement, "{% set a %}", "set a"),
        (TagKind::Statement, "{% for a in b %}", "for a in b"),
        (TagKind::Statement, "{% elif a %}", "elif a"),
    ] {
        assert!(!engine_rejects(&lexed(body), 0, kind, tag), "{tag}");
    }
    for (kind, tag, body) in [
        (TagKind::Expression, "{{ a b }}", "a b"),
        (TagKind::Statement, "{% for a on b %}", "for a on b"),
        (TagKind::Statement, "{% elif %}", "elif"),
    ] {
        assert!(engine_rejects(&lexed(body), 0, kind, tag), "{tag}");
    }
}

/// How tightly an expression holds together, loosest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Tightness {
    /// Anything: a conditional, a binary operation, a test without parentheses.
    Loose,
    /// An operand with filters, which more filters and tests can follow.
    Filtered,
    /// An operand that `.name`, `[...]`, and `(...)` can follow.
    Primary,
}

/// One way to put an expression inside a larger one.
#[derive(Debug, Clone, Copy)]
struct Wrapper {
    /// Text before the expression.
    before: &'static str,
    /// Text after it.
    after: &'static str,
    /// The loosest expression it reads without parentheses.
    takes: Tightness,
    /// What the result is.
    gives: Tightness,
}

/// A wrapper that reads `takes` and yields `gives`.
const fn wrapper(
    before: &'static str,
    after: &'static str,
    takes: Tightness,
    gives: Tightness,
) -> Wrapper {
    Wrapper {
        before,
        after,
        takes,
        gives,
    }
}

/// A wrapper that reads any expression and yields an operand.
const fn bracket(before: &'static str, after: &'static str) -> Wrapper {
    wrapper(before, after, Tightness::Loose, Tightness::Primary)
}

/// A filter or test that reads any expression as its argument.
const fn argument(before: &'static str, after: &'static str) -> Wrapper {
    wrapper(before, after, Tightness::Loose, Tightness::Filtered)
}

/// A wrapper around an operand that yields a looser expression.
const fn operator(before: &'static str, after: &'static str) -> Wrapper {
    wrapper(before, after, Tightness::Filtered, Tightness::Loose)
}

/// A wrapper that continues an operand with postfix syntax.
const fn suffix(after: &'static str) -> Wrapper {
    wrapper("", after, Tightness::Primary, Tightness::Primary)
}

/// Every way of nesting an expression, one per construct of the grammar.
const WRAPPERS: &[Wrapper] = &[
    bracket("(", ")"),
    bracket("(1, ", ")"),
    bracket("[", "]"),
    bracket("{'a': ", "}"),
    bracket("{", ": 1}"),
    bracket("f(", ")"),
    bracket("a.f(k=(", "))"),
    bracket("f(*(", "))"),
    bracket("f(**(", "))"),
    bracket("x[", "]"),
    bracket("x[", ":]"),
    bracket("x[::", "]"),
    argument("x|f(", ")"),
    argument("x is f(", ")"),
    argument("x is f [", "]"),
    operator("-", ""),
    operator("not ", ""),
    operator("1 + ", ""),
    operator("1 - ", ""),
    operator("", " + 1"),
    operator("", " * 1"),
    operator("", " ~ 1"),
    operator("", " - 1"),
    operator("", " == 1"),
    operator("", " not in x"),
    operator("x or ", ""),
    operator("", " and x"),
    operator("x if x else ", ""),
    operator("", " if x"),
    operator("", " is not f"),
    suffix(".a"),
    suffix("[1:]"),
    suffix("()"),
    wrapper("", "|f", Tightness::Filtered, Tightness::Filtered),
];

/// Statements that nest around whatever they enclose.
const BODIES: &[(&str, &str)] = &[
    ("{% if x %}", "{% endif %}"),
    ("{% if x %}{% elif x %}{% else %}", "{% endif %}"),
    ("{% for x in x %}", "{% endfor %}"),
    ("{% with a = 1 %}", "{% endwith %}"),
    ("{% set a %}", "{% endset %}"),
    ("{% filter f %}", "{% endfilter %}"),
    ("{% macro m(a) %}", "{% endmacro %}"),
    ("{% call(a) m() %}", "{% endcall %}"),
];

/// A template with the `wrappers` around one expression, innermost first, inside the `bodies`.
fn wrapped_template(wrappers: &[usize], bodies: &[usize]) -> String {
    let mut text = "x".to_owned();
    let mut tightness = Tightness::Primary;
    for &index in wrappers {
        let wrapper = WRAPPERS[index];
        if tightness < wrapper.takes {
            text = format!("({text})");
        }
        text = format!("{}{text}{}", wrapper.before, wrapper.after);
        tightness = wrapper.gives;
    }
    let mut template = format!("{{{{ {text} }}}}");
    for &index in bodies {
        let (open, close) = BODIES[index];
        template = format!("{open}{template}{close}");
    }
    template
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    /// Any mixture of constructs, nested as deep as the guard accepts, runs on 1 MiB of stack.
    #[test]
    fn the_deepest_accepted_mixture_runs_on_a_small_stack(
        wrappers in prop::collection::vec(0..WRAPPERS.len(), 420),
        bodies in prop::collection::vec(0..BODIES.len(), 0..60),
    ) {
        let accepts = |depth: usize| {
            guard_operators(&wrapped_template(&wrappers[..depth], &bodies)).is_ok()
        };
        // No wrapper removes weight, so the accepted depths are a prefix.
        let accepted = last_accepted(wrappers.len(), accepts);
        let refused = wrapped_template(&wrappers[..=accepted], &bodies);
        let error = guard_operators(&refused).unwrap_err();
        prop_assert_eq!(error.reason, TOO_DEEP);
        let deepest = wrapped_template(&wrappers[..accepted], &bodies);
        on_small_stack(move || render(&deepest));
    }
}

/// The guard's filter names are the sandbox's, so every rewrite reaches a bounded filter.
#[test]
fn rewrites_name_the_sandbox_filters() {
    assert_eq!(SPLAT_SUFFIX, format!("|{}", sandbox::SPLAT_FILTER));
    assert!(guarded("{{ s[1:] }}").contains(sandbox::SLICE_FILTER));
    assert!(guarded("{{ a + b }}").contains(sandbox::ADD_FILTER));
    assert!(guarded("{{ a ~ b }}").contains(sandbox::CONCAT_FILTER));
    assert!(guarded("{{ a * b }}").contains(sandbox::MULTIPLY_FILTER));
}

/// Rewrites keep every line break, so error locations after a rewritten tag do not move.
///
/// The operator and its surrounding whitespace disappear in a rewrite; their
/// line breaks move inside the filter call, and the whitespace around a tag
/// body is kept as written.
#[test]
fn rewrites_keep_line_breaks() {
    for source in [
        "{{\n  a\n  +\n  b\n}}",
        "{%-\n set x = a ~\n b\n-%}",
        "{{ a *\n\n b + c\n }}",
        "{{a+b}}",
        "{%+ if a * b +%}",
    ] {
        let rewritten = guarded(source);
        assert_ne!(rewritten, source);
        assert_eq!(
            rewritten.matches('\n').count(),
            source.matches('\n').count(),
            "{rewritten}"
        );
    }
    assert_eq!(guarded("{{a+b}}"), "{{a|__bounded_add(b)}}");
    assert_eq!(guarded("{{\n a\n + b }}"), "{{\n a|__bounded_add(\nb) }}");
}

/// Comma-separated lists of any length are flat and are not capped like chains.
///
/// MiniJinja parses, compiles, and drops list, map, and tuple items, call
/// arguments, and macro parameters iteratively, so only operator, unary,
/// postfix, filter, and conditional chains (which it handles recursively)
/// are limited.
#[test]
fn long_flat_lists_are_rewritten() {
    // More items than an expression may nest or chain.
    let count = 1_124;
    let join = |item: &dyn Fn(usize) -> String| (0..count).map(item).collect::<Vec<_>>().join(", ");
    for source in [
        format!("{{{{ [{}] }}}}", join(&|index| format!("{index} + 1"))),
        format!("{{{{ ({}) }}}}", join(&|index| format!("{index} + 1"))),
        format!(
            "{{{{ {{{}}} }}}}",
            join(&|index| format!("'k{index}': {index} * 2"))
        ),
        format!(
            "{{{{ f({}) }}}}",
            join(&|index| format!("k{index}=a ~ {index}"))
        ),
        format!(
            "{{% macro m({}) %}}{{% endmacro %}}",
            join(&|index| format!("p{index}={index} * 2"))
        ),
    ] {
        let rewritten = guarded(&source);
        assert_eq!(
            rewritten.matches("__bounded_").count(),
            count,
            "{}",
            &source[..40]
        );
    }
}

/// The lexer reads numbers, strings, and names exactly as MiniJinja does.
#[test]
fn lexer_matches_minijinja_tokens() {
    let tokens =
        lex("0x1F_ff 1_000 2.5e-3 1.e5 0b101 'a\\'b' \"q\" name_1 ** // == != <= >= + .").unwrap();
    let summary: Vec<(Kind, &str)> = tokens
        .iter()
        .map(|token| (token.kind, token.text))
        .collect();
    assert_eq!(
        summary,
        [
            (Kind::Integer, "0x1F_ff"),
            (Kind::Integer, "1_000"),
            (Kind::Float, "2.5e-3"),
            (Kind::Float, "1.e5"),
            (Kind::Integer, "0b101"),
            (Kind::String, "'a\\'b'"),
            (Kind::String, "\"q\""),
            (Kind::Name, "name_1"),
            (Kind::Symbol, "**"),
            (Kind::Symbol, "//"),
            (Kind::Symbol, "=="),
            (Kind::Symbol, "!="),
            (Kind::Symbol, "<="),
            (Kind::Symbol, ">="),
            (Kind::Symbol, "+"),
            (Kind::Symbol, "."),
        ]
    );
    assert!(lex("'open").is_err());
    assert!(lex("a ! b").is_err());
    assert!(lex("é").is_err());
    assert_eq!(number_end(b"12abc", 0), (2, false));
    assert_eq!(number_end(b"0xfg", 0), (3, false));
    assert_eq!(string_end(b"'a\\", 0), None);
    assert_eq!(shorten("short"), "short");
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4_096))]

    /// A number is readable exactly if MiniJinja compiles it.
    #[test]
    fn numbers_are_read_like_minijinjas(
        number in "(0[bBoOxX])?[0-9][0-9a-fA-F_.eE+-]{0,6}|[0-9]{36,42}|0x[0-9a-f]{30,34}",
    ) {
        // The lexer may split the text; only a lone number is compared.
        if let Ok([token]) = lex(&number).as_deref()
            && matches!(token.kind, Kind::Integer | Kind::Float)
        {
            let compiled = Environment::new()
                .template_from_str(&format!("{{{{ {number} }}}}"))
                .is_ok();
            prop_assert_eq!(token.is_readable(), compiled, "{}", number);
        }
    }
}

prop_compose! {
    /// A random token soup drawn from operators, operands, and punctuation.
    fn token_soup()(pieces in prop::collection::vec(prop::sample::select(vec![
        "a", "1", "'s'", "+", "-", "*", "~", "**", "//", "(", ")", "[", "]", "{", "}",
        ",", ":", "|", "upper", "is", "not", "in", "and", "if", "else", "=", ".", "x",
        "f(", "-1", "%", "== ", "*rest", "**kw", "[1:]", "[::-1]", "sameas", "divisibleby",
    ]), 0..24)) -> String {
        pieces.join(" ")
    }
}

/// Strategy for syntactically varied MiniJinja expressions (types are not considered).
///
/// It draws every construct of the expression grammar: binary operators of
/// every precedence level, unary minus and `not` chains, conditionals with
/// and without `else`, postfix attributes, integer attributes, subscripts,
/// slices with any combination of bounds, calls with positional, keyword,
/// `*`, and `**` arguments, filters with and without arguments,
/// parenthesis-free and called tests (negated or not), string runs, and
/// list, tuple, and map literals.
fn syntax_expression() -> impl Strategy<Value = String> {
    let leaf = prop::sample::select(vec![
        "a",
        "x1",
        "1",
        "2.5",
        "0x1f",
        "'s'",
        "'a' \"b\"",
        "true",
        "none",
        "loop",
        "f()",
    ])
    .prop_map(str::to_owned);
    leaf.prop_recursive(5, 48, 3, |inner| {
        let binary = prop::sample::select(vec![
            "+", "-", "*", "/", "//", "%", "**", "~", "==", "!=", "<", ">=", "in", "not in", "and",
            "or",
        ]);
        let bound = || prop::option::of(inner.clone());
        prop_oneof![
            (inner.clone(), binary, inner.clone())
                .prop_map(|(left, operator, right)| format!("{left} {operator} {right}")),
            inner.clone().prop_map(|operand| format!("-{operand}")),
            inner.clone().prop_map(|operand| format!("not {operand}")),
            inner.clone().prop_map(|operand| format!("({operand})")),
            (
                inner.clone(),
                inner.clone(),
                prop::option::of(inner.clone())
            )
                .prop_map(|(yes, test, no)| match no {
                    Some(no) => format!("{yes} if {test} else {no}"),
                    None => format!("{yes} if {test}"),
                }),
            inner
                .clone()
                .prop_map(|operand| format!("({operand}).name.0")),
            (inner.clone(), inner.clone())
                .prop_map(|(operand, index)| format!("a[{operand}][{index}]")),
            (bound(), bound(), bound(), any::<bool>()).prop_map(|(start, stop, step, two)| {
                let part = |bound: Option<String>| bound.unwrap_or_default();
                if two {
                    format!("a[{}:{}]", part(start), part(stop))
                } else {
                    format!("a.b[{}:{}:{}]", part(start), part(stop), part(step))
                }
            }),
            (inner.clone(), inner.clone(), inner.clone()).prop_map(|(first, keyword, splat)| {
                format!("f({first}, k={keyword}, *{splat}, **kw)")
            }),
            (inner.clone(), inner.clone()).prop_map(|(operand, argument)| {
                format!("({operand}) | upper | replace({argument}, 'x') | default(d=1)")
            }),
            (inner.clone(), inner.clone(), any::<bool>()).prop_map(
                |(operand, argument, negate)| {
                    let not = if negate { "not " } else { "" };
                    format!("({operand}) is {not}divisibleby {argument}")
                }
            ),
            (inner.clone(), inner.clone())
                .prop_map(|(operand, argument)| { format!("({operand}) is sameas({argument})") }),
            (inner.clone(), inner.clone())
                .prop_map(|(first, second)| format!("[{first}, {second}]")),
            (inner.clone(), inner.clone())
                .prop_map(|(first, second)| format!("({first}, {second},)")),
            (inner.clone(), inner.clone()).prop_map(|(key, value)| format!("{{{key}: {value}}}")),
        ]
    })
}

/// Parses an expression tag body with the guard's grammar, returning the refusal if any.
fn parse_expression(body: &str) -> Result<(), Refusal> {
    let tokens = lex(body).map_err(Refusal::Syntax)?;
    let mut values = Values::new(Vec::new());
    Parser::new(body, &tokens, &mut values)
        .tag(TagKind::Expression, &mut no_open_blocks())
        .map(drop)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    /// The guard is total: any tag either rewrites (keeping every token outside
    /// guarded operators) or is kept or refused, and never panics. A rewritten
    /// tag contains no bare guarded operator, and rewriting is idempotent.
    #[test]
    fn guard_is_total_and_leaves_no_guarded_operator(body in token_soup()) {
        let source = format!("{{{{ {body} }}}}");
        // Kept and refused tags need no further check: the guard did not panic.
        if let Ok(Cow::Owned(rewritten)) = guard_operators(&source) {
            let inner = &rewritten[2..rewritten.len() - 2];
            let tag = format!("{{{{{inner}}}}}");
            let tokens = lex(statement_parts(&tag).1).unwrap();
            // Remaining `*` tokens can only be splats, directly after `(` or `,`.
            for (index, token) in tokens.iter().enumerate() {
                if token.is_guarded() {
                    prop_assert_eq!(token.text, "*");
                    prop_assert!(index > 0 && matches!(tokens[index - 1].text, "(" | ","));
                }
            }
            prop_assert_eq!(guard_operators(&rewritten).unwrap().into_owned(), rewritten.clone());
        }
    }

    /// The guard reads every expression MiniJinja compiles, and its rewrite compiles too.
    ///
    /// Review finding GUARD-DIFFERENTIAL-COVERAGE asked for a check that no
    /// tag carrying a guarded operator, slice, or splat is kept verbatim
    /// while MiniJinja accepts it. Because a tag is kept verbatim only when
    /// it has nothing to rewrite or the guard cannot parse it, this checks
    /// the stronger property that the guard's grammar covers MiniJinja's:
    /// whenever MiniJinja compiles `{{ body }}`, the guard parses the body,
    /// and the rewritten tag compiles as well. The one documented exception
    /// is a variable named `not` used as an operand, which the guard refuses.
    #[test]
    fn guard_reads_every_expression_minijinja_compiles(
        body in prop_oneof![syntax_expression(), token_soup()]
    ) {
        let source = format!("{{{{ {body} }}}}");
        let environment = minijinja::Environment::new();
        if environment.template_from_str(&source).is_err() {
            // Invalid syntax: the guard may keep or refuse it; MiniJinja rejects it.
            return Ok(());
        }
        if let Err(refusal) = parse_expression(&body) {
            prop_assert!(false, "{source}: {refusal:?}");
        }
        let rewritten = match guard_operators(&source) {
            Ok(rewritten) => rewritten,
            Err(error) => {
                prop_assert!(error.reason.contains("variable named `not`"), "{source}: {error}");
                return Ok(());
            }
        };
        prop_assert!(environment.template_from_str(&rewritten).is_ok(), "{}", rewritten);
        // So does the tag with a run-time check at every place that may get one.
        let everywhere = Values::new(vec![true; 4 * source.len()]);
        match guard_template(&source, everywhere) {
            Ok((checked, _)) => {
                prop_assert!(environment.template_from_str(&checked).is_ok(), "{}", checked);
            }
            Err(error) => {
                prop_assert!(error.reason.contains("variable named `not`"), "{source}: {error}");
            }
        }
    }
}

/// Less common statement shapes, trailing commas, and dotted filter names still rewrite.
#[test]
fn uncommon_statement_shapes_rewrite_their_expressions() {
    let cases = [
        (
            "{% call m(u + 1) %}",
            "{% call m(u|__bounded_add(1)|__bounded_nesting) %}",
        ),
        (
            "{% set a, b = c * 2, %}",
            "{% set a, b = c|__bounded_mul(2), %}",
        ),
        (
            "{% set a, b, c = d * 2, e, f %}",
            "{% set a, b, c = d|__bounded_mul(2), e, f %}",
        ),
        (
            "{% for a, in x + y %}",
            "{% for a, in x|__bounded_add(y) %}",
        ),
        (
            "{% for (a,) in x + y %}",
            "{% for (a,) in x|__bounded_add(y) %}",
        ),
        (
            "{% macro m(x, y=1 + 2,) %}",
            "{% macro m(x, y=1|__bounded_add(2),) %}",
        ),
        (
            "{% filter a.b('x' ~ y) %}",
            "{% filter a.b('x'|__bounded_concat(y)) %}",
        ),
        ("{{ f(a + 1,) }}", "{{ f(a|__bounded_add(1),) }}"),
        ("{{ [a + 1,] }}", "{{ [a|__bounded_add(1),] }}"),
        ("{{ () + a }}", "{{ ()|__bounded_add(a) }}"),
    ];
    for (source, expected) in cases {
        assert_eq!(guarded(source), expected, "{source}");
    }
}

/// Statements missing a required keyword are refused when they hold a guarded operator.
#[test]
fn malformed_statements_with_guarded_operators_are_refused() {
    for source in [
        "{% (a + b) %}",
        "{% for x of a + b %}",
        "{% for x in a + b recursive if x %}",
        "{% set x a + b %}",
        "{% with x a + b %}",
        "{% macro m(a + b) %}",
        "{% call(u) m(a + b) c %}",
        "{% do a + b c %}",
        "{% autoescape a + b c %}",
        "{% filter a.('x' ~ y) %}",
    ] {
        let error = guard_operators(source).expect_err(source);
        assert!(
            error.to_string().contains("cannot be bounded"),
            "{source}: {error}"
        );
    }
}
