//! Compares the sandbox's containers with the MiniJinja builtins they replace.

use std::panic::{AssertUnwindSafe, catch_unwind};

use minijinja::{Environment, context};

use super::*;
use crate::tokenization::chat_template::{guard::guard_operators, sandbox};

/// Everything a template can observe of `v` but its length.
const PROBE: &str = "{{ v }} {{ v is sequence }} {{ v is iterable }} {{ v is mapping }} \
    {{ v|list }} {{ v|tojson }} {{ v[0] }} {{ v[1] }} {{ v[-1] }} {{ v[9] is undefined }} \
    {{ v|first }} {{ not v }} {{ v == v }} {{ v|pprint }} \
    {% for x in v %}{{ loop.index }} {{ x }}{{ loop.last }};{% endfor %}";
/// The length of `v`, which MiniJinja does not know for some views of `lazy`.
const LENGTH: &str = "{{ v|length }}{% for x in v %} {{ loop.length }}{% endfor %}";

/// Variables of the compared templates; `lazy` cannot tell its length.
fn variables() -> Value {
    context! {
        l => vec![
            Value::from(1),
            Value::from("b"),
            Value::from(vec![3, 4]),
            context! { k => 4 },
            Value::from(()),
        ],
        m => context! { b => 1, a => vec![2] },
        lazy => Value::make_iterable(|| (0..6).filter(|_| true)),
        people => vec![
            context! { name => "x", city => "B" },
            context! { name => "y", city => "a" },
            context! { name => "z", city => "b" },
            context! { name => "w" },
        ],
    }
}

/// Renders `source` with `environment`; an error becomes its kind and detail, without a location.
fn outcome(environment: &Environment<'_>, source: &str) -> Result<String, String> {
    environment
        .render_str(source, variables())
        .map_err(|error| format!("{:?}: {:?}", error.kind(), error.detail()))
}

/// The output of `source` with MiniJinja's builtins, and with the sandbox's.
fn outcomes(source: &str) -> [Result<String, String>; 2] {
    let budget = Arc::new(RenderBudget::new(
        crate::tokenization::chat_template::sandbox::RenderLimits::for_context_bytes(0),
    ));
    let mut sandboxed = Environment::new();
    sandbox::install(&mut sandboxed, &budget);
    let guarded = guard_operators(source).expect("an accepted template");
    [
        outcome(&Environment::new(), source),
        outcome(&sandboxed, &guarded),
    ]
}

/// Slices, reversed values, rows, merged maps, and groups look exactly like MiniJinja's.
#[test]
fn replacements_look_like_minijinjas_results() {
    for expression in [
        "l[1:]",
        "l[:2]",
        "l[::2]",
        "l[-2:]",
        "l[-2:-1]",
        "l[::-1]",
        "l[3:0:-1]",
        "l[3:1:-2]",
        "l[9:]",
        "l[1:4][1:]",
        "l[1:4][::-1]",
        "l[::-1][1:3]",
        "l[1:][0:0]",
        "l|reverse",
        "l[1:]|reverse",
        "l|reverse|reverse",
        "l|reverse|list",
        "range(7)[1:5]",
        "range(7)[::3]",
        "range(7)[::-2]",
        "range(7)|reverse",
        "m|items|list",
        "(m|items)[1:]",
        "(m|items)[::-1]",
        "lazy|list",
        "lazy|reverse",
        "lazy[::-1]",
        "lazy[4:1:-1]",
        "l|zip(range(9))",
        "l|zip('xyz', m)",
        "[]|zip(l)",
        "l|zip([])",
        "l|zip",
        "m|zip(m)",
        "l|zip(l)|reverse",
        "people|groupby('city')",
        "people|groupby('city', default='B')",
        "people|groupby(attribute='city', case_sensitive=true)",
        "(people|groupby('city')|last).list",
        "(people|groupby('city')|last)",
        "none|reverse",
        "l|map('reverse')|list if false else [1]",
    ] {
        let length = if expression.starts_with("lazy") {
            ""
        } else {
            LENGTH
        };
        let source = format!("{{% set v = {expression} %}}{PROBE}{length}");
        let [engine, sandboxed] = outcomes(&source);
        assert_eq!(sandboxed, engine, "{expression}");
    }
}

/// Merged maps look exactly like MiniJinja's chained ones.
#[test]
fn merged_maps_look_like_minijinjas_chains() {
    let probe = "{{ v }} {{ v|length }} {{ v is mapping }} {{ v is sequence }} {{ v|list }} \
        {{ v|items|list }} {{ v|dictsort }} {{ v.a }} {{ v['b'] }} {{ v.zz is undefined }} \
        {{ v|tojson }} {{ v.keys is undefined }} {% for k in v %}{{ k }}={{ v[k] }};{% endfor %}";
    for expression in [
        "m|chain",
        "m|chain({'c': 3})",
        "m|chain({'a': 7})",
        "m|chain({'a': 7}, {'b': none, 'a': 8})",
        "{}|chain({})",
        "{1: 'x'}|chain({1: 'y', 'k': 2})",
    ] {
        let source = format!("{{% set v = {expression} %}}{probe}");
        let [engine, sandboxed] = outcomes(&source);
        assert_eq!(sandboxed, engine, "{expression}");
        assert!(sandboxed.is_ok(), "{expression}: {sandboxed:?}");
    }
    // An undefined value does not hide an earlier one.
    let source = "{% set v = {'a': 1}|chain({'a': nothing, 'b': nothing}) %}{{ v.a }}{{ v|length }}{{ v.b is undefined }}";
    let [engine, sandboxed] = outcomes(source);
    assert_eq!(sandboxed, engine);
    assert_eq!(sandboxed.as_deref(), Ok("12true"));
}

/// Slices of a string with a negative step hold MiniJinja's characters, and none where it panics.
#[test]
fn characters_are_selected_like_minijinjas() {
    let environment = Environment::new();
    let slice = environment
        .compile_expression("text[start:stop:step]")
        .expect("a valid expression");
    let bounds = [None, Some(i64::MIN), Some(i64::MAX)]
        .into_iter()
        .chain((-7..=7).map(Some))
        .collect::<Vec<_>>();
    for text in ["", "a", "a\u{f1}b", "\u{e9}\u{6f22}\u{1f642}xyz"] {
        for (&start, &stop) in bounds
            .iter()
            .flat_map(|start| bounds.iter().map(move |stop| (start, stop)))
        {
            for step in [-1, -2, -3, -9, -i64::MAX] {
                let engine = catch_unwind(AssertUnwindSafe(|| {
                    slice.eval(context! { text, start, stop, step })
                }));
                let expected = match engine {
                    Ok(sliced) => sliced.expect("a slice of a string").to_string(),
                    Err(_) => String::new(),
                };
                assert_eq!(
                    sliced_text(text, start, stop, step),
                    expected,
                    "{text:?}[{start:?}:{stop:?}:{step}]"
                );
            }
        }
    }
    // MiniJinja cannot negate this step.
    assert_eq!(sliced_text("abc", None, None, i64::MIN), "c");
}

/// Mistakes are reported with MiniJinja's words.
#[test]
fn mistakes_are_reported_like_minijinjas() {
    for expression in [
        "l['a':]",
        "l[:'a']",
        "l[::'a']",
        "l['a'::0]",
        "l[::0]",
        "l[nothing:]",
        "m[1:]",
        "5[1:]",
        "5[::0]",
        "l|zip(5)",
        "5|zip(l)",
        "5|reverse",
        "people|groupby",
        "people|groupby('city', unknown=1)",
        "5|groupby('city')",
    ] {
        let source = format!("{{{{ {expression} }}}}");
        let [engine, sandboxed] = outcomes(&source);
        assert!(engine.is_err(), "{expression}: {engine:?}");
        assert_eq!(sandboxed, engine, "{expression}");
    }
}

/// Where a result differs from MiniJinja's, it is the more useful one.
#[test]
fn documented_differences_from_minijinja() {
    for (expression, engine_fails, expected) in [
        // The collected slice of a lazy iterable knows its length, and prints its items.
        ("lazy[1:3]|length", true, "2"),
        ("lazy[1:4]", false, "[1, 2, 3]"),
        ("lazy|zip(lazy)|length", true, "6"),
        // MiniJinja's arithmetic fails for these: it panics, or counts one item.
        ("[][::-1]|list", true, "[]"),
        ("[][::-1]|length", false, "0"),
        ("[1, 2, 3][0:2:-1]|list", cfg!(debug_assertions), "[]"),
        ("''[::-1]", true, ""),
        ("'abc'[0:2:-1]", cfg!(debug_assertions), ""),
        // MiniJinja leaves the keys of a map in order; Jinja2 reverses them.
        ("m|reverse|list", false, "[\"b\", \"a\"]"),
        // MiniJinja's rows end before the first when an operand is no iterable.
        ("lazy|zip(l, 5)|list", false, "error"),
    ] {
        let source = format!("{{{{ {expression} }}}}");
        let guarded = guard_operators(&source).expect("an accepted template");
        let plain = catch_unwind(|| outcome(&Environment::new(), &source));
        assert_eq!(
            !matches!(plain, Ok(Ok(_))),
            engine_fails,
            "{expression}: {plain:?}"
        );
        let budget = Arc::new(RenderBudget::new(
            crate::tokenization::chat_template::sandbox::RenderLimits::for_context_bytes(0),
        ));
        let mut sandboxed = Environment::new();
        sandbox::install(&mut sandboxed, &budget);
        let actual = outcome(&sandboxed, &guarded);
        match expected {
            "error" => assert!(actual.is_err(), "{expression}: {actual:?}"),
            text => assert_eq!(actual.as_deref(), Ok(text), "{expression}"),
        }
    }
}

/// Views share their list; everything that is collected is charged.
#[test]
fn views_are_free_and_copies_are_charged() {
    let limits = crate::tokenization::chat_template::sandbox::RenderLimits::for_context_bytes(0);
    let budget = RenderBudget::new(limits);
    let list = Value::from((0..100).map(Value::from).collect::<Vec<_>>());
    let mut view = sliced(&budget, &list, Some(1), None, 1).expect("a slice");
    for _ in 0..50 {
        view = sliced(&budget, &view, Some(1), None, 1).expect("a slice");
        view = reversed_items(&budget, &view).expect("a reversed slice");
    }
    assert_eq!(view.len(), Some(49));
    let held = view
        .downcast_object_ref::<SliceView>()
        .expect("a view of the list");
    assert_eq!(held.base().len(), 100);
    assert!(std::ptr::eq(
        Arc::as_ptr(held.base()),
        list.downcast_object_ref::<Vec<Value>>().expect("a list")
    ));
    assert_eq!(budget.produced(), 0);

    let item = size_of::<Value>();
    let range = Value::make_iterable(|| 0..100);
    sliced(&budget, &range, Some(90), None, 1).expect("a slice");
    assert_eq!(budget.produced(), 10 * item);
    zipped(&budget, &[list.clone(), range]).expect("rows");
    assert_eq!(budget.produced(), (10 + 100 * 3) * item);
}

/// Rows count against the limit of one sequence, whatever their operands claim.
#[test]
fn endless_operands_are_refused() {
    let limits = crate::tokenization::chat_template::sandbox::RenderLimits::for_context_bytes(0);
    let budget = RenderBudget::new(limits);
    let endless = Value::make_iterable(|| 0u64..);
    let error = zipped(&budget, &[endless.clone(), endless.clone()]).unwrap_err();
    assert!(error.to_string().contains("resource limit"), "{error}");
    let error = sliced(&budget, &endless, None, None, -1).unwrap_err();
    assert!(error.to_string().contains("resource limit"), "{error}");
}
