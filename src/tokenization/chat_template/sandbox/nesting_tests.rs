//! Tests of the run-time nesting checks and the context's nesting limit.

use minijinja::context;
use serde_json::json;

use super::*;
use crate::tokenization::chat_template::{
    guard::VALUE_NESTING,
    sandbox::{RenderBudget, install as install_sandbox},
};

/// A value of `levels` containers, each built by `wrap` around the one before.
fn nested(levels: usize, wrap: impl Fn(Value) -> Value) -> Value {
    (0..levels).fold(Value::from("x"), |value, _| wrap(value))
}

/// `[value]`.
fn list(value: Value) -> Value {
    Value::from(vec![value])
}

/// An environment with the sandbox's filters and namespaces.
fn environment() -> Environment<'static> {
    let limits = RenderLimits::for_context_bytes(0);
    let mut environment = Environment::new();
    install_sandbox(&mut environment, &Arc::new(RenderBudget::new(limits)));
    environment
}

/// Renders `source` with the variable `v`, or returns the error's text.
fn render(source: &str, v: Value) -> Result<String, String> {
    environment()
        .render_str(source, context! { v })
        .map_err(|error| error.to_string())
}

/// Every container counts one level, and the limit is exact.
#[test]
fn containers_nest_up_to_the_limit() {
    /// Builds one more container around a value.
    type Wrap = fn(Value) -> Value;
    let wraps: [(&str, Wrap); 5] = [
        ("list", list),
        ("map value", |value| context! { k => value }),
        ("map key", |value| {
            Value::from(BTreeMap::from([(value, Value::from(1))]))
        }),
        ("second item", |value| {
            Value::from(vec![Value::from(1), value, Value::from("y")])
        }),
        ("lazy iterable", |value| {
            Value::make_iterable(move || std::iter::once(value.clone()))
        }),
    ];
    for (name, wrap) in wraps {
        for filter in [NESTING_FILTER, OPERAND_FILTER] {
            let source = format!("{{% set w = v|{filter} %}}ok");
            let accepted = render(&source, nested(VALUE_NESTING, wrap));
            assert_eq!(accepted.as_deref(), Ok("ok"), "{name}");
            let error = render(&source, nested(VALUE_NESTING + 1, wrap)).unwrap_err();
            assert!(
                error.contains("a value nests lists and maps deeper than 208 levels"),
                "{name}: {error}"
            );
        }
    }
}

/// The checks return their operand, whatever it is.
#[test]
fn checks_pass_values_on() {
    for filter in [NESTING_FILTER, OPERAND_FILTER] {
        for expression in [
            "none",
            "nothing is undefined",
            "1.5",
            "'text'",
            "[1, [2]]",
            "{'a': [1]}",
            "range(3)",
            "[1, 2, 3]|reverse",
            "dict(a=1)",
        ] {
            let plain = render(&format!("{{{{ {expression} }}}}"), Value::UNDEFINED);
            let checked = render(
                &format!("{{{{ ({expression})|{filter} }}}}"),
                Value::UNDEFINED,
            );
            assert_eq!(checked, plain, "{expression}");
            assert!(plain.is_ok(), "{expression}: {plain:?}");
        }
        let macros = format!("{{% macro m(a) %}}{{% endmacro %}}{{{{ (m|{filter}).name }}}}");
        assert_eq!(render(&macros, Value::UNDEFINED).as_deref(), Ok("m"));
    }
}

/// A slice counts as deep as the list it keeps alive, and a group shows its items.
#[test]
fn views_count_what_they_hold() {
    let source = |expression: &str| format!("{{% set w = ({expression})|{NESTING_FILTER} %}}ok");
    let deep = || nested(VALUE_NESTING, list);
    for (expression, accepted) in [
        ("v|__bounded_slice(0, 0, none)", true),
        ("[v]|__bounded_slice(0, 0, none)", false),
        ("[v]|reverse", false),
        ("[v]|first", true),
        ("[1]|zip([v])", false),
        ("[{'k': v}]|groupby('k')", false),
        ("[{'k': 1, 'v': v[0]}]|groupby('k')", false),
        ("[{'k': 1, 'v': v[0][0][0]}]|groupby('k')", false),
        ("[{'k': 1, 'v': v[0][0][0][0]}]|groupby('k')", true),
        ("v|chain([1])", true),
        ("{'a': v}|chain({'b': 1})", false),
        ("dict(a=v)", false),
    ] {
        let outcome = render(&source(expression), deep());
        assert_eq!(outcome.is_ok(), accepted, "{expression}: {outcome:?}");
    }
}

/// A namespace is one level where it is stored, and refused where its items would be visited.
#[test]
fn namespaces_are_stored_but_not_descended_into() {
    let deep = nested(VALUE_NESTING, list);
    let source =
        "{% set n = namespace(v=v) %}{% set n.me = n %}{% set w = [n, n.v]|__bounded_nesting %}ok";
    // The attribute itself is visible in the list and one level too deep there.
    assert!(render(source, deep.clone()).is_err());
    let source =
        "{% set n = namespace(v=v) %}{% set n.me = n %}{% set w = [n]|__bounded_nesting %}ok";
    assert_eq!(render(source, deep).as_deref(), Ok("ok"));
    for expression in ["n", "[1, n]", "{'k': [n]}", "[n]|reverse"] {
        let source =
            format!("{{% set n = namespace() %}}{{{{ ({expression})|__bounded_operand }}}}");
        let error = render(&source, Value::UNDEFINED).unwrap_err();
        assert!(error.contains("holds a namespace"), "{expression}: {error}");
    }
    // An attribute read out of a namespace is an ordinary value.
    let source = "{% set n = namespace(a=[1]) %}{{ n.a|__bounded_operand }}";
    assert_eq!(render(source, Value::UNDEFINED).as_deref(), Ok("[1]"));
}

/// A `loop` may be stored, but neither in a container nor where an operation descends into it.
#[test]
fn loops_are_stored_alone_or_refused() {
    let use_of = |expression: &str, filter: &str| {
        let source = format!(
            "{{% for i in [7] %}}{{% set w = {expression}|{filter} %}}{{{{ w.index }}}}{{% endfor %}}"
        );
        render(&source, Value::UNDEFINED)
    };
    assert_eq!(use_of("loop", NESTING_FILTER).as_deref(), Ok("1"));
    for (expression, filter) in [
        ("loop", OPERAND_FILTER),
        ("[loop]", NESTING_FILTER),
        ("[loop]", OPERAND_FILTER),
        ("{'a': [1, loop]}", NESTING_FILTER),
        ("([loop]|reverse)", NESTING_FILTER),
        ("dict(a=loop)", NESTING_FILTER),
    ] {
        let error = use_of(expression, filter).unwrap_err();
        assert!(
            error.contains("`loop` is used as a value"),
            "{expression}: {error}"
        );
    }
}

/// Only what goes to MiniJinja's own `Display` is checked before it is printed.
#[test]
fn printing_is_checked_where_the_engine_prints() {
    /// Renders `{{ print(v) }}` with a function that passes its argument to `check`.
    fn printed(
        check: fn(&State<'_, '_>, &Value) -> Result<(), Error>,
        v: Value,
    ) -> Result<String, String> {
        let mut environment = environment();
        environment.add_function("print", move |state: &State<'_, '_>, value: Value| {
            check(state, &value).map(|()| "ok")
        });
        environment
            .render_str("{{ print(v) }}", context! { v })
            .map_err(|error| error.to_string())
    }
    let lazy = |value: Value| Value::make_iterable(move || std::iter::once(value.clone()));
    let shallow = nested(VALUE_NESTING - 1, list);
    let deep = nested(VALUE_NESTING, list);
    for value in [
        Value::from("x"),
        Value::from(1),
        Value::UNDEFINED,
        Value::from(()),
    ] {
        assert_eq!(printed(check_printed, value.clone()).as_deref(), Ok("ok"));
        assert_eq!(printed(check_displayed, value).as_deref(), Ok("ok"));
    }
    // `pycompat` prints lists and maps, and stops by itself.
    for value in [list(deep.clone()), context! { k => deep.clone() }] {
        assert_eq!(printed(check_printed, value.clone()).as_deref(), Ok("ok"));
        let error = printed(check_displayed, value).unwrap_err();
        assert!(error.contains("deeper than 208 levels"), "{error}");
    }
    for check in [check_printed, check_displayed] {
        assert_eq!(printed(check, lazy(shallow.clone())).as_deref(), Ok("ok"));
        let error = printed(check, lazy(deep.clone())).unwrap_err();
        assert!(error.contains("deeper than 208 levels"), "{error}");
    }
}

/// The names by which the walk recognizes MiniJinja's private objects.
#[test]
fn engine_types_keep_their_names() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut environment = environment();
    let names = Arc::clone(&seen);
    environment.add_filter("type_name", move |value: Value| {
        let name = value.as_object().map(|object| object.type_name());
        names.lock().expect("no panic").push(name);
    });
    environment
        .render_str(
            "{% for i in [1] %}{{ loop|type_name }}{% endfor %}{{ namespace()|type_name }}",
            (),
        )
        .expect("the template renders");
    assert_eq!(
        *seen.lock().expect("no panic"),
        [
            Some("minijinja::vm::loop_object::Loop"),
            Some("minijinja::value::namespace_object::Namespace"),
        ]
    );
}

/// Shared containers are measured once, so a value with 2^200 paths costs 200 steps.
#[test]
fn shared_parts_are_measured_once() {
    let mut measured = Measured::new(500, VALUE_NESTING);
    let shared = nested(200, |value| Value::from(vec![value.clone(), value]));
    let shape = measured.shape(&shared).expect("a shallow value");
    assert_eq!(shape.depth, 200);
    assert_eq!(measured.visits, 400);
    // The second time costs nothing, a new container its own items.
    measured.shape(&shared).expect("a known value");
    assert_eq!(measured.visits, 400);
    let around = Value::from(vec![shared.clone(), shared]);
    assert_eq!(measured.shape(&around).expect("a new list").depth, 201);
    assert_eq!(measured.visits, 402);
}

/// Values that compute their items cannot keep the walk busy.
#[test]
fn inspecting_items_is_limited() {
    let mut measured = Measured::new(1_000, VALUE_NESTING);
    let endless = Value::make_iterable(|| 0u64..);
    let error = measured.shape(&endless).unwrap_err().to_string();
    assert!(error.contains("took more than 1000 steps"), "{error}");
}

/// The context may nest 136 levels, itself included, whatever it is made of.
#[test]
fn contexts_nest_up_to_their_limit() {
    let lists = |levels: usize| (0..levels).fold(json!(1), |value, _| json!([value]));
    let maps = |levels: usize| (0..levels).fold(json!(1), |value, _| json!({ "k": value, "j": 2 }));
    for (name, form) in [
        ("lists", &lists as &dyn Fn(usize) -> serde_json::Value),
        ("maps", &maps),
    ] {
        assert!(check_context(&form(CONTEXT_NESTING)).is_ok(), "{name}");
        let error = check_context(&form(CONTEXT_NESTING + 1)).unwrap_err();
        assert!(error.to_string().contains("nesting exceeds 136 levels"));
        // An empty container counts as well.
        let empty = (1..CONTEXT_NESTING).fold(json!([]), |value, _| json!([1, value]));
        assert!(check_context(&empty).is_ok(), "{name}");
        assert!(check_context(&json!([empty])).is_err(), "{name}");
    }
    assert!(check_context(&json!("text")).is_ok());
}
