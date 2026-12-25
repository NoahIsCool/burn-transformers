//! Tests of which values the guard checks at run time, where, and whether its bounds hold.

use std::sync::{Arc, Mutex};

use minijinja::{Error, ErrorKind, UndefinedBehavior, Value, value::ValueKind};
use proptest::prelude::*;
use serde_json::json;

use super::super::{calls::copied_bound, guard_operators, guard_template, tests::on_small_stack};
use super::*;
use crate::tokenization::chat_template::{
    render_template, render_template_with, sandbox::RenderLimits,
};

/// `source` after the guard, which must accept it.
fn guarded(source: &str) -> String {
    guard_operators(source)
        .unwrap_or_else(|error| panic!("{source}: {error}"))
        .into_owned()
}

/// Templates whose values have a bound are compiled as written.
#[test]
fn bounded_values_are_left_alone() {
    for source in [
        // Reading, wrapping once, and taking apart.
        "{% set x = [y] %}{{ x }}",
        "{% set x = {'a': [y, [y]]} %}{{ x.a[0] ~ x }}",
        "{% for m in messages %}{% set c = m.content %}{{ c|upper }}{% endfor %}",
        "{% for m in messages %}{% for p in m.content %}{% set m = p %}{{ m }}{% endfor %}{% endfor %}",
        // A loop that replaces, copies, or extends a flat list.
        "{% for i in x %}{% set y = x %}{% set x = y %}{% endfor %}{{ x }}",
        "{% for i in x %}{% set l = l + [i] %}{% endfor %}{{ l }}",
        "{% for i in x %}{% set l = l + [{'role': i.role, 'content': i.content}] %}{% endfor %}{{ l|tojson }}",
        "{% for i in x %}{% set x = x[1:] %}{% endfor %}{{ x }}",
        "{% for i in x %}{% set s = s ~ i %}{% endfor %}{{ s }}",
        "{% for i in x %}{% set x = [x][0] %}{% endfor %}{{ x }}",
        "{% for i in x %}{% set x = x|batch(2)|first %}{% endfor %}{{ x }}",
        "{% for i in x %}{% set x = x|map(attribute='a')|list %}{% endfor %}{{ x }}",
        "{% for i in x %}{% set n = (x|length) + 1 %}{% set y = [n, i.name|upper] %}{% endfor %}{{ y }}",
        // Namespaces: attributes are told apart by name.
        "{% set ns = namespace(a=0, l=[]) %}{% for i in x %}{% set ns.a = ns.a + 1 %}{% set ns.l = ns.l + [i] %}{% endfor %}{{ ns.l }}",
        "{% set ns = namespace(a=[], b=[]) %}{% for i in x %}{% set ns.b = [ns.a] %}{% endfor %}{{ ns.b }}",
        "{% set ns = namespace() %}{% set ns.a = x %}{% set ns.b = {'k': ns.a} %}{{ ns.b }}",
        // Macros return text, however often they call each other.
        "{% macro f(v) %}{% for w in v %}{{ f(w) }}{% endfor %}{% endmacro %}{{ f(x) }}",
        "{% macro f(v) %}{{ f([1]) }}{% endmacro %}{% set r = [f(x)] %}{{ r }}",
        "{% macro f(v, w=[1]) %}{% set v = w %}{{ v }}{% endmacro %}{{ f(x, w=[x]) }}",
        "{% for i in x recursive %}{{ i.name }}{{ loop(i.children) }}{% endfor %}",
        "{% for i in x %}{{ loop.index ~ loop.cycle('a', 'b') ~ loop.previtem ~ loop.last }}{% endfor %}",
        "{% for i in x %}{% if loop.changed(i) %}{{ i }}{% endif %}{% endfor %}",
        "{% macro f() %}{{ caller() }}{% endmacro %}{% call f() %}{{ x }}{% endcall %}",
        "{% set x %}{{ x }}{% endset %}{% set x | trim %}{{ x }}{% endset %}{{ x }}",
        "{% for k, v in x|items %}{% for k, v in v.items() %}{{ k ~ v }}{% endfor %}{% endfor %}",
        "{% for k, v in x|dictsort %}{{ k }}={{ v }}{% endfor %}",
        // A macro that calls itself nests its argument once per nested call at most.
        "{% macro f(x) %}{{ f([x]) }}{% endmacro %}",
        "{% macro f(x) %}{{ f(x=[x]) }}{% endmacro %}",
        "{% macro f(x) %}{{ f(*[[x]]) }}{% endmacro %}",
        "{% macro f(x) %}{{ f(**{'x': [x]}) }}{% endmacro %}",
        "{% macro f(x) %}{% call(x) f(1) %}{{ caller([x]) }}{% endcall %}{% endmacro %}",
        "{% macro f(x) %}{{ caller([x]) }}{% endmacro %}{% call(z) f(1) %}{{ f(z) }}{% endcall %}",
        "{% macro type(t) %}{% if t is mapping %}{{ 'list[' + type(t|items) + ']' }}{% endif %}{% endmacro %}{{ type(x) }}",
        // The variables of a loop, `with` block, or macro end with it.
        "{% for i in [y] %}{% for y in [[y]] %}{% endfor %}{% endfor %}",
        "{% for i in y %}{% for j in [x, 1] %}{% set x = [j] %}{% endfor %}{% endfor %}",
        "{% for x in y %}{% set l = [x] %}{% endfor %}{% for l in y %}{% set x = [l] %}{% endfor %}",
        "{% macro f(d) %}{% for k, v in d|items %}{{ k }}{% endfor %}{% endmacro %}\
         {% macro g(v) %}{% set d = namespace(l=[]) %}{% set d.l = [v] + d.l %}{{ f({'l': d.l}) }}{% endmacro %}",
        // A variable the template has assigned is no use of the macro or function of its name.
        "{% macro word(w) %}{{ w }}{% endmacro %}\
         {% macro f(w) %}{% set word = w.word %}{% if w %}{{ word[1:] }}{{ f([word]) }}{% endif %}{% endmacro %}",
        "{% macro word(w) %}{{ w }}{% endmacro %}{% macro f(x) %}{% for word in x %}{{ word }}{{ f([x]) }}{% endfor %}{% endmacro %}",
        "{% macro tool(t, namespace='functions') %}{{ namespace ~ '.' ~ t.name }}{% endmacro %}{{ tool(x) }}",
        // The render ends at a filter or method nobody has, and at `dict(...)` of a list.
        "{% for i in y %}{% set x = x|unknown_filter %}{% endfor %}",
        "{% for i in y %}{% set x = x.unknown_method() %}{% endfor %}",
        "{% for i in y %}{% set x = '{}'.format([x]) %}{% endfor %}",
        "{% for i in y %}{% set l = l.append([l]) %}{% endfor %}",
        "{% for i in y %}{% set x = dict((x|items|list) + [('a', x)]) %}{% endfor %}",
    ] {
        assert_eq!(
            guarded(source).matches("__bounded_nesting").count(),
            0,
            "{source}"
        );
        assert_eq!(
            guarded(source).matches("__bounded_operand").count(),
            0,
            "{source}"
        );
    }
}

/// Templates that may nest a value once per iteration check it wherever it is stored.
#[test]
fn growing_values_are_checked_where_they_are_stored() {
    for source in [
        "{% for i in y %}{% set x = [x] %}{% endfor %}",
        "{% for i in y %}{% set x = {'a': x} %}{% endfor %}",
        "{% for i in y %}{% set x = {x: 1} %}{% endfor %}",
        "{% for i in y %}{% set x = (x, 1) %}{% endfor %}",
        "{% for i in y %}{% set x = 1, x %}{% endfor %}",
        "{% for i in y %}{% set x = (x,) %}{% endfor %}",
        "{% for i in y %}{% set a, b = [b], a %}{% endfor %}",
        "{% for i in y %}{% set x = i or [x] %}{% endfor %}",
        "{% for i in y %}{% set x = [x] if i else i %}{% endfor %}",
        "{% for i in y %}{% set x = [1] + [x] %}{% endfor %}",
        "{% for i in y %}{% set x = 3 * [x] %}{% endfor %}",
        "{% for i in y %}{% set x = z|default([x]) %}{% endfor %}",
        "{% for i in y %}{% set x = z|default(a=x) %}{% endfor %}",
        "{% for i in y %}{% set x = [x][0:1] %}{% endfor %}",
        "{% for i in y %}{% set x = x|items %}{% endfor %}",
        "{% for i in y %}{% set x = x|items|list %}{% endfor %}",
        "{% for i in y %}{% set x = {1: x}.items() %}{% endfor %}",
        "{% for i in y %}{% set x = {1: x}.values() %}{% endfor %}",
        "{% for i in y %}{% set x = {}.get(1, [x]) %}{% endfor %}",
        "{% for i in y %}{% set x = x|batch(1) %}{% endfor %}",
        "{% for i in y %}{% set x = [1]|batch(2, x) %}{% endfor %}",
        "{% for i in y %}{% set x = x|slice(1) %}{% endfor %}",
        "{% for i in y %}{% set x = [1]|zip(x) %}{% endfor %}",
        "{% for i in y %}{% set x = x|groupby('a') %}{% endfor %}",
        "{% for i in y %}{% set x = [1]|map(attribute='a', default=x) %}{% endfor %}",
        "{% for i in y %}{% set x = [1]|map('default', x) %}{% endfor %}",
        "{% for i in y %}{% set x = x|map('items')|list %}{% endfor %}",
        "{% for i in y %}{% set x = [x]|map('map', 'list')|list %}{% endfor %}",
        "{% for i in y %}{% set x = {}|chain({'a': x}) %}{% endfor %}",
        "{% for i in y %}{% set x = dict(a=x) %}{% endfor %}",
        "{% for i in y %}{% set x = dict({}, **{'a': x}) %}{% endfor %}",
        "{% for i in y %}{% set x = loop.cycle([x]) %}{% endfor %}",
        "{% with x = [x] %}{% endwith %}",
        "{% macro f(x=[x]) %}{% endmacro %}",
        "{% macro f(x) %}{% set g = f %}{{ g([x]) }}{% endmacro %}",
        "{% macro f(x) %}{{ [f][0]([x]) }}{% endmacro %}",
        "{% macro f(x) %}{{ {'g': f}.g([x]) }}{% endmacro %}",
        "{% macro f(x) %}{% for i in [1] %}{% if x %}{% set f = 1 %}{% endif %}{{ f([x]) or f }}{% endfor %}{% endmacro %}",
        "{% macro f(x) %}{{ f({}.get('a', x=[x])) }}{% endmacro %}",
        // An argument reaches its parameter by position, by name, or after a splat.
        "{% macro f(a, x) %}{% set g = f %}{{ f(1, [x]) }}{% endmacro %}",
        "{% macro f(a, x) %}{% set g = f %}{{ f(1, x=[x]) }}{% endmacro %}",
        "{% macro f() %}{{ f(caller=[caller]) }}{% endmacro %}",
        "{% for i in y recursive %}{{ loop(*[[i, [i]]]) }}{% endfor %}",
        // The `else` of a loop runs after it, among the variables around it.
        "{% for i in y %}{% for j in i %}{% else %}{% set x = z %}{% endfor %}{% set z = [x] %}{% endfor %}",
        // A macro can take the name of a function, and more than it.
        "{% macro dict(x) %}{% set y = {}.get('a', z=1) %}{{ dict([x] + [1]) }}{% endmacro %}",
        // What a nested call stores in a namespace outlives it.
        "{% set ns = namespace(l=1) %}{% macro f(x) %}{% set ns.l = [x] %}{{ f(ns.l) }}{% endmacro %}",
        // A recursive loop and a block see the variables of the place that runs them.
        "{% for i in y recursive %}{{ loop([i, [i]]) }}{% endfor %}",
        "{% for i in y recursive %}{% set z = [x] %}{% with x = z %}{{ loop(i) }}{% endwith %}{% endfor %}",
        "{% set ns = namespace(l=1) %}{% block b %}{% set ns.l = [x] %}{% endblock %}\
         {% for i in y %}{% for x in [ns.l] %}{{ self.b() }}{% endfor %}{% endfor %}",
        "{% set ns = namespace(l=1) %}{% for i in y %}{% set ns.l = [ns.l] %}{% endfor %}",
        "{% set ns = namespace(l=1) %}{% for i in y %}{% set ns = namespace(l=[ns.l]) %}{% endfor %}",
        "{% set ns = namespace(l=1) %}{% for i in y %}{% set ns.l = [ns['l']] %}{% endfor %}",
        "{% set ns = namespace(l=1) %}{% for i in y %}{% set ns.l = [ns|attr('l')] %}{% endfor %}",
        "{% set ns = namespace(l=1) %}{% for i in y %}{% set m = ns %}{% set m.l = [m.l] %}{% endfor %}",
        "{% set ns = namespace({'l': 1}) %}{% for i in y %}{% set ns = namespace({'l': [ns.l]}) %}{% endfor %}",
        "{% set ns = namespace() %}{% set ns.me = ns %}",
        "{% for i in y %}{% set x = loop %}{% if loop.changed(x) %}{% endif %}{% endfor %}",
        "{% for i in y %}{% set l = [l] %}{% for j in [l] %}{% set x = loop %}{% endfor %}{% endfor %}",
        "{% for i in y %}{% set x = [x] %}{% set x = x[0] %}{% set x = [x, x] %}{% endfor %}",
    ] {
        let rewritten = guarded(source);
        assert!(
            rewritten.contains("|__bounded_nesting"),
            "{source}\n{rewritten}"
        );
    }
}

/// Which operands of a template with unbounded values are checked, and how the text looks.
#[test]
fn checks_stand_where_values_are_stored_or_descended_into() {
    /// Makes `x` a value without a bound, whose own store is checked.
    const GROW: &str = "{% set n = namespace() %}{% for i in y %}{% set n.l = [n.l] %}{% endfor %}\
                        {% set x = n.l %}";
    /// [`GROW`] after the guard.
    const GROWN: &str = "{% set n = namespace() %}\
                         {% for i in y %}{% set n.l = [n.l]|__bounded_nesting %}{% endfor %}\
                         {% set x = n.l|__bounded_nesting %}";
    for (source, expected) in [
        // Stored values.
        ("{% set z = x %}", "{% set z = x|__bounded_nesting %}"),
        (
            "{% set z = x if y else 1 %}",
            "{% set z = (x if y else 1)|__bounded_nesting %}",
        ),
        ("{% set z = x, 1 %}", "{% set z = x|__bounded_nesting, 1 %}"),
        (
            "{% with z = x.a %}{% endwith %}",
            "{% with z = x.a|__bounded_nesting %}{% endwith %}",
        ),
        (
            "{% for z in x %}{% endfor %}",
            "{% for z in x|__bounded_nesting %}{% endfor %}",
        ),
        (
            "{{ f(x, k=x) }}",
            "{{ f(x|__bounded_nesting, k=x|__bounded_nesting) }}",
        ),
        (
            "{{ y.get(x) }}",
            "{{ y.get(x|__bounded_nesting)|__bounded_operand }}",
        ),
        (
            "{% macro f(k=x) %}{% endmacro %}",
            "{% macro f(k=x|__bounded_nesting) %}{% endmacro %}",
        ),
        (
            "{% set z | default(x) %}{% endset %}",
            "{% set z | default(x)|__bounded_nesting %}{% endset %}",
        ),
        // Printed, compared, and filtered values.
        ("{{ x }}", "{{ x|__bounded_operand }}"),
        ("{{- x[0].a -}}", "{{- x[0].a|__bounded_operand -}}"),
        ("{{ (x) }}", "{{ (x)|__bounded_operand }}"),
        (
            "{{ x ~ 1 ~ y }}",
            "{{ x|__bounded_operand|__bounded_concat(1)|__bounded_concat(y) }}",
        ),
        (
            "{{ 1 ~ x }}",
            "{{ 1|__bounded_concat(x|__bounded_operand) }}",
        ),
        (
            "{{ x|join(x) }}",
            "{{ x|__bounded_operand|join(x|__bounded_operand) }}",
        ),
        (
            "{{ x is eq(x) }}",
            "{{ x|__bounded_operand is eq(x|__bounded_operand) }}",
        ),
        (
            "{{ x is eq x }}",
            "{{ x|__bounded_operand is eq (x|__bounded_operand) }}",
        ),
        ("{{ x == x }}", "{{ x == x|__bounded_operand }}"),
        ("{{ x in y }}", "{{ x|__bounded_operand in y }}"),
        ("{{ x not in y }}", "{{ x|__bounded_operand not in y }}"),
        (
            "{{ {x: 1}|length }}",
            "{{ {x|__bounded_operand: 1}|length }}",
        ),
        (
            "{{ raise_exception(x) }}",
            "{{ raise_exception(x|__bounded_operand) }}",
        ),
        (
            "{% for v in y %}{{ loop.changed(x) }}{% endfor %}",
            "{% for v in y %}{{ loop.changed(x|__bounded_operand) }}{% endfor %}",
        ),
        (
            "{% filter default(x) %}{% endfilter %}",
            "{% filter default(x)|__bounded_operand %}{% endfilter %}",
        ),
        // Nothing to descend into, or a bounded result.
        ("{{ x|length }}", "{{ x|length }}"),
        (
            "{{ x is defined and x is not none }}",
            "{{ x is defined and x is not none }}",
        ),
        ("{{ x == 1 }}", "{{ x == 1 }}"),
        ("{{ 'a' in x }}", "{{ 'a' in x }}"),
        // The keys that a subscript is compared with are bounded.
        ("{{ y[x] }}", "{{ y[x] }}"),
        // Neither a macro nor `range` returns nested values, wherever it is kept.
        ("{{ y.f[0](1) }}", "{{ y.f[0](1) }}"),
        ("{{ 1|a.b }}", "{{ 1|a.b }}"),
        (
            "{% if x %}{{ y }}{% endif %}",
            "{% if x %}{{ y }}{% endif %}",
        ),
        ("{% do x %}", "{% do x %}"),
        // A check that is already there is not repeated, and a stricter one replaces none.
        ("{{ x|__bounded_operand }}", "{{ x|__bounded_operand }}"),
        ("{{ (x|__bounded_operand) }}", "{{ (x|__bounded_operand) }}"),
        (
            "{{ x|__bounded_nesting }}",
            "{{ x|__bounded_nesting|__bounded_operand }}",
        ),
        (
            "{% set z = x|__bounded_operand %}",
            "{% set z = x|__bounded_operand %}",
        ),
        // What is built from a checked value, or needs the stricter check, gets its own.
        (
            "{% set z = x|__bounded_nesting or [x] %}",
            "{% set z = (x|__bounded_nesting or [x])|__bounded_nesting %}",
        ),
        (
            "{% set z = (x|__bounded_nesting).items() %}",
            "{% set z = (x|__bounded_nesting).items()|__bounded_nesting %}",
        ),
        (
            "{{ x|__bounded_nesting|string }}",
            "{{ x|__bounded_nesting|__bounded_operand|string }}",
        ),
        (
            "{{ x|__bounded_nesting == x }}",
            "{{ x|__bounded_nesting == x|__bounded_operand }}",
        ),
        // Splats are charged after the check.
        (
            "{{ f(*x) }}",
            "{{ f(*x|__bounded_nesting|__bounded_splat) }}",
        ),
    ] {
        let rewritten = guarded(&format!("{GROW}{source}"));
        assert_eq!(rewritten, format!("{GROWN}{expected}"), "{source}");
        // The guard leaves its own output alone.
        assert_eq!(guarded(&rewritten), rewritten, "{source}");
    }
}

/// A template that may rename `dict` or `namespace` is checked everywhere.
#[test]
fn renamed_constructors_are_checked_everywhere() {
    for source in [
        "{% set d = dict %}{% set x = d(a=1) %}",
        "{% set n = namespace %}{% set x = 1 %}",
        "{{ [1]|map('default', namespace) }}{% set x = 1 %}",
        // Only one branch hides the function.
        "{% if y %}{% set dict = 1 %}{% endif %}{{ dict }}{% set x = 1 %}",
        "{% if y %}{% set dict = 1 %}{% else %}{{ dict }}{% endif %}{% set x = 1 %}",
        "{% if y %}{% set dict = 1 %}{% elif [dict] %}{% endif %}{% set x = 1 %}",
        // `self.b()` runs the block without what stands around it.
        "{% if y %}{% set dict = 1 %}{% block b %}{{ dict }}{% endblock %}{% endif %}{{ self.b() }}{% set x = 1 %}",
        // A loop inside a macro may miss the variable that hides it.
        "{% set dict = 1 %}{% macro m(l) %}{{ l([1]) }}{% endmacro %}\
         {% for i in y recursive %}{{ dict }}{{ m(loop) }}{% endfor %}{% set x = 1 %}",
    ] {
        let rewritten = guarded(source);
        assert!(
            rewritten.contains("set x = d(a=1|__bounded_nesting)|__bounded_nesting")
                || rewritten.contains("set x = 1|__bounded_nesting"),
            "{rewritten}"
        );
    }
}

// What the analysis takes for granted.

/// Renders `source` without a context and with the sandbox's defaults.
fn rendered(source: &str) -> Result<String, String> {
    render_template(source, &json!({}), Some(0)).map_err(|error| error.to_string())
}

/// Names the renderer's environment prints for one kind of extension, such as `filters`.
fn extensions(kind: &str) -> Vec<String> {
    let mut printed = String::new();
    let limits = RenderLimits::for_context_bytes(0);
    let done = render_template_with("", &json!({}), Some(0), limits, |environment| {
        printed = format!("{environment:?}");
    });
    done.unwrap();
    let list = printed.split(&format!("{kind}: [")).nth(1).unwrap();
    let names = list
        .split(']')
        .next()
        .unwrap()
        .split('"')
        .skip(1)
        .step_by(2);
    names.map(str::to_owned).collect()
}

/// Every filter of the renderer has a rule; a name without one ends the render.
#[test]
fn every_filter_has_a_rule() {
    let filters = extensions("filters");
    assert!(filters.len() > 40, "{filters:?}");
    for name in &filters {
        let known = Values::new(Vec::new()).known_filter(name, FLAT, NO_ARGUMENTS);
        assert!(known.is_some(), "{name}");
    }
    let unknown = Values::new(Vec::new()).known_filter("from_json", FLAT, NO_ARGUMENTS);
    assert_eq!(unknown, None);
    let error = rendered("{{ 1|from_json }}").unwrap_err();
    assert!(error.contains("unknown filter"), "{error}");
}

/// Every method of the renderer has a rule; a name without one ends the render.
#[test]
fn every_method_has_a_rule() {
    // The methods of Python's `str`, `dict`, and `list`, and of a `loop`.
    const METHODS: &str = "capitalize casefold center count encode endswith expandtabs find format \
        format_map index isalnum isalpha isascii isdecimal isdigit isidentifier islower isnumeric \
        isprintable isspace istitle isupper join ljust lower lstrip maketrans partition \
        removeprefix removesuffix replace rfind rindex rjust rpartition rsplit rstrip split \
        splitlines startswith strip swapcase title translate upper zfill clear copy fromkeys get \
        items keys pop popitem setdefault update values append extend insert remove reverse sort \
        changed cycle";
    let mut existing = 0;
    for method in METHODS.split_whitespace() {
        let receivers = ["'a'", "{'a': 1}", "[1]", "loop", "namespace(a=1)"];
        let exists = receivers.iter().any(|receiver| {
            let call =
                format!("{{% for i in [1] %}}{{{{ {receiver}.{method}('a') }}}}{{% endfor %}}");
            !rendered(&call).is_err_and(|error| error.contains("unknown method"))
        });
        let known = Values::new(Vec::new()).known_method(method, FLAT, NO_ARGUMENTS);
        assert_eq!(known.is_some(), exists, "{method}");
        existing += usize::from(exists);
    }
    assert!(existing > 30, "{existing}");
}

/// Only `dict` and `namespace` build containers of what they get.
#[test]
fn every_function_has_a_rule() {
    let mut names = Vec::new();
    let limits = RenderLimits::for_context_bytes(0);
    let done = render_template_with("", &json!({}), Some(0), limits, |environment| {
        names = environment
            .globals()
            .map(|(name, _)| name.to_owned())
            .collect();
    });
    done.unwrap();
    names.sort_unstable();
    let known = [
        "dict",
        "namespace",
        "raise_exception",
        "range",
        "strftime_now",
    ];
    assert_eq!(names, known);
}

/// The sandbox lets as many macro calls run inside each other as the analysis assumes.
#[test]
fn nested_calls_end_where_the_analysis_assumes() {
    let nested = |calls: usize| {
        rendered(&format!(
            "{{% macro m(n) %}}{{{{ n }}}}{{% if n > 1 %}}{{{{ m(n - 1) }}}}{{% endif %}}{{% endmacro %}}\
             {{{{ m({calls}) }}}}"
        ))
    };
    assert_eq!(nested(NESTED_CALLS).as_deref(), Ok("10987654321"));
    let error = nested(NESTED_CALLS + 1).unwrap_err();
    assert!(error.contains("recursion limit exceeded"), "{error}");
}

/// The engine's behavior behind some of the rules.
#[test]
fn the_engine_behaves_as_the_rules_say() {
    for (source, expected) in [
        // Variables end with the loop, block, or macro that assigns them.
        (
            "{% set x = 1 %}{% for i in [1, 2] %}{{ x }}{% set x = 5 %}{% endfor %}{{ x }}",
            Ok("151"),
        ),
        (
            "{% set x = 1 %}{% with x = 2, y = x %}{{ x }}{{ y }}{% endwith %}{{ x }}",
            Ok("221"),
        ),
        (
            "{% set x = 1 %}{% for x in [] %}{% else %}{% set x = 2 %}{% endfor %}{{ x }}",
            Ok("2"),
        ),
        // A macro sees those around its declaration as they are when it runs.
        (
            "{% set x = 1 %}{% macro m() %}{{ x }}{% endmacro %}{% set x = 2 %}\
             {% with x = 3 %}{{ m() }}{% endwith %}",
            Ok("2"),
        ),
        // A block and a recursive loop see those of the place that runs them.
        (
            "{% block b %}{{ x }}{% endblock %}{% for x in [1] %}{{ self.b() }}{% endfor %}",
            Ok("1"),
        ),
        (
            "{% for i in [1] recursive %}{{ x }}{% with x = 2 %}{% if i %}{{ loop([0]) }}{% endif %}{% endwith %}{% endfor %}",
            Ok("2"),
        ),
        // A default sees neither the parameters to its left nor what they hide.
        (
            "{% set a = 1 %}{% macro m(a, b=a) %}{{ b }}{% endmacro %}{{ m(2) }}",
            Ok(""),
        ),
        // A map of keyword arguments that comes back is read as keywords again.
        (
            "{% macro m(x) %}{{ x }}{% endmacro %}{{ m({}.get('a', x=3)) }}",
            Ok("3"),
        ),
        // Sums are no maps, and `dict` takes nothing else.
        ("{{ dict([('a', 1)] + []) }}", Err("invalid operation")),
        ("{{ {} + {} }}", Err("tried to use + operator")),
        (
            "{% macro m() %}{% block b %}{% endblock %}{% endmacro %}",
            Err("not allowed"),
        ),
    ] {
        match (rendered(source), expected) {
            (Ok(text), Ok(expected)) => assert_eq!(text, expected, "{source}"),
            (Err(error), Err(expected)) => assert!(error.contains(expected), "{source}\n{error}"),
            (found, _) => panic!("{source}\n{found:?}"),
        }
    }
}

// Bounds against real renders.

/// Levels of lists and maps in `value`; at least that many if `visits` runs out first.
fn nested_levels(value: &Value, visits: &mut usize) -> usize {
    let Some(items) = value.as_object().and_then(|_| value.try_iter().ok()) else {
        return 0;
    };
    let map = value.kind() == ValueKind::Map;
    let mut deepest = 0;
    for item in items {
        let Some(left) = visits.checked_sub(1) else {
            break;
        };
        *visits = left;
        deepest = deepest.max(nested_levels(&item, visits));
        if let Some(entry) = map.then(|| value.get_item(&item).ok()).flatten() {
            deepest = deepest.max(nested_levels(&entry, visits));
        }
    }
    deepest + 1
}

/// The most levels the analysis lets the value at each place of `source` have, `None` without a bound.
///
/// The context counts as empty here, so a bound comes from the template alone.
/// Returns nothing if the guard refuses the template.
fn site_bounds(source: &str) -> Vec<Option<usize>> {
    let empty = Values {
        context: 0,
        ..Values::new(Vec::new())
    };
    let Ok((_, mut values)) = guard_template(source, empty) else {
        return Vec::new();
    };
    if values.hides_constructors() {
        return Vec::new();
    }
    let level = |bound: Bound, depths: &[usize]| {
        (!exceeds(bound, depths))
            .then(|| depths[bound.cell].saturating_sub(bound.less) + bound.more)
    };
    let entangled = values.connect();
    let flat = values.flows.solve();
    let scopes = values.call_scopes();
    let nested = unroll(&values.flows, &scopes, NESTED_CALLS)
        .filter(|_| !entangled)
        .map(|unrolled| unrolled.solve());
    let bounds = values.sites.iter().map(|&site| {
        let by_calls = nested.as_ref().and_then(|depths| {
            (0..=NESTED_CALLS)
                .map(|call| level(copied_bound(site, &scopes, call), depths))
                .try_fold(0, |deepest, level| level.map(|level| deepest.max(level)))
        });
        match (level(site, &flat), by_calls) {
            (Some(flat), Some(by_calls)) => Some(flat.min(by_calls)),
            (flat, by_calls) => flat.or(by_calls),
        }
    });
    bounds.collect()
}

/// Renders `source` with a probe at place `site` and fails if a value there has more levels than `bound`.
///
/// Returns how many values passed the probe.
fn probed(source: &str, site: usize, bound: usize) -> Result<usize, String> {
    let mut only = vec![false; site + 1];
    only[site] = true;
    let (text, _) = guard_template(source, Values::new(only)).map_err(|error| error.to_string())?;
    let text = text
        .replace("|__bounded_nesting", "|probe")
        .replace("|__bounded_operand", "|probe");
    let seen = Arc::new(Mutex::new((0, None)));
    let record = Arc::clone(&seen);
    // What becomes of the render does not matter, only what it passed on the way.
    let _ = render_template_with(
        &text,
        &json!({}),
        Some(0),
        RenderLimits::for_context_bytes(0),
        |environment| {
            // More of the program runs if a missing attribute is no error.
            environment.set_undefined_behavior(UndefinedBehavior::Chainable);
            environment.add_filter("probe", move |value: Value| {
                let levels = nested_levels(&value, &mut 100_000);
                let mut seen = record.lock().unwrap();
                seen.0 += 1;
                if levels > bound {
                    seen.1 = Some(levels);
                    return Err(Error::new(ErrorKind::InvalidOperation, "too deep"));
                }
                Ok(value)
            });
        },
    );
    let (passed, exceeded) = *seen.lock().unwrap();
    match exceeded {
        Some(levels) => Err(format!(
            "{levels} levels, not {bound}, at place {site} of {text}"
        )),
        None => Ok(passed),
    }
}

/// An expression that moves, takes apart, or nests what variables hold.
///
/// With `wild` it also uses namespaces, macros, and loops as values.
fn moving_expression(wild: bool) -> impl Strategy<Value = String> {
    let mut leaves = vec!["x", "x", "y", "y", "z", "z", "ns.a", "ns.b", "1", "'s'"];
    let mut forms = vec![
        "[@]",
        "[@]",
        "[@, 1]",
        "{'a': @}",
        "{'a': @}.a",
        "{'a': @}['a']",
        "[@][0]",
        "[@]|first",
        "[@]|list",
        "[@][:1]",
        "[@]|last",
        "[@]|max",
        "[@, @]|reverse|list",
        "[@]|select('defined')|list",
        "[@]|unique",
        "[@]|sort",
        "[@] * 2",
        "[@]|chain([@])|list",
        "[1]|zip([@])|list",
        "[@]|slice(1)|list",
        "[1]|batch(2, @)|list",
        "{'a': @}|attr('a')",
        "{'a': @}|dictsort",
        "{'a': @}.values()",
        "{'a': @}.items()",
        "[{'a': @}]|map('items')|list",
        "[[@]]|map('map', 'list')|list",
        "dict(**{'a': @})",
        "namespace(**{'a': @}).a",
        "'abc'|list",
        "range(2)",
        "[@]|batch(1)|list",
        "{'a': @}|items|list",
        "{'a': @}.get('a')",
        "{}.get('a', @)",
        "[@] + [1]",
        "nothing|default(@)",
        "[1]|map('default', @)|list",
        "[{'a': @}]|map(attribute='a')|list",
        "[{'k': 1, 'v': @}]|groupby('k')",
        "dict(a=@)",
        "dict({'a': @}, b=1)",
        "namespace({'a': @}).a",
        "(@).a",
        "(@)[0]",
        "(@).b",
        "f(@)",
        "g(@, 1)",
        "g(y=@)",
        "f(*[@])",
        "f(**{'x': @})",
    ];
    if wild {
        leaves.extend(["ns", "f", "g"]);
        forms.extend([
            "namespace(a=@)",
            "f({}.get('a', x=@))",
            "[f][0](@)",
            "(f if @ else 1)",
        ]);
    }
    let leaf = prop::sample::select(leaves).prop_map(str::to_owned);
    leaf.prop_recursive(3, 8, 2, move |inner| {
        let form = prop::sample::select(forms.clone());
        let pair = prop::sample::select(vec!["[@, #]", "(@ or #)", "(@ if # else @)", "g(@, x=#)"]);
        prop_oneof![
            4 => (form, inner.clone()).prop_map(|(form, value)| form.replace('@', &value)),
            1 => (pair, inner.clone(), inner).prop_map(|(form, first, second)| {
                form.replace('#', &second).replace('@', &first)
            }),
        ]
    })
}

/// `form` with `value` for `@` and the two `bodies` for the first and the other `$`.
fn filled(form: &str, value: &str, bodies: [&str; 2]) -> String {
    form.replace('@', value)
        .replacen('$', bodies[0], 1)
        .replace('$', bodies[1])
}

/// Statements that assign and read the same few names in scopes inside each other.
fn scoped_statements(wild: bool) -> impl Strategy<Value = String> {
    let simple = prop::sample::select(vec![
        "{% set x = @ %}",
        "{% set y = @ %}",
        "{% set z = @ %}",
        "{% set x, y = @, z %}",
        "{% set ns.a = @ %}",
        "{% set ns.b = @ %}",
        "{% set ns = namespace(a=@) %}",
        "{% set _ = @ %}",
    ]);
    let simple = (simple, moving_expression(wild));
    let simple = simple.prop_map(|(form, value)| filled(form, &value, [""; 2]));
    simple.prop_recursive(3, 12, 3, move |inner| {
        let body = prop::collection::vec(inner, 1..4).prop_map(|statements| statements.concat());
        let mut compound = vec![
            "{% if @ %}${% else %}${% endif %}",
            "{% for x in [@, 1] %}${% endfor %}",
            "{% for x in [@, 1] %}${% set z = loop.previtem %}${% endfor %}",
            "{% for y in [1, @] if y %}${% set x = loop.cycle(y, x) %}${% endfor %}",
            "{% for x, z in [[1, @]] %}{% if loop.changed(z) %}${% endif %}${% endfor %}",
            "{% for z in [] %}${% else %}${% endfor %}",
            "{% for x in [@, 1] recursive %}${% if loop.depth < 4 %}{% set _ = loop([x]) %}{% endif %}${% endfor %}",
            "{% for z in [@] recursive %}{% with x = [z] %}${% if loop.depth < 4 %}{% set _ = loop([y]) %}{% endif %}{% endwith %}${% endfor %}",
            "{% with x = @, y = x %}${% endwith %}",
            "{% with z = @ %}${% endwith %}",
            "{% macro f(x) %}{% if ns.a %}{% endif %}${% endmacro %}",
            "{% macro f(x, n=1) %}{% if ns.a and n < 4 %}${{ f(@, n + 1) }}{% endif %}${% endmacro %}{{ f(@) }}",
            "{% macro g(y, x=@) %}{% if ns.a %}{% endif %}${% endmacro %}",
            "{% macro f(z) %}{% if ns.a %}{% endif %}{% macro g(y, x=z) %}${% endmacro %}{{ g(z) }}${% endmacro %}{{ f(@) }}",
            "{% macro h(x) %}{% if ns.a %}{% endif %}${{ caller(x) }}{% endmacro %}{% call(z) h(@) %}${% endcall %}",
            "{% call(y) h(@) %}${% endcall %}",
            "{% set z %}${% endset %}",
            "{% filter upper %}${% endfilter %}",
            "{% autoescape false %}${% endautoescape %}",
        ];
        if wild {
            compound.extend([
                "{% with f = @ %}${% endwith %}",
                "{% with dict = f %}{% set _ = dict([@] + [1]) %}{% endwith %}${% if x %}${% endif %}",
                "{% with a = 1 %}{% macro dict(x) %}${% endmacro %}{% set _ = dict([@] + [1]) %}{% endwith %}$",
                "{% macro x(z) %}${% endmacro %}",
                "{% for y in [@] %}${% set z = loop %}${% endfor %}",
                "{% macro f(x, y=1) %}{% if y %}${% endif %}{% endmacro %}{% call f(@) %}${% endcall %}",
            ]);
        }
        (
            prop::sample::select(compound),
            moving_expression(wild),
            body.clone(),
            body,
        )
            .prop_map(|(form, value, first, second)| filled(form, &value, [&first, &second]))
    })
}

/// A program of [`scoped_statements`] and blocks, which a loop runs again; `rounds` repeat all of them.
fn any_program(rounds: usize) -> impl Strategy<Value = String> {
    let programs = |wild: bool| {
        let block = (
            moving_expression(wild),
            scoped_statements(wild),
            scoped_statements(wild),
        );
        let block = block.prop_map(|(value, first, second)| {
            const BLOCK: &str = "{% block b# %}${% endblock %}\
                                 {% for x in [@, 1] %}{% set _ = self.b#() %}${% endfor %}";
            filled(BLOCK, &value, [&first, &second])
        });
        let statement = prop_oneof![9 => scoped_statements(wild), 1 => block];
        prop::collection::vec(statement, 2..6)
    };
    prop_oneof![3 => programs(false), 1 => programs(true)].prop_map(move |statements| {
        const START: &str = "{% macro f(x) %}{{ x }}{% endmacro %}{% macro g(y, x=1) %}{{ x ~ y }}{% endmacro %}\
                             {% macro h(x) %}{{ caller([x]) }}{% endmacro %}\
                             {% set x, y, z = 1, 1, 1 %}{% set ns = namespace(a=1, b=1) %}";
        let numbered = |(number, text): (usize, &String)| text.replace('#', &number.to_string());
        let statements = statements.iter().enumerate().map(numbered);
        let statements = statements.collect::<String>();
        if rounds == 1 {
            return format!("{START}{statements}");
        }
        format!(
            "{START}{{% for i in range({rounds}) %}}{statements}{{% endfor %}}{{{{ [x, y, z, ns.a, ns.b] }}}}"
        )
    })
}

/// Small programs for rules that random ones rarely need: the deepest value has exactly the levels given here.
///
/// `None` says that one of the places has no bound.
#[test]
fn small_programs_reach_their_bounds() {
    let mut wrong = Vec::new();
    for (source, levels) in [
        // Arguments reach parameters by position and name, and after a splat any of them.
        (
            "{% macro f(a, b) %}{% set z = b %}{% endmacro %}{{ f(1, [[1]]) }}",
            Some(2),
        ),
        (
            "{% macro f(a, b) %}{% set z = b %}{% endmacro %}{{ f(1, b=[[1]]) }}",
            Some(2),
        ),
        (
            "{% macro f(a, b) %}{% set z = b %}{% endmacro %}{{ f(*[1], [[1]]) }}",
            Some(2),
        ),
        (
            "{% macro f(a, b) %}{% set z = b %}{% endmacro %}{{ f(*[1, [[1]]]) }}",
            Some(3),
        ),
        (
            "{% macro f(a, b) %}{% set z = b %}{% endmacro %}{{ f(**{'b': [[1]]}) }}",
            Some(3),
        ),
        (
            "{% macro f(a, b=[[1]]) %}{% set z = b %}{% endmacro %}{{ f(1) }}",
            Some(2),
        ),
        (
            "{% macro f() %}{% set z = caller %}{% endmacro %}{{ f(caller=[[[1]]]) }}",
            Some(3),
        ),
        (
            "{% macro f() %}{% set z = caller %}{% endmacro %}{% call f() %}{% endcall %}",
            Some(2),
        ),
        (
            "{% macro f() %}{{ caller(1, [[1]]) }}{% endmacro %}{% call(a, b) f() %}{% set z = b %}{% endcall %}",
            Some(2),
        ),
        ("{% macro f() %}{% endmacro %}{% set z = [f] %}", Some(3)),
        // A macro calls one of its own name that an earlier iteration defined.
        (
            "{% set f = 1 %}{% for i in [1, 2, 3] %}{% set g = f %}\
             {% macro f(x) %}{% set z = x %}{{ g([x]) }}{% endmacro %}\
             {% if loop.last %}{{ f(1) }}{% endif %}{% endfor %}",
            None,
        ),
        // A macro's body runs after the name has got another value.
        (
            "{% if true %}{% set f = 1 %}\
             {% macro g(x) %}{% set h = f %}{% set z = x %}{{ h([x]) }}{% endmacro %}{% endif %}\
             {% macro f(x) %}{{ g(x) }}{% endmacro %}{{ g(1) }}",
            None,
        ),
        // Loops.
        (
            "{% for i in [1] recursive %}{% set z = i %}\
             {% if loop.depth < 2 %}{{ loop(*[[[[1]]]]) }}{% endif %}{% endfor %}",
            Some(4),
        ),
        (
            "{% for i in [1] recursive %}{% set z = i %}\
             {% if loop.depth < 2 %}{{ loop([[[1]]]) }}{% endif %}{% endfor %}",
            Some(3),
        ),
        (
            "{% for i, j in [[1, [1]]] %}{% set z = [j] %}{% endfor %}",
            Some(3),
        ),
        (
            "{% for i in [[1], 2] %}{% set z = [[[loop.previtem]]] %}{% endfor %}",
            Some(4),
        ),
        // Scopes.
        (
            "{% set x = [[1]] %}{% for i in [1] %}{% set z = x %}{% set x = 1 %}{% endfor %}",
            Some(2),
        ),
        (
            "{% for i in [1, 2] %}{% with z = [x] %}{% endwith %}{% set x = z %}{% endfor %}",
            Some(1),
        ),
        (
            "{% with x = [1] %}{% with y = [x] %}{% set z = [y] %}{% endwith %}{% endwith %}",
            Some(3),
        ),
        (
            "{% for x in [] %}{% else %}{% set x = [1] %}{% endfor %}{% set z = [x] %}",
            Some(2),
        ),
        // Expressions.
        ("{% set z = 1 if false else [1] %}", Some(1)),
        ("{% set z = [1] if true else 1 %}", Some(1)),
        ("{% set z = 0 or [1] %}{% set z = [1] or 0 %}", Some(1)),
        ("{% set z = 1 and [1] %}{% set z = [1] and 0 %}", Some(1)),
        ("{% set z = 1, [1], 1 %}{% set y = z %}", Some(2)),
        ("{% set z = [1], 1 %}{% set y = z %}", Some(2)),
        (
            "{% set z = (1, [1], 1) %}{% set z = [1, [1], 1] %}",
            Some(2),
        ),
        ("{% set z = {([1],): 1, 2: 3} %}", Some(3)),
        ("{% set z = {1: [1], 2: 3} %}", Some(2)),
        ("{% set z = () %}{% set z = [] %}{% set z = {} %}", Some(1)),
        ("{% set z = [[1]] + [1] %}", Some(2)),
        ("{% set z = [[1]][0:1] %}", Some(2)),
        ("{% set z = [[[1]]][0] %}{% set z = [[[1]]].0 %}", Some(2)),
        (
            "{% set x = [[1]] %}{% set z = [x[0]] %}{% set z = [x.0] %}",
            Some(2),
        ),
        (
            "{% set z | default([1], true) %}{% endset %}{% set y = [z] %}",
            Some(2),
        ),
        (
            "{% set a, (b, c) = 1, (2, [[1]]) %}{% set z = [[[c]]] %}",
            Some(5),
        ),
        (
            "{% set ns = namespace(a=1) %}{% set ns.a, b = [[1]], 1 %}{% set z = [ns.a] %}",
            Some(3),
        ),
        (
            "{% set z = 'ab'|map('upper' if false else 'map', 'map', 'map', 'map', \
             'map', 'map', 'map', 'map', 'groupby', 1) %}",
            Some(12),
        ),
        ("{% set z = dict({'a': [[1]]}) %}", Some(3)),
        ("{% set z = dict(a=[[1]]) %}", Some(3)),
    ] {
        let bounds = site_bounds(source);
        let deepest = bounds
            .iter()
            .try_fold(0, |deepest, &bound| Some(bound?.max(deepest)));
        if deepest != levels {
            wrong.push(format!("{source}\n{bounds:?}, not {levels:?}"));
        }
        for (site, bound) in bounds.iter().enumerate() {
            let Some(bound) = *bound else { continue };
            wrong.extend(probed(source, site, bound).err());
        }
        if let Some(levels) = levels {
            let mut deepest = (0..bounds.len()).filter(|&site| bounds[site] == Some(levels));
            if !deepest.any(|site| probed(source, site, levels - 1).is_err()) {
                wrong.push(format!("{source}\nnever has {levels} levels"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// No filter or method returns a deeper value than its rule says, whatever its operand and arguments.
///
/// Many combinations end the render, which bounds what they return as well.
#[test]
fn no_filter_or_method_exceeds_its_rule() {
    const VALUES: &str =
        "{% set x = [[1], {'a': [2]}] %}{% set y = {'a': [x], 'b': 'a b', 'c': 3} %}";
    const OPERANDS: [&str; 4] = ["x", "y", "[y, y]", "y.b"];
    const ARGUMENTS: [&str; 11] = [
        "()",
        "(x)",
        "(y)",
        "(1)",
        "('a')",
        "('a', x)",
        "(2, x)",
        "('default', x)",
        "(attribute='a')",
        "(attribute='b.c', default=x)",
        "(a=x)",
    ];
    let methods = [
        "items",
        "keys",
        "values",
        "get",
        "split",
        "splitlines",
        "join",
        "count",
        "index",
        "cycle",
        "changed",
    ];
    let filters = extensions("filters");
    let filters = filters.iter().filter(|name| !name.starts_with("__"));
    let calls = filters.map(|name| format!("|{name}"));
    let calls = calls.chain(methods.map(|name| format!(".{name}")));
    let mut returned = 0;
    for call in calls {
        for (operand, arguments) in OPERANDS
            .iter()
            .flat_map(|operand| ARGUMENTS.map(|arguments| (operand, arguments)))
        {
            let operand = if [".cycle", ".changed"].contains(&call.as_str()) {
                "loop"
            } else {
                operand
            };
            let source = format!(
                "{VALUES}{{% for i in [1] %}}{{% set z = {operand}{call}{arguments} %}}\
                 {{% set w = z %}}{{% endfor %}}"
            );
            let bounds = site_bounds(&source);
            let (site, bound) = (bounds.len() - 1, bounds[bounds.len() - 1]);
            let passed = probed(&source, site, bound.unwrap());
            assert!(passed.is_ok(), "{source}\n{}", passed.unwrap_err());
            returned += passed.unwrap();
        }
    }
    assert!(returned > 500, "{returned}");
}

/// `map('map', ...)` adds no more levels than its rule says, whatever filter comes last.
///
/// Every `map` can split a string into its characters, and the last filter can
/// do that once more.
#[test]
fn nested_maps_stay_within_their_rule() {
    let filters = extensions("filters");
    let filters = filters.iter().filter(|name| !name.starts_with("__"));
    let mut tight = Vec::new();
    let counts = [0, 1, 2, sandbox::NESTED_MAPS];
    for (name, count) in filters.flat_map(|name| counts.map(|count| (name, count))) {
        for operand in ["'ab'", "['ab']", "[[{'a': ['bc']}]]"] {
            for arguments in ["", ", 1", ", 'a'", ", attribute='a'"] {
                let maps = "'map', ".repeat(count);
                let value = format!("{operand}|map({maps}'{name}'{arguments})");
                let source = format!("{{% set z = {value} %}}{{% set w = z %}}");
                let bounds = site_bounds(&source);
                let site = bounds.len() - 1;
                let bound = bounds[site].unwrap();
                let passed = probed(&source, site, bound);
                assert!(passed.is_ok(), "{}", passed.unwrap_err());
                if probed(&source, site, bound - 1).is_err() {
                    tight.push(value);
                }
            }
        }
    }
    // The bound is reached, so it could not be lower.
    assert!(
        tight.iter().any(|value| value.contains("'groupby'")),
        "{tight:?}"
    );
}

/// `source` with a check at every place, or `None` if that makes it nest too deeply.
fn checked_everywhere(source: &str) -> Option<String> {
    // No byte stands for more than a few places.
    let everywhere = Values::new(vec![true; 4 * source.len()]);
    match guard_template(source, everywhere) {
        Ok((text, _)) => Some(text.into_owned()),
        Err(error) if error.reason.contains("bytes of native stack") => None,
        Err(error) => panic!("{source}\n{error}"),
    }
}

/// A check may stand at every place of every statement: MiniJinja still compiles the template.
#[test]
fn checks_fit_every_place_of_a_statement() {
    for source in [
        "{% filter upper %}{% endfilter %}",
        "{% filter upper|replace('a', x) %}{% endfilter %}",
        "{% set x | upper %}{% endset %}",
        "{% set x | default(x) | trim(x) %}{% endset %}",
        "{% set x %}{% endset %}",
        "{% set x, y = 1, 2 %}",
        "{% set x, y = z %}",
        "{% set (x, y), z = (1, 2), 3 %}",
        "{% set x = (1, 2) %}",
        "{% set x = 1, %}",
        "{% set ns.a, x = 1, 2 %}",
        "{% set x.y.z = 1 %}",
        "{% for x in y if x %}{% endfor %}",
        "{% for x, (y, z) in y|items if not x recursive %}{{ loop(x) }}{% else %}{% endfor %}",
        "{% with x = 1, y = x %}{% endwith %}",
        "{% macro m(x, y=1, z=(1, 2)) %}{% endmacro %}",
        "{% call(x, y=1) m(1, z=2) %}{% endcall %}",
        "{% call m() %}{% endcall %}",
        "{% if x is eq y %}{% elif not x is eq(y) %}{% else %}{% endif %}",
        "{% do f(x) %}",
        "{% autoescape x %}{% endautoescape %}",
        "{% block x %}{{ x }}{% endblock %}",
        "{% include x %}{% include [x, 'y'] ignore missing %}",
        "{% import x as y %}{% from x import y as z %}",
        "{% extends x %}",
        "{% for x in y %}{% break %}{% continue %}{% endfor %}",
    ] {
        let text = checked_everywhere(source).unwrap();
        let environment = minijinja::Environment::new();
        for template in [source, &text] {
            let compiled = environment.template_from_str(template).map(drop);
            assert!(compiled.is_ok(), "{template}: {compiled:?}");
        }
    }
}

/// Compares the bounds of the places of `source` that `choices` select with a render each.
fn check_bounds(source: &str, choices: &[prop::sample::Index]) -> Result<(), String> {
    let bounds = site_bounds(source);
    let bounded = bounds.iter().enumerate();
    let bounded = bounded.filter_map(|(site, bound)| bound.map(|bound| (site, bound)));
    let bounded = bounded.collect::<Vec<_>>();
    if bounded.is_empty() {
        return Ok(());
    }
    for choice in choices {
        let &(site, bound) = choice.get(&bounded);
        probed(source, site, bound)?;
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(384))]

    /// No value is deeper than the bound of the place it gets to, whichever scopes, calls, blocks,
    /// and loops it went through.
    #[test]
    fn no_value_exceeds_its_bound(
        source in any_program(1),
        choices in prop::collection::vec(any::<prop::sample::Index>(), 6),
    ) {
        let checked = check_bounds(&source, &choices);
        prop_assert!(checked.is_ok(), "{}\n{}", source, checked.unwrap_err());
        if let Some(text) = checked_everywhere(&source) {
            let compiled = minijinja::Environment::new().template_from_str(&text).map(drop);
            prop_assert!(compiled.is_ok(), "{}\n{:?}", text, compiled);
        }
    }
}

// Whole templates.

/// Renders `source` on a small stack and compares the text, or part of the error, with `expected`.
fn assert_renders(source: &str, expected: Result<&str, &str>) {
    let template = source.to_owned();
    let context = json!({ "messages": [{ "role": "user", "content": "text" }] });
    let rendered = on_small_stack(move || {
        render_template(&template, &context, Some(0)).map_err(|error| error.to_string())
    });
    match (&rendered, expected) {
        (Ok(text), Ok(expected)) => assert_eq!(text, expected, "{source}"),
        (Err(error), Err(expected)) => assert!(error.contains(expected), "{source}\n{error}"),
        _ => panic!("{source}\n{rendered:?}, not {expected:?}"),
    }
}

/// The error for a value that nests too deeply.
const TOO_DEEP: &str = "resource limit: a value nests lists and maps deeper than 208 levels";
/// The error for a namespace where the check cannot see how deep it nests.
const NAMESPACE: &str = "resource limit: a value that holds a namespace";
/// The error for a `loop` object where the check cannot see how deep it nests.
const LOOP: &str = "resource limit: `loop` is used as a value";

/// Loops that nest a value once per iteration end with an error instead of a stack overflow.
///
/// MiniJinja drops, prints, and compares the values of each of these by native
/// recursion, thousands of levels deep.
#[test]
fn values_nested_by_loops_are_refused_or_harmless() {
    for (body, expected) in [
        ("{% set x = [x] %}", Err(TOO_DEEP)),
        ("{% set x = (x, x) %}", Err(TOO_DEEP)),
        ("{% set x = x, 1 %}", Err(TOO_DEEP)),
        ("{% set x = {'a': x} %}", Err(TOO_DEEP)),
        ("{% set x = {x: 1} %}", Err(TOO_DEEP)),
        ("{% set ns.l = [ns.l] %}", Err(TOO_DEEP)),
        ("{% set ns.l = {'a': ns.l, 'b': 1} %}", Err(TOO_DEEP)),
        ("{% set ns = namespace(l=[ns.l]) %}", Err(TOO_DEEP)),
        ("{% set x = [x]|list %}", Err(TOO_DEEP)),
        ("{% set x = [x] + [1] %}", Err(TOO_DEEP)),
        ("{% set x = [x] * 2 %}", Err(TOO_DEEP)),
        ("{% set x = [x]|batch(2)|list %}", Err(TOO_DEEP)),
        ("{% set x = [1]|batch(2, x)|list %}", Err(TOO_DEEP)),
        ("{% set x = [x]|slice(1)|first %}", Err(TOO_DEEP)),
        ("{% set x = [1]|zip([x]) %}", Err(TOO_DEEP)),
        ("{% set x = {}|chain({'a': x}) %}", Err(TOO_DEEP)),
        ("{% set x = dict(a=x) %}", Err(TOO_DEEP)),
        ("{% set x = {'a': x}|items|list %}", Err(TOO_DEEP)),
        ("{% set x = {'a': x}.items() %}", Err(TOO_DEEP)),
        (
            "{% set x = [{'a': 1, 'b': x}]|groupby('a') %}",
            Err(TOO_DEEP),
        ),
        (
            "{% set x = [nothing]|map('default', [x])|list %}",
            Err(TOO_DEEP),
        ),
        (
            "{% set x = [{'b': 1}]|map(attribute='a', default=x)|list %}",
            Err(TOO_DEEP),
        ),
        ("{% set x = nothing|default([x]) %}", Err(TOO_DEEP)),
        ("{% set x = [x, 1]|select|list %}", Err(TOO_DEEP)),
        ("{% set x = [x]|sort %}", Err(TOO_DEEP)),
        ("{% set x = [x]|unique %}", Err(TOO_DEEP)),
        ("{% set x = loop.cycle([x], [x]) %}", Err(TOO_DEEP)),
        (
            "{% for y in [[ns.l]] %}{% set ns.l = y %}{% endfor %}",
            Err(TOO_DEEP),
        ),
        // A view that shows nothing keeps its whole list alive.
        ("{% set x = [x][0:0] %}", Err(TOO_DEEP)),
        ("{% set x = [x][::-1] %}", Err(TOO_DEEP)),
        ("{% set x = [x]|reverse %}", Err(TOO_DEEP)),
        // So does a loop, in places nothing outside can see.
        (
            "{% for j in [1] %}{% if loop.changed(ns.l) %}{% endif %}{% set ns.l = loop %}{% endfor %}",
            Err(LOOP),
        ),
        (
            "{% for j in [ns.l, 1] %}{% set ns.l = loop %}{% endfor %}",
            Err(LOOP),
        ),
        ("{% if loop.changed(loop) %}{% endif %}", Err(LOOP)),
        // These hold no more after an iteration than before it.
        ("{% set l = l[0:] %}", Ok("ok")),
        ("{% set l = l[::-1] %}", Ok("ok")),
        ("{% set l = l|reverse %}", Ok("ok")),
        ("{% set d = d|chain({'a': i}) %}", Ok("ok")),
        ("{% set l = l|zip([]) %}", Ok("ok")),
        ("{% set l = [l][0] %}", Ok("ok")),
        ("{% set l = [l]|first %}", Ok("ok")),
        ("{% set l = [l|length] %}", Ok("ok")),
        // Namespaces and macros refer to older ones without being dropped with them.
        ("{% set ns = namespace(l=ns) %}", Ok("ok")),
        ("{% set ns = namespace({'a b': ns}) %}", Ok("ok")),
        (
            "{% set ns.l = ns %}{% set ns = namespace(l=[ns]) %}",
            Ok("ok"),
        ),
        (
            "{% macro m() %}{{ x }}{% endmacro %}{% set x = m %}",
            Ok("ok"),
        ),
    ] {
        assert_renders(
            &format!(
                "{{% set ns = namespace(l=1) %}}{{% set l = [1, 2] %}}{{% set d = {{}} %}}\
                 {{% for i in range(9000) %}}{body}{{% endfor %}}ok"
            ),
            expected,
        );
    }
}

/// A namespace that holds itself can be stored, but not printed, compared, or serialized.
#[test]
fn cyclic_namespaces_are_never_descended_into() {
    for (use_of, expected) in [
        ("", Ok("ok")),
        ("{% set c = [a, b] %}{% set b.y = [a.x, c] %}", Ok("ok")),
        ("{{ a.n }}", Ok("1ok")),
        ("{{ a.x.x.x.n }}", Ok("1ok")),
        ("{{ a is defined }}", Ok("Trueok")),
        ("{{ a|length }}", Ok("2ok")),
        ("{{ a }}", Err(NAMESPACE)),
        ("{{ [a] }}", Err(NAMESPACE)),
        ("{{ a ~ '' }}", Err(NAMESPACE)),
        ("{{ '' ~ a }}", Err(NAMESPACE)),
        ("{{ a == b }}", Err(NAMESPACE)),
        ("{{ a != b }}", Err(NAMESPACE)),
        ("{{ a < b }}", Err(NAMESPACE)),
        ("{{ [a] == [b] }}", Err(NAMESPACE)),
        ("{{ a in 'text' }}", Err(NAMESPACE)),
        ("{{ a in [b] }}", Err(NAMESPACE)),
        ("{{ a not in [b] }}", Err(NAMESPACE)),
        ("{{ {a: 1, b: 2}|length }}", Err(NAMESPACE)),
        ("{{ {a: 1}[b] }}", Err(NAMESPACE)),
        ("{{ {a: 1}.get(b) }}", Err(NAMESPACE)),
        ("{{ raise_exception(a) }}", Err(NAMESPACE)),
        ("{{ a|upper }}", Err(NAMESPACE)),
        ("{{ a|string }}", Err(NAMESPACE)),
        ("{{ a|tojson }}", Err(NAMESPACE)),
        ("{{ a|pprint }}", Err(NAMESPACE)),
        ("{{ [a]|join }}", Err(NAMESPACE)),
        ("{{ a is eq(b) }}", Err(NAMESPACE)),
        ("{{ a is in([b]) }}", Err(NAMESPACE)),
        ("{{ a is lower }}", Err(NAMESPACE)),
        ("{{ [a, b]|max }}", Err(NAMESPACE)),
        ("{{ [a, b]|sort }}", Err(NAMESPACE)),
        ("{{ [a, b]|unique }}", Err(NAMESPACE)),
        ("{{ [a, b]|select('eq', a)|list }}", Err(NAMESPACE)),
        ("{{ [a, b]|map('string')|list }}", Err(NAMESPACE)),
        ("{{ 'x'|replace('x', a) }}", Err(NAMESPACE)),
        (
            "{% for v in [a, b] %}{% if loop.changed(v) %}{% endif %}{% endfor %}",
            Err(NAMESPACE),
        ),
        (
            "{% filter replace('x', a) %}x{% endfilter %}",
            Err(NAMESPACE),
        ),
        (
            "{% macro m(v) %}{{ v }}{% endmacro %}{{ m(a) }}",
            Err(NAMESPACE),
        ),
        (
            "{% set f = m %}{% macro m(v) %}{{ v }}{% endmacro %}{{ m(a) }}",
            Err(NAMESPACE),
        ),
    ] {
        assert_renders(
            &format!(
                "{{% set a = namespace(n=1) %}}{{% set a.x = a %}}\
                 {{% set b = namespace(n=1) %}}{{% set b.x = b %}}{use_of}ok"
            ),
            expected,
        );
    }
}

/// `map` calls itself natively for every leading `'map'` argument.
#[test]
fn nested_map_filters_are_limited() {
    let nested = |count: usize| {
        format!(
            "{{{{ 'abc'|map({}'upper')|list|length }}}}",
            "'map', ".repeat(count)
        )
    };
    assert_renders(&nested(8), Ok("3"));
    for count in [9, 1_900] {
        assert_renders(&nested(count), Err("map applies `map` more than 8 times"));
    }
    assert_renders(
        "{{ 'abc'|map(*(['map'] * 3000 + ['upper']))|list|length }}",
        Err("map applies `map` more than 8 times"),
    );
}

/// Calls and recursive loops that hand a growing value on are refused, or end at the call limit.
#[test]
fn values_nested_by_calls_are_refused() {
    for (source, expected) in [
        (
            "{% macro m(x) %}{{ m([x]) }}{% endmacro %}{{ m(1) }}",
            "recursion limit exceeded",
        ),
        (
            "{% set ns = namespace(l=1) %}{% macro m() %}{% set ns.l = [ns.l] %}{% endmacro %}\
             {% for i in range(9000) %}{{ m() }}{% endfor %}",
            TOO_DEEP,
        ),
        (
            "{% macro m(x) %}{% set x = [x] %}{% endmacro %}{% set f = m %}\
             {% for i in range(9000) %}{% set y = [y] %}{{ f(y) }}{% endfor %}",
            TOO_DEEP,
        ),
        (
            "{% set ns = namespace(l=1) %}\
             {% for i in range(9000) %}{% for j in [ns.l] recursive %}{% set ns.l = [j] %}{% endfor %}{% endfor %}",
            TOO_DEEP,
        ),
        (
            "{% for i in [1] recursive %}{{ loop([[i]]) }}{% endfor %}",
            "recursion limit exceeded",
        ),
    ] {
        assert_renders(source, Err(expected));
    }
}

/// An expression that never fails, over values the loop of [`any_template`] keeps changing.
fn total_expression() -> impl Strategy<Value = String> {
    let leaf = prop::sample::select(vec![
        "x", "y", "z", "ns.l", "ns.m", "ns", "i", "loop", "1", "'s'", "m", "messages",
    ])
    .prop_map(str::to_owned);
    leaf.prop_recursive(4, 16, 2, |inner| {
        let form = prop::sample::select(vec![
            "[@]",
            "[@, 1]",
            "(@,)",
            "{'a': @}",
            "[@][0]",
            "[@][0:1]",
            "[@][1:]",
            "[@]|reverse",
            "[@]|first",
            "[@]|list",
            "[@]|batch(1)",
            "[@]|zip([1])",
            "[1]|zip([@])",
            "{'a': @}|items",
            "{'a': @}.values()",
            "{'b': 1}|chain({'a': @})",
            "{'a': @}.get('a')",
            "dict(a=@)",
            "nothing|default(@)",
            "namespace(l=@)",
            "namespace(l=@).l",
            "[@]|length",
            "[@] + [1]",
            "[@] * 2",
            "loop.cycle(@)",
            "(@ is defined)",
            "[{'k': 1, 'v': @}]|groupby('k')",
            "[@]|select('defined')|list",
            "[1]|map('default', @)|list",
        ]);
        let pair = prop::sample::select(vec![
            "[@, #]",
            "{'a': @, 'b': #}",
            "(@ if # else 1)",
            "(@ or #)",
            "(@ and #)",
            "loop.cycle(@, #)",
        ]);
        prop_oneof![
            3 => (form, inner.clone()).prop_map(|(form, value)| form.replace('@', &value)),
            1 => (pair, inner.clone(), inner).prop_map(|(form, first, second)| {
                // `#` may not stand in what replaces `@`.
                form.replace('#', &second).replace('@', &first)
            }),
        ]
    })
}

/// A statement that stores or consumes a value.
fn any_statement() -> impl Strategy<Value = String> {
    let store = prop::sample::select(vec![
        "{% set x = @ %}",
        "{% set y = @ %}",
        "{% set z = @ %}",
        "{% set ns.l = @ %}",
        "{% set ns.m = @ %}",
        "{% set x, y = @, z %}",
        "{% for x in [@] %}{% set y = [x] %}{% endfor %}",
        "{% with x = @ %}{% set z = x %}{% endwith %}",
        "{% macro m(x, y=1) %}{% set ns.l = x %}{% endmacro %}{% set t = m(@) %}",
        "{% macro m(x) %}{% set ns.m = x %}{% endmacro %}{% set t = m(x=@) %}",
        "{% macro n() %}{{ caller([ns.l]) }}{% endmacro %}{% call(y) n() %}{% set ns.l = y %}{% endcall %}",
    ]);
    let consume = prop::sample::select(vec![
        "{% if i % 97 == 96 %}{% set t = @ ~ '' %}{% endif %}",
        "{% if i % 97 == 96 %}{% set t = @ == @ %}{% endif %}",
        "{% if i % 97 == 96 %}{% set t = @ in [@] %}{% endif %}",
        "{% if i % 97 == 96 %}{% set t = @|tojson %}{% endif %}",
        "{% if i % 97 == 96 %}{% set t = [@, x]|max %}{% endif %}",
        "{% if i % 97 == 96 %}{% set t = {@: 1} %}{% endif %}",
        "{% if @ %}{% endif %}",
    ]);
    let form = prop_oneof![4 => store, 1 => consume];
    (form, total_expression()).prop_map(|(form, value)| form.replace('@', &value))
}

/// A loop over a few random statements, followed by one that prints everything.
fn any_template() -> impl Strategy<Value = String> {
    prop::collection::vec(any_statement(), 1..5).prop_map(|statements| {
        format!(
            "{{% set ns = namespace(l=1, m=1) %}}{{% for i in range(4000) %}}{}{{% endfor %}}\
             {{{{ x }}}}{{{{ y }}}}{{{{ z }}}}{{{{ ns.l }}}}{{{{ ns.m }}}}",
            statements.concat()
        )
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    /// Whatever a loop does to its values, the render ends with a text or an error.
    ///
    /// An overflow would end the test process instead.
    #[test]
    fn random_loops_never_overflow_a_small_stack(source in any_template()) {
        let context = json!({ "messages": [{ "role": "user", "content": ["text"] }] });
        let rendered = on_small_stack({
            let source = source.clone();
            move || render_template(&source, &context, Some(0)).map_err(|error| error.to_string())
        });
        if let Err(error) = rendered {
            prop_assert!(!error.contains("syntax error"), "{}\n{}", source, error);
        }
    }

    /// The same for loops around macros, blocks, and recursive loops.
    #[test]
    fn random_programs_never_overflow_a_small_stack(source in any_program(2_000)) {
        let rendered = on_small_stack({
            let source = source.clone();
            let limits = RenderLimits::for_context_bytes(0);
            // More of the program runs if a missing attribute is no error.
            let lenient = |environment: &mut minijinja::Environment<'_>| {
                environment.set_undefined_behavior(UndefinedBehavior::Chainable);
            };
            move || {
                render_template_with(&source, &json!({}), Some(0), limits, lenient)
                    .map_err(|error| error.to_string())
            }
        });
        if let Err(error) = rendered {
            prop_assert!(!error.contains("syntax error"), "{}\n{}", source, error);
        }
    }
}
