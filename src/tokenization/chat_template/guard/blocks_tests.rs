//! Tests of the open statements: their weights and the jumps they stop, against a plain model.

use proptest::prelude::*;
use serde_json::json;

use super::{
    super::depth::{BRANCH, STACK_LIMIT, STATEMENT},
    *,
};
use crate::tokenization::chat_template::{
    guard::{guard_operators, tests::on_small_stack},
    render_template,
};

/// Every statement kind once.
const STATEMENTS: [Statement; 9] = [
    Statement::For,
    Statement::If,
    Statement::With,
    Statement::Set,
    Statement::Macro,
    Statement::Call,
    Statement::Filter,
    Statement::AutoEscape,
    Statement::Block,
];

/// An end tag releases what its statement and its branches added, and only if it matches.
#[test]
fn statements_release_exactly_their_own_weight() {
    let mut blocks = no_open_blocks();
    assert!(blocks.extend(BRANCH), "nothing to extend");
    assert_eq!(blocks.used(), 0);
    assert!(blocks.open(Statement::For, STATEMENT));
    assert!(blocks.open(Statement::If, STATEMENT));
    assert!(blocks.extend(BRANCH) && blocks.extend(BRANCH));
    assert_eq!(blocks.used(), 2 * STATEMENT + 2 * BRANCH);
    assert!(blocks.contains(Statement::If) && !blocks.contains(Statement::Block));
    blocks.close(Statement::For);
    assert_eq!(blocks.used(), 2 * STATEMENT + 2 * BRANCH, "mismatched");
    blocks.close(Statement::If);
    assert_eq!(blocks.used(), STATEMENT);
    blocks.close(Statement::For);
    blocks.close(Statement::For);
    assert_eq!(blocks, no_open_blocks());
    // A statement or branch that does not fit changes nothing.
    assert!(blocks.open(Statement::Block, STACK_LIMIT));
    assert!(!blocks.open(Statement::If, 1) && !blocks.extend(1));
    assert_eq!(blocks.used(), STACK_LIMIT);
    blocks.close(Statement::Block);
    assert_eq!(blocks.used(), 0);
}

/// Whether `loop(...)` and `break` reach a loop from inside `statements`, outermost first.
fn reached(statements: &[Statement]) -> (bool, bool) {
    let mut blocks = no_open_blocks();
    for &statement in statements {
        assert!(blocks.open(statement, 1));
    }
    (blocks.allows(Jump::Repeat), blocks.allows(Jump::Leave))
}

/// What may stand between a jump and the loop it goes to, statement by statement.
#[test]
fn jumps_reach_a_loop_only_past_what_they_may_cross() {
    use Statement::{AutoEscape, Block, Call, Filter, For, If, Macro, Set, With};
    assert_eq!(reached(&[]), (false, false), "no loop at all");
    assert_eq!(reached(&[For]), (true, true));
    for (inside, expected) in [
        (For, (true, true)),
        (If, (true, true)),
        (With, (true, false)),
        (Set, (true, false)),
        (Filter, (true, false)),
        (AutoEscape, (true, false)),
        (Macro, (false, false)),
        (Call, (false, false)),
        (Block, (false, false)),
    ] {
        assert_eq!(reached(&[For, inside]), expected, "{inside:?}");
        assert_eq!(reached(&[For, inside, If]), expected, "if in {inside:?}");
        assert_eq!(reached(&[For, If, inside]), expected, "{inside:?} in if");
        // A loop of their own is reached whatever they are.
        assert_eq!(reached(&[For, inside, For]), (true, true), "{inside:?}");
        if inside != For {
            assert_eq!(reached(&[inside]), (false, false), "{inside:?} alone");
        }
    }
}

/// The `else` part of a loop belongs to what is around the loop, and a recursive one has none.
#[test]
fn alternatives_end_a_loop() {
    let mut blocks = no_open_blocks();
    assert!(blocks.alternative(), "nothing is open");
    blocks.recursive();
    assert_eq!(blocks, no_open_blocks());

    assert!(blocks.open(Statement::For, STATEMENT) && blocks.alternative());
    assert!(!blocks.allows(Jump::Repeat) && !blocks.allows(Jump::Leave));
    assert_eq!(blocks.used(), STATEMENT);
    blocks.close(Statement::For);

    // In the `else` part of an inner loop, the jumps go to the outer one.
    assert!(blocks.open(Statement::For, STATEMENT) && blocks.open(Statement::For, STATEMENT));
    assert!(blocks.alternative());
    assert!(blocks.allows(Jump::Repeat) && blocks.allows(Jump::Leave));
    blocks.close(Statement::For);

    // A branch of an `if` changes nothing, in a recursive loop or not.
    blocks.recursive();
    assert!(blocks.open(Statement::If, STATEMENT) && blocks.alternative());
    assert!(blocks.extend(BRANCH), "the mark survives a branch");
    assert!(blocks.allows(Jump::Repeat) && blocks.allows(Jump::Leave));
    blocks.close(Statement::If);
    assert!(!blocks.alternative(), "the loop is recursive");
    assert!(blocks.allows(Jump::Repeat), "and its body goes on");
    blocks.close(Statement::For);
    assert_eq!(blocks, no_open_blocks());
}

/// A plain list of the open statements that recomputes every answer.
#[derive(Debug, Default)]
struct Model(
    /// The open statements, outermost first.
    Vec<OpenBlock>,
);

impl Model {
    /// Total weight of the open statements.
    fn used(&self) -> usize {
        self.0.iter().map(|open| open.weight).sum()
    }

    /// Whether `jump` reaches a loop, read off the names of the statements inside it.
    fn allows(&self, jump: Jump) -> bool {
        let is_body = |open: &OpenBlock| open.kind == Statement::For && !open.alternative;
        let Some(target) = self.0.iter().rposition(is_body) else {
            return false;
        };
        self.0[target + 1..].iter().all(|open| {
            matches!(open.kind, Statement::If | Statement::For)
                || jump == Jump::Repeat
                    && !matches!(
                        open.kind,
                        Statement::Macro | Statement::Call | Statement::Block
                    )
        })
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Any sequence of tags leaves the same state as a plain list of the open statements.
    #[test]
    fn open_statements_match_a_plain_model(
        steps in prop::collection::vec((0_usize..7, 0..STATEMENTS.len(), 0_usize..200_000), 0..60)
    ) {
        let mut blocks = no_open_blocks();
        let mut model = Model::default();
        for (step, kind, weight) in steps {
            let kind = STATEMENTS[kind];
            let fits = model.used() + weight <= STACK_LIMIT;
            match step {
                0..=2 => {
                    prop_assert_eq!(blocks.open(kind, weight), fits);
                    if fits {
                        model.0.push(OpenBlock { kind, weight, recursive: false, alternative: false });
                    }
                }
                3 => {
                    prop_assert_eq!(blocks.extend(weight), fits || model.0.is_empty());
                    if let Some(open) = model.0.last_mut().filter(|_| fits) {
                        open.weight += weight;
                    }
                }
                4 => {
                    blocks.recursive();
                    if let Some(open) = model.0.last_mut() {
                        open.recursive = true;
                    }
                }
                5 => {
                    let begun = model.0.last().is_none_or(|open| !open.recursive);
                    prop_assert_eq!(blocks.alternative(), begun);
                    if let Some(open) = model.0.last_mut().filter(|_| begun) {
                        open.alternative = true;
                    }
                }
                _ => {
                    blocks.close(kind);
                    if model.0.last().is_some_and(|open| open.kind == kind) {
                        model.0.pop();
                    }
                }
            }
            prop_assert_eq!(&blocks.blocks, &model.0);
            prop_assert_eq!(blocks.used(), model.used());
            for kind in STATEMENTS {
                prop_assert_eq!(blocks.contains(kind), model.0.iter().any(|open| open.kind == kind));
            }
            for jump in [Jump::Repeat, Jump::Leave] {
                prop_assert_eq!(blocks.allows(jump), model.allows(jump));
            }
        }
    }
}

// Templates that made MiniJinja run something else than they say.

/// What the refusals of [`Jump::Repeat`], [`Jump::Leave`], and an `else` part begin with.
const REPEAT: &str = "`loop(...)` must stand in the body of a loop";
/// See [`REPEAT`].
const LEAVE: &str = "only `if` may stand between `break` or `continue` and its loop";
/// See [`REPEAT`].
const ALTERNATIVE: &str = "a `recursive` loop cannot have an `else` part";

/// Renders `source` on a small stack.
fn rendered(source: &str) -> Result<String, String> {
    let source = source.to_owned();
    on_small_stack(move || {
        render_template(&source, &json!({}), Some(0)).map_err(|error| error.to_string())
    })
}

/// A `loop(...)` that MiniJinja would answer from the wrong place is refused.
///
/// In a block it went on at the loop's position in the block's own
/// instructions, for instance at a store behind the loop, once per iteration
/// and past every check. The value then nested as deep as the loop was long,
/// and comparing or dropping it overflowed the stack.
#[test]
fn loops_are_repeated_from_their_own_body_only() {
    /// The namespace that the templates write to.
    const START: &str = "{% set ns = namespace(x=0) %}";
    for (source, tag) in [
        // The findings of a review, as they were reported.
        (
            "{% for a in range(8000) recursive %}{% block b %}{{ loop([ns.x]) }}{% set ns.x = 0 %}{% endblock %}{% endfor %}{{ ns.x == [ns.x] }}",
            "{{ loop([ns.x]) }}",
        ),
        (
            "{% for a in range(9000) recursive %}{% block b %}{{ loop([ns.x]) }}{% set ns.x = 0 %}{% endblock %}{% endfor %}ok",
            "{{ loop([ns.x]) }}",
        ),
        (
            "{% for a in range(6000) recursive %}{% block b %}{{ loop([ns.x]) }}{% set ns.x = 0 %}{% endblock %}{% endfor %}{{ [ns.x,ns.x]|sort|length }}",
            "{{ loop([ns.x]) }}",
        ),
        (
            "{% for a in range(9000) recursive %}{% block b %}{{ loop([[[[[[[[[[[[[[[[[[[[ns.x]]]]]]]]]]]]]]]]]]]]) }}{% set ns.x = 0 %}{% endblock %}{% endfor %}{{ ns.x|tojson }}",
            "{{ loop([[[[[[[[[[[[[[[[[[[[ns.x]]]]]]]]]]]]]]]]]]]]) }}",
        ),
        // The same jump written in other ways.
        (
            "{% for a in range(8000) recursive %}{% block b %}{{ (loop)([ns.x]) }}{% set ns.x = 0 %}{% endblock %}{% endfor %}ok",
            "{{ (loop)([ns.x]) }}",
        ),
        (
            "{% for a in range(8000) recursive %}{% block b %}{% for c in loop([ns.x]) %}{% endfor %}{% set ns.x = 0 %}{% endblock %}{% endfor %}ok",
            "{% for c in loop([ns.x]) %}",
        ),
        (
            "{% for a in range(8000) recursive %}{% block b %}{% if a %}{{ [1, loop([ns.x])] }}{% endif %}{% set ns.x = 0 %}{% endblock %}{% endfor %}ok",
            "{{ [1, loop([ns.x])] }}",
        ),
        // The block may stand elsewhere, where there is no loop at all.
        (
            "{% if false %}{% block b %}{{ loop([ns.x]) }}{% set ns.x = 0 %}{% endblock %}{% endif %}{% for a in range(8000) recursive %}{{ self.b() }}{% endfor %}ok",
            "{{ loop([ns.x]) }}",
        ),
        // A macro ran the body of the loop with its own variables and operands.
        (
            "{% for i in range(8000) recursive %}{% macro m() %}{{ loop(['r'])|string }}{% endmacro %}{{ m() }}{% endfor %}ok",
            "{{ loop(['r'])|string }}",
        ),
        (
            "{% for i in [1] recursive %}{% macro m(a=loop([])) %}{% endmacro %}{{ m() }}{% endfor %}",
            "{% macro m(a=loop([])) %}",
        ),
        (
            "{% for i in [1] recursive %}{% call(a=loop([])) m() %}{% endcall %}{% endfor %}",
            "{% call(a=loop([])) m() %}",
        ),
        (
            "{% for i in [1] recursive %}{% call m() %}{% if i %}{{ loop([]) }}{% endif %}{% endcall %}{% endfor %}",
            "{{ loop([]) }}",
        ),
        // The `else` part runs after the loop, and so does everything behind it.
        (
            "{% for i in [] %}{% else %}{{ loop([1]) }}{% endfor %}",
            "{{ loop([1]) }}",
        ),
        (
            "{% for i in [1] recursive %}{% endfor %}{{ loop([1]) }}",
            "{{ loop([1]) }}",
        ),
        (
            "{% for i in loop([1]) recursive %}{% endfor %}",
            "{% for i in loop([1]) recursive %}",
        ),
        (
            "{% macro loop(x) %}{% endmacro %}{{ loop(1) }}",
            "{{ loop(1) }}",
        ),
    ] {
        let source = format!("{START}{source}");
        let error = guard_operators(&source).expect_err(&source);
        assert_eq!(error.tag, tag, "{source}");
        assert!(error.reason.starts_with(REPEAT), "{source}\n{error}");
        let error = rendered(&source).unwrap_err();
        assert!(error.contains(REPEAT), "{source}\n{error}");
    }
    for (source, expected) in [
        (
            "{% for i in [2] recursive %}{{ i }}{{ loop(range(i)) }}{% endfor %}",
            "2010",
        ),
        (
            "{% block b %}{% for i in [2] recursive %}{{ i }}{{ loop(range(i)) }}{% endfor %}{% endblock %}",
            "2010",
        ),
        (
            "{% macro m(n) %}{% for i in [n] recursive %}{{ i }}{{ loop(range(i)) }}{% endfor %}{% endmacro %}{{ m(2) }}",
            "2010",
        ),
        // The call of the inner block's macro runs in the loop.
        (
            "{% macro m() %}<{{ caller() }}>{% endmacro %}{% for i in [2] recursive %}{% call m() %}{{ i }}{% endcall %}{{ loop(range(i)) }}{% endfor %}",
            "<2><0><1><0>",
        ),
    ] {
        assert_eq!(rendered(source).as_deref(), Ok(expected), "{source}");
    }
}

/// The `else` part of a recursive loop left a truth value where the next call looks for its arguments.
#[test]
fn recursive_loops_have_no_else_part() {
    /// The namespace and the macros that the templates use.
    const START: &str = "{% set ns = namespace(x=0, y=0) %}{% macro m(p, q) %}{{ ns.y }}{% set ns.x = p %}{% endmacro %}\
                         {% macro f(s, t) %}{% endmacro %}";
    for source in [
        "{% for a in range(8000) recursive %}{{ m(0, f([ns.x], loop([]))) }}{% else %}e{% endfor %}ok",
        "{% for a in [1] recursive %}{% else %}{% endfor %}",
        "{% for a in [1] if a recursive %}{% if a %}{% else %}{% endif %}{% else %}{% endfor %}",
    ] {
        let source = format!("{START}{source}");
        let error = guard_operators(&source).expect_err(&source);
        assert_eq!(error.tag, "{% else %}", "{source}");
        assert!(error.reason.starts_with(ALTERNATIVE), "{source}\n{error}");
    }
    let source = "{% for a in [1, 2] recursive %}{% if a > 1 %}{{ loop([1]) }}{% else %}e{% endif %}{% endfor %}\
                  {% for a in [] %}{% else %}f{% endfor %}";
    assert_eq!(rendered(source).as_deref(), Ok("eef"));
}

/// A `break` or `continue` left variables, captures, and escape modes behind, or panicked.
#[test]
fn loops_are_left_from_their_own_body_only() {
    for jump in ["break", "continue"] {
        for (before, after) in [
            // The variables of 9 iterations were 9 levels of scopes, and the loop's own were lost.
            (
                "{% for i in range(9) %}{% with v = w %}{% set w = [v] %}",
                "{% endwith %}{% endfor %}",
            ),
            (
                "{% for i in range(9) %}{% with v = w %}{% if i %}",
                "{% endif %}{% endwith %}{% endfor %}",
            ),
            // Everything printed later went into the abandoned capture.
            (
                "{% for i in range(9) %}{% set s %}a",
                "{% endset %}{% endfor %}",
            ),
            (
                "{% for i in range(9) %}{% filter upper %}a",
                "{% endfilter %}{% endfor %}",
            ),
            (
                "{% for i in range(9) %}{% autoescape true %}",
                "{% endautoescape %}{% endfor %}{{ '<' }}",
            ),
            // MiniJinja knows no loop around the `else` part and starts the template again.
            ("{% for i in [] %}{% else %}", "{% endfor %}"),
            // Or it leaves one that another list of instructions runs.
            (
                "{% for j in [1] %}{% macro m() %}{% for i in [] %}{% else %}",
                "{% endfor %}{% endmacro %}{{ m() }}{% endfor %}",
            ),
            (
                "{% for j in [1] %}{% block b %}{% for i in [] %}{% else %}",
                "{% endfor %}{% endblock %}{% endfor %}",
            ),
        ] {
            let source = format!("{before}{{% {jump} %}}{after}");
            let error = guard_operators(&source).expect_err(&source);
            assert_eq!(error.tag, format!("{{% {jump} %}}"), "{source}");
            // In the `else` part of an outermost loop there is a loop around the tag, but none to leave.
            assert!(error.reason.starts_with(LEAVE), "{source}\n{error}");
        }
    }
    for (source, expected) in [
        (
            "{% for i in range(9) %}{{ i }}{% if i == 2 %}{% break %}{% endif %}{% endfor %}",
            "012",
        ),
        (
            "{% for i in range(4) %}{% if i % 2 %}{% continue %}{% endif %}{{ i }}{% endfor %}",
            "02",
        ),
        (
            "{% with a = 1 %}{% set s %}{% for i in range(9) %}{{ i }}{% break %}{% endfor %}{% endset %}{{ s }}{% endwith %}",
            "0",
        ),
        (
            "{% for i in range(3) %}{{ i }}{% for j in [] %}{% else %}{% if i %}{% break %}{% endif %}{% endfor %}{% endfor %}",
            "01",
        ),
    ] {
        assert_eq!(rendered(source).as_deref(), Ok(expected), "{source}");
    }
    // Outside of a loop the mistake is MiniJinja's to report.
    for source in [
        "{% break %}",
        "{% if 1 %}{% continue %}{% endif %}",
        "{% with a = 1 %}{% break %}{% endwith %}",
    ] {
        let error = rendered(source).unwrap_err();
        assert!(error.contains("must be placed inside a loop"), "{error}");
    }
}

// The engine against a plain reading of the template.

/// One step of a program that prints which way it takes.
#[derive(Debug, Clone)]
enum Step {
    /// Prints a letter.
    Letter(
        /// The letter.
        char,
    ),
    /// Prints `i`, the item of the innermost loop.
    Item,
    /// Prints `v`, which every `with` around it has counted up.
    Count,
    /// Runs the first part if the item is this number, and else the second.
    Branch(
        /// The number that takes the first part.
        i64,
        /// The first part.
        Vec<Step>,
        /// The second part.
        Vec<Step>,
    ),
    /// Runs a loop over so many numbers from zero on.
    Loop(
        /// How many numbers.
        i64,
        /// Condition, body, and what else belongs to the loop.
        LoopParts,
    ),
    /// Runs its body through a statement that is no loop.
    Inside(
        /// The statement around the body.
        Statement,
        /// The body.
        Vec<Step>,
    ),
    /// `break`.
    Break,
    /// `continue`.
    Continue,
    /// `loop(range(i))` in the place of this number in [`CALLS`].
    Repeat(
        /// Index into [`CALLS`].
        usize,
    ),
}

/// The parts of a loop other than what it iterates over.
#[derive(Debug, Clone)]
struct LoopParts {
    /// Whether `loop(...)` may run it again.
    recursive: bool,
    /// What it runs for every item.
    body: Vec<Step>,
    /// What it runs if there was none; empty without an `else`.
    other: Vec<Step>,
}

/// Every place where a statement can call `loop`, with `@` for the call.
const CALLS: [&str; 17] = [
    "{{ @ }}",
    "{{ '<' ~ @ ~ '>' }}",
    "{{ ['p', @, 'q']|join('.') }}",
    "{% set s = @ %}{{ s }}",
    "{% do range(@|length) %}",
    "{% for c in @ %}{{ c }}{% endfor %}",
    "{% if @ %}y{% else %}n{% endif %}",
    "{% if false %}{% elif @ %}y{% else %}n{% endif %}",
    "{{ pair(@, @) }}",
    "{{ pair(b=@, a='1') }}",
    "{% for c in [1, 2] if @ is defined %}{{ c }}{% endfor %}",
    "{% with w = @ %}{{ w }}{% endwith %}",
    "{{ @|upper if @ else 'E' }}",
    "{% filter replace('a', @) %}abc{% endfilter %}",
    "{% set s | replace('a', @) %}abc{% endset %}{{ s }}",
    "{% call(d) pass(@) %}{{ d }}{% endcall %}",
    "{% autoescape @ is defined %}x{% endautoescape %}",
];

/// What [`CALLS`] prints at `place` if `loop` prints `text`.
fn printed(place: usize, text: &str) -> String {
    let filled = if text.is_empty() { "n" } else { "y" };
    match place {
        0 | 3 | 5 | 11 => text.to_owned(),
        1 => format!("<{text}>"),
        2 => format!("p.{text}.q"),
        4 => String::new(),
        6 | 7 => filled.to_owned(),
        8 => format!("({text},{text})"),
        9 => format!("(1,{text})"),
        10 => "12".to_owned(),
        12 if text.is_empty() => "E".to_owned(),
        12 => text.to_uppercase(),
        13 | 14 => format!("{text}bc"),
        15 => format!("{text}{text}"),
        _ => "x".to_owned(),
    }
}

/// Appends the source of `steps` to `text`; `number` keeps macros and blocks apart.
///
/// `alone` says that no block, macro, or call block is around it, so a block
/// can also be run by its name.
fn write_steps(steps: &[Step], alone: bool, number: &mut usize, text: &mut String) {
    for step in steps {
        *number += 1;
        let name = *number;
        let mut around = |before: &str, body: &[Step], alone: bool, after: &str| {
            text.push_str(before);
            write_steps(body, alone, number, text);
            text.push_str(after);
        };
        match step {
            Step::Letter(letter) => text.push(*letter),
            Step::Item => text.push_str("{{ i }}"),
            Step::Count => text.push_str("{{ v }}"),
            Step::Branch(item, first, second) => {
                around(
                    &format!("{{% if i == {item} %}}"),
                    first,
                    alone,
                    "{% else %}",
                );
                around("", second, alone, "{% endif %}");
            }
            Step::Loop(items, parts) => {
                let recursive = if parts.recursive { " recursive" } else { "" };
                let head = format!("{{% for i in range({items}){recursive} %}}");
                around(&head, &parts.body, alone, "");
                if !parts.other.is_empty() {
                    around("{% else %}", &parts.other, alone, "");
                }
                text.push_str("{% endfor %}");
            }
            Step::Inside(statement, body) => match statement {
                Statement::With => {
                    // MiniJinja passes a `v` that its own `with` assigns to no macro around it.
                    let before = "{% with w = v %}{% with v = w + 1 %}";
                    around(before, body, alone, "{% endwith %}{% endwith %}");
                }
                Statement::Set => {
                    around("{% set s %}", body, alone, "{% endset %}[{{ s }}]");
                }
                Statement::Filter => {
                    around("{% filter upper %}", body, alone, "{% endfilter %}");
                }
                Statement::AutoEscape => {
                    around("{% autoescape true %}", body, alone, "{% endautoescape %}");
                }
                Statement::Macro => {
                    let after = format!("{{% endmacro %}}{{{{ '(' ~ m{name}() ~ ')' }}}}");
                    around(&format!("{{% macro m{name}() %}}"), body, false, &after);
                }
                Statement::Call => {
                    around("{% call(d) pass('-') %}", body, false, "{% endcall %}");
                }
                _ => {
                    let again = format!("{{{{ self.b{name}() }}}}");
                    let after = format!("{{% endblock %}}{}", if alone { &again } else { "" });
                    around(&format!("{{% block b{name} %}}"), body, false, &after);
                }
            },
            Step::Break => text.push_str("{% break %}"),
            Step::Continue => text.push_str("{% continue %}"),
            Step::Repeat(place) => text.push_str(&CALLS[*place].replace('@', "loop(range(i))")),
        }
    }
}

/// What stands around a step, as far as jumps are concerned.
#[derive(Debug, Clone, Copy)]
struct Surroundings {
    /// Whether `loop(...)` may stand here.
    repeat: bool,
    /// Whether `break` and `continue` may stand here.
    leave: bool,
    /// Whether a macro or call block is around, where no block may stand.
    in_macro: bool,
}

/// `steps` with a letter in place of every step that may not stand where it does.
fn mended(steps: &[Step], around: Surroundings) -> Vec<Step> {
    let mend = |step: &Step| match step {
        Step::Break | Step::Continue if !around.leave => Step::Letter('w'),
        Step::Repeat(_) if !around.repeat => Step::Letter('w'),
        Step::Branch(item, first, second) => {
            Step::Branch(*item, mended(first, around), mended(second, around))
        }
        Step::Loop(items, parts) => Step::Loop(
            *items,
            LoopParts {
                recursive: parts.recursive,
                body: mended(
                    &parts.body,
                    Surroundings {
                        repeat: true,
                        leave: true,
                        ..around
                    },
                ),
                other: if parts.recursive {
                    Vec::new()
                } else {
                    mended(&parts.other, around)
                },
            },
        ),
        Step::Inside(Statement::Block, _) if around.in_macro => Step::Letter('w'),
        Step::Inside(statement, body) => {
            let program = [Statement::Macro, Statement::Call, Statement::Block];
            let repeat = around.repeat && !program.contains(statement);
            let in_macro =
                around.in_macro || [Statement::Macro, Statement::Call].contains(statement);
            let inside = Surroundings {
                repeat,
                leave: false,
                in_macro,
            };
            Step::Inside(*statement, mended(body, inside))
        }
        other => other.clone(),
    };
    steps.iter().map(mend).collect()
}

/// The surroundings of a whole template.
const TOP: Surroundings = Surroundings {
    repeat: false,
    leave: false,
    in_macro: false,
};

/// How a body ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    /// After its last step.
    Last,
    /// At a `break`.
    Break,
    /// At a `continue`.
    Continue,
}

/// Why a reading stops early.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stop {
    /// `loop(...)` in a loop that is not `recursive`.
    NotRecursive,
    /// The program takes too long to be worth comparing.
    TooLong,
}

/// What a step of a program sees while it is read.
#[derive(Debug, Clone, Copy)]
struct Scene<'a> {
    /// The value of `i`.
    item: Option<i64>,
    /// The value of `v`.
    count: i64,
    /// The innermost loop.
    innermost: Option<&'a LoopParts>,
    /// Whether no block, macro, or call block is around.
    alone: bool,
}

/// Reads `steps` as the template says and appends what they print to `text`.
fn read_steps(
    steps: &[Step],
    scene: Scene<'_>,
    patience: &mut usize,
    text: &mut String,
) -> Result<End, Stop> {
    for step in steps {
        *patience = patience.checked_sub(1).ok_or(Stop::TooLong)?;
        match step {
            Step::Letter(letter) => text.push(*letter),
            Step::Item => text.push_str(&scene.item.map_or(String::new(), |item| item.to_string())),
            Step::Count => text.push_str(&scene.count.to_string()),
            Step::Branch(item, first, second) => {
                let chosen = if scene.item == Some(*item) {
                    first
                } else {
                    second
                };
                let end = read_steps(chosen, scene, patience, text)?;
                if end != End::Last {
                    return Ok(end);
                }
            }
            Step::Loop(items, parts) => {
                if !read_loop(*items, parts, scene, patience, text)? {
                    let end = read_steps(&parts.other, scene, patience, text)?;
                    if end != End::Last {
                        return Ok(end);
                    }
                }
            }
            Step::Inside(statement, body) => {
                let mut inside = String::new();
                let mut times = 1;
                let mut within = scene;
                match statement {
                    Statement::With => within.count += 1,
                    Statement::Macro => within.alone = false,
                    Statement::Call => (times, within.alone) = (2, false),
                    Statement::Block => {
                        times = if scene.alone { 2 } else { 1 };
                        within.alone = false;
                    }
                    _ => {}
                }
                for _ in 0..times {
                    read_steps(body, within, patience, &mut inside)?;
                }
                text.push_str(&match statement {
                    Statement::Set => format!("[{inside}]"),
                    Statement::Filter => inside.to_uppercase(),
                    Statement::Macro => format!("({inside})"),
                    _ => inside,
                });
            }
            Step::Break => return Ok(End::Break),
            Step::Continue => return Ok(End::Continue),
            Step::Repeat(place) => {
                let Some(parts) = scene.innermost.filter(|parts| parts.recursive) else {
                    return Err(Stop::NotRecursive);
                };
                let mut repeated = String::new();
                for _ in 0..CALLS[*place].matches('@').count() {
                    repeated.clear();
                    let items = scene.item.unwrap_or_default();
                    read_loop(items, parts, scene, patience, &mut repeated)?;
                }
                text.push_str(&printed(*place, &repeated));
            }
        }
    }
    Ok(End::Last)
}

/// Reads a loop over the numbers below `items` and returns whether its `else` part is skipped.
fn read_loop(
    items: i64,
    parts: &LoopParts,
    scene: Scene<'_>,
    patience: &mut usize,
    text: &mut String,
) -> Result<bool, Stop> {
    for item in 0..items {
        let scene = Scene {
            item: Some(item),
            innermost: Some(parts),
            ..scene
        };
        if read_steps(&parts.body, scene, patience, text)? == End::Break {
            // MiniJinja, unlike Jinja2, takes a loop that breaks at its first item for an empty one.
            return Ok(item > 0);
        }
    }
    Ok(items > 0)
}

/// Compares what the engine makes of `steps` with a plain reading of them.
///
/// The guard must refuse a program exactly if a step stands where it may not.
fn check_program(steps: &[Step]) -> Result<(), String> {
    /// The macros that the statements of a program call, and the counter `v`.
    const START: &str = "{% macro pair(a, b) %}({{ a }},{{ b }}){% endmacro %}\
                         {% macro pass(a) %}{{ caller(a) }}{{ caller(a) }}{% endmacro %}{% set v = 0 %}";
    let mut source = START.to_owned();
    write_steps(steps, true, &mut 0, &mut source);
    let scene = Scene {
        item: None,
        count: 0,
        innermost: None,
        alone: true,
    };
    let mut text = String::new();
    let read = read_steps(steps, scene, &mut 2_000, &mut text);
    let rendered = render_template(&source, &json!({}), Some(0)).map_err(|error| error.to_string());
    let in_place = format!("{:?}", mended(steps, TOP)) == format!("{steps:?}");
    match (in_place, read, rendered) {
        (true, Err(Stop::TooLong), _) => Ok(()),
        (true, Ok(_), Ok(rendered)) if rendered == text => Ok(()),
        (true, Err(Stop::NotRecursive), Err(error))
            if error.contains("cannot recurse outside of recursive loop") =>
        {
            Ok(())
        }
        (false, _, Err(error))
            if error.contains("cannot be bounded")
                || error.contains("must be placed inside a loop")
                || error.contains("block tags in macros are not allowed") =>
        {
            Ok(())
        }
        (_, read, rendered) => Err(format!(
            "{source}\nin place: {in_place}\nread: {read:?} {text:?}\nrendered: {rendered:?}"
        )),
    }
}

/// Every place of a call of `loop`, in every statement it may stand in, does what the template says.
#[test]
fn repeated_loops_come_back_to_where_they_were_called() {
    let mut wrong = Vec::new();
    for place in 0..CALLS.len() {
        for statement in STATEMENTS {
            let call = vec![Step::Letter('a'), Step::Repeat(place), Step::Letter('b')];
            let inside = match statement {
                Statement::For => Step::Loop(
                    3,
                    LoopParts {
                        recursive: true,
                        body: call,
                        other: Vec::new(),
                    },
                ),
                Statement::If => Step::Branch(1, call.clone(), call),
                statement => Step::Inside(statement, call),
            };
            let body = vec![Step::Item, inside, Step::Count];
            for (recursive, other) in [
                (true, Vec::new()),
                (false, vec![Step::Letter('e')]),
                (true, vec![Step::Letter('e')]),
            ] {
                let parts = LoopParts {
                    recursive,
                    body: body.clone(),
                    other,
                };
                wrong.extend(check_program(&[Step::Loop(3, parts)]).err());
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
}

/// Random steps, of which most jumps stand in a wrong place unless [`mended`] repairs that.
fn any_steps() -> impl Strategy<Value = Vec<Step>> {
    let leaf = prop_oneof![
        3 => prop::sample::select(vec!['a', 'b', 'c']).prop_map(Step::Letter),
        2 => Just(Step::Item),
        1 => Just(Step::Count),
        1 => Just(Step::Break),
        1 => Just(Step::Continue),
        3 => (0..CALLS.len()).prop_map(Step::Repeat),
    ];
    let step = leaf.prop_recursive(4, 32, 4, |inner| {
        let steps = || prop::collection::vec(inner.clone(), 1..4);
        let parts = (
            prop::bool::weighted(0.7),
            steps(),
            prop::option::of(steps()),
        )
            .prop_map(|(recursive, body, other)| LoopParts {
                recursive,
                body,
                other: other.unwrap_or_default(),
            });
        let statement = prop::sample::select(STATEMENTS[2..].to_vec());
        prop_oneof![
            3 => (0_i64..4, parts).prop_map(|(items, parts)| Step::Loop(items, parts)),
            1 => (0_i64..3, steps(), steps())
                .prop_map(|(item, first, second)| Step::Branch(item, first, second)),
            2 => (statement, steps())
                .prop_map(|(statement, body)| Step::Inside(statement, body)),
        ]
    });
    prop::collection::vec(step, 1..5)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(768))]

    /// MiniJinja runs every accepted program as it reads, and the guard refuses only the others.
    #[test]
    fn accepted_programs_run_as_written(steps in any_steps(), mend in prop::bool::weighted(0.8)) {
        let steps = if mend { mended(&steps, TOP) } else { steps };
        let checked = check_program(&steps);
        prop_assert!(checked.is_ok(), "{}", checked.unwrap_err());
    }
}
