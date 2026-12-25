//! Source rewrite that routes size-amplifying syntax of untrusted templates through bounded filters.
//!
//! MiniJinja meters templates with fuel, one unit per instruction, but a
//! single `+`, `~`, or `*` can allocate without bound (`'ab' * n`, `s ~ s`,
//! `l + l`), a slice copies its string (`s[1:]`), a `*sequence` or
//! `**mapping` call argument copies its operand, and the engine has no hook
//! for any of them. It even folds constant operands while *compiling*:
//! `{{ 'ab' * 4611686018427387904 }}` panics with "capacity overflow" before
//! a single unit of fuel is spent. [`guard_operators`] therefore rewrites the
//! source before compilation so that each of them calls a bounded filter
//! from the `sandbox` module with the original semantics plus size checks:
//!
//! | Source             | Rewritten                                                                 |
//! |--------------------|---------------------------------------------------------------------------|
//! | `a + b`            | `a\|__bounded_add(b)`                                                     |
//! | `a ~ b * c`        | `a\|__bounded_concat(b\|__bounded_mul(c))`                                |
//! | `a + b + c`        | `a\|__bounded_add(b)\|__bounded_add(c)`                                   |
//! | `a - b + c`        | `(a - b)\|__bounded_add(c)`                                               |
//! | `x ** y * z`       | `(x ** y)\|__bounded_mul(z)`                                              |
//! | `s[1:]`, `l[::-1]` | `s\|__bounded_slice(1, none, none)`, `l\|__bounded_slice(none, none, -1)` |
//! | `s[1:].upper()`    | `(s\|__bounded_slice(1, none, none)).upper()`                             |
//! | `f(*xs, **kw)`     | `f(*xs\|__bounded_splat, **kw\|__bounded_splat)`                          |
//! | `{% do f(x) %}`    | `{% if f(x) %}{% endif %}` (see below)                                    |
//!
//! A filter binds tighter than every binary operator and as tightly as
//! postfix syntax, so the left operand is parenthesized unless it already is
//! a unary-level expression (an operand, possibly negated, with postfix,
//! filter, or test syntax, or an earlier rewrite). Chains of the same
//! precedence become filter chains, which evaluate left to right exactly as
//! the left-associative operators did and add no parser nesting. A filter
//! call is never constant-folded, operands are evaluated in the original
//! order, and templates cannot assign to filter names, so `{% set %}` cannot
//! shadow the bounded operators. A rewrite keeps the whitespace around the
//! tag body, and the line breaks around a removed operator move inside the
//! filter call, so every tag keeps its line count and errors report the same
//! line numbers as the original template.
//!
//! A slice applies to everything before it in its postfix chain, unary minus
//! included (`-x[1:]` is `(-x)[1:]` in MiniJinja), which is exactly what a
//! filter on that text applies to. A filter cannot take further postfix
//! syntax, so the text is parenthesized before a following `.`, `[`, or `(`,
//! and a sliced parenthesis-free test argument is parenthesized so the
//! filter binds to the argument rather than to the test (`x is sameas (y|
//! __bounded_slice(...))` passes one argument, as `x is sameas y[1:]` did).
//! An omitted bound becomes `none`, the constant MiniJinja compiles for it.
//!
//! # Grammar
//!
//! Each expression and statement tag (found by the shared tag scanner, which
//! skips text, comments, raw sections, and string literals) is lexed and
//! parsed with MiniJinja 2.19's expression grammar. From loosest to tightest:
//! the conditional `a if b else c`; `or`; `and`; `not`; comparisons (`==`,
//! `!=`, `<`, `<=`, `>`, `>=`, `in`, `not in`); `+` and `-`; `~`; `*`, `/`,
//! `//`, and `%`; `**`; unary `-`; then a primary (literal, name, string run,
//! parenthesized expression or tuple, list, or map) followed by postfix
//! attribute, subscript, slice, and call syntax and finally filters
//! (`| name(args)`) and tests (`is [not] name arg`). Call arguments may be
//! positional, `name=value` (the value has no conditional), `*splat`, or
//! `**splat`. Statement tags are parsed far enough to find their expressions:
//! `for`, `if`, `elif`, `set` (including block `set` with a filter chain),
//! `with`, `macro`, `call`, `filter`, `do`, and `autoescape`; tags without
//! expressions (`else`, `endfor`, `break`, `block`, ...) are kept verbatim.
//! `include`, `import`, `from`, and `extends` are refused, because a chat
//! template comes alone and has nothing to load.
//!
//! # Failure policy
//!
//! A tag the parser cannot read is kept verbatim when it contains no `+`,
//! `~`, `*`, `**`, or `:` token and MiniJinja rejects it too, so MiniJinja
//! reports the mistake. Otherwise it is refused with a [`GuardError`], so
//! syntax this parser does not understand can never carry an unbounded
//! operation past the guard. An unknown statement keyword is kept verbatim
//! either way, because MiniJinja rejects it while parsing, before anything is
//! folded or evaluated. A variable named `not` used as an operand
//! (`x * not(y)`) is a name to MiniJinja, but a rewritten operand is re-read
//! inside filter arguments, where `not` would become the operator, so such a
//! tag is refused if anything in it has to be rewritten.
//!
//! MiniJinja's lexer counts columns in 16 bits and adds one to the column of a
//! mistake, which panics after 65,535 characters in a line if the build checks
//! for overflow. The guard therefore refuses the mistakes of a template with
//! such a line itself: text that is no token, a number MiniJinja cannot read,
//! and a tag, comment, or raw section that is not closed.
//!
//! # Control flow
//!
//! The limits below rest on what the template says, so MiniJinja has to run
//! what it says. It compiles a template to instructions with absolute jumps
//! and one stack of operands, and a few constructs jump to a wrong place or
//! leave something behind for a later one to use:
//!
//! - `loop(...)`, `break`, and `continue` do not look at what stands between
//!   them and their loop, and the `else` part of a `recursive` loop leaves a
//!   value on the operand stack (see [`blocks`]);
//! - `{% do x %}` leaves the value of `x` there, which an `if` without a body
//!   takes away;
//! - a macro that is declared inside another one is known by a number that
//!   means another macro elsewhere, and a loop that is handed on as a value can
//!   be repeated anywhere (see [`values`]);
//! - `loop.cycle()` without an argument panics.
//!
//! The guard refuses what could take such a path, except for `do`, which it
//! rewrites.
//!
//! # Nesting limit
//!
//! MiniJinja parses, compiles, and drops a template by native recursion over
//! its syntax tree, and a stack overflow aborts the process. Its parser counts
//! some of that recursion (150 levels) but not keyword arguments, `elif`,
//! `else`, unary operators, or assignment targets, and nothing counts chains
//! (`a - b - c - ...` is a left-deep tree). The guard therefore measures every
//! path through the template's syntax in bytes of stack (see [`depth`]) and
//! refuses a template with a path over 960 KiB: about 40 nested brackets, 80
//! nested statements, 310 `elif` branches, or 426 chained operators, or any
//! mixture of them that weighs as much. The parts add up, so a chain inside
//! brackets inside a loop has what the loop and the brackets leave.
//! Comma-separated lists (list, tuple, and map items, call arguments, macro
//! parameters) are flat in MiniJinja's parser, code generator, and
//! destructor, so their length is not limited.
//!
//! The measure is taken on the *rewritten* template, whose filter calls and
//! parentheses are nested one level deeper than the operators they replace.
//! Text MiniJinja reads before it reports a syntax error counts as well: an
//! unreadable or unclosed tag is handed on only if no reading of its tokens
//! could exceed the limit. `self.name()` inside `{% block %}` is refused,
//! because blocks that evaluate each other nest at run time, where the guard
//! cannot count them. Macros, call blocks, and `recursive` loops nest at run
//! time as well, up to MiniJinja's own recursion limit.
//!
//! # Nested values
//!
//! MiniJinja also compares, prints, and drops *values* by native recursion,
//! one level per list or map inside another, and offers no hook for it.
//! Brackets in the source nest a value at most 40 levels, but a loop, or a
//! namespace that holds itself, nests it without a limit:
//! `{% for i in range(40000) %}{% set x = [x] %}{% endfor %}`.
//!
//! While it parses, the guard therefore records where every value goes (see
//! [`values`]) and computes a bound of how deep it can nest (see [`flow`]). A
//! macro that calls itself with a deeper argument has one, because the sandbox
//! ends a render at ten calls inside each other (see [`calls`]). If every value
//! has a bound of at most 208 levels ([`VALUE_NESTING`]), the template is
//! compiled as rewritten above. That is so for all of 146 published templates.
//! For any other template a second pass appends a check wherever a value
//! without such a bound
//!
//! - is stored: `{% set x = [x]|__bounded_nesting %}`, and likewise in
//!   `with`, `for`, macro defaults, and call arguments; or
//! - is descended into: `x|__bounded_operand|sort`, and likewise as an operand
//!   of `~`, `in`, and most filters and tests, as the key of a map (so a lookup
//!   compares its subscript with checked keys only), and on the right of a
//!   comparison of two such values, which goes no deeper than the shallower
//!   one.
//!
//! The bounds are worth what the record of the values is worth. That record
//! does not follow blocks, call blocks, `recursive` loops, macros inside
//! macros, and functions under another name (see [`values`]), so a template
//! with any of them gets a check at *every* such place, whatever the bounds
//! say.
//!
//! A stored value is thus never deeper than the limit, and an expression adds
//! at most its own brackets and filters before the next check. The checks
//! (see `sandbox`) pass the value on unchanged or end the render with an error.
//! A print needs none in the source: the renderer's formatter stops at 256
//! levels, and itself checks the few values that it leaves to MiniJinja.
//!
//! That the record is complete is not proven. The tests compare it with what
//! generated programs really build, and run generated programs that only the
//! checks protect.

use std::borrow::Cow;

use minijinja::Environment;

use super::{
    TagKind, TagOpening, sandbox,
    scan::{
        basic_tag_end, char_boundary_at_most, find_pattern, has_line_of, newlines,
        next_tag_opening, next_tag_start, raw_section_end,
    },
    statement_parts, try_rewrite_tags,
};

// Each documents itself with `//!`; an outer `///` here would change its link scope.
mod blocks; // The open statements and the jumps that may cross them (Verus-verified).
mod calls; // The same cells, told apart by how deep macros call each other (Verus-verified).
mod depth; // Stack weight of nested syntax (Verus-verified).
mod flow; // How deep values can nest, as flows between cells (Verus-verified).
mod lexer; // Byte-level tag-body lexer mirroring MiniJinja (Verus-verified).
mod values; // Which values a template moves where.

use blocks::{Jump, OpenBlocks, Statement, no_open_blocks};
use depth::{BLOCK, BRACKET, BRANCH, LINK, STACK_LIMIT, STATEMENT, TARGET, TOKEN};
use flow::{Bound, FLAT, inner, opened, wrapped};
pub(crate) use flow::{CONTEXT_NESTING, VALUE_NESTING};
use lexer::{Kind, LexError, Span, lex_spans};
use values::{Arguments, Label, NO_ARGUMENTS, Values};

/// A template the guard refuses, with the offending tag and the reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GuardError {
    /// Byte offset of the tag in the source the guard received.
    pub(crate) offset: usize,
    /// The tag text for messages; a tag over 80 bytes is cut to an 80-byte
    /// prefix on a character boundary followed by `...` (see `shorten`).
    pub(crate) tag: String,
    /// Why the tag was refused.
    pub(crate) reason: String,
}

impl GuardError {
    /// Refuses `tag`, which starts at `offset`, for `reason`.
    fn new(offset: usize, tag: &str, reason: String) -> Self {
        Self {
            offset,
            tag: shorten(tag),
            reason,
        }
    }
}

impl std::fmt::Display for GuardError {
    /// Names the tag, its offset, and the reason.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "template tag `{}` at byte {} cannot be bounded: {}",
            self.tag, self.offset, self.reason
        )
    }
}

/// Characters in a line after which MiniJinja's lexer cannot report a mistake.
///
/// Its column is a `u16` that stands still at the largest one, and the range
/// of a mistake ends one column further.
const LONGEST_LINE: usize = u16::MAX as usize;

/// Rewrites `source` so that MiniJinja can compile, run, and drop it within the limits above.
///
/// Returns the source unchanged (borrowed) when it holds nothing to rewrite
/// and no value that needs a check.
///
/// # Errors
///
/// Returns a [`GuardError`] for a tag that uses a guarded operator in syntax
/// the parser cannot read, or whose nesting, counted from the root of the
/// template, exceeds the limit; for a construct that MiniJinja would not run
/// as written; and for a mistake MiniJinja's lexer could not report.
pub(crate) fn guard_operators(source: &str) -> Result<Cow<'_, str>, GuardError> {
    let (mut guarded, values) = guard_template(source, Values::new(Vec::new()))?;
    let deep = values.deep_sites();
    if !deep.is_empty() {
        // The second pass meets the same places in the same order.
        guarded = guard_template(source, Values::new(deep))?.0;
    }
    if has_line_of(guarded.as_bytes(), LONGEST_LINE) {
        check_lexemes(source)?;
    }
    Ok(guarded)
}

/// Refuses the mistakes MiniJinja's lexer would report in `source`, wherever they stand.
///
/// Called for a template with a line in which it could not (see the failure
/// policy above). A rewrite copies mistakes unchanged, so the source has the
/// same ones, and there a user can find them.
fn check_lexemes(source: &str) -> Result<(), GuardError> {
    let mut scanned = 0;
    try_rewrite_tags(source, |_, offset, tag| {
        scanned = offset + tag.len();
        let (tokens, mistake) = lex_prefix(statement_parts(tag).1);
        let mistake = mistake.or_else(|| {
            let number = tokens.iter().find(|token| !token.is_readable())?;
            Some(format!(
                "MiniJinja cannot read the number `{}`",
                shorten(number.text)
            ))
        });
        mistake.map_or(Ok(None), |reason| Err(GuardError::new(offset, tag, reason)))
    })?;
    // After the last complete tag only comments and raw sections can still close.
    let bytes = source.as_bytes();
    while let Some((start, opening)) = next_tag_opening(bytes, scanned) {
        let body = start + 2;
        let end = match opening {
            TagOpening::Comment => find_pattern(bytes, body, b"#}").map(|close| close + 2),
            TagOpening::Statement => basic_tag_end(bytes, body, b"raw")
                .and_then(|content| raw_section_end(bytes, content)),
            TagOpening::Expression => None,
        };
        let Some(end) = end else {
            let reason = "the tag is not closed".to_owned();
            return Err(GuardError::new(start, &source[start..], reason));
        };
        scanned = end;
    }
    Ok(())
}

/// One pass over `source`: rewrites it, and records in `values` where its values go.
///
/// `values` also tells which places need a run-time check of how deep their
/// value nests, if an earlier pass found any.
fn guard_template<'a>(
    source: &'a str,
    mut values: Values<'a>,
) -> Result<(Cow<'a, str>, Values<'a>), GuardError> {
    let mut blocks = no_open_blocks();
    let mut scanned = 0;
    let guarded = try_rewrite_tags(source, |kind, offset, tag| {
        scanned = offset + tag.len();
        guard_tag(kind, tag, &mut blocks, &mut values)
            .map_err(|reason| GuardError::new(offset, tag, reason))
    })?;
    // A tag that starts after the last complete one has no end, and MiniJinja
    // reads into it before it notices.
    if let Some((kind, start)) = next_tag_start(source.as_bytes(), scanned) {
        let tag = &source[start..];
        check_unclosed_tag(kind, tag, &mut blocks, &mut values)
            .map_err(|reason| GuardError::new(start, tag, reason))?;
    }
    Ok((guarded, values))
}

/// Counts the line feeds in `text`, the line breaks MiniJinja counts for error locations.
fn newline_count(text: &str) -> usize {
    newlines(text.as_bytes())
}

/// Shortens a tag for an error message: tags over 80 bytes keep their longest
/// prefix of at most 80 bytes that ends on a character boundary, followed by `...`.
fn shorten(tag: &str) -> String {
    /// Largest retained byte length; longer tags keep a prefix and gain a `...` suffix.
    const LIMIT: usize = 80;
    if tag.len() <= LIMIT {
        return tag.to_owned();
    }
    // Verified: the largest character boundary at or below the limit.
    let end = char_boundary_at_most(tag, LIMIT);
    format!("{}...", &tag[..end])
}

/// Rewrites one tag (delimiters included), or returns `None` to keep it verbatim.
///
/// `blocks` holds the statements open before the tag and is updated by it;
/// `values` learns what the tag does with values.
fn guard_tag<'a>(
    kind: TagKind,
    tag: &'a str,
    blocks: &mut OpenBlocks,
    values: &mut Values<'a>,
) -> Result<Option<String>, String> {
    let (open_marker, body, close_marker) = statement_parts(tag);
    let used = blocks.used();
    let (tokens, unread) = lex_prefix(body);
    if let Some(reason) = unread {
        // MiniJinja's lexer fails on the same input, unless it only skipped a
        // guarded byte inside text this lexer misread; refuse those.
        if body.contains(['+', '~', '*', ':']) || !engine_rejects(&tokens, used, kind, tag) {
            return Err(reason);
        }
        return Ok(None);
    }
    let mut parser = Parser::new(body, &tokens, values);
    let text = match parser.tag(kind, blocks) {
        Ok(text) => text,
        Err(Refusal::Limit(reason)) => return Err(reason),
        Err(Refusal::Syntax(reason)) => {
            if tokens.iter().any(Token::needs_guard) || !engine_rejects(&tokens, used, kind, tag) {
                return Err(reason);
            }
            return Ok(None);
        }
    };
    let Some(text) = text.filter(|_| parser.rewrites > 0) else {
        return Ok(None);
    };
    if parser.operand_not {
        return Err("a variable named `not` cannot be an operand of a bounded operator".to_owned());
    }
    // Keep the whitespace around the body, newlines included, so every later
    // line keeps its number in error messages.
    let inner = &tag[2 + open_marker.len()..tag.len() - 2 - close_marker.len()];
    let leading = &inner[..inner.len() - inner.trim_start().len()];
    let trailing = &inner[inner.trim_end().len()..];
    Ok(Some(format!(
        "{}{open_marker}{leading}{text}{trailing}{close_marker}{}",
        &tag[..2],
        &tag[tag.len() - 2..]
    )))
}

/// Refuses an unclosed tag that MiniJinja could not read safely up to the missing end.
///
/// `tag` runs from its opening delimiter to the end of the source. A tag this
/// accepts is left for MiniJinja to report.
fn check_unclosed_tag<'a>(
    kind: TagKind,
    tag: &'a str,
    blocks: &mut OpenBlocks,
    values: &mut Values<'a>,
) -> Result<(), String> {
    let used = blocks.used();
    let body = &tag[2..];
    let body = body.strip_prefix(['-', '+']).unwrap_or(body);
    let (tokens, _) = lex_prefix(body);
    if let Err(Refusal::Limit(reason)) = Parser::new(body, &tokens, values).tag(kind, blocks) {
        return Err(reason);
    }
    if reading_fits(&tokens, used) {
        Ok(())
    } else {
        Err("the tag is not closed".to_owned())
    }
}

/// Whether MiniJinja reports a syntax error for a tag this parser could not read.
///
/// The tag is compiled on its own, inside the block it needs, and only if any
/// reading of its tokens fits the nesting limit. This makes the guard
/// independent of its parser's coverage: a tag that MiniJinja accepts is never
/// kept without having been read. A tag in which its lexer could not report a
/// mistake is not tried.
fn engine_rejects(tokens: &[Token<'_>], used: usize, kind: TagKind, tag: &str) -> bool {
    if !reading_fits(tokens, used) {
        return false;
    }
    let keyword = tokens.first().map_or("", |token| token.text);
    let sources = match kind {
        TagKind::Expression => vec![tag.to_owned()],
        TagKind::Statement if keyword == "elif" => {
            vec![format!("{{% if true %}}{tag}{{% endif %}}")]
        }
        TagKind::Statement => vec![tag.to_owned(), format!("{tag}{{% end{keyword} %}}")],
    };
    let environment = Environment::new();
    sources.iter().all(|source| {
        !has_line_of(source.as_bytes(), LONGEST_LINE)
            && environment.template_from_str(source).is_err()
    })
}

/// Whether MiniJinja can read any part of `tokens` and drop it again within the nesting limit.
///
/// Without a syntax tree to measure, every token counts for the recursion it
/// can start in the parser or for its share of a chain, as if all of them were
/// on one path. That also covers compiling the tag, should MiniJinja accept it.
fn reading_fits(tokens: &[Token<'_>], used: usize) -> bool {
    let weights = tokens.iter().map(Token::reading_weight).collect::<Vec<_>>();
    depth::entered(used, depth::total_weight(&weights)).is_some()
}

// Lexing.

/// One token of a tag body with its byte range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Token<'a> {
    /// What the token is.
    kind: Kind,
    /// The token's source text.
    text: &'a str,
    /// Byte offset of the first byte in the tag body.
    start: usize,
    /// Byte offset just past the last byte in the tag body.
    end: usize,
}

impl Token<'_> {
    /// Whether this is a `+`, `~`, or `*` symbol (an operator or a `*` splat).
    fn is_guarded(&self) -> bool {
        self.kind == Kind::Symbol && matches!(self.text, "+" | "~" | "*")
    }

    /// Whether a tag holding this token may need a rewrite: a guarded operator,
    /// a `**` splat (or power), or the `:` of a slice (or map entry).
    ///
    /// A tag the parser cannot read is refused if it holds one of these, so
    /// syntax the parser misreads can never carry an unbounded operation past
    /// the guard.
    fn needs_guard(&self) -> bool {
        self.is_guarded() || (self.kind == Kind::Symbol && matches!(self.text, "**" | ":"))
    }

    /// Whether MiniJinja's lexer reads this token without a mistake.
    ///
    /// Only a number can have one: it must not end in an underscore, an
    /// exponent needs a digit, and an integer has a digit and at most 128 bits.
    fn is_readable(&self) -> bool {
        if !matches!(self.kind, Kind::Integer | Kind::Float) {
            return true;
        }
        let (radix, digits) = match self.text.get(..2) {
            Some("0b" | "0B") => (2, &self.text[2..]),
            Some("0o" | "0O") => (8, &self.text[2..]),
            Some("0x" | "0X") => (16, &self.text[2..]),
            _ => (10, self.text),
        };
        let number = digits.replace('_', "");
        !digits.ends_with('_')
            && match self.kind {
                Kind::Float => number.parse::<f64>().is_ok(),
                _ => u128::from_str_radix(&number, radix).is_ok(),
            }
    }

    /// Most stack any reading of this token costs MiniJinja (see [`depth`]).
    fn reading_weight(&self) -> usize {
        match (self.kind, self.text) {
            (Kind::Symbol, "(" | "[" | "{") => BRACKET,
            (Kind::Symbol, "-") | (Kind::Name, "not" | "else") => LINK,
            _ => TOKEN,
        }
    }
}

/// Splits a tag body into tokens exactly as MiniJinja 2.19's block lexer does.
///
/// ASCII whitespace separates tokens; strings honour backslash escapes;
/// numbers follow MiniJinja's state machine (digits, `_`, one `.` fraction,
/// an exponent with an optional sign, radix prefixes); identifiers are ASCII
/// (MiniJinja is built without its `unicode` feature). The spans come from
/// the verified [`lex_spans`], which partitions the body into tokens of their
/// kinds' lexical classes; every span boundary is an ASCII byte or the end,
/// so each token's text is a valid `str` slice.
#[cfg(test)]
fn lex(body: &str) -> Result<Vec<Token<'_>>, String> {
    match lex_prefix(body) {
        (tokens, None) => Ok(tokens),
        (_, Some(reason)) => Err(reason),
    }
}

/// The tokens of `body` up to the first text that is none, and what is wrong with that text.
///
/// MiniJinja lexes while it parses, so it acts on the same tokens before it
/// reports the same mistake (see [`lex_spans`]).
fn lex_prefix(body: &str) -> (Vec<Token<'_>>, Option<String>) {
    let tokens = |spans: Vec<Span>| {
        spans
            .into_iter()
            .map(|Span { kind, start, end }| Token {
                kind,
                text: &body[start..end],
                start,
                end,
            })
            .collect::<Vec<_>>()
    };
    let (start, reason) = match lex_spans(body.as_bytes()) {
        Ok(spans) => return (tokens(spans), None),
        Err(LexError::UnterminatedString { start }) => (
            start,
            format!("unterminated string literal at byte {start}"),
        ),
        Err(LexError::UnexpectedCharacter { start }) => {
            (start, format!("unexpected character at byte {start}"))
        }
    };
    let before = lex_spans(&body.as_bytes()[..start]).unwrap_or_default();
    (tokens(before), Some(reason))
}

// Parsing.

/// An expression's source span, its (possibly rewritten) text, and its nesting.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Fragment<'a> {
    /// Byte offset of the expression's first token.
    start: usize,
    /// Byte offset just past its last token.
    end: usize,
    /// The expression's text with every guarded operator rewritten.
    text: String,
    /// Weight of the heaviest path inside the rewritten expression (see [`depth`]).
    height: usize,
    /// Whether a trailing `| filter` would bind to the whole expression.
    unary: bool,
    /// What its value can be.
    origin: Origin<'a>,
    /// The strictest run-time check its value has passed or, as a literal, does not need.
    checked: Option<Check>,
    /// Whether the text ends in a filter this module added, which must be
    /// parenthesized before postfix syntax or as a test argument.
    open_filter: bool,
}

impl<'a> Fragment<'a> {
    /// The construct that begins with this fragment, ends at `end`, and yields a value of `bound`.
    fn extended(self, end: usize, text: String, height: usize, unary: bool, bound: Bound) -> Self {
        Self {
            start: self.start,
            end,
            text,
            height,
            unary,
            origin: Origin::Value(bound),
            checked: None,
            open_filter: false,
        }
    }
}

/// Where an expression's value comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Origin<'a> {
    /// A bare variable, in parentheses or not: what follows decides whether it is read.
    Name(
        /// The variable's name.
        &'a str,
    ),
    /// The result of `namespace(...)`.
    Namespace(
        /// Bound of how deep it nests.
        Bound,
    ),
    /// The result of `+`, `~`, or `*`, which is never a map.
    Sum(
        /// Bound of how deep it nests.
        Bound,
    ),
    /// Any other value.
    Value(
        /// Bound of how deep it nests.
        Bound,
    ),
}

/// A run-time check of how deep a value nests, the more lenient one first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Check {
    /// `__bounded_nesting`, for a value that is stored.
    Nesting,
    /// `__bounded_operand`, for a value that an operation descends into.
    Operand,
}

impl Check {
    /// The filter call that performs the check.
    fn suffix(self) -> &'static str {
        match self {
            Self::Nesting => "|__bounded_nesting",
            Self::Operand => "|__bounded_operand",
        }
    }
}

/// One name an assignment gives a value to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Target<'a> {
    /// The variable's name, or the attribute's in `object.attribute`.
    name: &'a str,
    /// Whether it is an attribute.
    attribute: bool,
    /// Tuples that are unpacked between the assigned value and this one.
    unpacked: usize,
}

/// Rebuilds a construct's text from the source between its child expressions.
struct Splice<'a> {
    /// The tag body.
    source: &'a str,
    /// Source offset up to which text has been copied.
    cursor: usize,
    /// Text built so far.
    text: String,
}

impl<'a> Splice<'a> {
    /// Starts a construct at `start`.
    fn new(source: &'a str, start: usize) -> Self {
        Self {
            source,
            cursor: start,
            text: String::new(),
        }
    }

    /// Continues the construct that begins with the parsed `first` part.
    fn after(source: &'a str, first: &mut Fragment<'_>) -> Self {
        Self {
            source,
            cursor: first.end,
            text: std::mem::take(&mut first.text),
        }
    }

    /// Copies source up to `child` and then appends the child's rewritten text.
    fn child(&mut self, child: &Fragment<'_>) {
        self.text.push_str(&self.source[self.cursor..child.start]);
        self.text.push_str(&child.text);
        self.cursor = child.end;
    }

    /// Copies source up to `end` and appends `text`, which stands for nothing in the source.
    fn insert(&mut self, end: usize, text: &str) {
        self.text.push_str(&self.source[self.cursor..end]);
        self.text.push_str(text);
        self.cursor = end;
    }

    /// Copies source up to `end` and moves the text built so far out, leaving the splice at `end`.
    fn take(&mut self, end: usize) -> String {
        self.text.push_str(&self.source[self.cursor..end]);
        self.cursor = end;
        std::mem::take(&mut self.text)
    }

    /// Replaces the text built so far with `text` and resumes copying source at `cursor`.
    fn restart(&mut self, text: String, cursor: usize) {
        self.text = text;
        self.cursor = cursor;
    }

    /// Copies the remaining source up to `end` and returns the construct's text.
    fn finish(mut self, end: usize) -> String {
        self.text.push_str(&self.source[self.cursor..end]);
        self.text
    }
}

/// How tightly an operator binds, loosest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Binding {
    /// `or`.
    Or,
    /// `and`.
    And,
    /// Comparisons, `in`, and `not in`; `not` applies to everything from here on.
    Comparison,
    /// `+` and `-`.
    Sum,
    /// `~`.
    Concat,
    /// `*`, `/`, `//`, and `%`.
    Product,
    /// `**`.
    Power,
    /// Tighter than every binary operator.
    Unary,
}

impl Binding {
    /// The next tighter level, which the right operand of a left-associative operator needs.
    fn tighter(self) -> Self {
        match self {
            Self::Or => Self::And,
            Self::And => Self::Comparison,
            Self::Comparison => Self::Sum,
            Self::Sum => Self::Concat,
            Self::Concat => Self::Product,
            Self::Product => Self::Power,
            Self::Power | Self::Unary => Self::Unary,
        }
    }
}

/// A binary operator at the parser's position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Operator {
    /// How tightly it binds.
    binding: Binding,
    /// What it does with its operands.
    effect: Effect,
    /// The bounded filter that replaces it, if it is guarded.
    filter: Option<&'static str>,
    /// Syntax-tree nodes MiniJinja builds for it: `not in` is a `not` over an `in`.
    nodes: usize,
}

/// What a binary operator does with its operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Effect {
    /// Yields one of them, or a list of the items of one or both.
    Either,
    /// Computes a number.
    Number,
    /// Prints both.
    Print,
    /// Compares them, descending into both at once.
    Compare,
    /// Looks for the left one in the right one, comparing or printing it.
    Contains,
}

/// Whether the filter `name` descends into values: prints, compares, or nests them.
///
/// The others pass them on or look at their outermost level.
fn filter_descends(name: &str) -> bool {
    !matches!(
        name,
        "count"
            | "d"
            | "default"
            | "first"
            | "last"
            | "length"
            | "list"
            | "reverse"
            | sandbox::ADD_FILTER
            | sandbox::MULTIPLY_FILTER
            | sandbox::NESTING_FILTER
            | sandbox::OPERAND_FILTER
            | sandbox::SLICE_FILTER
            | sandbox::SPLAT_FILTER
    )
}

/// Whether the test `name` descends into values.
///
/// The others look at a value's type only, or at its identity.
fn test_descends(name: &str) -> bool {
    !matches!(
        name,
        "boolean"
            | "defined"
            | "false"
            | "float"
            | "integer"
            | "iterable"
            | "mapping"
            | "none"
            | "number"
            | "sameas"
            | "sequence"
            | "string"
            | "true"
            | "undefined"
    )
}

/// The value a chain of filters and tests has computed so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Chain {
    /// Weight of the heaviest path inside the expression that computes it.
    height: usize,
    /// Bound of how deep it nests.
    bound: Bound,
    /// The strictest run-time check it has passed.
    checked: Option<Check>,
}

/// The filter call appended to a splatted call argument (see `sandbox::SPLAT_FILTER`).
///
/// An argument that already ends in it is left alone, so rewriting is idempotent.
const SPLAT_SUFFIX: &str = "|__bounded_splat";
/// Names that are constants rather than variables.
const CONSTANTS: [&str; 6] = ["true", "True", "false", "False", "none", "None"];

/// The statement a keyword opens until its `end` tag, and the weight of being inside it.
fn block_statement(keyword: &str) -> Option<(Statement, usize)> {
    let statement = match keyword {
        "for" => Statement::For,
        "if" => Statement::If,
        "with" => Statement::With,
        "set" => Statement::Set,
        "macro" => Statement::Macro,
        "call" => Statement::Call,
        "filter" => Statement::Filter,
        "autoescape" => Statement::AutoEscape,
        "block" => return Some((Statement::Block, BLOCK)),
        _ => return None,
    };
    Some((statement, STATEMENT))
}

/// Why a tag could not be parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Refusal {
    /// Syntax this parser does not read; refused only if the tag has a guarded operator.
    Syntax(
        /// Human-readable description of the unsupported construct.
        String,
    ),
    /// Nesting past the limit, or something MiniJinja would not run as written; always refused.
    Limit(
        /// Human-readable description naming the limit or the reason.
        String,
    ),
}

impl From<String> for Refusal {
    /// Treats a plain message as a syntax refusal.
    fn from(reason: String) -> Self {
        Self::Syntax(reason)
    }
}

/// A parse step: the parsed construct or the reason it was refused.
type Parse<T> = Result<T, Refusal>;

/// The refusal of a path that weighs more than the limit.
fn too_deep() -> Refusal {
    Refusal::Limit(format!(
        "its nesting needs more than {} KiB of native stack, the limit for one template",
        STACK_LIMIT / 1024
    ))
}

/// The refusal of a template for `reason`, whatever else its tag holds.
fn forbidden(reason: &str) -> Refusal {
    Refusal::Limit(reason.to_owned())
}

/// Stack in use inside a construct of `weight` (see [`depth::entered`]), or a refusal.
fn enter(used: usize, weight: usize) -> Parse<usize> {
    depth::entered(used, weight).ok_or_else(too_deep)
}

/// Height of a construct over `left` and `right`, each a height and its weight, or a refusal.
///
/// See [`depth::joined`].
fn join(used: usize, left: (usize, usize), right: (usize, usize)) -> Parse<usize> {
    depth::joined(used, left.0, left.1, right.0, right.1).ok_or_else(too_deep)
}

/// Puts `fragment` in parentheses unless it already is a unary-level expression, or refuses it.
fn parenthesize(fragment: &mut Fragment<'_>, used: usize) -> Parse<()> {
    if !fragment.unary {
        fragment.text = format!("({})", fragment.text);
        fragment.height = join(used, (fragment.height, BRACKET), (0, 0))?;
        fragment.unary = true;
    }
    Ok(())
}

/// Opens a statement and returns the stack in use inside it, or a refusal.
fn open(blocks: &mut OpenBlocks, statement: Statement, weight: usize) -> Parse<usize> {
    if blocks.open(statement, weight) {
        Ok(blocks.used())
    } else {
        Err(too_deep())
    }
}

/// A recursive-descent parser over one tag body that mirrors MiniJinja's grammar.
///
/// Every method that reads an expression takes `used`, the native stack in
/// use where the expression starts, and passes a larger value on to the parts
/// inside it (see [`depth`]). Nothing is subtracted afterwards, so no level
/// can be left uncounted. A method's own recursion spends less per level than
/// the weight it adds.
struct Parser<'a, 't> {
    /// The tag body the tokens index into.
    source: &'a str,
    /// The body's tokens.
    tokens: &'t [Token<'a>],
    /// What the template does with values.
    values: &'t mut Values<'a>,
    /// Index of the next unread token.
    position: usize,
    /// Whether a `{% block %}` encloses the tag.
    in_block: bool,
    /// Whether `loop(...)` reaches the body of a loop from here (see [`blocks`]).
    in_loop: bool,
    /// Number of operators rewritten so far.
    rewrites: usize,
    /// Whether a variable named `not` was read as an operand.
    ///
    /// MiniJinja reads `not` there as a name (`x * not(y)`), but a rewritten
    /// operand is re-read inside filter arguments or parentheses, where `not`
    /// is the operator, so such a tag cannot be rewritten faithfully.
    operand_not: bool,
}

impl<'a, 't> Parser<'a, 't> {
    /// A parser at the start of the tag body `source`, lexed into `tokens`.
    fn new(source: &'a str, tokens: &'t [Token<'a>], values: &'t mut Values<'a>) -> Self {
        Self {
            source,
            tokens,
            values,
            position: 0,
            in_block: false,
            in_loop: false,
            rewrites: 0,
            operand_not: false,
        }
    }

    // Token access.

    /// The next unread token.
    fn peek(&self) -> Option<Token<'a>> {
        self.tokens.get(self.position).copied()
    }

    /// The token `offset` places after the next one.
    fn peek_at(&self, offset: usize) -> Option<Token<'a>> {
        self.tokens.get(self.position + offset).copied()
    }

    /// Whether the next token is the symbol `symbol`.
    fn at_symbol(&self, symbol: &str) -> bool {
        self.peek()
            .is_some_and(|token| token.kind == Kind::Symbol && token.text == symbol)
    }

    /// Whether the next token is the name `name`.
    fn at_name(&self, name: &str) -> bool {
        self.peek()
            .is_some_and(|token| token.kind == Kind::Name && token.text == name)
    }

    /// Whether another item of a comma-separated list follows, before which its comma is consumed.
    ///
    /// Otherwise the list's closing symbol `close` is consumed; it may follow
    /// a trailing comma. `first` starts as true and becomes false.
    fn next_item(&mut self, first: &mut bool, close: &str) -> Parse<bool> {
        if self.eat_symbol(close) {
            return Ok(false);
        }
        if std::mem::take(first) {
            return Ok(true);
        }
        self.expect_symbol(",")?;
        Ok(!self.eat_symbol(close))
    }

    /// Whether every token has been read.
    fn at_end(&self) -> bool {
        self.position == self.tokens.len()
    }

    /// Consumes the next token if it is the symbol `symbol`.
    fn eat_symbol(&mut self, symbol: &str) -> bool {
        let found = self.at_symbol(symbol);
        if found {
            self.position += 1;
        }
        found
    }

    /// Consumes the next token if it is the name `name`.
    fn eat_name(&mut self, name: &str) -> bool {
        let found = self.at_name(name);
        if found {
            self.position += 1;
        }
        found
    }

    /// Consumes the symbol `symbol` or reports what was found instead.
    fn expect_symbol(&mut self, symbol: &str) -> Parse<Token<'a>> {
        match self.peek() {
            Some(token) if token.kind == Kind::Symbol && token.text == symbol => {
                self.position += 1;
                Ok(token)
            }
            _ => Err(self.unexpected(&format!("`{symbol}`"))),
        }
    }

    /// Consumes a name token or reports what was found instead.
    fn expect_name(&mut self) -> Parse<Token<'a>> {
        match self.peek() {
            Some(token) if token.kind == Kind::Name => {
                self.position += 1;
                Ok(token)
            }
            _ => Err(self.unexpected("a name")),
        }
    }

    /// Consumes the keyword `keyword` or reports what was found instead.
    fn expect_keyword(&mut self, keyword: &str) -> Parse<()> {
        if self.eat_name(keyword) {
            Ok(())
        } else {
            Err(self.unexpected(&format!("`{keyword}`")))
        }
    }

    /// The refusal of the next token (or of the end of the tag) where `expected` was needed.
    fn unexpected(&self, expected: &str) -> Refusal {
        Refusal::Syntax(match self.peek() {
            Some(token) => format!("expected {expected}, found `{}`", token.text),
            None => format!("expected {expected}, found the end of the tag"),
        })
    }

    /// Byte offset of the next token, or of the end of the body.
    fn offset(&self) -> usize {
        self.peek().map_or(self.source.len(), |token| token.start)
    }

    /// Byte offset just past the last consumed token.
    fn last_end(&self) -> usize {
        self.position
            .checked_sub(1)
            .map_or(0, |index| self.tokens[index].end)
    }

    /// The fragment of a literal, `start..end` of the source.
    fn literal(&self, start: usize, end: usize) -> Fragment<'a> {
        Fragment {
            start,
            end,
            text: self.source[start..end].to_owned(),
            height: 0,
            unary: true,
            origin: Origin::Value(FLAT),
            checked: Some(Check::Operand),
            open_filter: false,
        }
    }

    // Values.

    /// Bound of how deep the value of `fragment` nests, where it is stored or handed on.
    fn bound(&mut self, fragment: &Fragment<'a>) -> Bound {
        match fragment.origin {
            Origin::Name(name) => self.values.variable(name),
            Origin::Namespace(bound) | Origin::Sum(bound) | Origin::Value(bound) => bound,
        }
    }

    /// Bound of how deep the value of `fragment` nests, where it is only looked at.
    fn examined(&mut self, fragment: &Fragment<'a>) -> Bound {
        match fragment.origin {
            Origin::Name(name) => self.values.examined(name),
            Origin::Namespace(bound) | Origin::Sum(bound) | Origin::Value(bound) => bound,
        }
    }

    /// Appends `check` to `fragment` if its value may nest too deeply and has not passed it yet.
    ///
    /// Whoever keeps the value then asks for its [`Self::bound`].
    fn check(&mut self, fragment: &mut Fragment<'a>, check: Check, used: usize) -> Parse<()> {
        let bound = self.examined(fragment);
        if self.values.site(bound) {
            self.append_check(fragment, check, used)
        } else {
            Ok(())
        }
    }

    /// Appends `check` to `fragment` unless its value has passed one as strict.
    fn append_check(
        &mut self,
        fragment: &mut Fragment<'a>,
        check: Check,
        used: usize,
    ) -> Parse<()> {
        if fragment.checked >= Some(check) {
            return Ok(());
        }
        parenthesize(fragment, used)?;
        fragment.text.push_str(check.suffix());
        fragment.height = join(used, (fragment.height, LINK), (0, 0))?;
        fragment.checked = Some(check);
        fragment.open_filter = true;
        self.rewrites += 1;
        Ok(())
    }

    /// Records that a value of at most `value` levels is assigned to `targets`.
    fn assign(&mut self, targets: &[Target<'a>], value: Bound) {
        for target in targets {
            let part = opened(value, target.unpacked);
            if target.attribute {
                self.values.assign_attribute(target.name, part);
            } else {
                self.values.assign(target.name, part);
            }
        }
    }

    /// Checks `value` if need be and records that it is assigned to `targets`.
    fn store(
        &mut self,
        targets: &[Target<'a>],
        value: &mut Fragment<'a>,
        used: usize,
    ) -> Parse<()> {
        if let (
            Origin::Namespace(_),
            &[
                Target {
                    name,
                    attribute: false,
                    unpacked: 0,
                },
            ],
        ) = (value.origin, targets)
        {
            self.values.assign_namespace(name);
            return Ok(());
        }
        self.check(value, Check::Nesting, used)?;
        let bound = self.bound(value);
        self.assign(targets, bound);
        Ok(())
    }

    /// Records that every variable among `targets` holds an assigned value from here on.
    fn assigned(&mut self, targets: &[Target<'a>]) {
        for target in targets.iter().filter(|target| !target.attribute) {
            self.values.assigned(target.name);
        }
    }

    // Tags.

    /// Parses a whole tag of `kind` inside the open statements `blocks`, and updates them.
    ///
    /// Returns the rewritten body, or `None` for a statement without
    /// expressions.
    fn tag(&mut self, kind: TagKind, blocks: &mut OpenBlocks) -> Parse<Option<String>> {
        self.in_block = blocks.contains(Statement::Block);
        self.in_loop = blocks.allows(Jump::Repeat);
        let text = match kind {
            // The renderer checks what it prints.
            TagKind::Expression => Some(self.expression(blocks.used())?.text),
            TagKind::Statement => self.statement(blocks)?,
        };
        if let Some(reason) = self.values.misplaced() {
            return Err(forbidden(reason));
        }
        if text.is_some() && !self.at_end() {
            return Err(self.unexpected("the end of the tag"));
        }
        Ok(text)
    }

    /// Parses a statement tag far enough to rewrite its expressions.
    ///
    /// Returns `None` for statements without expressions and for unknown
    /// keywords, which MiniJinja rejects while parsing.
    fn statement(&mut self, blocks: &mut OpenBlocks) -> Parse<Option<String>> {
        let Some(keyword) = self.peek().filter(|token| token.kind == Kind::Name) else {
            return Err(self.unexpected("a statement keyword"));
        };
        self.position += 1;
        if let Some((statement, _)) = keyword.text.strip_prefix("end").and_then(block_statement) {
            blocks.close(statement);
            self.values.leave();
            return Ok(None);
        }
        // MiniJinja reads a statement's own expressions inside the statement.
        let used = match block_statement(keyword.text) {
            // Only a `set` without a value has a body.
            Some((Statement::Set, _)) | None => enter(blocks.used(), STATEMENT)?,
            Some((statement, weight)) => open(blocks, statement, weight)?,
        };
        let mut splice = Splice::new(self.source, 0);
        match keyword.text {
            "for" => {
                let mut targets = Vec::new();
                self.assignment_target(false, used, &mut targets)?;
                self.expect_keyword("in")?;
                let mut iterable = self.operators(Binding::Or, used)?;
                self.check(&mut iterable, Check::Nesting, used)?;
                splice.child(&iterable);
                let iterable = self.examined(&iterable);
                self.values.open(Statement::For);
                let item = self.values.iterated(iterable);
                self.assign(&targets, item);
                self.assigned(&targets);
                if self.eat_name("if") {
                    splice.child(&self.expression(used)?);
                }
                if self.eat_name("recursive") {
                    blocks.recursive();
                    self.values.repeat();
                }
            }
            "if" => {
                splice.child(&self.operators(Binding::Or, used)?);
                self.values.open(Statement::If);
            }
            "elif" => {
                if !blocks.extend(BRANCH) {
                    return Err(too_deep());
                }
                self.values.alternative();
                splice.child(&self.operators(Binding::Or, blocks.used())?);
            }
            "else" => {
                if !blocks.alternative() {
                    return Err(forbidden(
                        "a `recursive` loop cannot have an `else` part, because MiniJinja leaves a \
                         value of it among the operands around `loop(...)`",
                    ));
                }
                self.values.alternative();
                return Ok(None);
            }
            "break" | "continue" => {
                // Outside of any loop MiniJinja reports the mistake.
                if blocks.contains(Statement::For) && !blocks.allows(Jump::Leave) {
                    return Err(forbidden(
                        "only `if` may stand between `break` or `continue` and its loop, because \
                         MiniJinja does not end any other statement they leave",
                    ));
                }
                return Ok(None);
            }
            "set" => {
                if self.set_statement(&mut splice, used)? {
                    open(blocks, Statement::Set, STATEMENT)?;
                    self.values.open(Statement::Set);
                }
            }
            "with" => {
                self.values.open(Statement::With);
                self.with_statement(&mut splice, used)?;
            }
            "macro" => {
                let name = self.expect_name()?.text;
                self.values.define(name);
                self.values.open(Statement::Macro);
                self.expect_symbol("(")?;
                self.macro_parameters(name, &mut splice, used)?;
            }
            "call" => {
                // The body becomes a macro that the called one knows as `caller`.
                self.values.open(Statement::Call);
                if self.eat_symbol("(") {
                    self.macro_parameters("caller", &mut splice, used)?;
                }
                // The call itself stands outside of it.
                let body = self.values.leave();
                splice.child(&self.expression(used)?);
                self.values.enter(body);
            }
            "filter" => {
                self.filter_chain(&mut splice, used)?;
                self.values.open(Statement::Filter);
            }
            "autoescape" => {
                splice.child(&self.expression(used)?);
                self.values.open(Statement::AutoEscape);
            }
            "block" => {
                self.values.open(Statement::Block);
                return Ok(None);
            }
            "do" => {
                // MiniJinja leaves the value of a `do` among the operands; an `if` takes it,
                // but reads no conditional expression of its own.
                let mut value = self.expression(used)?;
                parenthesize(&mut value, used)?;
                splice.restart("if".to_owned(), keyword.end);
                splice.child(&value);
                splice.insert(value.end, " %}{% endif");
                self.rewrites += 1;
            }
            "extends" | "from" | "import" | "include" => {
                return Err(forbidden("a chat template cannot load other templates"));
            }
            _ => return Ok(None),
        }
        Ok(Some(splice.finish(self.source.len())))
    }

    /// Parses `target = value[, target = value...]` of a `with` statement.
    fn with_statement(&mut self, splice: &mut Splice<'_>, used: usize) -> Parse<()> {
        while !self.at_end() {
            if self.position > 1 {
                self.expect_symbol(",")?;
            }
            let mut targets = Vec::new();
            if self.eat_symbol("(") {
                self.assignment_target(false, enter(used, TARGET)?, &mut targets)?;
                self.expect_symbol(")")?;
            } else {
                targets.push(Target {
                    name: self.expect_name()?.text,
                    attribute: false,
                    unpacked: 0,
                });
            }
            self.expect_symbol("=")?;
            let mut value = self.expression(used)?;
            self.store(&targets, &mut value, used)?;
            self.assigned(&targets);
            splice.child(&value);
        }
        Ok(())
    }

    /// Parses `set target = value[, value...]`, or a `set target [| filters]` that opens a block.
    ///
    /// Returns whether the statement opens a block.
    fn set_statement(&mut self, splice: &mut Splice<'_>, used: usize) -> Parse<bool> {
        let mut targets = Vec::new();
        self.assignment_target(true, used, &mut targets)?;
        if self.at_end() {
            self.assign(&targets, FLAT);
            return Ok(true);
        }
        if self.at_symbol("|") {
            let result = self.filter_chain(splice, used)?;
            if self.values.site(result.bound) && result.checked.is_none() {
                splice.insert(self.last_end(), Check::Nesting.suffix());
                self.rewrites += 1;
                join(used, (result.height, LINK), (0, 0))?;
            }
            self.assign(&targets, result.bound);
            return Ok(true);
        }
        self.expect_symbol("=")?;
        // More than one value makes a tuple around them, one node.
        let used = enter(used, LINK)?;
        let mut value = self.expression(used)?;
        if !self.at_symbol(",") {
            self.store(&targets, &mut value, used)?;
            self.assigned(&targets);
            splice.child(&value);
            return Ok(false);
        }
        let mut items = FLAT;
        loop {
            self.check(&mut value, Check::Nesting, used)?;
            splice.child(&value);
            let item = self.bound(&value);
            items = self.values.either(items, item);
            if !self.eat_symbol(",") || self.at_end() {
                break;
            }
            value = self.expression(used)?;
        }
        self.assign(&targets, wrapped(items, 1));
        self.assigned(&targets);
        Ok(false)
    }

    /// Reads an assignment target: names (dotted for `set`), commas, and parenthesized groups.
    ///
    /// Elements are separated by commas; a trailing comma before `)`, `in`, or
    /// the end of the tag is accepted, as in a one-element tuple `(a,)`. Every
    /// name is added to `targets`; a comma makes the elements around it a
    /// tuple, which is unpacked.
    fn assignment_target(
        &mut self,
        dotted: bool,
        used: usize,
        targets: &mut Vec<Target<'a>>,
    ) -> Parse<()> {
        let first = targets.len();
        let mut tuple = false;
        while !(self.at_symbol(")") || self.at_end() || self.at_name("in")) {
            if self.eat_symbol("(") {
                self.assignment_target(dotted, enter(used, TARGET)?, targets)?;
                self.expect_symbol(")")?;
            } else {
                let mut target = Target {
                    name: self.expect_name()?.text,
                    attribute: false,
                    unpacked: 0,
                };
                let mut inside = used;
                while dotted && self.eat_symbol(".") {
                    inside = enter(inside, LINK)?;
                    target.name = self.expect_name()?.text;
                    target.attribute = true;
                }
                targets.push(target);
            }
            if !self.eat_symbol(",") {
                break;
            }
            tuple = true;
        }
        if tuple {
            for target in &mut targets[first..] {
                target.unpacked += 1;
            }
        }
        Ok(())
    }

    /// Parses the parameters of the macro or call block `owner` after `(`: names with optional defaults.
    ///
    /// The defaults belong to the body, which no `loop(...)` can leave.
    /// Parameter lists, like every comma-separated list below, are flat: MiniJinja
    /// parses, compiles, and drops them iteratively, so their length is not capped.
    fn macro_parameters(
        &mut self,
        owner: &'a str,
        splice: &mut Splice<'_>,
        used: usize,
    ) -> Parse<()> {
        let around = std::mem::take(&mut self.in_loop);
        let mut first = true;
        let mut parameters = Vec::new();
        while self.next_item(&mut first, ")")? {
            let name = self.expect_name()?.text;
            self.values.parameter(owner, parameters.len(), name);
            let target = Target {
                name,
                attribute: false,
                unpacked: 0,
            };
            parameters.push(target);
            if self.eat_symbol("=") {
                let mut default = self.expression(used)?;
                self.store(&[target], &mut default, used)?;
                splice.child(&default);
            }
        }
        // A default is evaluated before the parameters to its left are assigned.
        self.assigned(&parameters);
        self.in_loop = around;
        Ok(())
    }

    /// Parses a `{% filter %}` or block-`set` chain, which applies to text: `name(args) | name(args) ...`.
    fn filter_chain(&mut self, splice: &mut Splice<'_>, used: usize) -> Parse<Chain> {
        let mut value = Chain {
            height: 0,
            bound: FLAT,
            // The text needs no check, and a tag has no place for one before its first filter.
            checked: Some(Check::Operand),
        };
        let mut first = true;
        while !self.at_end() {
            let end = self.last_end();
            if !first || self.at_symbol("|") {
                self.expect_symbol("|")?;
            }
            value = self.filter(value, end, splice, used)?;
            first = false;
        }
        Ok(value)
    }

    /// Parses one filter and applies it to `operand`, whose text ends at `end`.
    fn filter(
        &mut self,
        operand: Chain,
        end: usize,
        splice: &mut Splice<'_>,
        used: usize,
    ) -> Parse<Chain> {
        let name = self.dotted_name()?;
        let descends = filter_descends(name);
        let height = if descends {
            self.check_chain(operand, end, splice, used)?
        } else {
            operand.height
        };
        let check = descends.then_some(Check::Operand);
        let (arguments, weight) = self.optional_arguments(check, splice, used)?;
        Ok(Chain {
            height: join(used, (height, LINK), (weight, 0))?,
            bound: self.values.filter(name, operand.bound, arguments),
            checked: match name {
                sandbox::NESTING_FILTER => Some(Check::Nesting),
                sandbox::OPERAND_FILTER => Some(Check::Operand),
                // Its result nests as its operand does.
                sandbox::SPLAT_FILTER => operand.checked,
                _ => None,
            },
        })
    }

    /// Checks the operand of a filter or test if need be, and returns its height.
    fn check_chain(
        &mut self,
        operand: Chain,
        end: usize,
        splice: &mut Splice<'_>,
        used: usize,
    ) -> Parse<usize> {
        if !self.values.site(operand.bound) || operand.checked == Some(Check::Operand) {
            return Ok(operand.height);
        }
        splice.insert(end, Check::Operand.suffix());
        self.rewrites += 1;
        join(used, (operand.height, LINK), (0, 0))
    }

    // Expressions, loosest first.

    /// Parses a full expression, including the conditional form `a if b else c`.
    fn expression(&mut self, used: usize) -> Parse<Fragment<'a>> {
        let first = self.operators(Binding::Or, used)?;
        if self.at_name("if") {
            self.conditional(first, used)
        } else {
            Ok(first)
        }
    }

    /// Parses `if b else c` after `first`, chained left to right like MiniJinja.
    ///
    /// MiniJinja recurses at every `else`, so each alternative stands one link
    /// deeper than the one before it. This loop enters them in source order and
    /// then joins their heights from the last one outwards.
    fn conditional(&mut self, mut first: Fragment<'a>, used: usize) -> Parse<Fragment<'a>> {
        let mut bound = self.bound(&first);
        let mut splice = Splice::after(self.source, &mut first);
        // The stack in use where the current alternative starts, and its height so far.
        let mut here = used;
        let mut height = first.height;
        // The heights of what stands before each `else`, outermost first.
        let mut before_else = Vec::new();
        while self.eat_name("if") {
            let inside = enter(here, LINK)?;
            let condition = self.operators(Binding::Or, inside)?;
            splice.child(&condition);
            height = join(here, (height, LINK), (condition.height, LINK))?;
            if self.eat_name("else") {
                before_else.push(height);
                here = inside;
                let alternative = self.operators(Binding::Or, here)?;
                splice.child(&alternative);
                height = alternative.height;
                let other = self.bound(&alternative);
                bound = self.values.either(bound, other);
            }
        }
        while let Some(before) = before_else.pop() {
            here -= LINK;
            height = join(here, (before, 0), (height, LINK))?;
        }
        let end = self.last_end();
        Ok(first.extended(end, splice.finish(end), height, false, bound))
    }

    /// Parses operands joined by left-associative operators that bind as tightly as `loosest`.
    ///
    /// `not` is an operator only where a comparison may stand; elsewhere
    /// MiniJinja reads it as a variable.
    fn operators(&mut self, loosest: Binding, used: usize) -> Parse<Fragment<'a>> {
        let mut left = if loosest <= Binding::Comparison && self.at_name("not") {
            self.negation(used)?
        } else {
            self.unary(used)?
        };
        while let Some(operator) = self.operator(loosest)? {
            left = self.binary(left, operator, used)?;
        }
        Ok(left)
    }

    /// Consumes a binary operator that binds at least as tightly as `loosest`, if one is next.
    fn operator(&mut self, loosest: Binding) -> Parse<Option<Operator>> {
        let Some(token) = self.peek() else {
            return Ok(None);
        };
        let (binding, effect, filter) = match (token.kind, token.text) {
            (Kind::Name, "or") => (Binding::Or, Effect::Either, None),
            (Kind::Name, "and") => (Binding::And, Effect::Either, None),
            (Kind::Name, "in" | "not") => (Binding::Comparison, Effect::Contains, None),
            (Kind::Symbol, "==" | "!=" | "<" | "<=" | ">" | ">=") => {
                (Binding::Comparison, Effect::Compare, None)
            }
            (Kind::Symbol, "+") => (Binding::Sum, Effect::Either, Some(sandbox::ADD_FILTER)),
            (Kind::Symbol, "-") => (Binding::Sum, Effect::Number, None),
            (Kind::Symbol, "~") => (Binding::Concat, Effect::Print, Some(sandbox::CONCAT_FILTER)),
            (Kind::Symbol, "*") => (
                Binding::Product,
                Effect::Either,
                Some(sandbox::MULTIPLY_FILTER),
            ),
            (Kind::Symbol, "/" | "//" | "%") => (Binding::Product, Effect::Number, None),
            (Kind::Symbol, "**") => (Binding::Power, Effect::Number, None),
            _ => return Ok(None),
        };
        if binding < loosest {
            return Ok(None);
        }
        self.position += 1;
        let negated = token.kind == Kind::Name && token.text == "not";
        if negated {
            self.expect_keyword("in")?;
        }
        Ok(Some(Operator {
            binding,
            effect,
            filter,
            nodes: if negated { 2 } else { 1 },
        }))
    }

    /// Parses the right operand of `operator` and joins it with `left`.
    ///
    /// A guarded operator becomes a filter call on the left operand, which is
    /// parenthesized unless it binds like one; other operators keep their
    /// source.
    fn binary(
        &mut self,
        mut left: Fragment<'a>,
        operator: Operator,
        used: usize,
    ) -> Parse<Fragment<'a>> {
        let weight = match operator.filter {
            Some(_) => BRACKET,
            None => operator.nodes * LINK,
        };
        let inside = enter(used, weight)?;
        let mut right = self.operators(operator.binding.tighter(), inside)?;
        let bound = self.operation(operator.effect, &mut left, &mut right, used, inside)?;
        let between = &self.source[left.end..right.start];
        let (left_weight, text) = match operator.filter {
            Some(filter) => {
                // The operator and the whitespace around it disappear; their
                // newlines move inside the filter call so later lines keep
                // their numbers.
                let newlines = "\n".repeat(newline_count(between));
                let operand = std::mem::take(&mut left.text);
                self.rewrites += 1;
                if left.unary {
                    let text = format!("{operand}|{filter}({newlines}{})", right.text);
                    (LINK, text)
                } else {
                    let text = format!("({operand})|{filter}({newlines}{})", right.text);
                    (LINK + BRACKET, text)
                }
            }
            None => {
                let mut text = std::mem::take(&mut left.text);
                text.push_str(between);
                text.push_str(&right.text);
                (weight, text)
            }
        };
        let height = join(used, (left.height, left_weight), (right.height, weight))?;
        let whole = left.extended(right.end, text, height, operator.filter.is_some(), bound);
        Ok(match operator.filter {
            Some(_) => Fragment {
                origin: Origin::Sum(bound),
                ..whole
            },
            None => whole,
        })
    }

    /// Checks the operands of an operator with `effect` if need be, and returns its result's bound.
    fn operation(
        &mut self,
        effect: Effect,
        left: &mut Fragment<'a>,
        right: &mut Fragment<'a>,
        used: usize,
        inside: usize,
    ) -> Parse<Bound> {
        match effect {
            Effect::Either => {
                let (first, second) = (self.bound(left), self.bound(right));
                return Ok(self.values.either(first, second));
            }
            Effect::Number => {}
            Effect::Print => {
                self.check(left, Check::Operand, used)?;
                self.check(right, Check::Operand, inside)?;
            }
            Effect::Compare => {
                // A comparison goes no deeper than the shallower side.
                let (first, second) = (self.examined(left), self.examined(right));
                let deep = [self.values.site(first), self.values.site(second)];
                if deep == [true; 2] && left.checked != Some(Check::Operand) {
                    self.append_check(right, Check::Operand, inside)?;
                }
            }
            Effect::Contains => self.check(left, Check::Operand, used)?,
        }
        Ok(FLAT)
    }

    /// Parses one or more `not` and the comparison they apply to.
    fn negation(&mut self, used: usize) -> Parse<Fragment<'a>> {
        let start = self.offset();
        let mut inside = used;
        while self.eat_name("not") {
            inside = enter(inside, LINK)?;
        }
        let operand = self.operators(Binding::Comparison, inside)?;
        let mut splice = Splice::new(self.source, start);
        splice.child(&operand);
        let (end, height) = (operand.end, operand.height + (inside - used));
        let whole = Fragment { start, ..operand };
        Ok(whole.extended(end, splice.finish(end), height, false, FLAT))
    }

    /// Parses unary minus, a primary, postfix syntax, then filters and tests.
    fn unary(&mut self, used: usize) -> Parse<Fragment<'a>> {
        let mut operand = self.unary_postfix(used)?;
        if !(self.at_symbol("|") || self.at_name("is")) {
            return Ok(Fragment {
                open_filter: false,
                ..operand
            });
        }
        let mut value = Chain {
            height: operand.height,
            // A test keeps nothing of its operand, and a filter may return it.
            bound: if self.at_symbol("|") {
                self.bound(&operand)
            } else {
                self.examined(&operand)
            },
            checked: operand.checked,
        };
        let mut splice = Splice::after(self.source, &mut operand);
        loop {
            let end = self.last_end();
            if self.eat_symbol("|") {
                value = self.filter(value, end, &mut splice, used)?;
            } else if self.eat_name("is") {
                value = self.test(value, end, &mut splice, used)?;
            } else {
                break;
            }
        }
        let end = self.last_end();
        Ok(Fragment {
            checked: value.checked,
            ..operand.extended(end, splice.finish(end), value.height, true, value.bound)
        })
    }

    /// Parses one test after its `is` and applies it to `operand`, whose text ends at `end`.
    fn test(
        &mut self,
        operand: Chain,
        end: usize,
        splice: &mut Splice<'_>,
        used: usize,
    ) -> Parse<Chain> {
        // `is not` is a `not` over the test.
        let weight = if self.eat_name("not") { 2 * LINK } else { LINK };
        let name = self.dotted_name()?;
        let descends = test_descends(name);
        let height = if descends {
            self.check_chain(operand, end, splice, used)?
        } else {
            operand.height
        };
        let check = descends.then_some(Check::Operand);
        let argument = self.test_argument(check, splice, used)?;
        Ok(Chain {
            height: join(used, (height, weight), (argument, weight - LINK))?,
            bound: FLAT,
            checked: None,
        })
    }

    /// Parses a test's argument, called or without parentheses, and returns its weight.
    fn test_argument(
        &mut self,
        check: Option<Check>,
        splice: &mut Splice<'_>,
        used: usize,
    ) -> Parse<usize> {
        if self.at_symbol("(") || !self.starts_test_argument() {
            let (_, weight) = self.optional_arguments(check, splice, used)?;
            return Ok(weight);
        }
        let inside = enter(used, LINK)?;
        let mut argument = self.unary_postfix(inside)?;
        if let Some(check) = check {
            self.check(&mut argument, check, inside)?;
        }
        let mut weight = LINK;
        if argument.open_filter {
            // `x is t y|f` would filter the test's result;
            // `x is t (y|f)` passes the one argument instead.
            argument.text = format!("({})", argument.text);
            weight += BRACKET;
        }
        splice.child(&argument);
        join(used, (argument.height, weight), (0, 0))
    }

    /// Whether the next token starts MiniJinja's parenthesis-free test argument.
    fn starts_test_argument(&self) -> bool {
        let Some(token) = self.peek() else {
            return false;
        };
        match token.kind {
            Kind::Name => !matches!(token.text, "and" | "or" | "else" | "is"),
            Kind::String | Kind::Integer | Kind::Float => true,
            Kind::Symbol => matches!(token.text, "+" | "-" | "[" | "{"),
        }
    }

    /// Parses leading minus signs, a primary, and postfix syntax (no filters).
    ///
    /// Slices are rewritten into the bounded slice filter (see
    /// [`Self::subscript`]); a filter cannot take further postfix syntax, so
    /// the text so far is parenthesized before the next `.`, `[`, or `(`.
    fn unary_postfix(&mut self, used: usize) -> Parse<Fragment<'a>> {
        let start = self.offset();
        let mut inside = used;
        while self.eat_symbol("-") {
            inside = enter(inside, LINK)?;
        }
        let mut operand = self.primary(inside)?;
        if operand.start != start {
            let mut splice = Splice::new(self.source, start);
            splice.child(&operand);
            let (end, height) = (operand.end, operand.height + (inside - used));
            let whole = Fragment { start, ..operand };
            operand = whole.extended(end, splice.finish(end), height, true, FLAT);
        }
        while let Some(token) = self
            .peek()
            .filter(|token| token.kind == Kind::Symbol && matches!(token.text, "." | "[" | "("))
        {
            self.postfix(&mut operand, token, used)?;
        }
        Ok(operand)
    }

    /// Parses one attribute, method call, subscript, slice, or call onto `operand`.
    ///
    /// It starts with `token`.
    fn postfix(&mut self, operand: &mut Fragment<'a>, token: Token<'a>, used: usize) -> Parse<()> {
        if operand.open_filter {
            let between = &self.source[operand.end..token.start];
            operand.text = format!("({}{between})", operand.text);
            operand.end = token.start;
            operand.height = join(used, (operand.height, BRACKET), (0, 0))?;
            operand.open_filter = false;
        }
        if operand.origin == Origin::Name("self") && self.in_block {
            return Err(forbidden(
                "`self` inside `{% block %}` could evaluate blocks without a limit on their nesting",
            ));
        }
        let mut splice = Splice::after(self.source, operand);
        let (links, inside, origin) = match token.text {
            "." => self.attribute(&mut splice, operand, used)?,
            "[" => {
                self.position += 1;
                let (inside, bound) = self.subscript(&mut splice, operand, token, used)?;
                (LINK, inside, Origin::Value(bound))
            }
            _ => {
                let (inside, origin) = self.call(&mut splice, operand, used)?;
                (LINK, inside, origin)
            }
        };
        operand.height = join(used, (operand.height, links), (inside, 0))?;
        operand.end = self.last_end();
        operand.text = splice.finish(operand.end);
        operand.origin = origin;
        operand.checked = None;
        Ok(())
    }

    /// Parses `.name`, `.0`, or `.name(args)` after `operand`.
    ///
    /// Returns the weight of the links it adds, the weight inside its
    /// parentheses, and where its value comes from. `self.name()` evaluates a
    /// block, which yields text.
    fn attribute(
        &mut self,
        splice: &mut Splice<'_>,
        operand: &Fragment<'a>,
        used: usize,
    ) -> Parse<(usize, usize, Origin<'a>)> {
        self.position += 1;
        let Some(name) = self
            .peek()
            .filter(|token| matches!(token.kind, Kind::Name | Kind::Integer))
        else {
            return Err(self.unexpected("an attribute or index"));
        };
        self.position += 1;
        if name.kind == Kind::Integer || !self.at_symbol("(") {
            let bound = match operand.origin {
                Origin::Name(variable) => self.values.member(variable, name.text),
                Origin::Namespace(bound) | Origin::Sum(bound) | Origin::Value(bound) => {
                    inner(bound)
                }
            };
            return Ok((LINK, 0, Origin::Value(bound)));
        }
        let check = if name.text == "changed" {
            // `loop.changed(x)` compares its argument with the last one.
            Check::Operand
        } else {
            Check::Nesting
        };
        let (arguments, inside) = self.call_arguments(None, Some(check), splice, used)?;
        if name.text == "cycle" && !arguments.certain {
            return Err(forbidden(
                "`cycle` needs an argument that is not a `*splat`, because MiniJinja panics if it \
                 gets none",
            ));
        }
        let bound = match operand.origin {
            Origin::Name("self") => FLAT,
            Origin::Name(variable) => {
                let receiver = self.values.examined(variable);
                self.values.method(name.text, receiver, arguments)
            }
            Origin::Namespace(receiver) | Origin::Sum(receiver) | Origin::Value(receiver) => {
                self.values.method(name.text, receiver, arguments)
            }
        };
        Ok((2 * LINK, inside, Origin::Value(bound)))
    }

    /// Parses `(args)` after `operand`, a function, macro, or any other value that is called.
    ///
    /// Returns the weight inside the parentheses and where the result comes from.
    fn call(
        &mut self,
        splice: &mut Splice<'_>,
        operand: &Fragment<'a>,
        used: usize,
    ) -> Parse<(usize, Origin<'a>)> {
        let check = Some(Check::Nesting);
        let Origin::Name(name) = operand.origin else {
            let (_, inside) = self.call_arguments(None, check, splice, used)?;
            return Ok((inside, Origin::Value(values::returned())));
        };
        if name == "loop" && !self.in_loop {
            return Err(forbidden(
                "`loop(...)` must stand in the body of a loop and outside of any macro, call \
                 block, or block in it, because MiniJinja would go on at the wrong place",
            ));
        }
        let (arguments, inside) = self.call_arguments(Some(name), check, splice, used)?;
        let bound = self.values.call(name, arguments);
        let origin = if name == "namespace" {
            Origin::Namespace(bound)
        } else {
            Origin::Value(bound)
        };
        Ok((inside, origin))
    }

    /// Parses a subscript or slice of `operand` after its `[` token `open`.
    ///
    /// Returns the weight inside the brackets and the bound of the result.
    ///
    /// A subscript `value[index]` keeps its source. A slice
    /// `value[start:stop:step]` becomes
    /// `value|__bounded_slice(start, stop, step)` on the text built so far,
    /// with `none` for an omitted bound (MiniJinja compiles an omitted bound
    /// as the constant `none`, so this is exact). Slicing a string copies it,
    /// and the engine has no hook for that. Line breaks inside the brackets
    /// move inside the call, and the operand is marked as ending in a filter.
    fn subscript(
        &mut self,
        splice: &mut Splice<'_>,
        operand: &mut Fragment<'a>,
        open: Token<'a>,
        used: usize,
    ) -> Parse<(usize, Bound)> {
        let inside = enter(used, BRACKET)?;
        let mut bounds: [Option<Fragment<'a>>; 3] = [None, None, None];
        if !self.at_symbol(":") {
            bounds[0] = Some(self.expression(inside)?);
        }
        let slice = self.eat_symbol(":");
        if slice {
            if !self.at_symbol("]") && !self.at_symbol(":") {
                bounds[1] = Some(self.expression(inside)?);
            }
            if self.eat_symbol(":") && !self.at_symbol("]") {
                bounds[2] = Some(self.expression(inside)?);
            }
        }
        let close = self.expect_symbol("]")?;
        let deepest = bounds.iter().flatten().map(|bound| bound.height).max();
        let weight = BRACKET + deepest.unwrap_or(0);
        if !slice {
            if let Some(index) = &bounds[0] {
                splice.child(index);
            }
            let item = match operand.origin {
                Origin::Name(variable) => self.values.members(variable),
                Origin::Namespace(bound) | Origin::Sum(bound) | Origin::Value(bound) => {
                    inner(bound)
                }
            };
            return Ok((weight, item));
        }
        let text = splice.take(open.start);
        let mut inner_newlines = 0;
        let arguments = bounds
            .iter()
            .map(|bound| match bound {
                Some(bound) => {
                    inner_newlines += newline_count(&self.source[bound.start..bound.end]);
                    bound.text.as_str()
                }
                None => "none",
            })
            .collect::<Vec<_>>()
            .join(", ");
        let newlines =
            "\n".repeat(newline_count(&self.source[open.start..close.end]) - inner_newlines);
        splice.restart(
            format!("{text}|{}({arguments}{newlines})", sandbox::SLICE_FILTER),
            close.end,
        );
        self.rewrites += 1;
        operand.open_filter = true;
        Ok((weight, self.bound(operand)))
    }

    /// Parses a filter or test name, `name` or `name.name...`, and returns its source.
    fn dotted_name(&mut self) -> Parse<&'a str> {
        let start = self.expect_name()?.start;
        while self.at_symbol(".")
            && self
                .peek_at(1)
                .is_some_and(|token| token.kind == Kind::Name)
        {
            self.position += 2;
        }
        Ok(&self.source[start..self.last_end()])
    }

    /// Parses `(args)` if present (see [`Self::call_arguments`]).
    fn optional_arguments(
        &mut self,
        check: Option<Check>,
        splice: &mut Splice<'_>,
        used: usize,
    ) -> Parse<(Arguments<'a>, usize)> {
        if self.at_symbol("(") {
            self.call_arguments(None, check, splice, used)
        } else {
            Ok((NO_ARGUMENTS, 0))
        }
    }

    /// Parses the `(args)` of a call and splices every argument.
    ///
    /// `function` is the name in `name(...)`. Each argument gets `check` if
    /// need be. Returns what the arguments hold and the weight of the heaviest.
    fn call_arguments(
        &mut self,
        function: Option<&'a str>,
        check: Option<Check>,
        splice: &mut Splice<'_>,
        used: usize,
    ) -> Parse<(Arguments<'a>, usize)> {
        let inside = enter(used, BRACKET)?;
        self.expect_symbol("(")?;
        let mut arguments = NO_ARGUMENTS;
        let start = self.position;
        let mut deepest = 0;
        let mut first = true;
        while self.next_item(&mut first, ")")? {
            let height = self.call_argument(function, check, splice, inside, &mut arguments)?;
            deepest = deepest.max(height);
            if self.position == start + 1 {
                arguments.literal = string_literal(self.tokens[start]);
            }
        }
        Ok((arguments, BRACKET + deepest))
    }

    /// Parses one call argument: positional, `name=value`, `*sequence`, or `**mapping`.
    ///
    /// The source around the value, a name or stars included, is copied as
    /// written. Adds the argument, or for a splat its items, to `arguments`
    /// and returns the value's height.
    fn call_argument(
        &mut self,
        function: Option<&'a str>,
        check: Option<Check>,
        splice: &mut Splice<'_>,
        used: usize,
        arguments: &mut Arguments<'a>,
    ) -> Parse<usize> {
        // `**mapping` and `*sequence` splats: these stars are not products.
        let mapping = self.eat_symbol("**");
        let splat = mapping || self.eat_symbol("*");
        let mut argument = self.expression(used)?;
        let mut label = Label::Positional;
        if let Origin::Name(name) = argument.origin
            && !splat
            && self.eat_symbol("=")
        {
            argument = self.operators(Binding::Or, used)?;
            label = Label::Named(name);
        }
        if let Some(check) = check {
            self.check(&mut argument, check, used)?;
        }
        let mut bound = self.bound(&argument);
        if splat {
            label = if mapping { Label::Entry } else { Label::Item };
            bound = inner(bound);
            self.charge_splat(&mut argument, used)?;
        }
        arguments.sum |= label == Label::Positional && matches!(argument.origin, Origin::Sum(_));
        self.values.pass(function, label, bound, arguments);
        splice.child(&argument);
        Ok(argument.height)
    }

    /// Appends the bounded splat filter to the operand of a splat, unless it ends in one.
    ///
    /// MiniJinja copies the operand into the call's arguments; the filter
    /// charges that copy.
    fn charge_splat(&mut self, argument: &mut Fragment<'a>, used: usize) -> Parse<()> {
        if argument.unary && argument.text.ends_with(SPLAT_SUFFIX) {
            return Ok(());
        }
        parenthesize(argument, used)?;
        argument.text.push_str(SPLAT_SUFFIX);
        argument.height = join(used, (argument.height, LINK), (0, 0))?;
        self.rewrites += 1;
        Ok(())
    }

    /// Parses a primary: a literal, name, string run, group or tuple, list, or map.
    fn primary(&mut self, used: usize) -> Parse<Fragment<'a>> {
        let Some(token) = self.peek() else {
            return Err(self.unexpected("an expression"));
        };
        match (token.kind, token.text) {
            (Kind::Symbol, "(") => return self.group(used),
            (Kind::Symbol, "[") => return self.items("]", false, used),
            (Kind::Symbol, "{") => return self.items("}", true, used),
            (Kind::Symbol, _) => return Err(self.unexpected("an expression")),
            // Adjacent string literals form one constant.
            (Kind::String, _) => {
                while self.peek().is_some_and(|token| token.kind == Kind::String) {
                    self.position += 1;
                }
            }
            (Kind::Name | Kind::Integer | Kind::Float, _) => self.position += 1,
        }
        let literal = self.literal(token.start, self.last_end());
        if token.kind != Kind::Name || CONSTANTS.contains(&token.text) {
            return Ok(literal);
        }
        self.operand_not |= token.text == "not";
        self.values.mention(token.text);
        Ok(Fragment {
            origin: Origin::Name(token.text),
            checked: None,
            ..literal
        })
    }

    /// Parses `()`, `(expr)`, or a tuple `(a, b, ...)`.
    fn group(&mut self, used: usize) -> Parse<Fragment<'a>> {
        let inside = enter(used, BRACKET)?;
        let start = self.offset();
        self.position += 1;
        let mut splice = Splice::new(self.source, start);
        if self.eat_symbol(")") {
            return Ok(self.bracketed(splice, start, 0, wrapped(FLAT, 1)));
        }
        let item = self.expression(inside)?;
        splice.child(&item);
        if !self.at_symbol(",") {
            self.expect_symbol(")")?;
            // Parentheses change nothing about the value.
            return Ok(Fragment {
                origin: item.origin,
                checked: item.checked,
                ..self.bracketed(splice, start, item.height, FLAT)
            });
        }
        let mut deepest = item.height;
        let mut items = self.bound(&item);
        let mut first = false;
        while self.next_item(&mut first, ")")? {
            let item = self.expression(inside)?;
            splice.child(&item);
            deepest = deepest.max(item.height);
            let item = self.bound(&item);
            items = self.values.either(items, item);
        }
        Ok(self.bracketed(splice, start, deepest, wrapped(items, 1)))
    }

    /// Parses list items up to `]`, or map entries `key: value` up to `}`.
    ///
    /// A map compares its keys while it is built.
    fn items(&mut self, close: &str, map: bool, used: usize) -> Parse<Fragment<'a>> {
        let inside = enter(used, BRACKET)?;
        let start = self.offset();
        self.position += 1;
        let mut splice = Splice::new(self.source, start);
        let mut deepest = 0;
        let mut items = FLAT;
        let mut first = true;
        while self.next_item(&mut first, close)? {
            let mut item = self.expression(inside)?;
            if map {
                self.check(&mut item, Check::Operand, inside)?;
                splice.child(&item);
                deepest = deepest.max(item.height);
                let key = self.bound(&item);
                items = self.values.either(items, key);
                self.expect_symbol(":")?;
                item = self.expression(inside)?;
            }
            splice.child(&item);
            deepest = deepest.max(item.height);
            let item = self.bound(&item);
            items = self.values.either(items, item);
        }
        Ok(self.bracketed(splice, start, deepest, wrapped(items, 1)))
    }

    /// The fragment of a bracketed construct from `start` to the last token read.
    fn bracketed(
        &self,
        splice: Splice<'_>,
        start: usize,
        deepest: usize,
        bound: Bound,
    ) -> Fragment<'a> {
        let end = self.last_end();
        Fragment {
            start,
            end,
            text: splice.finish(end),
            height: BRACKET + deepest,
            unary: true,
            origin: Origin::Value(bound),
            checked: None,
            open_filter: false,
        }
    }
}

/// The text of a string literal as MiniJinja reads it, if it holds no escape sequence.
fn string_literal(token: Token<'_>) -> Option<&str> {
    let text =
        Some(token.text).filter(|text| token.kind == Kind::String && !text.contains('\\'))?;
    text.get(1..text.len() - 1)
}

#[cfg(test)]
#[path = "guard_tests.rs"]
mod tests;
