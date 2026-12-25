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
//! `with`, `macro`, `call`, `filter`, `do`, `autoescape`, `include`,
//! `import`, `from`, `extends`, and `block`; tags without expressions (`else`,
//! `endfor`, `break`, ...) are kept verbatim.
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
//! cannot count them.

use std::borrow::Cow;

use minijinja::Environment;

use super::{
    TagKind, sandbox,
    scan::{char_boundary_at_most, next_tag_start},
    statement_parts, try_rewrite_tags,
};

// Each documents itself with `//!`; an outer `///` here would change its link scope.
mod depth; // Stack weight of nested syntax (Verus-verified).
mod lexer; // Byte-level tag-body lexer mirroring MiniJinja (Verus-verified).

use depth::{
    BLOCK, BRACKET, BRANCH, LINK, OpenBlocks, STACK_LIMIT, STATEMENT, Statement, TARGET, TOKEN,
};
use lexer::{Kind, LexError, Span, lex_spans};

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

/// Rewrites every binary `+`, `~`, and `*` in `source` into a bounded filter call.
///
/// Returns the source unchanged (borrowed) when it has none.
///
/// # Errors
///
/// Returns a [`GuardError`] for a tag that uses a guarded operator in syntax
/// the parser cannot read, or whose nesting, counted from the root of the
/// template, exceeds the limit above.
pub(crate) fn guard_operators(source: &str) -> Result<Cow<'_, str>, GuardError> {
    let refused = |offset: usize, tag: &str, reason: String| GuardError {
        offset,
        tag: shorten(tag),
        reason,
    };
    let mut blocks = depth::no_open_blocks();
    let mut scanned = 0;
    let guarded = try_rewrite_tags(source, |kind, offset, tag| {
        scanned = offset + tag.len();
        guard_tag(kind, tag, &mut blocks).map_err(|reason| refused(offset, tag, reason))
    })?;
    // A tag that starts after the last complete one has no end, and MiniJinja
    // reads into it before it notices.
    if let Some((kind, start)) = next_tag_start(source.as_bytes(), scanned) {
        let tag = &source[start..];
        check_unclosed_tag(kind, tag, &mut blocks).map_err(|reason| refused(start, tag, reason))?;
    }
    Ok(guarded)
}

/// Counts the line feeds in `text`, the line breaks MiniJinja counts for error locations.
fn newline_count(text: &str) -> usize {
    text.bytes().filter(|&byte| byte == b'\n').count()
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
/// `blocks` holds the statements open before the tag and is updated by it.
fn guard_tag(kind: TagKind, tag: &str, blocks: &mut OpenBlocks) -> Result<Option<String>, String> {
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
    let mut parser = Parser::new(body, &tokens);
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
fn check_unclosed_tag(kind: TagKind, tag: &str, blocks: &mut OpenBlocks) -> Result<(), String> {
    let used = blocks.used();
    let body = &tag[2..];
    let body = body.strip_prefix(['-', '+']).unwrap_or(body);
    let (tokens, _) = lex_prefix(body);
    if let Err(Refusal::Limit(reason)) = Parser::new(body, &tokens).tag(kind, blocks) {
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
/// kept without having been read.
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
    sources
        .iter()
        .all(|source| environment.template_from_str(source).is_err())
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
    /// The variable's name if the expression is a bare one, in parentheses or not.
    name: Option<&'a str>,
    /// Whether the text ends in a filter added by a slice rewrite, which must
    /// be parenthesized before postfix syntax or as a test argument.
    open_filter: bool,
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
    /// The bounded filter that replaces it, if it is guarded.
    filter: Option<&'static str>,
    /// Syntax-tree nodes MiniJinja builds for it: `not in` is a `not` over an `in`.
    nodes: usize,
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
    /// Nesting past the limit; always refused, to protect the native stack.
    Limit(
        /// Human-readable description naming the exceeded limit.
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
struct Parser<'a> {
    /// The tag body the tokens index into.
    source: &'a str,
    /// The body's tokens.
    tokens: &'a [Token<'a>],
    /// Index of the next unread token.
    position: usize,
    /// Whether a `{% block %}` encloses the tag.
    in_block: bool,
    /// Number of operators rewritten so far.
    rewrites: usize,
    /// Whether a variable named `not` was read as an operand.
    ///
    /// MiniJinja reads `not` there as a name (`x * not(y)`), but a rewritten
    /// operand is re-read inside filter arguments or parentheses, where `not`
    /// is the operator, so such a tag cannot be rewritten faithfully.
    operand_not: bool,
}

impl<'a> Parser<'a> {
    /// A parser at the start of the tag body `source`, lexed into `tokens`.
    fn new(source: &'a str, tokens: &'a [Token<'a>]) -> Self {
        Self {
            source,
            tokens,
            position: 0,
            in_block: false,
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

    /// An unchanged unary-level fragment without nested parts, covering `start..end`.
    fn verbatim(&self, start: usize, end: usize) -> Fragment<'a> {
        Fragment {
            start,
            end,
            text: self.source[start..end].to_owned(),
            height: 0,
            unary: true,
            name: None,
            open_filter: false,
        }
    }

    // Tags.

    /// Parses a whole tag of `kind` inside the open statements `blocks`, and updates them.
    ///
    /// Returns the rewritten body, or `None` for a statement without
    /// expressions.
    fn tag(&mut self, kind: TagKind, blocks: &mut OpenBlocks) -> Parse<Option<String>> {
        self.in_block = blocks.contains(Statement::Block);
        let text = match kind {
            TagKind::Expression => Some(self.expression(blocks.used())?.text),
            TagKind::Statement => self.statement(blocks)?,
        };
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
                self.assignment_target(false, used)?;
                self.expect_keyword("in")?;
                splice.child(&self.operators(Binding::Or, used)?);
                if self.eat_name("if") {
                    splice.child(&self.expression(used)?);
                }
                self.eat_name("recursive");
            }
            "if" => splice.child(&self.operators(Binding::Or, used)?),
            "elif" => {
                if !blocks.extend(BRANCH) {
                    return Err(too_deep());
                }
                splice.child(&self.operators(Binding::Or, blocks.used())?);
            }
            "set" => {
                if self.set_statement(&mut splice, used)? {
                    open(blocks, Statement::Set, STATEMENT)?;
                }
            }
            "with" => self.with_statement(&mut splice, used)?,
            "macro" => {
                self.expect_name()?;
                self.expect_symbol("(")?;
                self.macro_parameters(&mut splice, used)?;
            }
            "call" => {
                if self.eat_symbol("(") {
                    self.macro_parameters(&mut splice, used)?;
                }
                splice.child(&self.expression(used)?);
            }
            "filter" => self.filter_chain(&mut splice, used)?,
            "do" | "autoescape" | "extends" => splice.child(&self.expression(used)?),
            "include" => {
                splice.child(&self.expression(used)?);
                self.context_marker();
                if self.eat_name("ignore") {
                    self.expect_keyword("missing")?;
                    self.context_marker();
                }
            }
            "import" => {
                splice.child(&self.expression(used)?);
                self.expect_keyword("as")?;
                splice.child(&self.expression(used)?);
                self.context_marker();
            }
            "from" => {
                splice.child(&self.expression(used)?);
                self.expect_keyword("import")?;
                self.imported_names()?;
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
            if self.eat_symbol("(") {
                self.assignment_target(false, enter(used, TARGET)?)?;
                self.expect_symbol(")")?;
            } else {
                self.expect_name()?;
            }
            self.expect_symbol("=")?;
            splice.child(&self.expression(used)?);
        }
        Ok(())
    }

    /// Parses `set target = value[, value...]`, or a `set target [| filters]` that opens a block.
    ///
    /// Returns whether the statement opens a block.
    fn set_statement(&mut self, splice: &mut Splice<'_>, used: usize) -> Parse<bool> {
        self.assignment_target(true, used)?;
        if self.at_end() {
            return Ok(true);
        }
        if self.at_symbol("|") {
            self.filter_chain(splice, used)?;
            return Ok(true);
        }
        self.expect_symbol("=")?;
        // More than one value makes a tuple around them, one node.
        let used = enter(used, LINK)?;
        splice.child(&self.expression(used)?);
        while self.eat_symbol(",") && !self.at_end() {
            splice.child(&self.expression(used)?);
        }
        Ok(false)
    }

    /// Skips an assignment target: names (dotted for `set`), commas, and parenthesized groups.
    ///
    /// Elements are separated by commas; a trailing comma before `)`, `in`, or
    /// the end of the tag is accepted, as in a one-element tuple `(a,)`.
    fn assignment_target(&mut self, dotted: bool, used: usize) -> Parse<()> {
        loop {
            if self.at_symbol(")") || self.at_end() || self.at_name("in") {
                return Ok(());
            }
            if self.eat_symbol("(") {
                self.assignment_target(dotted, enter(used, TARGET)?)?;
                self.expect_symbol(")")?;
            } else {
                self.expect_name()?;
                let mut inside = used;
                while dotted && self.eat_symbol(".") {
                    inside = enter(inside, LINK)?;
                    self.expect_name()?;
                }
            }
            if !self.eat_symbol(",") {
                return Ok(());
            }
        }
    }

    /// Parses macro or call-block parameters after `(`: names with optional defaults.
    ///
    /// Parameter lists, like every comma-separated list below, are flat: MiniJinja
    /// parses, compiles, and drops them iteratively, so their length is not capped.
    fn macro_parameters(&mut self, splice: &mut Splice<'_>, used: usize) -> Parse<()> {
        let mut first = true;
        while self.next_item(&mut first, ")")? {
            self.expect_name()?;
            if self.eat_symbol("=") {
                splice.child(&self.expression(used)?);
            }
        }
        Ok(())
    }

    /// Parses a `{% filter %}` or block-`set` chain: `name(args) | name(args) ...`.
    fn filter_chain(&mut self, splice: &mut Splice<'_>, used: usize) -> Parse<()> {
        let mut height = 0;
        let mut first = true;
        while !self.at_end() {
            if !first || self.at_symbol("|") {
                self.expect_symbol("|")?;
            }
            self.dotted_name()?;
            let arguments = self.optional_arguments(splice, used)?;
            height = join(used, (height, LINK), (arguments, 0))?;
            first = false;
        }
        Ok(())
    }

    /// Consumes `with context` or `without context` if present.
    fn context_marker(&mut self) -> bool {
        let marker = self.at_name("with") || self.at_name("without");
        let context = self
            .peek_at(1)
            .is_some_and(|token| token.kind == Kind::Name && token.text == "context");
        if marker && context {
            self.position += 2;
        }
        marker && context
    }

    /// Skips the names of `from template import name [as name], ...`.
    fn imported_names(&mut self) -> Parse<()> {
        while !self.at_end() && !self.context_marker() {
            self.eat_symbol(",");
            self.expect_name()?;
            if self.eat_name("as") {
                self.expect_name()?;
            }
        }
        Ok(())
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
            }
        }
        while let Some(before) = before_else.pop() {
            here -= LINK;
            height = join(here, (before, 0), (height, LINK))?;
        }
        let end = self.last_end();
        Ok(Fragment {
            end,
            text: splice.finish(end),
            height,
            unary: false,
            name: None,
            open_filter: false,
            ..first
        })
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
        let (binding, filter) = match (token.kind, token.text) {
            (Kind::Name, "or") => (Binding::Or, None),
            (Kind::Name, "and") => (Binding::And, None),
            (Kind::Name, "in" | "not") => (Binding::Comparison, None),
            (Kind::Symbol, "==" | "!=" | "<" | "<=" | ">" | ">=") => (Binding::Comparison, None),
            (Kind::Symbol, "+") => (Binding::Sum, Some(sandbox::ADD_FILTER)),
            (Kind::Symbol, "-") => (Binding::Sum, None),
            (Kind::Symbol, "~") => (Binding::Concat, Some(sandbox::CONCAT_FILTER)),
            (Kind::Symbol, "*") => (Binding::Product, Some(sandbox::MULTIPLY_FILTER)),
            (Kind::Symbol, "/" | "//" | "%") => (Binding::Product, None),
            (Kind::Symbol, "**") => (Binding::Power, None),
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
        let right = self.operators(operator.binding.tighter(), enter(used, weight)?)?;
        let between = &self.source[left.end..right.start];
        let left_weight = match operator.filter {
            Some(filter) => {
                // The operator and the whitespace around it disappear; their
                // newlines move inside the filter call so later lines keep
                // their numbers.
                let newlines = "\n".repeat(newline_count(between));
                let operand = left.text;
                left.text = if left.unary {
                    format!("{operand}|{filter}({newlines}{})", right.text)
                } else {
                    format!("({operand})|{filter}({newlines}{})", right.text)
                };
                self.rewrites += 1;
                if left.unary { LINK } else { LINK + BRACKET }
            }
            None => {
                left.text.push_str(between);
                left.text.push_str(&right.text);
                weight
            }
        };
        Ok(Fragment {
            end: right.end,
            height: join(used, (left.height, left_weight), (right.height, weight))?,
            unary: operator.filter.is_some(),
            name: None,
            open_filter: false,
            ..left
        })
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
        Ok(Fragment {
            start,
            text: splice.finish(operand.end),
            height: operand.height + (inside - used),
            unary: false,
            name: None,
            open_filter: false,
            ..operand
        })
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
        let mut splice = Splice::after(self.source, &mut operand);
        let mut height = operand.height;
        loop {
            if self.eat_symbol("|") {
                self.dotted_name()?;
                let arguments = self.optional_arguments(&mut splice, used)?;
                height = join(used, (height, LINK), (arguments, 0))?;
            } else if self.eat_name("is") {
                // `is not` is a `not` over the test.
                let weight = if self.eat_name("not") { 2 * LINK } else { LINK };
                self.dotted_name()?;
                let argument = self.test_argument(&mut splice, used)?;
                height = join(used, (height, weight), (argument, weight - LINK))?;
            } else {
                break;
            }
        }
        let end = self.last_end();
        Ok(Fragment {
            end,
            text: splice.finish(end),
            height,
            unary: true,
            name: None,
            open_filter: false,
            ..operand
        })
    }

    /// Parses a test's argument, called or without parentheses, and returns its weight.
    fn test_argument(&mut self, splice: &mut Splice<'_>, used: usize) -> Parse<usize> {
        if self.at_symbol("(") || !self.starts_test_argument() {
            return self.optional_arguments(splice, used);
        }
        let mut argument = self.unary_postfix(enter(used, LINK)?)?;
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
            operand = Fragment {
                start,
                text: splice.finish(operand.end),
                height: operand.height + (inside - used),
                name: None,
                ..operand
            };
        }
        while let Some(token) = self
            .peek()
            .filter(|token| token.kind == Kind::Symbol && matches!(token.text, "." | "[" | "("))
        {
            self.postfix(&mut operand, token, used)?;
        }
        Ok(operand)
    }

    /// Parses one attribute, subscript, slice, or call, which starts with `token`, onto `operand`.
    fn postfix(&mut self, operand: &mut Fragment<'a>, token: Token<'a>, used: usize) -> Parse<()> {
        if operand.open_filter {
            let between = &self.source[operand.end..token.start];
            operand.text = format!("({}{between})", operand.text);
            operand.end = token.start;
            operand.height = join(used, (operand.height, BRACKET), (0, 0))?;
            operand.open_filter = false;
        }
        if operand.name == Some("self") && self.in_block {
            return Err(Refusal::Limit(
                "`self` inside `{% block %}` could evaluate blocks without a limit on their nesting"
                    .to_owned(),
            ));
        }
        let mut splice = Splice::after(self.source, operand);
        let inside = match token.text {
            "." => {
                self.position += 1;
                match self.peek() {
                    Some(token) if matches!(token.kind, Kind::Name | Kind::Integer) => {
                        self.position += 1;
                    }
                    _ => return Err(self.unexpected("an attribute or index")),
                }
                0
            }
            "[" => {
                self.position += 1;
                self.subscript(&mut splice, operand, token, used)?
            }
            _ => self.call_arguments(&mut splice, used)?,
        };
        operand.height = join(used, (operand.height, LINK), (inside, 0))?;
        operand.end = self.last_end();
        operand.text = splice.finish(operand.end);
        operand.name = None;
        Ok(())
    }

    /// Parses a subscript or slice of `operand` after its `[` token `open`, and returns its weight.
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
    ) -> Parse<usize> {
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
            return Ok(weight);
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
        Ok(weight)
    }

    /// Parses a filter or test name: `name` or `name.name...`.
    fn dotted_name(&mut self) -> Parse<()> {
        self.expect_name()?;
        while self.at_symbol(".")
            && self
                .peek_at(1)
                .is_some_and(|token| token.kind == Kind::Name)
        {
            self.position += 2;
        }
        Ok(())
    }

    /// Parses `(args)` if present (see [`Self::call_arguments`]).
    fn optional_arguments(&mut self, splice: &mut Splice<'_>, used: usize) -> Parse<usize> {
        if self.at_symbol("(") {
            self.call_arguments(splice, used)
        } else {
            Ok(0)
        }
    }

    /// Parses `(args)`, splices every argument, and returns the weight of the heaviest.
    fn call_arguments(&mut self, splice: &mut Splice<'_>, used: usize) -> Parse<usize> {
        let inside = enter(used, BRACKET)?;
        self.expect_symbol("(")?;
        let mut deepest = 0;
        let mut first = true;
        while self.next_item(&mut first, ")")? {
            let argument = self.call_argument(inside)?;
            splice.child(&argument);
            deepest = deepest.max(argument.height);
        }
        Ok(BRACKET + deepest)
    }

    /// Parses one call argument: positional, `name=value`, `*sequence`, or `**mapping`.
    ///
    /// The fragment covers the value only; the source around it, a name or
    /// stars included, is copied as written.
    fn call_argument(&mut self, used: usize) -> Parse<Fragment<'a>> {
        // `**mapping` and `*sequence` splats: these stars are not products.
        let splat = self.eat_symbol("**") || self.eat_symbol("*");
        let mut argument = self.expression(used)?;
        if !splat && argument.name.is_some() && self.eat_symbol("=") {
            return self.operators(Binding::Or, used);
        }
        if splat && !argument.text.ends_with(SPLAT_SUFFIX) {
            // MiniJinja copies a splatted operand into the call's arguments;
            // the bounded splat filter charges that copy.
            let mut weight = LINK;
            if !argument.unary {
                argument.text = format!("({})", argument.text);
                weight += BRACKET;
            }
            argument.text.push_str(SPLAT_SUFFIX);
            argument.height = join(used, (argument.height, weight), (0, 0))?;
            self.rewrites += 1;
        }
        Ok(argument)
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
        let mut fragment = self.verbatim(token.start, self.last_end());
        if token.kind == Kind::Name {
            self.operand_not |= token.text == "not";
            fragment.name = Some(token.text).filter(|name| !CONSTANTS.contains(name));
        }
        Ok(fragment)
    }

    /// Parses `()`, `(expr)`, or a tuple `(a, b, ...)`.
    fn group(&mut self, used: usize) -> Parse<Fragment<'a>> {
        let inside = enter(used, BRACKET)?;
        let start = self.offset();
        self.position += 1;
        let mut splice = Splice::new(self.source, start);
        if self.eat_symbol(")") {
            return Ok(self.bracketed(splice, start, 0, None));
        }
        let item = self.expression(inside)?;
        splice.child(&item);
        if !self.at_symbol(",") {
            self.expect_symbol(")")?;
            return Ok(self.bracketed(splice, start, item.height, item.name));
        }
        let mut deepest = item.height;
        let mut first = false;
        while self.next_item(&mut first, ")")? {
            let item = self.expression(inside)?;
            splice.child(&item);
            deepest = deepest.max(item.height);
        }
        Ok(self.bracketed(splice, start, deepest, None))
    }

    /// Parses list items up to `]`, or map entries `key: value` up to `}`.
    fn items(&mut self, close: &str, map: bool, used: usize) -> Parse<Fragment<'a>> {
        let inside = enter(used, BRACKET)?;
        let start = self.offset();
        self.position += 1;
        let mut splice = Splice::new(self.source, start);
        let mut deepest = 0;
        let mut first = true;
        while self.next_item(&mut first, close)? {
            let item = self.expression(inside)?;
            splice.child(&item);
            deepest = deepest.max(item.height);
            if map {
                self.expect_symbol(":")?;
                let value = self.expression(inside)?;
                splice.child(&value);
                deepest = deepest.max(value.height);
            }
        }
        Ok(self.bracketed(splice, start, deepest, None))
    }

    /// The fragment of a bracketed construct from `start` to the last token read.
    fn bracketed(
        &self,
        splice: Splice<'_>,
        start: usize,
        deepest: usize,
        name: Option<&'a str>,
    ) -> Fragment<'a> {
        let end = self.last_end();
        Fragment {
            start,
            end,
            text: splice.finish(end),
            height: BRACKET + deepest,
            unary: true,
            name,
            open_filter: false,
        }
    }
}

#[cfg(test)]
#[path = "guard_tests.rs"]
mod tests;
