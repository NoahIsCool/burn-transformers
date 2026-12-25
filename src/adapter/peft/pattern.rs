//! Python regular expressions over module names.
//!
//! PEFT selects modules and exceptions with Python's `re`. This module evaluates the
//! same expressions with the `regex` engine that burn-store already links, so it needs
//! no dependency of its own. The two languages share their common syntax.
//!
//! What only Python has, such as look-around and back-references, does not compile
//! here. What both accept with different meanings is found by [`translated`] and
//! refused as well. A pattern therefore selects the modules that PEFT selects, or it
//! is reported as unreadable. Some expressions that Python rejects are accepted; PEFT
//! cannot load an adapter with one.
//!
//! Module names are ASCII and have no line breaks, so the engines cannot disagree
//! about `.`, `$` or Unicode classes.
//!
//! # Cost
//!
//! An adapter file may come from a stranger, and a short expression can be expensive:
//! `\w{180}` compiles to about 10 MiB, the engine's own limit. All expressions of one
//! file therefore share an allowance ([`MAX_WRITTEN_OUT`]), which keeps them below
//! about 250 MiB together. Paths and endings such as `layers.0.self_attn.q_proj`, of
//! which a file may have one per module, are compared without the engine and are free.

use burn_store::KeyRemapper;

/// Largest total length of the expressions of one file, repetitions written out.
///
/// The most expensive one measured, `\w`, takes 55 KiB for its two characters.
const MAX_WRITTEN_OUT: usize = 8192;

/// Compiles the expressions of one file.
#[derive(Debug)]
pub(super) struct Compiler {
    /// Written-out characters that the next expressions may still have.
    allowance: usize,
}

impl Default for Compiler {
    /// Starts with the whole allowance of a file.
    fn default() -> Self {
        Self {
            allowance: MAX_WRITTEN_OUT,
        }
    }
}

impl Compiler {
    /// Compiles `re.fullmatch(python, name)`, PEFT's rule for `target_modules`.
    ///
    /// # Errors
    ///
    /// Returns the reason why the expression cannot be evaluated faithfully.
    pub(super) fn whole(&mut self, python: &str) -> Result<Pattern, String> {
        self.expression(python, |python| format!("^(?:{python})$"))
    }

    /// Compiles `re.match(rf"(.*\.)?({python})$", name)`, PEFT's rule for the keys of
    /// `rank_pattern` and `alpha_pattern`.
    ///
    /// # Errors
    ///
    /// Returns the reason why the expression cannot be evaluated faithfully.
    pub(super) fn ending(&mut self, python: &str) -> Result<Pattern, String> {
        match PlainEnding::read(python) {
            Some(plain) => Ok(Pattern::Plain(plain)),
            None => self.expression(python, |python| format!(r"^(?:.*\.)?(?:{python})$")),
        }
    }

    /// Compiles `re.match(rf".*\.{list}\.(\d+)\.", name)`, PEFT's way to find the number
    /// of a module's layer behind an entry of `layers_pattern`.
    ///
    /// # Errors
    ///
    /// Returns the reason why the expression cannot be evaluated faithfully. A group in
    /// `list` is one: PEFT would read the number from it.
    pub(super) fn layer(&mut self, list: &str) -> Result<Pattern, String> {
        if translated(list).is_ok_and(|engine| engine != list) {
            return Err("PEFT would take its first group for the number of the layer".into());
        }
        // The outer group anchors both sides of an alternation, as `re.match` does.
        self.expression(list, |list| format!(r"^(?:.*\.{list}\.(\d+)\.)"))
    }

    /// Compiles `wrap(python)` with the engine, as far as the allowance reaches.
    fn expression(
        &mut self,
        python: &str,
        wrap: impl Fn(&str) -> String,
    ) -> Result<Pattern, String> {
        let translated = translated(python)
            .map_err(|construct| format!("{construct} has another meaning in Python"))?;
        self.allowance = self
            .allowance
            .checked_sub(written_out(python))
            .ok_or_else(|| {
                format!(
                    "the expressions of one file may have {MAX_WRITTEN_OUT} characters together, repetitions written out"
                )
            })?;
        KeyRemapper::new()
            .add_pattern(wrap(&translated), "")
            .map(Pattern::Expression)
            .map_err(|error| error.to_string())
    }
}

/// A compiled expression over module names.
#[derive(Clone, Debug)]
pub(super) enum Pattern {
    /// A path or the end of one.
    Plain(
        /// The characters to compare.
        PlainEnding,
    ),
    /// Any other expression.
    Expression(
        /// The engine, which holds this expression alone.
        KeyRemapper,
    ),
}

impl Pattern {
    /// Returns the number in the first group of the match, if there is one.
    ///
    /// Only patterns from [`Compiler::layer`] have a group.
    pub(super) fn number(&self, name: &str) -> Option<i64> {
        let Self::Expression(engine) = self else {
            return None;
        };
        let (regex, _) = engine.patterns.first()?;
        regex.captures(name)?.get(1)?.as_str().parse().ok()
    }

    /// Returns whether the expression matches a module name.
    pub(super) fn matches(&self, name: &str) -> bool {
        match self {
            Self::Plain(plain) => plain.matches(name),
            Self::Expression(engine) => engine
                .patterns
                .iter()
                .any(|(regex, _)| regex.is_match(name)),
        }
    }
}

/// The end of a path without any operator but the dot, which stands for one character.
///
/// This is what people write as a key and what [`save_peft`](super::save_peft) writes,
/// with escaped dots and `^` in front.
#[derive(Clone, Debug)]
pub(super) struct PlainEnding {
    /// Whether an initial `^` demands the whole name.
    whole: bool,
    /// The characters in order; `None` for an unescaped dot.
    characters: Vec<Option<char>>,
}

impl PlainEnding {
    /// Reads an expression, or returns `None` if it needs the engine.
    fn read(python: &str) -> Option<Self> {
        let (whole, path) = match python.strip_prefix('^') {
            Some(path) => (true, path),
            None => (false, python),
        };
        let mut characters = Vec::with_capacity(path.len());
        let mut rest = path.chars();
        while let Some(character) = rest.next() {
            characters.push(match character {
                '.' => None,
                // Escaped punctuation stands for itself; angle brackets are refused.
                '\\' => Some(rest.next().filter(|escaped| {
                    escaped.is_ascii_punctuation() && !matches!(escaped, '<' | '>')
                })?),
                '^' | '$' | '*' | '+' | '?' | '{' | '}' | '[' | ']' | '|' | '(' | ')' => {
                    return None;
                }
                character => Some(character),
            });
        }
        Some(Self { whole, characters })
    }

    /// Returns whether `name` ends with the characters, at its start or behind a dot.
    fn matches(&self, name: &str) -> bool {
        let mut before = name.chars();
        let ends = self.characters.iter().rev().all(|expected| {
            before.next_back().is_some_and(|found| match expected {
                Some(expected) => *expected == found,
                None => found != '\n',
            })
        });
        let before = before.as_str();
        ends && (before.is_empty()
            || !self.whole && before.ends_with('.') && !before.contains('\n'))
    }
}

/// Returns the length of an expression with its counted repetitions written out.
///
/// Repetitions side by side are counted as if they were nested, so the result may be
/// larger than necessary, but never smaller.
fn written_out(python: &str) -> usize {
    python
        .split('{')
        .skip(1)
        .filter_map(|rest| rest.split_once('}'))
        .flat_map(|(counts, _)| counts.split(','))
        .filter_map(|count| count.trim().parse::<usize>().ok())
        .fold(python.len(), |length, count| {
            length.saturating_mul(count.max(1))
        })
}

/// Rewrites a Python expression for the engine.
///
/// Groups become `(?:…)`. Nothing reads what they match, since back-references do not
/// compile. The engine's fallback for names that its automaton cannot process would
/// reserve memory for every pair of a group and a state, which came to 378 MiB for
/// 2,000 groups.
///
/// # Errors
///
/// Returns the first construct that both languages accept with different meanings:
///
/// * `[a[b]`, `[a&&b]`, `[a--b]` and `[a~~b]` are nested classes and set operations
///   here, plain characters in Python.
/// * `a*+` repeats a repetition here and is possessive in Python.
/// * `\<`, `\>` and `\b{` are word boundaries here, characters or an error in Python.
/// * `(?<name>a)` is a group here and an error in Python, which writes `(?P<name>a)`.
/// * `(?x)` ignores spaces in character classes here, but not in Python.
/// * `a)|(b` closes a group of the expression around it, which PEFT writes differently.
fn translated(python: &str) -> Result<String, &'static str> {
    let bytes = python.as_bytes();
    let mut engine = String::with_capacity(python.len());
    // Everything before this position has been written.
    let mut written = 0;
    let mut in_class = false;
    let mut open_groups = 0_usize;
    let mut at = 0;
    while at < bytes.len() {
        let next = bytes.get(at + 1).copied();
        match bytes[at] {
            b'\\' => {
                match next {
                    Some(b'<' | b'>') => return Err("an escaped angle bracket"),
                    Some(b'b') if bytes.get(at + 2) == Some(&b'{') => {
                        return Err("a word boundary before a brace");
                    }
                    _ => {}
                }
                at += 1;
            }
            b'[' if in_class => return Err("a bracket inside a character class"),
            b'[' => {
                in_class = true;
                // A leading `]`, also after `^`, is a character of the class.
                at += usize::from(next == Some(b'^'));
                at += usize::from(bytes.get(at + 1) == Some(&b']'));
            }
            b']' => in_class = false,
            operator @ (b'&' | b'-' | b'~') if in_class && next == Some(operator) => {
                return Err("a doubled operator inside a character class");
            }
            b'*' | b'+' | b'?' | b'}' if !in_class && next == Some(b'+') => {
                return Err("a possessive repetition");
            }
            b')' if !in_class => {
                open_groups = open_groups
                    .checked_sub(1)
                    .ok_or("a closing parenthesis alone")?;
            }
            b'(' if !in_class && next != Some(b'?') => {
                open_groups += 1;
                engine.push_str(&python[written..at]);
                engine.push_str("(?:");
                written = at + 1;
            }
            b'(' if !in_class => {
                open_groups += 1;
                let inside = &python[at + 2..];
                let named = inside.strip_prefix("P<");
                if let Some((_, content)) = named.and_then(|named| named.split_once('>')) {
                    engine.push_str(&python[written..at]);
                    engine.push_str("(?:");
                    written = python.len() - content.len();
                    at = written - 1;
                } else if let Some(rest) = inside.strip_prefix('<')
                    && !rest.starts_with(['=', '!'])
                {
                    return Err("a group name without P");
                } else if flags(inside).contains('x') {
                    return Err("the verbose flag x");
                }
            }
            _ => {}
        }
        at += 1;
    }
    engine.push_str(&python[written..]);
    Ok(engine)
}

/// Returns the flags that begin `inside`, the text behind `(?`, if it sets some.
fn flags(inside: &str) -> &str {
    let is_flag = |character: char| character.is_ascii_alphabetic() || character == '-';
    let length = inside.find(|character| !is_flag(character));
    match length.map(|length| inside.split_at(length)) {
        Some((flags, rest)) if rest.starts_with([')', ':']) => flags,
        _ => "",
    }
}

#[cfg(test)]
#[path = "pattern_tests.rs"]
mod tests;
