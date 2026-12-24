//! Python regular expressions over module names.
//!
//! PEFT selects modules and exceptions with Python's `re`. This module evaluates the
//! same expressions with the `regex` engine that burn-store already links, so it needs
//! no dependency of its own. The two languages share their common syntax.
//!
//! What only Python has, such as look-around and back-references, does not compile
//! here. What both accept with different meanings is found by [`difference`] and
//! refused as well. A pattern therefore selects the modules that PEFT selects, or it
//! is reported as unreadable.
//!
//! Module names are ASCII and have no line breaks, so the engines cannot disagree
//! about `.`, `$` or Unicode classes.

use burn_store::KeyRemapper;

/// A compiled expression over module names.
#[derive(Clone, Debug)]
pub(super) struct Pattern(
    /// The engine, which holds this expression alone.
    KeyRemapper,
);

impl Pattern {
    /// Compiles `re.fullmatch(python, name)`, PEFT's rule for `target_modules`.
    ///
    /// # Errors
    ///
    /// Returns the reason why the expression cannot be evaluated faithfully.
    pub(super) fn whole(python: &str) -> Result<Self, String> {
        Self::compile(python, &format!("^(?:{python})$"))
    }

    /// Compiles `re.match(rf"(.*\.)?({python})$", name)`, PEFT's rule for the keys of
    /// `rank_pattern` and `alpha_pattern`.
    ///
    /// # Errors
    ///
    /// Returns the reason why the expression cannot be evaluated faithfully.
    pub(super) fn ending(python: &str) -> Result<Self, String> {
        Self::compile(python, &format!(r"^(?:.*\.)?(?:{python})$"))
    }

    /// Compiles `re.match(rf".*\.{list}\.(\d+)\.", name)`, PEFT's way to find the number
    /// of a module's layer behind an entry of `layers_pattern`.
    ///
    /// # Errors
    ///
    /// Returns the reason why the expression cannot be evaluated faithfully.
    pub(super) fn layer(list: &str) -> Result<Self, String> {
        Self::compile(list, &format!(r"^.*\.{list}\.(\d+)\."))
    }

    /// Compiles `wrapped` after checking the `python` expression inside it.
    fn compile(python: &str, wrapped: &str) -> Result<Self, String> {
        if let Some(construct) = difference(python) {
            return Err(format!("{construct} has another meaning in Python"));
        }
        KeyRemapper::new()
            .add_pattern(wrapped, "")
            .map(Self)
            .map_err(|error| error.to_string())
    }

    /// Returns the number in the first group of the match, if there is one.
    pub(super) fn number(&self, name: &str) -> Option<i64> {
        let (regex, _) = self.0.patterns.first()?;
        regex.captures(name)?.get(1)?.as_str().parse().ok()
    }

    /// Returns whether the expression matches a module name.
    pub(super) fn matches(&self, name: &str) -> bool {
        self.0
            .patterns
            .iter()
            .any(|(regex, _)| regex.is_match(name))
    }
}

/// Finds the first construct that is valid in both languages but differs between them.
///
/// * `[a[b]`, `[a&&b]`, `[a--b]` and `[a~~b]` are nested classes and set operations
///   here, plain characters in Python.
/// * `a*+` repeats a repetition here and is possessive in Python.
/// * `\<`, `\>` and `\b{` are word boundaries here, characters or an error in Python.
fn difference(python: &str) -> Option<&'static str> {
    let bytes = python.as_bytes();
    let mut in_class = false;
    let mut at = 0;
    while at < bytes.len() {
        let next = bytes.get(at + 1).copied();
        match bytes[at] {
            b'\\' => {
                match next {
                    Some(b'<' | b'>') => return Some("an escaped angle bracket"),
                    Some(b'b') if bytes.get(at + 2) == Some(&b'{') => {
                        return Some("a word boundary before a brace");
                    }
                    _ => {}
                }
                at += 1;
            }
            b'[' if in_class => return Some("a bracket inside a character class"),
            b'[' => {
                in_class = true;
                // A leading `]`, also after `^`, is a character of the class.
                at += usize::from(next == Some(b'^'));
                at += usize::from(bytes.get(at + 1) == Some(&b']'));
            }
            b']' => in_class = false,
            operator @ (b'&' | b'-' | b'~') if in_class && next == Some(operator) => {
                return Some("a doubled operator inside a character class");
            }
            b'*' | b'+' | b'?' | b'}' if !in_class && next == Some(b'+') => {
                return Some("a possessive repetition");
            }
            _ => {}
        }
        at += 1;
    }
    None
}

#[cfg(test)]
#[path = "pattern_tests.rs"]
mod tests;
