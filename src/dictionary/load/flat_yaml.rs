//! The small part of YAML that circuit-tracer configurations use.
//!
//! These files consist of `key: value` lines, comments, and at most lists of
//! strings:
//!
//! ```yaml
//! model_kind: "transcoder_set"
//! feature_input_hook: mlp.hook_in   # comment
//! k: 128
//! transcoders:
//!   - "hf://…"
//! ```
//!
//! Everything else, such as nesting, block strings, escapes, or anchors, is
//! refused with its line number. A complete YAML parser would be a dependency
//! for six lines of text.

use serde_json::{Map, Value};

/// Parses a document into the values that a YAML parser would give.
///
/// # Errors
///
/// Returns a message that names the first line outside the supported part.
pub(super) fn parse(text: &str) -> Result<Map<String, Value>, String> {
    let mut values = Map::new();
    // Key whose value may be a list in the following lines.
    let mut open: Option<String> = None;
    for (index, line) in text.lines().enumerate() {
        let refuse = |reason: &str| format!("line {}: {reason}", index + 1);
        let content = line.trim_start_matches(' ');
        if content.is_empty() || content.starts_with('#') {
            continue;
        }
        if let Some(item) = content.strip_prefix("- ") {
            let item = scalar(item.trim()).ok_or_else(|| refuse("unsupported list item"))?;
            let list = open
                .as_ref()
                .and_then(|key| values.get_mut(key))
                .ok_or_else(|| refuse("a list item without a key"))?;
            match list {
                Value::Array(items) => items.push(item),
                other => *other = Value::Array(vec![item]),
            }
            continue;
        }
        let entry = (content.len() == line.len())
            .then(|| content.split_once(':'))
            .flatten();
        let (key, value) = entry
            .filter(|(key, value)| is_key(key) && (value.is_empty() || value.starts_with(' ')))
            .ok_or_else(|| refuse("only `key: value` lines and lists of strings are supported"))?;
        let value = scalar(value.trim()).ok_or_else(|| refuse("unsupported value"))?;
        open = value.is_null().then(|| key.to_owned());
        if values.insert(key.to_owned(), value).is_some() {
            return Err(refuse(&format!("duplicate key `{key}`")));
        }
    }
    Ok(values)
}

/// Whether `key` consists of letters, digits, and underscores.
fn is_key(key: &str) -> bool {
    let valid = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_';
    !key.is_empty() && key.bytes().all(valid)
}

/// Value of a trimmed scalar, with an optional comment after it.
fn scalar(text: &str) -> Option<Value> {
    for quote in ['"', '\''] {
        if let Some(rest) = text.strip_prefix(quote) {
            let (value, rest) = rest.split_once(quote)?;
            let rest = rest.trim_start_matches(' ');
            // Escapes: a backslash in double quotes, a doubled single quote.
            let plain = !value.contains('\\') && (rest.is_empty() || rest.starts_with('#'));
            return plain.then(|| Value::from(value));
        }
    }
    let text = text
        .split_once(" #")
        .map_or(text, |(value, _)| value)
        .trim_end();
    let integer = |text: &str| {
        let digits = text.strip_prefix('-').unwrap_or(text);
        let canonical = digits == "0" || !digits.starts_with('0');
        let valid = !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit());
        (canonical && valid)
            .then(|| text.parse::<i64>().ok())
            .flatten()
    };
    match text {
        "" | "null" | "~" => return Some(Value::Null),
        "true" => return Some(Value::from(true)),
        "false" => return Some(Value::from(false)),
        _ => {}
    }
    if let Some(value) = integer(text) {
        return Some(Value::from(value));
    }
    if let Some((whole, fraction)) = text.split_once('.')
        && integer(whole).is_some()
        && !fraction.is_empty()
        && fraction.bytes().all(|byte| byte.is_ascii_digit())
    {
        return text.parse::<f64>().ok().map(Value::from);
    }
    // Words that some YAML versions read as Booleans or numbers must be quoted.
    let ambiguous = ["yes", "no", "on", "off", "true", "false", "null"];
    let plain = text.starts_with(|first: char| first.is_ascii_alphabetic())
        && !text.contains(": ")
        && !text.ends_with(':')
        && !text.chars().any(char::is_control)
        && !ambiguous.contains(&text.to_ascii_lowercase().as_str());
    plain.then(|| Value::from(text))
}

#[cfg(test)]
#[path = "flat_yaml_tests.rs"]
mod tests;
