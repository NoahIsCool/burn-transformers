//! The token list of a model and the tokens that have a role.
//!
//! The configuration and the tokenizer both read it, so that they agree on the
//! numbers of the special tokens.
//!
//! A file names one token that ends a text (`eos`) and at most two more that
//! end a turn (`eot`) or a message (`eom`). Models use more than these, so
//! llama.cpp completes the set from the texts of the tokens. The import does
//! the same with the same list: generation stops where llama.cpp stops. Its
//! rules for models that cannot be imported (`flint`, `soprano`, and PLaMo) are
//! left out.

use std::collections::{BTreeMap, BTreeSet};

use super::{GgufArray, GgufError, GgufModel, GgufValue, GgufValueType};
use crate::checkpoint::{CheckpointError, Result};

/// Prefix of the entries that describe the tokenizer.
const PREFIX: &str = "tokenizer.ggml.";

/// Entry of the default chat template; the others append their names to it.
const TEMPLATE: &str = "tokenizer.chat_template";

/// Names the type of an entry that is a text.
const TEXT: &str = "a UTF-8 string";

/// Value of `tokenizer.ggml.model` for vocabularies of `SentencePiece`.
pub(crate) const SENTENCE_PIECE: &str = "llama";

/// Value of `tokenizer.ggml.model` for tokens that are spelled in bytes.
pub(crate) const BYTE_LEVEL: &str = "gpt2";

/// Value of `tokenizer.ggml.model` for the vocabulary of Gemma 4.
pub(crate) const GEMMA_4: &str = "gemma4";

/// Entries `tokenizer.ggml.…` that are read whatever the kind of the vocabulary.
///
/// [`reads`] adds those that only some kinds have. Some of them only decide
/// that the tokenizer cannot be rebuilt. An entry that is missing here is
/// reported to the user as unused, so [`value`] checks that every entry that is
/// looked up is known.
const ENTRIES: [&str; 26] = [
    "add_bos_token",
    "add_eos_token",
    "add_space_prefix",
    "bos_token_id",
    "cls_token_id",
    "dna_auto_tags",
    "eom_token_id",
    ENDING,
    "eot_token_id",
    "fim_pad_token_id",
    "fim_rep_token_id",
    "fim_sep_token_id",
    "mask_token_id",
    "metaspace.prepend_scheme",
    "model",
    "normalizer.lowercase",
    "normalizer.nfc",
    "normalizer.strip_accents",
    "padding_token_id",
    "precompiled_charsmap",
    "remove_extra_whitespaces",
    "seperator_token_id",
    "suppress_tokens",
    "token_type",
    "tokens",
    "unknown_token_id",
];

/// Beginnings of entries that change the characters of a text.
///
/// An unknown one would give a text other tokens, so it cannot be left out.
#[cfg(feature = "tokenizers")]
const CHANGES: [&str; 2] = ["normalizer.", "metaspace."];

/// Texts that end a generation in every vocabulary (`special_eog_ids`).
const ENDS: [&str; 24] = [
    "<|eot_id|>",
    "<|eot|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<｜end▁of▁sentence｜>",
    "[e~[",
    "<|ifm|im_end|>",
];

/// Entry that names the token which ends a text.
const ENDING: &str = "eos_token_id";

/// Entries that name a token which ends a generation, each with the texts that
/// identify the token when the entry is absent.
///
/// The last three separate the parts of a fill-in-the-middle prompt. Of several
/// matching texts the token with the smallest number counts; llama.cpp takes
/// the first one of an unordered map.
const NAMED_ENDS: [(&str, &[&str]); 5] = [
    ("eot_token_id", &[]),
    ("eom_token_id", &[]),
    (
        "fim_pad_token_id",
        &["<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"],
    ),
    (
        "fim_rep_token_id",
        &[
            "<|fim_repo|>",
            "<|repo_name|>",
            "<fim-repo>",
            "<REPO>",
            "<reponame>",
        ],
    ),
    (
        "fim_sep_token_id",
        &["<|file_sep|>", "<|plamo:file_separator|>"],
    ),
];

/// What a token stands for (`tokenizer.ggml.token_type`).
#[cfg(feature = "tokenizers")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TokenKind {
    /// Part of ordinary text.
    Normal,
    /// Replaces text that the vocabulary cannot express.
    Unknown,
    /// Structures the input and never results from ordinary text.
    Control,
    /// Added text that is always kept as one token.
    UserDefined,
    /// A token that the model never learned.
    Unused,
    /// A single byte.
    Byte,
}

/// The token list with access to the other tokenizer entries.
#[derive(Clone, Copy)]
pub(crate) struct Vocabulary<'a> {
    /// Model that contains the entries.
    source: &'a GgufModel,
    /// Kind of tokenizer (`tokenizer.ggml.model`).
    model: &'a str,
    /// Texts of all tokens.
    tokens: &'a GgufArray,
}

impl<'a> Vocabulary<'a> {
    /// Reads the token list, or returns `None` for a model without tokenizer.
    pub(crate) fn read(source: &'a GgufModel) -> Result<Option<Self>> {
        /// Texts of all tokens.
        const TOKENS: &str = "tokens";
        let Some(model) = text(source, "model")? else {
            return Ok(None);
        };
        if matches!(model, "no_vocab" | "none") {
            return Ok(None);
        }
        let tokens = strings(source, TOKENS)?.ok_or_else(|| missing(source, TOKENS))?;
        if u32::try_from(tokens.len()).is_err() {
            return Err(invalid(source, TOKENS, "token numbers must fit in 32 bits"));
        }
        Ok(Some(Self {
            source,
            model,
            tokens,
        }))
    }

    /// Returns the kind of tokenizer.
    pub(crate) const fn model(&self) -> &'a str {
        self.model
    }

    /// Returns the number of tokens.
    pub(crate) fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Iterates over the numbers and the texts of all tokens.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (u32, &'a [u8])> + use<'a> {
        let tokens = self.tokens;
        // `read` checked that all numbers fit.
        (0..tokens.len() as u32)
            .filter_map(move |id| tokens.string(id as usize).map(|text| (id, text)))
    }

    /// Reads the number of a token with a role.
    ///
    /// The number `-1`, stored as `u32::MAX`, means that there is none.
    pub(crate) fn token(&self, key: &str) -> Result<Option<u32>> {
        let Some(value) = value(self.source, key) else {
            return Ok(None);
        };
        let number = match value.as_u64() {
            Some(number) => number,
            None if value.as_i64() == Some(-1) => return Ok(None),
            None => return Err(mismatch(self.source, key, "a token number", value)),
        };
        if number == u64::from(u32::MAX) {
            return Ok(None);
        }
        match u32::try_from(number) {
            Ok(id) if (id as usize) < self.len() => Ok(Some(id)),
            _ => Err(invalid(
                self.source,
                key,
                format!(
                    "there is no token {number}; the vocabulary has {}",
                    self.len()
                ),
            )),
        }
    }

    /// Reads the number of a token that `SentencePiece` files may leave out.
    fn token_or_usual(&self, key: &str, usual: u32) -> Result<Option<u32>> {
        let exists = self.model == SENTENCE_PIECE && (usual as usize) < self.len();
        Ok(self.token(key)?.or(exists.then_some(usual)))
    }

    /// Returns the token that begins a text, if the model has one.
    pub(crate) fn beginning(&self) -> Result<Option<u32>> {
        self.token_or_usual("bos_token_id", 1)
    }

    /// Returns the token that ends a text, if the model has one.
    pub(crate) fn ending(&self) -> Result<Option<u32>> {
        self.token_or_usual(ENDING, 2)
    }

    /// Returns the token that fills up a batch, if the model has one.
    pub(crate) fn padding(&self) -> Result<Option<u32>> {
        self.token("padding_token_id")
    }

    /// Returns all tokens at which a generation ends, in ascending order.
    pub(crate) fn end_of_generation(&self) -> Result<Vec<u32>> {
        /// In vocabularies with this token `</s>` is ordinary text.
        const PARAMETER: &str = "<rfl:parameter name=\"";
        let mut wanted: BTreeSet<&[u8]> = ENDS.iter().map(|text| text.as_bytes()).collect();
        wanted.insert(PARAMETER.as_bytes());
        for (_, texts) in NAMED_ENDS {
            wanted.extend(texts.iter().map(|text| text.as_bytes()));
        }
        // Reversed, so that the smallest of several equal texts remains.
        let known: BTreeMap<&[u8], u32> = self
            .iter()
            .filter(|(_, text)| wanted.contains(text))
            .map(|(id, text)| (text, id))
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let find = |text: &str| known.get(text.as_bytes()).copied();

        let mut ends: BTreeSet<u32> = ENDS.iter().filter_map(|text| find(text)).collect();
        ends.extend(self.ending()?);
        for (key, texts) in NAMED_ENDS {
            let named = self.token(key)?;
            ends.extend(named.or_else(|| texts.iter().filter_map(|text| find(text)).min()));
        }

        let has = |ends: &BTreeSet<u32>, text| find(text).is_some_and(|id| ends.contains(&id));
        // Where the end of a message is not the end of the answer.
        let call = has(&ends, "<|call|>") || has(&ends, "<|calls|>");
        let mut keep_open = Vec::new();
        if call && (has(&ends, "<|return|>") || has(&ends, "<|flush|>")) {
            keep_open.extend(find("<|end|>"));
        }
        if find(PARAMETER).is_some() || has(&ends, "<|tool_response>") {
            keep_open.extend(find("</s>"));
        }
        ends.retain(|id| !keep_open.contains(id));
        Ok(ends.into_iter().collect())
    }

    /// Reports an entry that contradicts the format or another entry.
    pub(crate) fn invalid(&self, key: &str, reason: impl Into<String>) -> CheckpointError {
        invalid(self.source, key, reason)
    }
}

/// What only the tokenizer needs.
#[cfg(feature = "tokenizers")]
impl<'a> Vocabulary<'a> {
    /// Returns the architecture of the model, if the file names one.
    pub(crate) fn architecture(&self) -> Option<&'a str> {
        self.source
            .metadata()
            .get("general.architecture")
            .and_then(GgufValue::as_str)
    }

    /// Returns the token that replaces unknown text, if the model has one.
    pub(crate) fn unknown(&self) -> Result<Option<u32>> {
        self.token_or_usual("unknown_token_id", 0)
    }

    /// Reads what every token stands for.
    pub(crate) fn kinds(&self) -> Result<Vec<TokenKind>> {
        /// Kinds of all tokens.
        const KINDS: &str = "token_type";
        self.numbers(KINDS)?
            .iter()
            .enumerate()
            .map(|(id, kind)| match kind.as_u64() {
                Some(1) => Ok(TokenKind::Normal),
                Some(2) => Ok(TokenKind::Unknown),
                Some(3) => Ok(TokenKind::Control),
                Some(4) => Ok(TokenKind::UserDefined),
                Some(5) => Ok(TokenKind::Unused),
                Some(6) => Ok(TokenKind::Byte),
                _ => Err(self.invalid(KINDS, format!("token {id} is of an unknown type"))),
            })
            .collect()
    }

    /// Reads the scores that order the merges of a `SentencePiece` vocabulary.
    pub(crate) fn scores(&self) -> Result<Vec<f32>> {
        /// Scores of all tokens.
        const SCORES: &str = "scores";
        self.numbers(SCORES)?
            .iter()
            .enumerate()
            .map(|(id, score)| match score {
                GgufValue::F32(score) if score.is_finite() => Ok(score),
                _ => Err(self.invalid(SCORES, format!("token {id} has no finite F32 score"))),
            })
            .collect()
    }

    /// Reads a list with one entry for every token.
    fn numbers(&self, key: &str) -> Result<&'a GgufArray> {
        let numbers = array(self.source, key)?.ok_or_else(|| missing(self.source, key))?;
        if numbers.len() != self.len() {
            let reason = format!("{} entries for {} tokens", numbers.len(), self.len());
            return Err(self.invalid(key, reason));
        }
        Ok(numbers)
    }

    /// Reads the pairs of tokens that are merged, the first of them first.
    pub(crate) fn merges(&self) -> Result<Vec<(String, String)>> {
        /// The pairs, each written with a space between its tokens.
        const MERGES: &str = "merges";
        let merges = strings(self.source, MERGES)?.ok_or_else(|| missing(self.source, MERGES))?;
        (0..merges.len())
            .map(|index| {
                merges
                    .string(index)
                    .and_then(|pair| std::str::from_utf8(pair).ok()?.split_once(' '))
                    .filter(|(left, right)| {
                        !left.is_empty() && !right.is_empty() && !right.contains(' ')
                    })
                    .map(|(left, right)| (left.to_owned(), right.to_owned()))
                    .ok_or_else(|| {
                        self.invalid(MERGES, format!("entry {index} is not a pair of tokens"))
                    })
            })
            .collect()
    }

    /// Reads a setting that is either on or off.
    pub(crate) fn flag(&self, key: &str) -> Result<Option<bool>> {
        value(self.source, key)
            .map(|value| {
                value
                    .as_bool()
                    .ok_or_else(|| mismatch(self.source, key, "a Boolean", value))
            })
            .transpose()
    }

    /// Reads a setting that is a text.
    pub(crate) fn text(&self, key: &str) -> Result<Option<&'a str>> {
        text(self.source, key)
    }

    /// Whether the file has an entry, whatever it holds.
    pub(crate) fn has(&self, key: &str) -> bool {
        value(self.source, key).is_some()
    }

    /// Returns an unknown setting that changes the characters of a text.
    pub(crate) fn unknown_change(&self) -> Option<&'a str> {
        self.source
            .metadata()
            .iter()
            .filter(|(key, _)| !reads(Some(self.model), key))
            .filter_map(|(key, _)| key.strip_prefix(PREFIX))
            .find(|key| CHANGES.iter().any(|prefix| key.starts_with(prefix)))
    }

    /// Reads the names and the texts of all chat templates.
    ///
    /// The file also lists the names (`tokenizer.chat_templates`), which says
    /// nothing that the entries themselves do not.
    pub(crate) fn chat_templates(&self) -> Result<Vec<(&'a str, &'a str)>> {
        let mut templates = Vec::new();
        for (key, value) in self.source.metadata().iter() {
            let Some(name) = template_name(key) else {
                continue;
            };
            let template = value.as_str().ok_or_else(|| {
                self.source.error(GgufError::MetadataType {
                    key: key.to_owned(),
                    expected: TEXT,
                    found: value.value_type(),
                })
            })?;
            templates.push((name, template));
        }
        Ok(templates)
    }

    /// Reports a tokenizer that cannot be reproduced.
    pub(crate) fn unsupported(&self, reason: impl Into<String>) -> CheckpointError {
        self.source.error(GgufError::Tokenizer {
            reason: reason.into(),
        })
    }
}

/// Lists the entries about the tokenizer that nothing reads.
///
/// `vocabulary` is the token list of `source`, if it has one.
pub(super) fn unread(source: &GgufModel, vocabulary: Option<&Vocabulary>) -> Vec<String> {
    let kind = vocabulary.map(Vocabulary::model);
    source
        .metadata()
        .iter()
        .map(|(key, _)| key)
        .filter(|key| key.starts_with("tokenizer.") && !reads(kind, key))
        .map(str::to_owned)
        .collect()
}

/// Whether an entry about the tokenizer is read in a vocabulary of a kind.
///
/// Without a vocabulary only the entry that says so is read.
fn reads(kind: Option<&str>, key: &str) -> bool {
    let Some(kind) = kind else {
        return key.strip_prefix(PREFIX) == Some("model");
    };
    match key.strip_prefix(PREFIX) {
        Some("pre") => kind == BYTE_LEVEL,
        Some("merges") => matches!(kind, BYTE_LEVEL | GEMMA_4),
        Some("scores") => kind == SENTENCE_PIECE,
        Some(key) => ENTRIES.contains(&key),
        None => template_name(key).is_some(),
    }
}

/// Returns the name of the chat template that an entry holds.
fn template_name(key: &str) -> Option<&str> {
    match key.strip_prefix(TEMPLATE)? {
        "" => Some("default"),
        rest => rest.strip_prefix('.'),
    }
}

/// Returns the complete name of a tokenizer entry.
fn full(key: &str) -> String {
    format!("{PREFIX}{key}")
}

/// Looks up a tokenizer entry.
fn value<'a>(source: &'a GgufModel, key: &str) -> Option<&'a GgufValue> {
    debug_assert!(
        ENTRIES.contains(&key) || matches!(key, "pre" | "merges" | "scores"),
        "`{key}` would be reported as unused"
    );
    source.metadata().get(&full(key))
}

/// Reads a tokenizer entry that is a text.
fn text<'a>(source: &'a GgufModel, key: &str) -> Result<Option<&'a str>> {
    value(source, key)
        .map(|value| {
            value
                .as_str()
                .ok_or_else(|| mismatch(source, key, TEXT, value))
        })
        .transpose()
}

/// Reads a tokenizer entry that is an array.
fn array<'a>(source: &'a GgufModel, key: &str) -> Result<Option<&'a GgufArray>> {
    value(source, key)
        .map(|value| {
            value
                .as_array()
                .ok_or_else(|| mismatch(source, key, "an array", value))
        })
        .transpose()
}

/// Reads a tokenizer entry that is an array of texts.
fn strings<'a>(source: &'a GgufModel, key: &str) -> Result<Option<&'a GgufArray>> {
    let Some(found) = array(source, key)? else {
        return Ok(None);
    };
    if found.element_type() != GgufValueType::String {
        let reason = format!("it holds {} instead of strings", found.element_type());
        return Err(invalid(source, key, reason));
    }
    Ok(Some(found))
}

/// Reports an entry that a tokenizer cannot do without.
fn missing(source: &GgufModel, key: &str) -> CheckpointError {
    source.error(GgufError::MissingMetadata { key: full(key) })
}

/// Reports an entry of the wrong type.
fn mismatch(
    source: &GgufModel,
    key: &str,
    expected: &'static str,
    found: &GgufValue,
) -> CheckpointError {
    source.error(GgufError::MetadataType {
        key: full(key),
        expected,
        found: found.value_type(),
    })
}

/// Reports an entry that contradicts the format or another entry.
fn invalid(source: &GgufModel, key: &str, reason: impl Into<String>) -> CheckpointError {
    source.error(GgufError::InvalidMetadata {
        key: full(key),
        reason: reason.into(),
    })
}

#[cfg(test)]
#[path = "vocabulary_tests.rs"]
mod tests;
