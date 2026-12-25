//! The tokenizer of a GGUF model.
//!
//! A GGUF file contains the tokens of its model, what each of them stands for,
//! and the merges or scores that put them together. Of the rest it only has
//! hints. This module completes them to the pipeline that Hugging Face's
//! `tokenizer.json` describes, which is the reference: a text has to get the
//! token IDs that the model was trained with, and llama.cpp's own tokenizer
//! deviates from them in some cases.
//!
//! | `tokenizer.ggml.model` | Tokens are | Text is split | Merges |
//! |---|---|---|---|
//! | `gpt2` | bytes | by a [named rule](splitting) | listed |
//! | `llama` | characters, else bytes | not at all | [derived](pieces) from scores |
//! | `gemma4` | characters, else bytes | not at all | listed |
//!
//! What the entries mean was read from the converters of llama.cpp at the
//! commit that [`crate::checkpoint::gguf`] names (`conversion/base.py` and
//! `gguf-py/gguf/vocab.py`).

use std::{
    borrow::Cow,
    collections::HashSet,
    path::{Path, PathBuf},
};

use serde_json::{Map, Value, json};
use tokenizers::{
    AddedToken, DecoderWrapper, Tokenizer,
    decoders::{
        byte_fallback::ByteFallback, fuse::Fuse, sequence::Sequence as Decoders, strip::Strip,
    },
    models::bpe::{BPE, BpeBuilder, Merges, Vocab},
    normalizers::{NFC, Prepend, Replace, Sequence as Normalizers},
    pre_tokenizers::{
        byte_level::ByteLevel,
        metaspace::{Metaspace, PrependScheme},
    },
    processors::template::TemplateProcessing,
};

use super::{
    LocalTokenizer, PaddingSide, SpecialToken, SpecialTokens, TOKENIZER_FILE, TokenizerMetadata,
    TruncationSide, catalog::named_templates, read_pipeline,
};
use crate::{
    Error, Result,
    checkpoint::gguf::{
        BYTE_LEVEL, GEMMA_4, GgufError, GgufModel, SENTENCE_PIECE, TokenKind, Vocabulary,
    },
};

mod pieces; // The merges of `SentencePiece` vocabularies.
mod splitting; // How byte-level vocabularies split a text into words.

use splitting::Splitting;

/// Setting that joins accents to their letters before anything else.
const COMPOSES: &str = "normalizer.nfc";

/// Setting that says how a space gets in front of a text.
const SCHEME: &str = "metaspace.prepend_scheme";

/// Setting that puts a space in front of a text or not.
const PREFIXED: &str = "add_space_prefix";

/// Table by which T5's kind of tokenizer replaces characters.
const REPLACEMENTS: &str = "precompiled_charsmap";

/// Stands for a space in vocabularies that are spelled in characters.
const SPACE: char = '\u{2581}';

/// Settings that change a text before it is split.
///
/// They belong to kinds of tokenizers that are not supported. In a supported
/// kind they would mean something that this module does not know.
const UNKNOWN_CHANGES: [&str; 4] = [
    "normalizer.lowercase",
    "normalizer.strip_accents",
    "remove_extra_whitespaces",
    "dna_auto_tags",
];

/// Largest total length of the special and other added tokens in bytes.
///
/// The automaton that finds them in a text takes a multiple of it. The
/// thousands of reserved tokens of Gemma 3 have about 80 kB together.
const MAX_ADDED_BYTES: usize = 1 << 22;

/// Opens the tokenizer of a model as [`LocalTokenizer::from_gguf`] describes.
pub(super) fn open(model: &GgufModel) -> Result<LocalTokenizer> {
    let Some(vocabulary) = Vocabulary::read(model)? else {
        let reason = "the file contains no tokenizer".into();
        return Err(model.error(GgufError::Tokenizer { reason }).into());
    };
    let tokens = Tokens::read(&vocabulary)?;
    let root = model.root();
    let (tokenizer, source) = match original(root, &tokens) {
        Ok(Some(original)) => (original, root.join(TOKENIZER_FILE)),
        Ok(None) => {
            let advice = "put the model's original `tokenizer.json` into the folder of the file";
            embedded(model, vocabulary, &tokens, advice.into())?
        }
        Err(reason) => {
            let advice =
                format!("the `{TOKENIZER_FILE}` in its folder cannot replace it: {reason}");
            embedded(model, vocabulary, &tokens, advice)?
        }
    };
    let metadata = metadata(&vocabulary, &tokens, &tokenizer)?;
    Ok(LocalTokenizer {
        tokenizer,
        metadata,
        root: root.to_owned(),
        source,
        model_vocabulary_size: None,
    })
}

/// Reads the original pipeline from `root` if it has the tokens of the file.
///
/// Returns `None` if there is none, and the reason if it cannot be used.
fn original(root: &Path, tokens: &Tokens) -> std::result::Result<Option<Tokenizer>, String> {
    let Some(original) = read_pipeline(root, false).map_err(|error| error.to_string())? else {
        return Ok(None);
    };
    match tokens.difference(&original) {
        None => Ok(Some(original)),
        Some(difference) => Err(difference),
    }
}

/// Rebuilds the pipeline from the entries of the file.
fn embedded(
    model: &GgufModel,
    vocabulary: Vocabulary,
    tokens: &Tokens,
    advice: String,
) -> Result<(Tokenizer, PathBuf)> {
    let builder = Builder {
        vocabulary,
        tokens,
        advice,
    };
    let file = model
        .files()
        .first()
        .map_or("", |file| file.relative_path());
    Ok((builder.build()?, model.root().join(file)))
}

/// Text and meaning of a token, or `None` for a number without token.
type Entry<'a> = Option<(Cow<'a, str>, TokenKind)>;

/// The tokens of a file with the texts that Hugging Face's tokenizer has.
struct Tokens<'a> {
    /// All tokens in the order of their numbers.
    entries: Vec<Entry<'a>>,
}

impl<'a> Tokens<'a> {
    /// Reads all tokens and reverts what the converter changed.
    ///
    /// The converter gives numbers without token the text `[PAD123]`. In added
    /// tokens it replaces the character that stands for a space, which only
    /// concerns the runs of spaces that Gemma's vocabularies list as such; for
    /// tokens in bytes see [`Self::restore_symbols`].
    fn read(vocabulary: &Vocabulary<'a>) -> Result<Self> {
        let spelled = vocabulary.model() != BYTE_LEVEL;
        let entry = |id: u32, text: &'a [u8], kind| -> Result<Entry<'a>> {
            let text = std::str::from_utf8(text).map_err(|_| {
                vocabulary.invalid("tokens", format!("the text of token {id} is not UTF-8"))
            })?;
            Ok(match kind {
                TokenKind::Unused if text == format!("[PAD{id}]") => None,
                TokenKind::UserDefined if spelled && is_run_of_spaces(text) => {
                    Some((String::from(SPACE).repeat(text.len()).into(), kind))
                }
                _ => Some((text.into(), kind)),
            })
        };
        let entries: Result<_> = (vocabulary.iter().zip(vocabulary.kinds()?))
            .map(|((id, text), kind)| entry(id, text, kind))
            .collect();
        let mut tokens = Self { entries: entries? };
        if !spelled {
            tokens.restore_symbols();
        }
        Ok(tokens)
    }

    /// Restores the symbols of single bytes that the converter has decoded.
    ///
    /// The converter encodes and decodes every added token, because the text
    /// that a tokenizer looks for may differ from the one in its list. Falcon 3
    /// lists the symbols of the line break and the tab as added tokens, and
    /// decoding turns them into the characters that they stand for. A
    /// vocabulary needs the symbols of all bytes. If one of them is missing and
    /// its character is an added token, the first such token is the symbol.
    fn restore_symbols(&mut self) {
        let single = |text: &str| {
            let mut characters = text.chars();
            characters.next().filter(|_| characters.next().is_none())
        };
        let mut listed: HashSet<char> = self
            .iter()
            .filter_map(|(_, text, _)| single(text))
            .collect();
        for (text, kind) in self.entries.iter_mut().flatten() {
            let added = matches!(kind, TokenKind::Control | TokenKind::UserDefined);
            if added
                && let &[byte] = text.as_bytes()
                && let Some(symbol) = symbol(byte)
                && listed.insert(symbol)
            {
                *text = String::from(symbol).into();
            }
        }
    }

    /// Iterates over the numbers, texts, and meanings of all tokens.
    fn iter(&self) -> impl Iterator<Item = (u32, &str, TokenKind)> {
        (0u32..).zip(&self.entries).filter_map(|(id, entry)| {
            let (text, kind) = entry.as_ref()?;
            Some((id, &**text, *kind))
        })
    }

    /// Returns the text of a token.
    fn text(&self, id: u32) -> Option<&str> {
        let (text, _) = self.entries.get(id as usize)?.as_ref()?;
        Some(text)
    }

    /// Describes the first token that a tokenizer has under another text.
    fn difference(&self, other: &Tokenizer) -> Option<String> {
        let name = |text: Option<&str>| match text {
            Some(text) => format!("`{text}`"),
            None => "missing".into(),
        };
        let different = (0u32..).zip(&self.entries).find_map(|(id, _)| {
            let (here, there) = (self.text(id), other.id_to_token(id));
            (here != there.as_deref()).then(|| {
                let (here, there) = (name(here), name(there.as_deref()));
                format!("token {id} is {there} there and {here} in the GGUF file")
            })
        });
        different.or_else(|| {
            let last = other.get_vocab(true).into_values().max()?;
            let count = self.entries.len();
            (last as usize >= count)
                .then(|| format!("it has a token {last}, but the GGUF file has {count} tokens"))
        })
    }
}

/// Returns the character that stands for an ASCII byte that cannot be seen.
///
/// Byte-level vocabularies number the bytes without a visible character from
/// `U+0100` on: first the control characters and the space, then `DEL`.
fn symbol(byte: u8) -> Option<char> {
    match byte {
        0..=b' ' => char::from_u32(0x100 + u32::from(byte)),
        0x7f => Some('\u{121}'),
        _ => None,
    }
}

/// Whether a text consists of one or more spaces.
fn is_run_of_spaces(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte == b' ')
}

/// Puts a pipeline together from the entries of a file.
struct Builder<'a> {
    /// All entries about the tokenizer.
    vocabulary: Vocabulary<'a>,
    /// Texts and meanings of the tokens.
    tokens: &'a Tokens<'a>,
    /// What to do about a tokenizer that cannot be rebuilt.
    advice: String,
}

impl Builder<'_> {
    /// Builds the complete pipeline.
    fn build(&self) -> Result<Tokenizer> {
        let unsupported =
            |key: &str| self.refuse(format!("`tokenizer.ggml.{key}` is not supported"));
        for key in UNKNOWN_CHANGES {
            if self.vocabulary.flag(key)? == Some(true) {
                return Err(unsupported(key));
            }
        }
        if let Some(key) = self.vocabulary.unknown_change() {
            return Err(unsupported(key));
        }
        if self.vocabulary.has(REPLACEMENTS) {
            return Err(unsupported(REPLACEMENTS));
        }
        let (mut tokenizer, begins) = match self.vocabulary.model() {
            BYTE_LEVEL => self.byte_level()?,
            SENTENCE_PIECE | GEMMA_4 => (self.character_level()?, true),
            model => {
                return Err(self.refuse(format!(
                    "a vocabulary of the kind `{model}` is not supported"
                )));
            }
        };
        if let Some(frame) = self.frame(begins)? {
            tokenizer.with_post_processor(Some(frame));
        }
        tokenizer.add_tokens(&self.added()?);
        Ok(tokenizer)
    }

    /// Reports a tokenizer that cannot be rebuilt.
    fn refuse(&self, reason: impl std::fmt::Display) -> Error {
        let reason = format!("{reason}; {}", self.advice);
        self.vocabulary.unsupported(reason).into()
    }

    /// Builds a pipeline whose tokens are spelled in bytes.
    ///
    /// Also returns whether a text begins with the BOS token by default.
    fn byte_level(&self) -> Result<(Tokenizer, bool)> {
        let scheme = self.vocabulary.text(SCHEME)?.unwrap_or("never");
        if self.vocabulary.flag(PREFIXED)? == Some(true) || scheme != "never" {
            return Err(self.refuse("a space in front of a text is not supported for byte tokens"));
        }
        let Some(name) = self.vocabulary.text("pre")? else {
            return Err(self.refuse("the file does not name its rules for splitting a text"));
        };
        let splitting = Splitting::find(name, self.vocabulary.architecture()).ok_or_else(|| {
            self.refuse(format!(
                "the rules `{name}` for splitting a text are unknown"
            ))
        })?;
        let composes = self.vocabulary.flag(COMPOSES)?;
        let model = BPE::builder()
            .vocab_and_merges(self.numbers()?, self.vocabulary.merges()?)
            .ignore_merges(splitting.whole_words);
        let mut tokenizer = self.finish(model)?;
        if composes.unwrap_or(splitting.composes) {
            tokenizer.with_normalizer(Some(NFC));
        }
        let steps = splitting
            .pre_tokenizer()
            .map_err(|error| self.refuse(error))?;
        tokenizer.with_pre_tokenizer(Some(steps));
        tokenizer.with_decoder(Some(ByteLevel::new(true, true, true)));
        Ok((tokenizer, splitting.begins))
    }

    /// Builds a pipeline whose tokens are spelled in characters.
    ///
    /// Characters without token fall back to the tokens of their bytes. The
    /// text is not split; its spaces turn into the character [`SPACE`]. Most
    /// vocabularies also expect a space in front of the text. Older tokenizers
    /// put it in front of every part between special tokens; newer ones name a
    /// scheme and do not double a space. Files that were converted before the
    /// scheme was recorded count as older, as they do in llama.cpp.
    fn character_level(&self) -> Result<Tokenizer> {
        if self.vocabulary.flag(COMPOSES)? == Some(true) {
            return Err(self.refuse("normalizing a text is only supported for byte tokens"));
        }
        let scheme = match self.vocabulary.text(SCHEME)? {
            None => None,
            Some("never") => Some(PrependScheme::Never),
            Some("first") => Some(PrependScheme::First),
            Some("always") => Some(PrependScheme::Always),
            Some(other) => {
                let reason = format!("`{other}` is neither `never`, `first`, nor `always`");
                return Err(self.vocabulary.invalid(SCHEME, reason).into());
            }
        };
        let scored = self.vocabulary.model() == SENTENCE_PIECE;
        let prefixed = scheme != Some(PrependScheme::Never)
            && (self.vocabulary.flag(PREFIXED)?).unwrap_or(scored || scheme.is_some());

        let numbers = self.numbers()?;
        let merges = if scored {
            self.derived_merges(&numbers)?
        } else {
            self.vocabulary.merges()?
        };
        let mut model = BPE::builder()
            .vocab_and_merges(numbers, merges)
            .fuse_unk(true)
            .byte_fallback(true);
        if let Some(unknown) = self
            .vocabulary
            .unknown()?
            .and_then(|id| self.tokens.text(id))
        {
            model = model.unk_token(unknown.to_owned());
        }
        let mut tokenizer = self.finish(model)?;

        let marker = String::from(SPACE);
        let replace =
            |from: &str, to: &str| Replace::new(from, to).map_err(|error| self.refuse(error));
        let mark = replace(" ", &marker)?;
        match scheme {
            Some(scheme) if prefixed => {
                tokenizer.with_pre_tokenizer(Some(Metaspace::new(SPACE, scheme, false)));
            }
            None if prefixed => {
                let steps = vec![Prepend::new(marker.clone()).into(), mark.into()];
                tokenizer.with_normalizer(Some(Normalizers::new(steps)));
            }
            _ => {
                tokenizer.with_normalizer(Some(mark));
            }
        }
        let mut decoders: Vec<DecoderWrapper> = vec![
            replace(&marker, " ")?.into(),
            ByteFallback::new().into(),
            Fuse::new().into(),
        ];
        if prefixed {
            decoders.push(Strip::new(' ', 1, 0).into());
        }
        tokenizer.with_decoder(Some(Decoders::new(decoders)));
        Ok(tokenizer)
    }

    /// Derives the merges from the scores of the tokens.
    ///
    /// Added tokens are found in the text before anything is merged, and are
    /// no unions. The runs of spaces are an exception: they are listed with
    /// the character [`SPACE`], which the text does not contain at that time.
    /// Their true score is that of the first merges; the converter replaces it.
    fn derived_merges(&self, numbers: &Vocab) -> Result<Merges> {
        let scores = self.vocabulary.scores()?;
        let unions = (self.tokens.iter()).filter_map(|(id, text, kind)| match kind {
            TokenKind::UserDefined if text.trim_start_matches(SPACE).is_empty() => {
                Some((text, f32::INFINITY))
            }
            TokenKind::Control | TokenKind::UserDefined => None,
            _ => Some((text, scores[id as usize])),
        });
        pieces::merges(unions, |text| numbers.contains_key(text))
            .map_err(|reason| self.refuse(reason))
    }

    /// Creates the pipeline around a finished vocabulary.
    fn finish(&self, model: BpeBuilder) -> Result<Tokenizer> {
        let model = model.build().map_err(|error| {
            let reason = format!("they do not fit the tokens: {error}");
            self.vocabulary.invalid("merges", reason)
        })?;
        Ok(Tokenizer::new(model))
    }

    /// Returns the number of every text.
    fn numbers(&self) -> Result<Vocab> {
        let mut numbers = Vocab::with_capacity(self.tokens.entries.len());
        for (id, text, _) in self.tokens.iter() {
            if let Some(first) = numbers.insert(text.to_owned(), id) {
                let reason = format!("tokens {first} and {id} have the same text `{text}`");
                return Err(self.vocabulary.invalid("tokens", reason).into());
            }
        }
        Ok(numbers)
    }

    /// Lists the tokens that are found in a text before it is split.
    ///
    /// Their text is compared with the input as it is, without normalization.
    fn added(&self) -> Result<Vec<AddedToken>> {
        let mut added = Vec::new();
        let mut bytes = 0;
        for (_, text, kind) in self.tokens.iter() {
            let special = match kind {
                TokenKind::Control | TokenKind::Unknown => true,
                TokenKind::UserDefined => false,
                TokenKind::Normal | TokenKind::Unused | TokenKind::Byte => continue,
            };
            bytes += text.len();
            if bytes > MAX_ADDED_BYTES {
                let reason = format!("its added tokens have more than {MAX_ADDED_BYTES} bytes");
                return Err(self.refuse(reason));
            }
            added.push(AddedToken::from(text, special).normalized(false));
        }
        Ok(added)
    }

    /// Describes the tokens that surround every text, if there are any.
    fn frame(&self, begins: bool) -> Result<Option<TemplateProcessing>> {
        let first = self.edge("add_bos_token", begins, self.vocabulary.beginning()?)?;
        let last = self.edge("add_eos_token", false, self.vocabulary.ending()?)?;
        if first.is_none() && last.is_none() {
            return Ok(None);
        }
        let special = |token: Option<(u32, &str)>, type_id: u32| {
            token.map(|(_, text)| json!({"SpecialToken": {"id": text, "type_id": type_id}}))
        };
        let part = |name: &str, type_id: u32| {
            let text = json!({"Sequence": {"id": name, "type_id": type_id}});
            let parts = [special(first, type_id), Some(text), special(last, type_id)];
            parts.into_iter().flatten().collect::<Vec<Value>>()
        };
        let tokens: Map<String, Value> = (first.into_iter().chain(last))
            .map(|(id, text)| {
                let token = json!({"id": text, "ids": [id], "tokens": [text]});
                (text.to_owned(), token)
            })
            .collect();
        let pair = [part("A", 0), part("B", 1)].concat();
        let frame = json!({
            "single": part("A", 0),
            "pair": pair,
            "special_tokens": tokens,
        });
        serde_json::from_value(frame)
            .map(Some)
            .map_err(|error| self.refuse(error))
    }

    /// Returns the token at one end of every text, if the setting `key` or,
    /// without it, `default` asks for one.
    fn edge(&self, key: &str, default: bool, id: Option<u32>) -> Result<Option<(u32, &str)>> {
        if !self.vocabulary.flag(key)?.unwrap_or(default) {
            return Ok(None);
        }
        match id.and_then(|id| Some((id, self.tokens.text(id)?))) {
            Some(token) => Ok(Some(token)),
            None => Err(self.refuse(format!(
                "`tokenizer.ggml.{key}` applies, but the file does not name the token"
            ))),
        }
    }
}

/// Reads the special tokens and the chat templates.
///
/// A role may have a number without token, for example a padding number that
/// only the model configuration of the original states. The tokenizer has no
/// such token then.
fn metadata(
    vocabulary: &Vocabulary,
    tokens: &Tokens,
    tokenizer: &Tokenizer,
) -> Result<TokenizerMetadata> {
    let special = |id: Option<u32>| {
        let id = id?;
        let content = tokens.text(id)?.to_owned();
        Some(SpecialToken { content, id })
    };
    Ok(TokenizerMetadata {
        tokenizer_class: None,
        model_max_length: None,
        padding_side: PaddingSide::default(),
        truncation_side: TruncationSide::default(),
        vocabulary_size: tokenizer.get_vocab_size(true),
        special_tokens: SpecialTokens {
            bos: special(vocabulary.beginning()?),
            eos: special(vocabulary.ending()?),
            pad: special(vocabulary.padding()?),
            unk: special(vocabulary.unknown()?),
            sep: special(vocabulary.token("seperator_token_id")?),
            cls: special(vocabulary.token("cls_token_id")?),
            mask: special(vocabulary.token("mask_token_id")?),
            additional: Vec::new(),
        },
        chat_templates: named_templates(vocabulary.chat_templates()?)?,
    })
}

#[cfg(test)]
#[path = "gguf_tests.rs"]
mod tests;
