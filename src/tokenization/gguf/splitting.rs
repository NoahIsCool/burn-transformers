//! How byte-level vocabularies split a text into words.
//!
//! A byte-level tokenizer first splits a text into words and then merges the
//! bytes of every word on its own. A GGUF file contains the merges, but of the
//! splitting only a name (`tokenizer.ggml.pre`), so the rules behind the names
//! have to be known here. Each entry of the table was copied from the
//! `tokenizer.json` of the repository that it names, at the given commit, and
//! not from llama.cpp, whose own patterns differ in a few characters.
//!
//! The names are given by the converter
//! (`conversion/base.py::get_vocab_base_pre`), which compares token IDs of one
//! long test text. Two tokenizers that agree on this text get the same name,
//! although other settings may differ. Where that happens the architecture
//! decides between them.

use tokenizers::{
    PreTokenizerWrapper, SplitDelimiterBehavior,
    pre_tokenizers::{
        byte_level::ByteLevel,
        digits::Digits,
        punctuation::Punctuation,
        sequence::Sequence,
        split::{Split, SplitPattern},
    },
};

/// One step of splitting; each works on the results of the one before.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// Separates the matches of a pattern from the text around them.
    Matches(
        /// Regular expression in the syntax of Oniguruma.
        &'static str,
    ),
    /// Separates every digit.
    Digits,
    /// Separates runs of punctuation.
    Punctuation,
    /// Splits as GPT-2 does, and replaces every byte by a visible character.
    Words,
    /// Only replaces every byte by a visible character.
    Bytes,
}

impl Step {
    /// Builds the step for the `tokenizers` crate.
    fn build(self) -> tokenizers::Result<PreTokenizerWrapper> {
        Ok(match self {
            Self::Matches(pattern) => Split::new(
                SplitPattern::Regex(pattern.to_owned()),
                SplitDelimiterBehavior::Isolated,
                false,
            )?
            .into(),
            Self::Digits => Digits::new(true).into(),
            Self::Punctuation => Punctuation::new(SplitDelimiterBehavior::Contiguous).into(),
            Self::Words => ByteLevel::new(false, true, true).into(),
            Self::Bytes => ByteLevel::new(false, true, false).into(),
        })
    }
}

/// Everything about a byte-level tokenizer that a GGUF file only names.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Splitting {
    /// Names in `tokenizer.ggml.pre`.
    names: &'static [&'static str],
    /// Architectures to which the entry is limited, or none if it is general.
    architectures: &'static [&'static str],
    /// Whether accents are first joined to their letters (Unicode NFC).
    pub(super) composes: bool,
    /// Steps that split the text, one of which replaces the bytes.
    steps: &'static [Step],
    /// Whether a word that is a token stays whole even if no merges lead there.
    pub(super) whole_words: bool,
    /// Whether a text begins with the BOS token if the file does not say.
    pub(super) begins: bool,
}

impl Splitting {
    /// Finds the entry for a name and an architecture.
    ///
    /// The first entry that fits applies, so that the exceptions for certain
    /// architectures come before the general entry.
    pub(super) fn find(name: &str, architecture: Option<&str>) -> Option<&'static Self> {
        TABLE.iter().find(|entry| {
            entry.names.contains(&name)
                && (entry.architectures.is_empty()
                    || architecture.is_some_and(|name| entry.architectures.contains(&name)))
        })
    }

    /// Builds the splitting for the `tokenizers` crate.
    pub(super) fn pre_tokenizer(&self) -> tokenizers::Result<PreTokenizerWrapper> {
        let steps: tokenizers::Result<Vec<_>> =
            self.steps.iter().map(|step| step.build()).collect();
        Ok(Sequence::new(steps?).into())
    }
}

/// English contractions, words with one character in front, up to three
/// digits, other characters with a space in front, and whitespace.
const LLAMA_3: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// Like [`LLAMA_3`] with every digit on its own.
const QWEN_2: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// Like [`QWEN_2`] with accents that follow a letter as part of the word.
const QWEN_3_5: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// Words end before a capital that follows a small letter, and include a
/// contraction; slashes belong to the other characters (GPT-4o).
const GPT_4O: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// Like [`GPT_4O`] without contractions and with every digit on its own.
const TEKKEN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// Like [`QWEN_2`], but line breaks never belong to the other characters.
const SEED_CODER: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1}",
    r"| ?[^\s\p{L}\p{N}\r\n]+|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// Letters of the scripts with capitals, with whitespace in front.
const DEEPSEEK_LETTERS: &str = concat!(
    "\\s?[",
    "A-Za-z\u{b5}\u{c0}-\u{d6}\u{d8}-\u{f6}\u{f8}-\u{1ba}\u{1bc}-\u{1bf}\u{1c4}-\u{293}",
    "\u{295}-\u{2af}\u{370}-\u{373}\u{376}\u{377}\u{37b}-\u{37d}\u{37f}\u{386}",
    "\u{388}-\u{38a}\u{38c}\u{38e}-\u{3a1}\u{3a3}-\u{3f5}\u{3f7}-\u{481}\u{48a}-\u{52f}",
    "\u{531}-\u{556}\u{10a0}-\u{10c5}\u{13a0}-\u{13f5}\u{13f8}-\u{13fd}",
    "\u{1c90}-\u{1cba}\u{1cbd}-\u{1cbf}\u{1d00}-\u{1d2b}\u{1d6b}-\u{1d77}",
    "\u{1d79}-\u{1d9a}\u{1e00}-\u{1f15}\u{1f18}-\u{1f1d}\u{1f20}-\u{1f45}",
    "\u{1f48}-\u{1f4d}\u{1f50}-\u{1f57}\u{1f59}\u{1f5b}\u{1f5d}\u{1f5f}-\u{1f7d}",
    "\u{1f80}-\u{1fb4}\u{1fb6}-\u{1fbc}\u{1fbe}\u{1fc2}-\u{1fc4}\u{1fc6}-\u{1fcc}",
    "\u{1fd0}-\u{1fd3}\u{1fd6}-\u{1fdb}\u{1fe0}-\u{1fec}\u{1ff2}-\u{1ff4}",
    "\u{1ff6}-\u{1ffc}\u{2102}\u{2107}\u{210a}-\u{2113}\u{2115}\u{2119}-\u{211d}",
    "\u{2124}\u{2126}\u{2128}\u{212a}-\u{212d}\u{212f}-\u{2134}\u{2139}",
    "\u{213c}-\u{213f}\u{2145}-\u{2149}\u{214e}\u{2183}\u{2184}\u{2c00}-\u{2c7b}",
    "\u{2c7e}-\u{2ce4}\u{2ceb}-\u{2cee}\u{2cf2}\u{2cf3}\u{a640}-\u{a66d}",
    "\u{a680}-\u{a69b}\u{a722}-\u{a76f}\u{a771}-\u{a787}\u{a78b}-\u{a78e}",
    "\u{ab70}-\u{abbf}\u{fb00}-\u{fb06}\u{fb13}-\u{fb17}\u{ff21}-\u{ff3a}",
    "\u{ff41}-\u{ff5a}\u{10400}-\u{1044f}\u{104b0}-\u{104d3}\u{104d8}-\u{104fb}",
    "\u{10c80}-\u{10cb2}\u{10cc0}-\u{10cf2}\u{118a0}-\u{118df}\u{1e900}-\u{1e943}",
    "]+",
);

/// ASCII and East Asian punctuation, with whitespace in front.
const DEEPSEEK_PUNCTUATION: &str =
    "\\s?[!-/:-~\u{ff01}-\u{ff0f}\u{ff1a}-\u{ff5e}\u{2018}-\u{201f}\u{3000}-\u{3002}]+";

/// Chinese and Korean characters, and those between U+0800 and U+4E00.
const DEEPSEEK_EAST_ASIAN: &str = "[\u{4e00}-\u{9fa5}\u{800}-\u{4e00}\u{ac00}-\u{d7ff}]+";

/// Chinese and Japanese characters.
const DEEPSEEK_3_EAST_ASIAN: &str = "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+";

/// Words with one character in front, punctuation with a space in front, and
/// whitespace.
const DEEPSEEK_3: &str = concat!(
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+"##,
    r"|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+",
    r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// The settings that most tokenizers share, for the entries of the table.
const PLAIN: Splitting = Splitting {
    names: &[],
    architectures: &[],
    composes: false,
    steps: &[],
    whole_words: false,
    begins: false,
};

/// All splittings that are known.
static TABLE: [Splitting; 18] = [
    // HuggingFaceTB/SmolLM-135M 1d461723eec654e65efdc40cf49301c89c0c92f4
    Splitting {
        names: &["smollm"],
        steps: &[Step::Digits, Step::Words],
        ..PLAIN
    },
    // openai-community/gpt2 607a30d783dfa663caf39e06633721c8d4cfcd7e
    Splitting {
        names: &["gpt-2"],
        steps: &[Step::Words],
        ..PLAIN
    },
    // Qwen/Qwen2.5-7B-Instruct a09a35458c702b33eeacc393d103063234e8bc28 and
    // deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562
    Splitting {
        names: &["qwen2", "deepseek-r1-qwen"],
        composes: true,
        steps: &[Step::Matches(QWEN_2), Step::Bytes],
        ..PLAIN
    },
    // Qwen/Qwen3.5-0.8B 2fc06364715b967f1860aea9cf38778875588b17
    Splitting {
        names: &["qwen35"],
        composes: true,
        steps: &[Step::Matches(QWEN_3_5), Step::Bytes],
        ..PLAIN
    },
    // Qwen/Qwen4-35B-A3B c93e56b88723044caa5fb44d752795e41f7a0cc8 (`tokenizer-compat`)
    Splitting {
        names: &["qwen4"],
        steps: &[Step::Matches(QWEN_3_5), Step::Bytes],
        whole_words: true,
        ..PLAIN
    },
    // unsloth/Llama-3.2-1B-Instruct 5a8abab4a5d6f164389b1079fb721cfab8d7126c
    Splitting {
        names: &["llama-bpe", "llama3", "llama-v3"],
        steps: &[Step::Matches(LLAMA_3), Step::Bytes],
        whole_words: true,
        begins: true,
        ..PLAIN
    },
    // HuggingFaceTB/SmolLM3-3B fcdab600285a1a9288ed2b08a38e2499bb9cca79
    Splitting {
        names: &["smaug-bpe"],
        architectures: &["smollm3"],
        steps: &[Step::Matches(LLAMA_3), Step::Bytes],
        whole_words: true,
        ..PLAIN
    },
    // abacusai/Smaug-Llama-3-70B-Instruct 8f558d6211b9d8f1712b80df40c5b65bea0b56ea
    Splitting {
        names: &["smaug-bpe"],
        steps: &[Step::Matches(LLAMA_3), Step::Bytes],
        ..PLAIN
    },
    // zai-org/GLM-4.7-Flash 7dd20894a642a0aa287e9827cb1a1f7f91386b67
    Splitting {
        names: &["glm4"],
        steps: &[Step::Matches(LLAMA_3), Step::Bytes],
        whole_words: true,
        ..PLAIN
    },
    // allenai/OLMo-2-0425-1B-Instruct 48d788eca847d4d7548f375ad03d3c9312f6139e;
    // it drops the text between the matches, but the pattern leaves none
    Splitting {
        names: &["dbrx"],
        steps: &[Step::Matches(LLAMA_3), Step::Bytes],
        ..PLAIN
    },
    // openai/gpt-oss-20b 6cee5e81ee83917806bbde320786a8fb61efebee,
    // meta-models/Muse-Glimmer-30B 1b461a261934254dc8f8a1cdce71687c72498b50, and
    // meta-models/Muse-Glimmer-1.5-30B 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa
    Splitting {
        names: &["gpt-4o", "llama4", "inkling2"],
        steps: &[Step::Matches(GPT_4O), Step::Bytes],
        whole_words: true,
        ..PLAIN
    },
    // unsloth/Nemotron-3-Nano-30B-A3B 2cea3c74d09568ab80edcffec2dc2383f661a610
    Splitting {
        names: &["pixtral", "tekken"],
        architectures: &["nemotron_h", "nemotron_h_moe"],
        steps: &[Step::Matches(TEKKEN), Step::Bytes],
        whole_words: true,
        ..PLAIN
    },
    // mistralai/Mistral-Nemo-Instruct-2407 04d8a90549d23fc6bd7f642064003592df51e9b3
    Splitting {
        names: &["pixtral", "tekken"],
        steps: &[Step::Matches(TEKKEN), Step::Bytes],
        whole_words: true,
        begins: true,
        ..PLAIN
    },
    // deepseek-ai/DeepSeek-V2-Lite 604d5664dddd88a0433dbae533b7fe9472482de0
    Splitting {
        names: &["deepseek-llm"],
        steps: &[
            Step::Matches("[\r\n]"),
            Step::Matches(DEEPSEEK_LETTERS),
            Step::Matches(DEEPSEEK_PUNCTUATION),
            Step::Matches(r"\s+$"),
            Step::Matches(DEEPSEEK_EAST_ASIAN),
            Step::Digits,
            Step::Bytes,
        ],
        ..PLAIN
    },
    // deepseek-ai/deepseek-coder-6.7b-base ce2207a8bfef3ee92bd7dd4cc31c52cfa0046912
    Splitting {
        names: &["deepseek-coder"],
        steps: &[
            Step::Matches("[\r\n]"),
            Step::Matches(r"\s?\p{L}+"),
            Step::Matches(r"\s?\p{P}+"),
            Step::Matches(DEEPSEEK_EAST_ASIAN),
            Step::Digits,
            Step::Bytes,
        ],
        ..PLAIN
    },
    // deepseek-ai/DeepSeek-V3 e815299b0bcbac849fa540c768ef21845365c9eb
    Splitting {
        names: &["deepseek-v3"],
        steps: &[
            Step::Matches(r"\p{N}{1,3}"),
            Step::Matches(DEEPSEEK_3_EAST_ASIAN),
            Step::Matches(DEEPSEEK_3),
            Step::Bytes,
        ],
        ..PLAIN
    },
    // tiiuae/Falcon3-7B-Base bf3d7ed586cb22a921520e2d681a9d3d7642cde8
    Splitting {
        names: &["falcon3"],
        steps: &[Step::Punctuation, Step::Words, Step::Digits],
        ..PLAIN
    },
    // ByteDance-Seed/Seed-Coder-8B-Base 049f843238b40ea67671836204f3d8585a679327
    Splitting {
        names: &["seed-coder"],
        composes: true,
        steps: &[Step::Matches(SEED_CODER), Step::Bytes],
        ..PLAIN
    },
];

#[cfg(test)]
#[path = "splitting_tests.rs"]
mod tests;
