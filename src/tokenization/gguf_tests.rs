//! Tests of rebuilding the tokenizer of a GGUF model.
//!
//! The expected token IDs of the small vocabularies follow from their merges.
//! Vocabularies in the forms of published models are compared with Hugging
//! Face's tokenizers in `tests/gguf_tokenizers.rs`.

use std::fs;

use super::*;
use crate::{
    EncodeOptions,
    checkpoint::gguf::test_support::{GgufBuilder, TOKENS, with_tokens},
};

/// Number of the first byte token of [`spelled`].
const FIRST_BYTE: u32 = 3;

/// Characters and unions of [`spelled`], beginning with number 259.
const PIECES: [(&str, f32); 9] = [
    ("\u{2581}", -5.0),
    ("a", -6.0),
    ("b", -7.0),
    ("\u{2581}a", -1.0),
    ("ab", -2.0),
    ("\u{2581}ab", -3.0),
    ("ba", -4.0),
    ("x", -8.0),
    ("xx", -9.0),
];

/// The byte-level vocabulary of the shared fixtures in a file of its own.
fn bytes() -> GgufBuilder {
    with_tokens(GgufBuilder::new().string("general.architecture", "llama"))
}

/// A vocabulary that is spelled in characters.
///
/// `<unk>`, `<s>`, and `</s>` are followed by 256 byte tokens, [`PIECES`], the
/// added token `<tool>` (268), and a run of two spaces (269).
fn spelled(model: &str) -> GgufBuilder {
    let mut tokens = vec!["<unk>".to_owned(), "<s>".into(), "</s>".into()];
    let mut kinds = vec![2, 3, 3];
    let mut scores = vec![0.0; 3];
    for byte in 0..256 {
        tokens.push(format!("<0x{byte:02X}>"));
        kinds.push(6);
        scores.push(0.0);
    }
    for (text, score) in PIECES {
        tokens.push(text.into());
        kinds.push(1);
        scores.push(score);
    }
    for text in ["<tool>", "  "] {
        tokens.push(text.into());
        kinds.push(4);
        scores.push(-1000.0);
    }
    GgufBuilder::new()
        .string("general.architecture", "llama")
        .string("tokenizer.ggml.model", model)
        .strings("tokenizer.ggml.tokens", &tokens)
        .i32s("tokenizer.ggml.token_type", &kinds)
        .f32s("tokenizer.ggml.scores", &scores)
        .u32("tokenizer.ggml.unknown_token_id", 0)
        .u32("tokenizer.ggml.bos_token_id", 1)
        .u32("tokenizer.ggml.eos_token_id", 2)
}

/// Rebuilds the tokenizer of a file that is alone in its folder.
fn open(builder: &GgufBuilder) -> Result<LocalTokenizer> {
    let (_folder, model) = builder.open();
    LocalTokenizer::from_gguf(&model)
}

/// Returns why a tokenizer cannot be rebuilt.
fn refusal(builder: &GgufBuilder) -> String {
    match open(builder) {
        Ok(_) => panic!("the tokenizer must be refused"),
        Err(error) => error.to_string(),
    }
}

/// Encodes a text with the tokens around it.
fn ids(tokenizer: &LocalTokenizer, text: &str) -> Vec<u32> {
    let encoded = tokenizer.encode(text, &EncodeOptions::default()).unwrap();
    encoded.token_ids()[0].clone()
}

/// Bytes are merged within words, and added tokens are found first.
#[test]
fn byte_tokens_are_merged_in_order() {
    let tokenizer = open(&bytes()).unwrap();
    assert_eq!(ids(&tokenizer, "abc ab a"), [8, 10, 9]);
    assert_eq!(ids(&tokenizer, "ab<tool> c</s>"), [7, 15, 6, 5, 2]);
    // The vocabulary has no token for `x`. It is skipped before its neighbors
    // are merged, as in Hugging Face's tokenizers.
    assert_eq!(ids(&tokenizer, "axb"), [7]);
    let decoded = tokenizer.decode(&[8, 10, 15, 2], false).unwrap();
    assert_eq!(decoded, "abc ab<tool></s>");
    // `<tool>` is added but not special.
    assert_eq!(
        tokenizer.decode(&[8, 10, 15, 2], true).unwrap(),
        "abc ab<tool>"
    );

    let metadata = tokenizer.metadata();
    assert_eq!(metadata.vocabulary_size, TOKENS.len());
    let special = &metadata.special_tokens;
    let named: Vec<_> = special
        .named()
        .map(|(name, token)| (name, token.id))
        .collect();
    assert_eq!(
        named,
        [("bos_token", 1), ("eos_token", 2), ("pad_token", 0)]
    );
    assert!(metadata.chat_templates.is_empty());
}

/// The flags decide what surrounds a text; without them the rules do.
#[test]
fn edges_follow_the_flags_and_the_rules() {
    let first = "tokenizer.ggml.add_bos_token";
    let last = "tokenizer.ggml.add_eos_token";
    let named = |rules: &str| {
        bytes()
            .without("tokenizer.ggml.pre")
            .string("tokenizer.ggml.pre", rules)
    };
    let encoded = |builder: &GgufBuilder| ids(&open(builder).unwrap(), "a");
    assert_eq!(encoded(&named("smollm")), [3]);
    assert_eq!(encoded(&named("smollm").bool(first, true)), [1, 3]);
    assert_eq!(encoded(&named("smollm").bool(last, true)), [3, 2]);
    assert_eq!(encoded(&named("llama-bpe")), [1, 3]);
    assert_eq!(encoded(&named("llama-bpe").bool(first, false)), [3]);
    let both = named("llama-bpe").bool(last, true);
    assert_eq!(encoded(&both), [1, 3, 2]);

    let tokenizer = open(&both).unwrap();
    let plain = EncodeOptions {
        add_special_tokens: false,
        ..EncodeOptions::default()
    };
    let without = tokenizer.encode("a", &plain).unwrap();
    assert_eq!(without.token_ids()[0], [3]);
    assert_eq!(tokenizer.num_special_tokens_to_add(), 2);

    let nameless = named("llama-bpe").without("tokenizer.ggml.bos_token_id");
    let reason = refusal(&nameless);
    assert!(
        reason.contains("`tokenizer.ggml.add_bos_token` applies, but the file does not name"),
        "{reason}"
    );
    assert_eq!(encoded(&nameless.bool(first, false)), [3]);
}

/// Accents are composed where the original does it, or where the file says so.
#[test]
fn composition_follows_the_file() {
    let build = |rules: &str| {
        let mut tokens: Vec<&str> = TOKENS.to_vec();
        // The two bytes of the letter `é` as visible characters.
        tokens.extend(["\u{c3}", "\u{a9}"]);
        let mut kinds = [1; 18];
        kinds[..3].fill(3);
        bytes()
            .without("tokenizer.ggml.pre")
            .without("tokenizer.ggml.tokens")
            .without("tokenizer.ggml.token_type")
            .string("tokenizer.ggml.pre", rules)
            .strings("tokenizer.ggml.tokens", &tokens)
            .i32s("tokenizer.ggml.token_type", &kinds)
    };
    let encoded = |builder: &GgufBuilder| ids(&open(builder).unwrap(), "e\u{301}");
    let flag = "tokenizer.ggml.normalizer.nfc";
    assert_eq!(encoded(&build("qwen2")), [16, 17]);
    assert_eq!(encoded(&build("qwen2").bool(flag, false)), [12]);
    assert_eq!(encoded(&build("smollm")), [12]);
    assert_eq!(encoded(&build("smollm").bool(flag, true)), [16, 17]);
}

/// Characters are merged by their scores, and unknown ones become bytes.
#[test]
fn scored_pieces_are_merged() {
    let tokenizer = open(&spelled("llama")).unwrap();
    // A space comes in front of the text and of every part after an added token.
    assert_eq!(ids(&tokenizer, "ab"), [1, 264]);
    assert_eq!(ids(&tokenizer, "a ba"), [1, 262, 259, 265]);
    assert_eq!(ids(&tokenizer, "ab<tool>ab"), [1, 264, 268, 264]);
    assert_eq!(ids(&tokenizer, "xxx"), [1, 259, 267, 266]);
    let accent = FIRST_BYTE + 0xc3;
    assert_eq!(ids(&tokenizer, "é"), [1, 259, accent, FIRST_BYTE + 0xa9]);
    // Runs of spaces are joined before anything else.
    assert_eq!(ids(&tokenizer, " ab"), [1, 269, 263]);
    let back = |text| tokenizer.decode(&ids(&tokenizer, text), true).unwrap();
    for text in ["ab a", "é\n", "  xb<tool>", ""] {
        assert_eq!(back(text), text);
    }
    // Decoding only removes the space in front of the whole text.
    assert_eq!(back("ab<tool>ab"), "ab<tool> ab");
    let special = &tokenizer.metadata().special_tokens;
    assert_eq!(special.unk.as_ref().unwrap().content, "<unk>");
}

/// Without tokens for bytes, a run of unknown characters is one token.
#[test]
fn unknown_characters_are_joined() {
    let builder = GgufBuilder::new()
        .string("general.architecture", "llama")
        .string("tokenizer.ggml.model", "llama")
        .strings("tokenizer.ggml.tokens", &["<unk>", "\u{2581}", "a"])
        .i32s("tokenizer.ggml.token_type", &[2, 1, 1])
        .f32s("tokenizer.ggml.scores", &[0.0, -1.0, -2.0])
        .bool("tokenizer.ggml.add_bos_token", false);
    let tokenizer = open(&builder).unwrap();
    assert_eq!(ids(&tokenizer, "éüa ü"), [1, 0, 2, 1, 0]);
}

/// The schemes for the first space.
#[test]
fn the_first_space_follows_the_scheme() {
    let scheme = |name: &str| {
        spelled("llama")
            .string("tokenizer.ggml.metaspace.prepend_scheme", name)
            .bool("tokenizer.ggml.add_bos_token", false)
    };
    let encoded = |builder: &GgufBuilder, text: &str| ids(&open(builder).unwrap(), text);
    let text = "ab<tool>ab";
    assert_eq!(encoded(&scheme("always"), text), [264, 268, 264]);
    assert_eq!(encoded(&scheme("first"), text), [264, 268, 263]);
    assert_eq!(encoded(&scheme("never"), text), [263, 268, 263]);
    // A scheme does not double a space that the text already has.
    assert_eq!(encoded(&scheme("first"), " ab"), [264]);

    let prefix = "tokenizer.ggml.add_space_prefix";
    let without = scheme("first").bool(prefix, false);
    assert_eq!(encoded(&without, text), [263, 268, 263]);
    let old = spelled("llama").bool(prefix, false);
    assert_eq!(encoded(&old, text), [1, 263, 268, 263]);
    let tokenizer = open(&old).unwrap();
    assert_eq!(tokenizer.decode(&[1, 264], true).unwrap(), " ab");

    let reason = refusal(&scheme("sometimes"));
    assert!(reason.contains("`sometimes` is neither"), "{reason}");
}

/// Gemma 4 lists its merges and puts no space in front.
#[test]
fn listed_pieces_are_merged() {
    let merges = "tokenizer.ggml.merges";
    // As in the original, runs of spaces come first.
    let listed = spelled("gemma4").strings(merges, &["\u{2581} \u{2581}", "a b", "\u{2581} ab"]);
    let tokenizer = open(&listed).unwrap();
    assert_eq!(ids(&tokenizer, "ab ab"), [1, 263, 264]);
    assert_eq!(ids(&tokenizer, "ab  ab"), [1, 263, 269, 263]);
    assert_eq!(tokenizer.decode(&[1, 264], true).unwrap(), " ab");
    let missing = refusal(&spelled("gemma4"));
    assert!(
        missing.contains("`tokenizer.ggml.merges` is missing"),
        "{missing}"
    );
}

/// What cannot be reproduced is named together with a way out.
#[test]
fn unknown_rules_are_refused_with_advice() {
    let advice = "put the model's original `tokenizer.json` into the folder of the file";
    let pre = "tokenizer.ggml.pre";
    let kind = "tokenizer.ggml.model";
    let equal = {
        let scores = [0.0; 270];
        let name = "tokenizer.ggml.scores";
        spelled("llama").without(name).f32s(name, &scores)
    };
    for (builder, expected) in [
        (
            bytes().without(pre).string(pre, "unheard-of"),
            "the rules `unheard-of` for splitting a text are unknown",
        ),
        (
            bytes().without(pre),
            "the file does not name its rules for splitting a text",
        ),
        (
            bytes().without(kind).string(kind, "bert"),
            "a vocabulary of the kind `bert` is not supported",
        ),
        (
            bytes().bool("tokenizer.ggml.normalizer.lowercase", true),
            "`tokenizer.ggml.normalizer.lowercase` is not supported",
        ),
        (
            bytes().bool("tokenizer.ggml.normalizer.unheard_of", false),
            "`tokenizer.ggml.normalizer.unheard_of` is not supported",
        ),
        (
            spelled("llama").bool("tokenizer.ggml.metaspace.unheard_of", false),
            "`tokenizer.ggml.metaspace.unheard_of` is not supported",
        ),
        (
            bytes().bool("tokenizer.ggml.add_space_prefix", true),
            "a space in front of a text is not supported for byte tokens",
        ),
        (
            bytes().string("tokenizer.ggml.metaspace.prepend_scheme", "first"),
            "a space in front of a text is not supported for byte tokens",
        ),
        (
            bytes().raw("tokenizer.ggml.precompiled_charsmap", 9, &[0; 12]),
            "`tokenizer.ggml.precompiled_charsmap` is not supported",
        ),
        (
            spelled("llama").bool("tokenizer.ggml.normalizer.nfc", true),
            "normalizing a text is only supported for byte tokens",
        ),
        (
            spelled("llama").raw("tokenizer.ggml.precompiled_charsmap", 9, &[0; 12]),
            "`tokenizer.ggml.precompiled_charsmap` is not supported",
        ),
        (equal, "all its scores are equal"),
    ] {
        let reason = refusal(&builder);
        assert!(reason.contains(expected), "{reason}");
        assert!(reason.contains(advice), "{reason}");
        assert!(reason.contains("model.gguf"), "{reason}");
    }
    let off = bytes()
        .bool("tokenizer.ggml.normalizer.lowercase", false)
        .bool("tokenizer.ggml.add_space_prefix", false)
        .string("tokenizer.ggml.metaspace.prepend_scheme", "never");
    assert!(open(&off).is_ok());
}

/// The first added token of an invisible byte becomes its symbol if that is missing.
#[test]
fn missing_symbols_are_restored_once() {
    let mut tokens = TOKENS.map(str::to_owned).to_vec();
    let mut kinds = vec![1; tokens.len()];
    kinds[..3].fill(3);
    // Two line breaks, a listed and a missing symbol, and a token that is not added.
    for (text, kind) in [
        ("\n", 4),
        ("\n", 4),
        ("\t", 3),
        ("\u{109}", 1),
        ("\u{7f}", 3),
        ("\r", 1),
        ("!", 4),
    ] {
        tokens.push(text.into());
        kinds.push(kind);
    }
    let first = TOKENS.len();
    let builder = bytes()
        .without("tokenizer.ggml.tokens")
        .without("tokenizer.ggml.token_type")
        .strings("tokenizer.ggml.tokens", &tokens)
        .i32s("tokenizer.ggml.token_type", &kinds);
    let (_folder, model) = builder.open();
    let vocabulary = Vocabulary::read(&model).unwrap().unwrap();
    let read = Tokens::read(&vocabulary).unwrap();
    let texts: Vec<_> = read.iter().map(|(_, text, _)| text.to_owned()).collect();
    assert_eq!(texts[..first], tokens[..first]);
    let restored = ["\u{10a}", "\n", "\t", "\u{109}", "\u{121}", "\r", "!"];
    assert_eq!(texts[first..], restored);
}

/// The time for a file grows with its size, also if all its tokens are one byte.
///
/// The file has 300,000 of them, and the symbol of the byte comes last. When
/// all tokens were searched again for each, that took minutes.
#[test]
fn many_tokens_of_one_byte_are_refused_soon() {
    /// Number of tokens before the symbol.
    const COUNT: usize = 300_000;
    let mut tokens = vec!["\n"; COUNT];
    let mut kinds = vec![4; COUNT];
    tokens.push("\u{10a}");
    kinds.push(1);
    let builder = bytes()
        .without("tokenizer.ggml.tokens")
        .without("tokenizer.ggml.token_type")
        .strings("tokenizer.ggml.tokens", &tokens)
        .i32s("tokenizer.ggml.token_type", &kinds);
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || sender.send(refusal(&builder)));
    let reason = receiver
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("the file must be refused within a minute");
    assert!(
        reason.contains("tokens 0 and 1 have the same text"),
        "{reason}"
    );
}

/// Files without a tokenizer say so.
#[test]
fn files_without_tokenizer_are_refused() {
    let without = GgufBuilder::new().string("general.architecture", "llama");
    for builder in [
        without.clone(),
        without.string("tokenizer.ggml.model", "no_vocab"),
    ] {
        let reason = refusal(&builder);
        assert!(
            reason.contains("the file contains no tokenizer"),
            "{reason}"
        );
    }
}

/// Entries that contradict each other are errors about the entry.
#[test]
fn contradictions_are_refused() {
    let tokens = "tokenizer.ggml.tokens";
    let merges = "tokenizer.ggml.merges";
    let mut double = TOKENS;
    double[14] = "a";
    let mut latin = TOKENS.map(|text| text.as_bytes().to_vec());
    latin[11] = vec![0xe9];
    for (builder, expected) in [
        (
            bytes().without(tokens).strings(tokens, &double),
            "tokens 3 and 14 have the same text `a`",
        ),
        (
            bytes().without(tokens).strings(tokens, &latin),
            "the text of token 11 is not UTF-8",
        ),
        (
            bytes().without(merges).strings(merges, &["a z"]),
            "they do not fit the tokens",
        ),
        (
            bytes().without(merges).strings(merges, &["ab"]),
            "entry 0 is not a pair of tokens",
        ),
        (
            bytes().u32("tokenizer.ggml.mask_token_id", 16),
            "there is no token 16",
        ),
    ] {
        let reason = refusal(&builder);
        assert!(reason.contains(expected), "{reason}");
    }
}

/// The automaton for added tokens stays small.
#[test]
fn many_added_bytes_are_refused() {
    let tokens = "tokenizer.ggml.tokens";
    let mut long = TOKENS.map(str::to_owned);
    long[15] = "t".repeat(MAX_ADDED_BYTES);
    let reason = refusal(&bytes().without(tokens).strings(tokens, &long));
    assert!(
        reason.contains("its added tokens have more than 4194304 bytes"),
        "{reason}"
    );
}

/// Numbers that only fill up the table are not in the vocabulary.
#[test]
fn placeholders_are_no_tokens() {
    let mut tokens: Vec<_> = TOKENS.map(str::to_owned).to_vec();
    tokens.extend(["[PAD16]".to_owned(), "[PAD16]".into(), "<|image|>".into()]);
    let mut kinds = [1; 19];
    kinds[..3].fill(3);
    kinds[16..].fill(5);
    kinds[18] = 3;
    let builder = bytes()
        .without("tokenizer.ggml.tokens")
        .without("tokenizer.ggml.token_type")
        .without("tokenizer.ggml.padding_token_id")
        .strings("tokenizer.ggml.tokens", &tokens)
        .i32s("tokenizer.ggml.token_type", &kinds)
        .u32("tokenizer.ggml.padding_token_id", 16);
    let tokenizer = open(&builder).unwrap();
    let metadata = tokenizer.metadata();
    // Number 17 bears the text of number 16 and therefore is a real token.
    assert_eq!(metadata.vocabulary_size, 18);
    assert_eq!(metadata.special_tokens.pad, None);
    assert_eq!(ids(&tokenizer, "<|image|>"), [18]);
    assert!(tokenizer.validate_model_vocabulary(19).is_ok());
    assert!(tokenizer.validate_model_vocabulary(18).is_err());
}

/// A symbol that the converter has decoded is found again.
#[test]
fn decoded_symbols_are_restored() {
    let tokens = "tokenizer.ggml.tokens";
    let kinds = "tokenizer.ggml.token_type";
    let build = |texts: &[&str; 16]| {
        let mut numbers = [1; 16];
        numbers[..3].fill(3);
        numbers[13..].fill(4);
        let builder = bytes().without(tokens).without(kinds);
        builder.strings(tokens, texts).i32s(kinds, &numbers)
    };
    let mut decoded = TOKENS;
    decoded[13] = "\n";
    decoded[14] = "\u{7f}";
    let tokenizer = open(&build(&decoded)).unwrap();
    assert_eq!(ids(&tokenizer, "a\n\u{7f}"), [3, 13, 14]);
    // The original finds the symbols themselves in a text, too.
    assert_eq!(ids(&tokenizer, "\u{10a}\u{121}"), [13, 14]);
    assert_eq!(tokenizer.decode(&[13, 3], false).unwrap(), "\na");

    // With the symbol present, a line break is a token of its own.
    decoded[14] = "\u{10a}";
    let tokenizer = open(&build(&decoded)).unwrap();
    assert_eq!(ids(&tokenizer, "\n\u{10a}"), [13, 14]);
    for (byte, expected) in [(0, 0x100), (b'\t', 0x109), (b' ', 0x120), (0x7f, 0x121)] {
        assert_eq!(symbol(byte), char::from_u32(expected));
    }
    assert_eq!(symbol(b'!'), None);
    assert_eq!(symbol(0x80), None);
}

/// Chat templates keep their names, and empty ones do not exist.
#[test]
fn chat_templates_are_read() {
    let builder = bytes()
        .string("tokenizer.chat_template", "{{ messages[0].content }}")
        .string("tokenizer.chat_template.tool_use", "tools")
        .string("tokenizer.chat_template.rag", "")
        .strings("tokenizer.chat_templates", &["tool_use", "rag"]);
    let tokenizer = open(&builder).unwrap();
    let names: Vec<_> = tokenizer.metadata().chat_templates.keys().collect();
    assert_eq!(names, ["default", "tool_use"]);

    #[cfg(feature = "chat-templates")]
    {
        use crate::tokenization::{ChatMessage, ChatTemplateOptions};
        let messages = [ChatMessage::text("user", "ab c")];
        let options = ChatTemplateOptions {
            add_generation_prompt: false,
            ..ChatTemplateOptions::default()
        };
        assert_eq!(tokenizer.render_chat(&messages, &options).unwrap(), "ab c");
    }
}

/// An original pipeline with the same tokens takes precedence.
#[test]
fn an_original_with_the_same_tokens_is_preferred() {
    let (folder, model) = bytes()
        .string("tokenizer.chat_template", "from the file")
        .open();
    let embedded = LocalTokenizer::from_gguf(&model).unwrap();
    let file = model.root().join("model.gguf");
    assert_eq!(embedded.source(), file);
    assert!(format!("{embedded:?}").contains("model.gguf"));

    // The original also puts a token in front of the text.
    let mut original = embedded.tokenizer.clone();
    let frame = TemplateProcessing::builder()
        .try_single("<s> $A")
        .unwrap()
        .special_tokens(vec![("<s>", 1)])
        .build()
        .unwrap();
    original.with_post_processor(Some(frame));
    let path = folder.path().join(TOKENIZER_FILE);
    original.save(&path, false).unwrap();
    let tokenizer = LocalTokenizer::from_gguf(&model).unwrap();
    assert_eq!(tokenizer.source(), model.root().join(TOKENIZER_FILE));
    assert_eq!(ids(&tokenizer, "a"), [1, 3]);
    assert_eq!(
        tokenizer.metadata().chat_templates["default"],
        "from the file"
    );
    assert_eq!(
        tokenizer.metadata().special_tokens.eos.as_ref().unwrap().id,
        2
    );

    // One with more tokens belongs to another model.
    original.add_tokens(&[AddedToken::from("<new>", false)]);
    original.save(&path, false).unwrap();
    let tokenizer = LocalTokenizer::from_gguf(&model).unwrap();
    assert_eq!(tokenizer.source(), file);
    assert_eq!(ids(&tokenizer, "a"), [3]);
}

/// A file whose rules are unknown says why its neighbor does not help.
#[test]
fn an_unusable_original_is_explained() {
    let builder = bytes()
        .without("tokenizer.ggml.pre")
        .string("tokenizer.ggml.pre", "unheard-of");
    let (folder, model) = builder.open();
    let path = folder.path().join(TOKENIZER_FILE);
    let refusal = || {
        LocalTokenizer::from_gguf(&model)
            .map(|_| ())
            .unwrap_err()
            .to_string()
    };

    // The same tokens in another order.
    let mut tokens = TOKENS;
    tokens.swap(11, 12);
    let name = "tokenizer.ggml.tokens";
    let other = open(&bytes().without(name).strings(name, &tokens)).unwrap();
    other.tokenizer.save(&path, false).unwrap();
    let reason = refusal();
    assert!(reason.contains("`unheard-of`"), "{reason}");
    assert!(
        reason.contains("token 11 is `e` there and `d` in the GGUF file"),
        "{reason}"
    );

    // One more token than the file.
    let mut more = open(&bytes()).unwrap().tokenizer.clone();
    more.add_tokens(&[AddedToken::from("<new>", false)]);
    more.save(&path, false).unwrap();
    let reason = refusal();
    assert!(
        reason.contains("it has a token 16, but the GGUF file has 16 tokens"),
        "{reason}"
    );

    fs::write(&path, "{").unwrap();
    let reason = refusal();
    assert!(
        reason.contains("in its folder cannot replace it"),
        "{reason}"
    );

    // With the right tokens the rules need not be known.
    let same = open(&bytes()).unwrap();
    same.tokenizer.save(&path, false).unwrap();
    let tokenizer = LocalTokenizer::from_gguf(&model).unwrap();
    assert_eq!(ids(&tokenizer, "ab"), [7]);
}
