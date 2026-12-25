//! Tests of the token list and of the tokens with a role.

use super::*;
use crate::checkpoint::gguf::test_support::{GgufBuilder, TOKENS, with_tokens};

/// Reads something from the vocabulary of a file.
fn read<T>(
    builder: &GgufBuilder,
    read: impl FnOnce(&Vocabulary<'_>) -> Result<T>,
) -> std::result::Result<T, String> {
    let (_folder, model) = builder.open();
    Vocabulary::read(&model)
        .and_then(|vocabulary| read(&vocabulary.expect("a vocabulary")))
        .map_err(|error| error.to_string())
}

/// A vocabulary of the given kind with nothing but its tokens.
fn listed(model: &str, tokens: &[&str]) -> GgufBuilder {
    GgufBuilder::new()
        .string("tokenizer.ggml.model", model)
        .strings("tokenizer.ggml.tokens", tokens)
}

/// The number that stands for "no token".
fn none(builder: GgufBuilder, key: &str) -> GgufBuilder {
    builder.raw(&format!("{PREFIX}{key}"), 5, &(-1_i32).to_le_bytes())
}

/// Files without a tokenizer have no vocabulary, and broken ones are refused.
#[test]
fn a_vocabulary_needs_a_model_and_tokens() {
    let absent = |builder: GgufBuilder| {
        let (_folder, model) = builder.open();
        Vocabulary::read(&model).unwrap().is_none()
    };
    assert!(absent(GgufBuilder::new()));
    assert!(absent(
        GgufBuilder::new().string("tokenizer.ggml.model", "none")
    ));
    assert!(absent(
        GgufBuilder::new().string("tokenizer.ggml.model", "no_vocab")
    ));

    let model = || GgufBuilder::new().string("tokenizer.ggml.model", "gpt2");
    for (builder, expected) in [
        (model(), "`tokenizer.ggml.tokens` is missing"),
        (
            model().i32s("tokenizer.ggml.tokens", &[1]),
            "it holds i32 instead of strings",
        ),
        (
            model().string("tokenizer.ggml.tokens", "a"),
            "expected an array",
        ),
        (
            GgufBuilder::new().u32("tokenizer.ggml.model", 1),
            "expected a UTF-8 string",
        ),
    ] {
        let reason = read(&builder, |_| Ok(())).unwrap_err();
        assert!(reason.contains(expected), "{expected}: {reason}");
    }
    let (_folder, model) = with_tokens(GgufBuilder::new()).open();
    let vocabulary = Vocabulary::read(&model).unwrap().unwrap();
    assert_eq!(vocabulary.len(), 16);
    let texts: Vec<_> = vocabulary.iter().collect();
    assert_eq!(texts[3], (3, &b"a"[..]));
    assert!(
        texts
            .iter()
            .zip(TOKENS)
            .all(|((_, found), text)| *found == text.as_bytes())
    );
}

/// What is read depends on the kind of the vocabulary; the rest is listed.
#[test]
fn unread_entries_depend_on_the_kind() {
    let conditional = ["tokenizer.ggml.merges", "tokenizer.ggml.pre"];
    let scores = "tokenizer.ggml.scores";
    let unread = |model: &str| {
        let mut builder = listed(model, &["a"])
            .string("tokenizer.chat_template", "D")
            .u32("tokenizer.ggml.eos_token_id", 0)
            .bool("tokenizer.ggml.clean_spaces", true)
            .bool(scores, true);
        for key in conditional {
            builder = builder.bool(key, true);
        }
        let (_folder, model) = builder.open();
        let vocabulary = Vocabulary::read(&model).unwrap();
        super::unread(&model, vocabulary.as_ref())
    };
    let clean = "tokenizer.ggml.clean_spaces";
    let [merges, pre] = conditional;
    let sorted = |mut keys: Vec<String>| {
        keys.sort_unstable();
        keys
    };
    assert_eq!(sorted(unread("gpt2")), [clean, scores]);
    assert_eq!(sorted(unread("llama")), [clean, merges, pre]);
    assert_eq!(sorted(unread("gemma4")), [clean, pre, scores]);
    assert_eq!(sorted(unread("bert")), [clean, merges, pre, scores]);
    // Without a vocabulary there is no tokenizer.
    assert_eq!(
        sorted(unread("no_vocab")),
        [
            "tokenizer.chat_template",
            clean,
            "tokenizer.ggml.eos_token_id",
            merges,
            pre,
            scores,
            "tokenizer.ggml.tokens",
        ]
    );
    assert!(ENTRIES.is_sorted());
}

/// A role names an existing token, or none.
#[test]
fn roles_name_existing_tokens() {
    let builder = with_tokens(GgufBuilder::new());
    assert_eq!(read(&builder, |found| found.beginning()), Ok(Some(1)));
    assert_eq!(read(&builder, |found| found.ending()), Ok(Some(2)));
    assert_eq!(read(&builder, |found| found.padding()), Ok(Some(0)));
    let key = "tokenizer.ggml.padding_token_id";
    let bare = builder.clone().without(key);
    assert_eq!(read(&bare, |found| found.padding()), Ok(None));
    let negative = none(bare.clone(), "padding_token_id");
    assert_eq!(read(&negative, |found| found.padding()), Ok(None));
    let largest = bare.clone().u32(key, u32::MAX);
    assert_eq!(read(&largest, |found| found.padding()), Ok(None));
    let beyond = read(&bare.clone().u32(key, 16), |found| found.padding()).unwrap_err();
    assert!(
        beyond.contains("there is no token 16; the vocabulary has 16"),
        "{beyond}"
    );
    let text = read(&bare.string(key, "0"), |found| found.padding()).unwrap_err();
    assert!(text.contains("a token number"), "{text}");
}

/// `SentencePiece` files may leave out the numbers that they all share.
#[test]
fn sentence_piece_roles_have_defaults() {
    let roles = |vocabulary: &Vocabulary<'_>| {
        Ok([
            vocabulary.beginning()?,
            vocabulary.ending()?,
            vocabulary.padding()?,
        ])
    };
    let tokens = ["<unk>", "<s>", "</s>", "a"];
    assert_eq!(
        read(&listed("llama", &tokens), roles),
        Ok([Some(1), Some(2), None])
    );
    assert_eq!(
        read(&listed("llama", &tokens[..2]), roles),
        Ok([Some(1), None, None])
    );
    assert_eq!(read(&listed("gpt2", &tokens), roles), Ok([None; 3]));
    let stated = listed("llama", &tokens).u32("tokenizer.ggml.eos_token_id", 3);
    assert_eq!(read(&stated, roles), Ok([Some(1), Some(3), None]));
}

/// Generation ends at the named tokens and at those with a known text.
#[test]
fn known_texts_end_a_generation() {
    let ends = |builder: &GgufBuilder| read(builder, |found| found.end_of_generation()).unwrap();
    let chat = [
        "a",
        "<|im_end|>",
        "b",
        "<|endoftext|>",
        "<|repo_name|>",
        "x",
    ];
    assert_eq!(ends(&listed("gpt2", &chat)), [1, 3, 4]);
    let named = listed("gpt2", &chat)
        .u32("tokenizer.ggml.eos_token_id", 5)
        .u32("tokenizer.ggml.eot_token_id", 2)
        .u32("tokenizer.ggml.fim_rep_token_id", 0);
    assert_eq!(ends(&named), [0, 1, 2, 3, 5]);
    // Of equal texts and of several fill-in-the-middle texts the first counts.
    assert_eq!(ends(&listed("gpt2", &["x", "<eos>", "<eos>"])), [1]);
    assert_eq!(ends(&listed("gpt2", &["<fim_pad>", "<PAD>", "x"])), [0]);
    assert_eq!(ends(&listed("gpt2", &["x"])), [0; 0]);
}

/// Some models use a known end inside an answer.
#[test]
fn some_ends_belong_to_the_answer() {
    let ends =
        |tokens: &[&str]| read(&listed("gpt2", tokens), |found| found.end_of_generation()).unwrap();
    // gpt-oss ends a message with `<|end|>` and an answer with the other two.
    assert_eq!(ends(&["<|return|>", "<|call|>", "<|end|>"]), [0, 1]);
    assert_eq!(ends(&["<|flush|>", "<|calls|>", "<|end|>"]), [0, 1]);
    assert_eq!(ends(&["x", "<|call|>", "<|end|>"]), [1, 2]);
    assert_eq!(ends(&["<|return|>", "x", "<|end|>"]), [0, 2]);
    // In these vocabularies `</s>` is ordinary text.
    assert_eq!(ends(&["</s>", "<|tool_response>"]), [1]);
    assert_eq!(ends(&["</s>", "<rfl:parameter name=\"", "<eos>"]), [2]);
    assert_eq!(ends(&["</s>", "x"]), [0]);
}

#[cfg(feature = "tokenizers")]
mod tokenizer {
    //! What only the tokenizer reads.

    use super::*;

    /// Every token needs a known type.
    #[test]
    fn kinds_are_complete_and_known() {
        let kinds = |values: &[i32]| {
            let builder = listed("gpt2", &["a", "b"]).i32s("tokenizer.ggml.token_type", values);
            read(&builder, |found| found.kinds())
        };
        assert_eq!(
            kinds(&[1, 2]),
            Ok(vec![TokenKind::Normal, TokenKind::Unknown])
        );
        assert_eq!(
            kinds(&[3, 4]),
            Ok(vec![TokenKind::Control, TokenKind::UserDefined])
        );
        assert_eq!(kinds(&[5, 6]), Ok(vec![TokenKind::Unused, TokenKind::Byte]));
        assert!(kinds(&[1]).unwrap_err().contains("1 entries for 2 tokens"));
        for unknown in [0, 7, -1] {
            let reason = kinds(&[1, unknown]).unwrap_err();
            assert!(reason.contains("token 1 is of an unknown type"), "{reason}");
        }
        let missing = read(&listed("gpt2", &["a"]), |found| found.kinds()).unwrap_err();
        assert!(
            missing.contains("`tokenizer.ggml.token_type` is missing"),
            "{missing}"
        );
    }

    /// Scores are finite F32 numbers, one for every token.
    #[test]
    fn scores_are_complete_and_finite() {
        let scores = |values: &[f32]| {
            let builder = listed("llama", &["a", "b"]).f32s("tokenizer.ggml.scores", values);
            read(&builder, |found| found.scores())
        };
        assert_eq!(scores(&[0.5, -1000.0]), Ok(vec![0.5, -1000.0]));
        assert!(
            scores(&[0.5])
                .unwrap_err()
                .contains("1 entries for 2 tokens")
        );
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let reason = scores(&[0.0, value]).unwrap_err();
            assert!(
                reason.contains("token 1 has no finite F32 score"),
                "{reason}"
            );
        }
        let integers = listed("llama", &["a"]).i32s("tokenizer.ggml.scores", &[1]);
        assert!(read(&integers, |found| found.scores()).is_err());
    }

    /// A merge is two texts with exactly one space between them.
    #[test]
    fn merges_are_pairs() {
        let merges = |values: &[&[u8]]| {
            let builder = listed("gpt2", &["a"]).strings("tokenizer.ggml.merges", values);
            read(&builder, |found| found.merges())
        };
        let pair = |left: &str, right: &str| (left.to_owned(), right.to_owned());
        assert_eq!(
            merges(&[b"a b", b"ab c"]),
            Ok(vec![pair("a", "b"), pair("ab", "c")])
        );
        assert_eq!(merges(&[]), Ok(Vec::new()));
        for broken in [&b"ab"[..], b"a b c", b" b", b"a ", b"a  b", b"", b"\xff b"] {
            let reason = merges(&[b"a b", broken]).unwrap_err();
            assert!(
                reason.contains("entry 1 is not a pair"),
                "{broken:?}: {reason}"
            );
        }
    }

    /// Settings have their types, and `has` ignores them.
    #[test]
    fn settings_are_typed() {
        let builder = listed("gpt2", &["a"])
            .bool("tokenizer.ggml.add_bos_token", true)
            .string("tokenizer.ggml.pre", "qwen2")
            .string("general.architecture", "x");
        let (_folder, model) = builder.open();
        let vocabulary = Vocabulary::read(&model).unwrap().unwrap();
        assert_eq!(vocabulary.flag("add_bos_token").unwrap(), Some(true));
        assert_eq!(vocabulary.flag("add_eos_token").unwrap(), None);
        assert!(vocabulary.flag("pre").is_err());
        assert_eq!(vocabulary.text("pre").unwrap(), Some("qwen2"));
        assert!(vocabulary.text("add_bos_token").is_err());
        assert!(vocabulary.has("pre") && !vocabulary.has("add_eos_token"));
        assert_eq!(vocabulary.model(), "gpt2");
        assert_eq!(vocabulary.architecture(), Some("x"));
        assert_eq!(vocabulary.unknown().unwrap(), None);
    }

    /// The default template has no name of its own; others are named by their entry.
    #[test]
    fn chat_templates_have_names() {
        let builder = listed("gpt2", &["a"])
            .string("tokenizer.chat_template", "D")
            .string("tokenizer.chat_template.tool_use", "T")
            .strings("tokenizer.chat_templates", &["tool_use"])
            .string("tokenizer.chat_template_note", "N");
        let (_folder, model) = builder.open();
        let vocabulary = Vocabulary::read(&model).unwrap().unwrap();
        assert_eq!(
            vocabulary.chat_templates().unwrap(),
            [("default", "D"), ("tool_use", "T")]
        );
        let typed = listed("gpt2", &["a"]).u32("tokenizer.chat_template", 1);
        let (_folder, model) = typed.open();
        let vocabulary = Vocabulary::read(&model).unwrap().unwrap();
        let reason = vocabulary.chat_templates().unwrap_err().to_string();
        assert!(
            reason.contains("`tokenizer.chat_template` is u32"),
            "{reason}"
        );
    }
}
