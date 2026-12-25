//! Tests of the settings that all decoders share.

use std::collections::BTreeSet;

use super::{super::fields::Remarks, *};
use crate::checkpoint::gguf::test_support::{GgufBuilder, tiny_decoder};

/// Reads something from the entries of a file.
fn read<T>(
    builder: &GgufBuilder,
    read: impl FnOnce(&mut Fields<'_>) -> Result<T>,
) -> std::result::Result<T, String> {
    let (_folder, model) = builder.open();
    read(&mut Fields::new(&model, "llama")).map_err(|error| error.to_string())
}

/// Reads the shared settings.
fn decoder(builder: &GgufBuilder) -> std::result::Result<Decoder, String> {
    read(builder, Decoder::read)
}

/// The sizes of the tiny model.
const TINY: Decoder = Decoder {
    layers: 2,
    draft_layers: 0,
    vocabulary: 16,
    context: 64,
    width: 8,
    heads: 2,
    head_width: 4,
    tied: true,
};

/// Sizes come from the entries, the embedding, and the presence of an output layer.
#[test]
fn sizes_follow_the_file() {
    assert_eq!(decoder(&tiny_decoder("llama")), Ok(TINY));
    let wide = tiny_decoder("llama")
        .u32("llama.attention.key_length", 6)
        .u32("llama.vocab_size", 16)
        .bool("llama.attention.causal", true)
        .u32("llama.pooling_type", 0)
        .u32("llama.nextn_predict_layers", 0)
        .tensor_f32("output.weight", &[16, 8], &[0.0; 128]);
    let expected = Decoder {
        head_width: 6,
        tied: false,
        ..TINY
    };
    assert_eq!(decoder(&wide), Ok(expected));
}

/// Blocks of a draft head are counted separately and only where allowed.
#[test]
fn draft_blocks_are_separate() {
    let drafted = tiny_decoder("llama").u32("llama.nextn_predict_layers", 1);
    let reason = decoder(&drafted).unwrap_err();
    assert!(
        reason.contains("draft (multi-token prediction) blocks"),
        "{reason}"
    );
    let found = read(&drafted, Decoder::read_with_draft).unwrap();
    assert_eq!(
        (found.layers, found.draft_layers, found.blocks()),
        (1, 1, 2)
    );
    let only_draft = tiny_decoder("llama").u32("llama.nextn_predict_layers", 2);
    let reason = read(&only_draft, Decoder::read_with_draft).unwrap_err();
    assert!(reason.contains("are no model"), "{reason}");
}

/// Sizes that contradict each other or cannot be represented are refused.
#[test]
fn contradictory_sizes_are_refused() {
    let without = |name: &str| tiny_decoder("llama").without(name);
    let replaced = |key: &str, value| without(key).u32(key, value);
    let too_many = MAX_LAYERS as u32 + 1;
    for (builder, expected) in [
        (
            without("llama.block_count"),
            "`llama.block_count` is missing",
        ),
        (replaced("llama.block_count", 0), "are no model"),
        (replaced("llama.block_count", too_many), "exceeds"),
        (
            without("llama.embedding_length"),
            "`llama.embedding_length` is missing",
        ),
        (
            replaced("llama.embedding_length", 9),
            "has the shape [16, 8]",
        ),
        (
            without("llama.context_length"),
            "`llama.context_length` is missing",
        ),
        (
            without("llama.attention.head_count"),
            "`llama.attention.head_count` is missing",
        ),
        (without("token_embd.weight"), "does not contain it"),
        (
            without("token_embd.weight").tensor_f32("token_embd.weight", &[8], &[0.0; 8]),
            "has the shape [8]",
        ),
        (
            tiny_decoder("llama").u32("llama.vocab_size", 17),
            "it is 17, but the token embedding has 16 rows",
        ),
        (
            without("llama.attention.head_count").i32s("llama.attention.head_count", &[2, 4]),
            "differs between blocks (2 and 4)",
        ),
        (
            tiny_decoder("llama").bool("llama.attention.causal", false),
            "attention to later positions",
        ),
        (
            tiny_decoder("llama").u32("llama.pooling_type", 1),
            "pooled (embedding) outputs",
        ),
    ] {
        let reason = decoder(&builder).unwrap_err();
        assert!(reason.contains(expected), "{expected}: {reason}");
    }
    // Without heads there is no width; the family refuses it.
    let headless = decoder(&replaced("llama.attention.head_count", 0)).unwrap();
    assert_eq!((headless.heads, headless.head_width), (0, 0));
}

/// Absent widths and head counts have the defaults of llama.cpp.
#[test]
fn absent_sizes_have_defaults() {
    let builder = tiny_decoder("llama");
    let heads = |builder: &GgufBuilder| read(builder, |fields| TINY.key_value_heads(fields));
    assert_eq!(heads(&builder), Ok(1));
    let builder = builder.without("llama.attention.head_count_kv");
    assert_eq!(heads(&builder), Ok(2));

    let width = |builder: &GgufBuilder| read(builder, |fields| TINY.equal_value_width(fields));
    assert_eq!(width(&builder), Ok(()));
    let equal = builder.clone().u32("llama.attention.value_length", 4);
    assert_eq!(width(&equal), Ok(()));
    let unequal = builder.u32("llama.attention.value_length", 5);
    let reason = width(&unequal).unwrap_err();
    assert!(
        reason.contains("width 5 next to key heads of width 4"),
        "{reason}"
    );

    let missing = tiny_decoder("llama").without("llama.feed_forward_length");
    let reason = read(&missing, |fields| TINY.feed_forward(fields)).unwrap_err();
    assert!(
        reason.contains("`llama.feed_forward_length` is missing"),
        "{reason}"
    );
}

/// Counts of experts are positive and bounded, and zero means "not scaled".
#[test]
fn expert_settings_are_checked() {
    let count = |count| {
        read(
            &GgufBuilder::new().u32("llama.expert_count", count),
            experts,
        )
    };
    assert_eq!(count(8), Ok(8));
    assert!(count(0).unwrap_err().contains("a mixture needs experts"));
    let too_many = count(MAX_EXPERTS as u32 + 1).unwrap_err();
    assert!(too_many.contains("exceeds"), "{too_many}");

    let scale = |builder: GgufBuilder| read(&builder, expert_scale);
    assert_eq!(scale(GgufBuilder::new()), Ok(None));
    let stated = |scale| GgufBuilder::new().f32("llama.expert_weights_scale", scale);
    assert_eq!(scale(stated(0.0)), Ok(None));
    assert_eq!(scale(stated(2.5)), Ok(Some(2.5)));

    let function = |number| {
        let builder = GgufBuilder::new().u32("llama.expert_gating_func", number);
        read(&builder, gating)
    };
    assert_eq!(function(0), Ok(None));
    assert_eq!(function(1), Ok(Some(Gating::Softmax)));
    assert_eq!(function(2), Ok(Some(Gating::Sigmoid)));
    assert!(
        function(3)
            .unwrap_err()
            .contains("neither softmax nor sigmoid")
    );
    assert_eq!(read(&GgufBuilder::new(), gating), Ok(None));
}

/// The pattern of sliding layers is a period or a list.
#[test]
fn sliding_layers_follow_a_period_or_a_list() {
    /// Pattern entry of the architecture.
    const PATTERN: &str = "llama.attention.sliding_window_pattern";
    let sliding =
        |builder: GgufBuilder| read(&builder, |fields| sliding_layers(fields, 6, 3)).unwrap();
    let every_third = vec![true, true, false, true, true, false];
    assert_eq!(sliding(GgufBuilder::new()), every_third);
    let period = |period| sliding(GgufBuilder::new().u32(PATTERN, period));
    assert_eq!(period(2), [true, false, true, false, true, false]);
    assert_eq!(period(1), [false; 6]);
    assert_eq!(period(0), [true; 6]);
    assert_eq!(period(7), [true; 6]);
    let list = [true, false, false, true, true, true];
    assert_eq!(sliding(GgufBuilder::new().bools(PATTERN, &list)), list);
    let short = GgufBuilder::new().bools(PATTERN, &list[..5]);
    let reason = read(&short, |fields| sliding_layers(fields, 6, 3)).unwrap_err();
    assert!(
        reason.contains("5 elements, but there are 6 blocks"),
        "{reason}"
    );
    assert_eq!(
        layer_types(&[true, false]),
        ["sliding_attention", "full_attention"]
    );
}

/// Without a pattern the order of sliding and global layers is an assumption.
#[test]
fn an_absent_pattern_is_assumed() {
    let assumed = |builder: GgufBuilder| {
        let (_folder, model) = builder.open();
        let mut fields = Fields::new(&model, "llama");
        sliding_layers(&mut fields, 6, 3).unwrap();
        fields.finish().unwrap().assumed
    };
    let pattern = "llama.attention.sliding_window_pattern";
    assert_eq!(
        assumed(GgufBuilder::new()),
        BTreeSet::from(["layer_types".to_owned()])
    );
    assert!(assumed(GgufBuilder::new().u32(pattern, 2)).is_empty());
    assert!(assumed(GgufBuilder::new().bools(pattern, &[true; 6])).is_empty());
}

/// Reads the rotary embedding of four dimensions, refusing unread entries.
fn rope(builder: GgufBuilder) -> std::result::Result<(Value, Remarks), String> {
    let (_folder, model) = builder.open();
    let mut fields = Fields::new(&model, "llama");
    rope_parameters(&mut fields, "rope", 4, 64)
        .and_then(|rope| Ok((Value::Object(rope), fields.finish()?)))
        .map_err(|error| error.to_string())
}

/// Every supported scaling becomes the `rope_parameters` of its kind.
#[test]
fn rotary_scaling_is_translated() {
    let kind = |kind| GgufBuilder::new().string("llama.rope.scaling.type", kind);
    let plain = json!({"rope_type": "default", "rope_theta": 10_000.0});
    assert_eq!(rope(GgufBuilder::new()).unwrap().0, plain);
    assert_eq!(rope(kind("none")).unwrap().0, plain);
    let neutral = kind("linear")
        .f32("llama.rope.scaling.factor", 1.0)
        .f32("llama.rope.scaling.attn_factor", 1.0)
        .u32("llama.rope.dimension_count", 4)
        .u32("llama.rope.scaling.original_context_length", 32);
    let (neutral, remarks) = rope(neutral).unwrap();
    assert_eq!(neutral, plain);
    assert_eq!(
        remarks.unused,
        ["llama.rope.scaling.original_context_length"]
    );
    let unscaled = GgufBuilder::new().f32("llama.rope.scale_linear", 0.0);
    assert_eq!(rope(unscaled).unwrap().0, plain);

    let linear = json!({"rope_type": "linear", "factor": 4.0, "rope_theta": 5000.0});
    for key in ["llama.rope.scaling.factor", "llama.rope.scale_linear"] {
        let builder = GgufBuilder::new()
            .f32(key, 4.0)
            .f32("llama.rope.freq_base", 5000.0);
        assert_eq!(rope(builder).unwrap().0, linear, "{key}");
    }

    let short = kind("yarn").f32("llama.rope.scaling.factor", 2.5);
    assert_eq!(
        rope(short.clone()).unwrap().0,
        json!({
            "rope_type": "yarn",
            "factor": 2.5,
            "original_max_position_embeddings": 64,
            "rope_theta": 10_000.0,
        })
    );
    let long = short
        .u32("llama.rope.scaling.original_context_length", 32)
        .f32("llama.rope.scaling.yarn_ext_factor", 1.0)
        .f32("llama.rope.scaling.yarn_attn_factor", 1.25)
        .f32("llama.rope.scaling.yarn_beta_fast", 24.0)
        .f32("llama.rope.scaling.yarn_beta_slow", 1.5)
        .bool("llama.rope.scaling.yarn_truncate", false);
    let (long, remarks) = rope(long).unwrap();
    assert_eq!(
        long,
        json!({
            "rope_type": "yarn",
            "factor": 2.5,
            "original_max_position_embeddings": 32,
            "attention_factor": 1.25,
            "beta_fast": 24.0,
            "beta_slow": 1.5,
            "truncate": false,
            "rope_theta": 10_000.0,
        })
    );
    assert!(remarks.unused.is_empty());
}

/// What the entries of the rotary embedding leave open is named.
#[test]
fn missing_rotary_settings_are_assumed() {
    let based = || GgufBuilder::new().f32("llama.rope.freq_base", 5000.0);
    let factor = |factor| based().f32("llama.rope.scaling.factor", factor);
    let yarn = || factor(2.5).string("llama.rope.scaling.type", "yarn");
    for (builder, expected) in [
        (
            GgufBuilder::new(),
            &["rope.rope_theta", "rope.rope_type"][..],
        ),
        (based(), &["rope.rope_type"]),
        (based().string("llama.rope.scaling.type", "none"), &[]),
        (factor(4.0), &[]),
        // An old converter states in this way that there is no scaling.
        (factor(0.0), &[]),
        (yarn(), &["rope.mscale", "rope.mscale_all_dim"]),
        (yarn().f32("llama.rope.scaling.yarn_attn_factor", 1.25), &[]),
    ] {
        let (_, remarks) = rope(builder).unwrap();
        assert_eq!(remarks.assumed.into_iter().collect::<Vec<_>>(), expected);
    }
}

/// Rotary embeddings that cannot be represented are refused.
#[test]
fn unknown_rotary_settings_are_refused() {
    let kind = |kind| GgufBuilder::new().string("llama.rope.scaling.type", kind);
    for (builder, expected) in [
        (
            GgufBuilder::new().u32("llama.rope.dimension_count", 2),
            "2 dimensions in heads of width 4",
        ),
        (kind("longrope"), "`longrope` scaling"),
        (
            GgufBuilder::new().f32("llama.rope.scaling.attn_factor", 1.5),
            "a magnitude factor of the rotary embedding",
        ),
        (
            kind("yarn").f32("llama.rope.scaling.yarn_ext_factor", 0.5),
            "partial extrapolation in YaRN",
        ),
        (
            kind("linear").f32("llama.rope.scaling.yarn_beta_fast", 32.0),
            "no counterpart for the metadata `llama.rope.scaling.yarn_beta_fast`",
        ),
    ] {
        let reason = rope(builder).unwrap_err();
        assert!(reason.contains(expected), "{expected}: {reason}");
    }
}
