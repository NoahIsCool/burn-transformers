//! Tests T5 beam-search configuration, execution, and pinned reference tokens.

use std::{fs, path::PathBuf};

use burn::{
    backend::Flex,
    tensor::{Int, Tensor},
};

use super::{T5BeamSearchOptions, generate_t5_beam_search, one_token, token_to_u32};
use crate::{
    CausalLmInput, Error, FinishReason,
    checkpoint::LoadOptions,
    generation::EarlyStopping,
    models::{
        config::{ModelConfig, TokenIds},
        t5::{T5Config, T5FeedForwardProjection, T5ForConditionalGeneration},
    },
};

/// CPU backend used by T5 beam-search regressions.
type TestBackend = Flex<f32, i32>;

/// Builds a minimal real T5 graph for family-wrapper coverage.
fn tiny_config() -> T5Config {
    T5Config {
        vocab_size: 16,
        d_model: 8,
        d_kv: 4,
        d_ff: 16,
        num_layers: 1,
        num_decoder_layers: Some(1),
        num_heads: 2,
        relative_attention_num_buckets: 8,
        relative_attention_max_distance: 16,
        dropout_rate: 0.0,
        feed_forward_proj: T5FeedForwardProjection::Relu,
        tie_word_embeddings: true,
        ..T5Config::default()
    }
}

/// Checkpoint start/EOS/PAD fields drive a complete cached beam request.
#[test]
fn family_helper_runs_a_tiny_real_t5_graph() {
    let device = Default::default();
    let model = T5ForConditionalGeneration::<TestBackend>::init(tiny_config(), &device)
        .expect("tiny T5 model");
    let output = generate_t5_beam_search(
        &model,
        CausalLmInput {
            token_ids: Tensor::<TestBackend, 2, Int>::from_ints([[3, 4]], &device),
            token_mask: None,
            position_ids: None,
        },
        T5BeamSearchOptions {
            max_new_tokens: 2,
            num_beams: 2,
            num_return_sequences: 2,
            ..T5BeamSearchOptions::default()
        },
    )
    .expect("tiny T5 beam search");
    assert_eq!(output.sequences.len(), 1);
    assert_eq!(output.sequences[0].len(), 2);
    assert!(output.sequences[0].iter().all(|sequence| {
        sequence.decoder_prompt_length == 1
            && (1..=2).contains(&sequence.token_ids.len())
            && sequence.log_probabilities.len() == sequence.token_ids.len()
            && matches!(
                sequence.finish_reason,
                FinishReason::Length | FinishReason::EndOfSequence { .. }
            )
    }));
}

/// An exactly sized cache (`max_new_tokens` slots) suffices for every length and stopping flag.
///
/// The decoder-start token takes one slot and the final selected token is
/// never decoded, so a run writes at most `1 + max_new_tokens - 1` slots;
/// the shared preflight rejects smaller caches and the decode state rejects
/// writes beyond its capacity, so success proves the size is sufficient.
#[test]
fn family_helper_sizes_the_cache_exactly_for_every_length() {
    let device = Default::default();
    let model = T5ForConditionalGeneration::<TestBackend>::init(tiny_config(), &device)
        .expect("tiny T5 model");
    for max_new_tokens in 1..=4 {
        for early_stopping in [
            EarlyStopping::Eager,
            EarlyStopping::Heuristic,
            EarlyStopping::Never,
        ] {
            let output = generate_t5_beam_search(
                &model,
                CausalLmInput {
                    token_ids: Tensor::<TestBackend, 2, Int>::from_ints(
                        [[3, 4, 5], [6, 7, 8]],
                        &device,
                    ),
                    token_mask: None,
                    position_ids: None,
                },
                T5BeamSearchOptions {
                    max_new_tokens,
                    num_beams: 3,
                    num_return_sequences: 2,
                    early_stopping,
                    ..T5BeamSearchOptions::default()
                },
            )
            .expect("exactly sized T5 beam search");
            assert_eq!(output.sequences.len(), 2);
            assert!(
                output
                    .sequences
                    .iter()
                    .flatten()
                    .all(|sequence| { (1..=max_new_tokens).contains(&sequence.token_ids.len()) })
            );
        }
    }
}

/// The default stopping rule is Transformers' heuristic, as FLAN-T5's generation config selects.
#[test]
fn default_options_use_the_transformers_heuristic() {
    assert_eq!(
        T5BeamSearchOptions::default().early_stopping,
        EarlyStopping::Heuristic
    );
}

/// Options keep Transformers' `early_stopping` encoding, so former Boolean options still load.
#[test]
fn early_stopping_serializes_like_transformers() {
    for (json, rule) in [
        ("true", EarlyStopping::Eager),
        ("false", EarlyStopping::Heuristic),
        ("\"never\"", EarlyStopping::Never),
    ] {
        let options: T5BeamSearchOptions =
            serde_json::from_str(&format!("{{\"early_stopping\": {json}}}")).unwrap();
        assert_eq!(
            options,
            T5BeamSearchOptions {
                early_stopping: rule,
                ..T5BeamSearchOptions::default()
            }
        );
        let written = serde_json::to_value(&options).unwrap();
        assert_eq!(
            written["early_stopping"],
            serde_json::from_str::<serde_json::Value>(json).unwrap()
        );
    }
    let error = serde_json::from_str::<T5BeamSearchOptions>(r#"{"early_stopping": "sometimes"}"#)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("early_stopping must be true, false, or \"never\""),
        "{error}"
    );
}

/// PAD is intentionally singular because inactive beam rows need one ID.
#[test]
fn family_token_defaults_reject_missing_empty_and_ambiguous_pad() {
    assert!(one_token(None, "pad_token_id").is_err());
    assert!(one_token(Some(&TokenIds::Many(Vec::new())), "pad_token_id").is_err());
    assert!(one_token(Some(&TokenIds::Many(vec![0, 1])), "pad_token_id").is_err());
    assert_eq!(
        one_token(Some(&TokenIds::One(7)), "pad_token_id").unwrap(),
        7
    );
}

/// Each unusable PAD setting is reported with the first rule it breaks.
#[test]
fn unusable_pad_settings_name_the_violated_rule() {
    let beyond = u32::MAX as usize + 1;
    let several = "T5 config pad_token_id must contain exactly one token";
    for (tokens, expected) in [
        (None, "T5 config has no pad_token_id"),
        (
            Some(TokenIds::Many(Vec::new())),
            "T5 config pad_token_id list is empty",
        ),
        (Some(TokenIds::Many(vec![0, 1])), several),
        // The count is judged before the value.
        (Some(TokenIds::Many(vec![beyond, 1])), several),
        (
            Some(TokenIds::One(beyond)),
            "T5 config pad_token_id token 4294967296 exceeds the u32 token-ID domain",
        ),
    ] {
        let error = one_token(tokens.as_ref(), "pad_token_id").unwrap_err();
        assert!(
            matches!(&error, Error::Generation(reason) if reason == expected),
            "{error:?}"
        );
    }
}

/// Token IDs beyond the `u32` generation domain are rejected with the field name.
#[test]
fn token_ids_beyond_u32_are_rejected() {
    assert_eq!(
        token_to_u32(u32::MAX as usize, "eos_token_id").unwrap(),
        u32::MAX
    );
    let error = token_to_u32(u32::MAX as usize + 1, "eos_token_id").unwrap_err();
    assert!(
        matches!(&error, Error::Generation(reason)
            if *reason == format!("T5 config eos_token_id token {} exceeds the u32 token-ID domain", u32::MAX as usize + 1)),
        "{error:?}"
    );
}

/// Missing start or EOS tokens, and an edited empty EOS list, stop generation before any work.
#[test]
fn missing_or_empty_generation_tokens_are_rejected() {
    let device = Default::default();
    let source = || CausalLmInput {
        token_ids: Tensor::<TestBackend, 2, Int>::from_ints([[3, 4, 1]], &device),
        token_mask: None,
        position_ids: None,
    };
    let options = || T5BeamSearchOptions {
        max_new_tokens: 2,
        num_beams: 2,
        num_return_sequences: 1,
        length_penalty: 1.0,
        early_stopping: EarlyStopping::Heuristic,
    };
    let mut model =
        T5ForConditionalGeneration::<TestBackend>::init(tiny_config(), &device).unwrap();
    let reason = |model: &T5ForConditionalGeneration<TestBackend>| match generate_t5_beam_search(
        model,
        source(),
        options(),
    )
    .unwrap_err()
    {
        Error::Generation(reason) => reason,
        other => panic!("expected a generation error, found {other:?}"),
    };
    // The public config may be edited after validation; generation re-checks what it reads.
    model.config.eos_token_id = Some(TokenIds::Many(Vec::new()));
    assert_eq!(
        reason(&model),
        "T5 config eos_token_id list must not be empty"
    );
    model.config.eos_token_id = None;
    assert_eq!(reason(&model), "T5 config has no eos_token_id");
    model.config.decoder_start_token_id = None;
    assert_eq!(reason(&model), "T5 config has no decoder_start_token_id");
}

/// Pinned FLAN-Small beam output matches Transformers 5.2.0 token-for-token.
#[test]
#[ignore = "requires pinned google/flan-t5-small SafeTensors artifacts"]
fn pinned_flan_small_beam_search_matches_reference_tokens() {
    let root = std::env::var_os("TRANSFORMERS_FLAN_T5_SMALL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("models/google/flan-t5-small-0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab")
        });
    let config = T5Config::from_json_str(
        &fs::read_to_string(root.join("config.json")).expect("read pinned FLAN config"),
    )
    .expect("parse pinned FLAN config");
    let device = Default::default();
    let mut model = T5ForConditionalGeneration::<TestBackend>::init(config, &device)
        .expect("initialize FLAN graph");
    model
        .load_checkpoint(&root, &LoadOptions::default())
        .expect("strictly load pinned FLAN weights");

    let output = generate_t5_beam_search(
        &model,
        CausalLmInput {
            token_ids: Tensor::<TestBackend, 2, Int>::from_ints(
                [[13_959, 1_566, 12, 2_968, 10, 37, 629, 19, 1_627, 5, 1]],
                &device,
            ),
            token_mask: None,
            position_ids: None,
        },
        T5BeamSearchOptions {
            max_new_tokens: 16,
            num_beams: 4,
            num_return_sequences: 1,
            length_penalty: 1.0,
            early_stopping: EarlyStopping::Heuristic,
        },
    )
    .expect("run cached FLAN beam search");
    assert_eq!(output.sequences.len(), 1);
    assert_eq!(output.sequences[0].len(), 1);
    assert_eq!(
        output.sequences[0][0].token_ids,
        [644, 4_598, 229, 9_685, 5, 1]
    );
    assert!(matches!(
        output.sequences[0][0].finish_reason,
        FinishReason::EndOfSequence { token_id: 1 }
    ));
}
