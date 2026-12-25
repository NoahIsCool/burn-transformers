//! T5-family defaults for the generic encoder-decoder beam coordinator.
//!
//! T5 begins autoregressive decoding with `decoder_start_token_id` (normally
//! PAD), while EOS and PAD policy live in checkpoint configuration. This module
//! translates those family fields into the architecture-neutral beam request;
//! the actual cache reordering and probability search remain shared in
//! [`crate::generation`].

use burn::tensor::{Int, Tensor, TensorData, backend::Backend};
use serde::{Deserialize, Serialize};

use crate::{
    CausalLmInput, Error, Result,
    cache::CacheConfig,
    generation::{
        BeamSearchConfig, EarlyStopping, Seq2SeqBeamSearchOutput, Seq2SeqBeamSearchRequest,
        generate_seq2seq_beam_search,
    },
    models::config::TokenIds,
};

use super::T5ForConditionalGeneration;
use tokens::{TokenFault, single_token, token_list};

/// Verified conversion of configured token IDs.
mod tokens;

/// Family-level T5 beam controls; token IDs come from the loaded checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct T5BeamSearchOptions {
    /// Maximum number of tokens generated after T5's decoder-start token.
    pub max_new_tokens: usize,
    /// Number of decoder prefixes retained per source row.
    pub num_beams: usize,
    /// Number of ranked hypotheses returned per source row.
    pub num_return_sequences: usize,
    /// Exponent used to normalize cumulative log probability by output length.
    pub length_penalty: f64,
    /// When a source row stops searching, as Transformers' `early_stopping`.
    ///
    /// The default is [`EarlyStopping::Heuristic`], Transformers' `false` and
    /// the rule FLAN-T5's generation configuration selects.
    /// [`EarlyStopping::Eager`] (`true`) stops once a row has `num_beams`
    /// finished hypotheses, and [`EarlyStopping::Never`] (`"never"`) gives the
    /// result of searching every row to the length bound. Serialized as
    /// `true`, `false`, or `"never"`, so options saved with the former Boolean
    /// field still load.
    pub early_stopping: EarlyStopping,
}

impl Default for T5BeamSearchOptions {
    /// Returns common FLAN/T5 beam-search defaults.
    fn default() -> Self {
        Self {
            max_new_tokens: 64,
            num_beams: 4,
            num_return_sequences: 1,
            length_penalty: 1.0,
            early_stopping: EarlyStopping::Heuristic,
        }
    }
}

/// Generates ranked T5/FLAN/UL2 continuations using checkpoint token defaults.
///
/// The helper constructs a one-token decoder prompt and a cache whose fixed
/// batch is `source_batch * num_beams`. Each row holds the decoder-start token
/// plus every fed-back token; the final selected token is never decoded, so
/// the cache capacity is exactly `1 + max_new_tokens - 1 = max_new_tokens`.
/// Call
/// [`generate_seq2seq_beam_search`] directly when prefix-constrained decoding
/// needs a longer caller-supplied decoder prompt.
pub fn generate_t5_beam_search<B: Backend>(
    model: &T5ForConditionalGeneration<B>,
    source: CausalLmInput<B>,
    options: T5BeamSearchOptions,
) -> Result<Seq2SeqBeamSearchOutput> {
    let config = model.config();
    let decoder_start = config
        .decoder_start_token_id
        .ok_or_else(|| Error::Generation("T5 config has no decoder_start_token_id".into()))?;
    let decoder_start = token_to_u32(decoder_start, "decoder_start_token_id")?;
    let pad_token_id = one_token(config.pad_token_id.as_ref(), "pad_token_id")?;
    let eos_token_ids = configured(config.eos_token_id.as_ref(), "eos_token_id")?;
    let eos_token_ids = token_list(&eos_token_ids).map_err(|fault| match fault {
        TokenFault::Empty => {
            Error::Generation("T5 config eos_token_id list must not be empty".into())
        }
        fault => token_error(fault, "eos_token_id"),
    })?;
    let search = BeamSearchConfig {
        max_new_tokens: options.max_new_tokens,
        num_beams: options.num_beams,
        num_return_sequences: options.num_return_sequences,
        length_penalty: options.length_penalty,
        early_stopping: options.early_stopping,
        eos_token_ids,
        pad_token_id,
    };
    search.validate(config.vocab_size)?;
    let [batch, _] = source.token_ids.dims();
    let expanded_batch = batch
        .checked_mul(search.num_beams)
        .ok_or_else(|| Error::Generation("T5 beam batch overflows usize".into()))?;
    // The decoder-start prompt (one token) plus `max_new_tokens - 1` fed-back
    // tokens; `validate` guarantees `max_new_tokens >= 1`.
    let cache = CacheConfig::new(expanded_batch, search.max_new_tokens)
        .map_err(|error| Error::Generation(format!("invalid T5 beam cache geometry: {error}")))?;
    let device = source.token_ids.device();
    let decoder_prompt = CausalLmInput {
        token_ids: Tensor::<B, 2, Int>::from_data(
            TensorData::new(vec![i64::from(decoder_start); batch], [batch, 1]),
            &device,
        ),
        token_mask: None,
        position_ids: None,
    };
    generate_seq2seq_beam_search(
        model,
        Seq2SeqBeamSearchRequest {
            source,
            decoder_prompt,
            cache,
            search,
            vocabulary_size: config.vocab_size,
        },
    )
}

/// Extracts one unambiguous scalar token ID from a configuration field.
fn one_token(tokens: Option<&TokenIds>, field: &str) -> Result<u32> {
    single_token(&configured(tokens, field)?).map_err(|fault| token_error(fault, field))
}

/// Narrows a validated model token ID to the public generation domain.
fn token_to_u32(token: usize, field: &str) -> Result<u32> {
    single_token(&[token]).map_err(|fault| token_error(fault, field))
}

/// Returns the token IDs of a configuration field that must be present.
fn configured(tokens: Option<&TokenIds>, field: &str) -> Result<Vec<usize>> {
    tokens
        .map(|tokens| tokens.iter().collect())
        .ok_or_else(|| Error::Generation(format!("T5 config has no {field}")))
}

/// Names the configuration field whose token IDs generation cannot use.
fn token_error(fault: TokenFault, field: &str) -> Error {
    Error::Generation(match fault {
        TokenFault::Empty => format!("T5 config {field} list is empty"),
        TokenFault::Several => format!("T5 config {field} must contain exactly one token"),
        TokenFault::TooLarge(token) => {
            format!("T5 config {field} token {token} exceeds the u32 token-ID domain")
        }
    })
}

#[cfg(test)]
#[path = "generation_tests.rs"]
mod tests;
