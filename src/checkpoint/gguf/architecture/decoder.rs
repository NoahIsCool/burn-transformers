//! Settings that the decoders of all architectures share.

use serde_json::{Map, Value, json};

use super::{Fields, Geometry};
use crate::{
    checkpoint::Result,
    models::config::{MAX_EXPERTS, MAX_LAYERS},
};

/// Sizes that every imported decoder states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Decoder {
    /// Blocks of the model, without those of a draft head.
    pub(super) layers: u64,
    /// Blocks of the draft head, which follow them.
    pub(super) draft_layers: u64,
    /// Rows of the token embedding.
    pub(super) vocabulary: u64,
    /// Longest sequence that the model was made for.
    pub(super) context: u64,
    /// Width of the residual stream.
    pub(super) width: u64,
    /// Query heads.
    pub(super) heads: u64,
    /// Width of one query head and of one key head.
    pub(super) head_width: u64,
    /// Whether the output layer is the token embedding.
    pub(super) tied: bool,
}

impl Decoder {
    /// Reads the shared settings of a causal decoder without a draft head.
    pub(super) fn read(fields: &mut Fields<'_>) -> Result<Self> {
        fields.only_count(
            "nextn_predict_layers",
            0,
            "draft (multi-token prediction) blocks are not supported",
        )?;
        Self::read_with_draft(fields)
    }

    /// Reads the shared settings of a causal decoder.
    ///
    /// The vocabulary size is the number of embedding rows. llama.cpp requires
    /// the token list to have that length, and so does this import. The number
    /// of blocks is bounded because per-block lists are made from it.
    pub(super) fn read_with_draft(fields: &mut Fields<'_>) -> Result<Self> {
        /// Number of blocks, including those of the draft head.
        const BLOCKS: &str = "block_count";
        let blocks = fields.count(BLOCKS)?;
        if blocks > MAX_LAYERS as u64 {
            return Err(fields.invalid(BLOCKS, format!("{blocks} exceeds {MAX_LAYERS}")));
        }
        let draft_layers = fields.optional_count("nextn_predict_layers")?.unwrap_or(0);
        let Some(layers) = blocks.checked_sub(draft_layers).filter(|&count| count > 0) else {
            return Err(fields.invalid(
                BLOCKS,
                format!("{blocks} blocks, of which {draft_layers} form a draft head, are no model"),
            ));
        };
        if fields.optional_flag("attention.causal")? == Some(false) {
            return Err(fields.unsupported("attention to later positions is not supported"));
        }
        fields.only_count(
            "pooling_type",
            0,
            "pooled (embedding) outputs are not supported",
        )?;

        let width = fields.count("embedding_length")?;
        let vocabulary = match fields.shape("token_embd.weight")? {
            &[rows, columns] if columns == width => rows,
            shape => {
                return Err(fields.invalid(
                    "embedding_length",
                    format!("it is {width}, but the token embedding has the shape {shape:?}"),
                ));
            }
        };
        if let Some(declared) = fields.optional_count("vocab_size")?
            && declared != vocabulary
        {
            return Err(fields.invalid(
                "vocab_size",
                format!("it is {declared}, but the token embedding has {vocabulary} rows"),
            ));
        }

        /// Number of attention heads.
        const HEADS: &str = "attention.head_count";
        let heads = fields.uniform_count(HEADS, blocks)?;
        let heads = fields.required(HEADS, heads)?;
        let head_width = match fields.optional_count("attention.key_length")? {
            Some(head_width) => head_width,
            None => width.checked_div(heads).unwrap_or(0),
        };
        Ok(Self {
            layers,
            draft_layers,
            vocabulary,
            context: fields.count("context_length")?,
            width,
            heads,
            head_width,
            tied: !fields.has("output.weight"),
        })
    }

    /// Number of all blocks, which is the length of per-block arrays.
    pub(super) const fn blocks(&self) -> u64 {
        self.layers + self.draft_layers
    }

    /// Reads the number of key and value heads, by default that of query heads.
    pub(super) fn key_value_heads(&self, fields: &mut Fields<'_>) -> Result<u64> {
        let heads = fields.uniform_count("attention.head_count_kv", self.blocks())?;
        Ok(heads.unwrap_or(self.heads))
    }

    /// Requires value heads as wide as key heads, the only layout of most families.
    pub(super) fn equal_value_width(&self, fields: &mut Fields<'_>) -> Result<()> {
        let width = fields.optional_count("attention.value_length")?;
        let expected = self.head_width;
        match width.unwrap_or(expected) {
            width if width == expected => Ok(()),
            width => Err(fields.unsupported(format!(
                "value heads of width {width} next to key heads of width {expected}"
            ))),
        }
    }

    /// Reads the width of the feed-forward layers, which must all be equal.
    pub(super) fn feed_forward(&self, fields: &mut Fields<'_>) -> Result<u64> {
        /// Width of the feed-forward layers.
        const WIDTH: &str = "feed_forward_length";
        let width = fields.uniform_count(WIDTH, self.blocks())?;
        fields.required(WIDTH, width)
    }

    /// Returns the sizes that the rules for ordinary attention use.
    pub(super) fn geometry(&self, key_value_heads: u64) -> Geometry {
        Geometry {
            layers: self.layers,
            draft_layers: self.draft_layers,
            heads: self.heads,
            key_value_heads,
            head_width: self.head_width,
            value_width: self.head_width,
            ..Geometry::default()
        }
    }

    /// Starts a configuration with the settings that all families spell alike.
    pub(super) fn config(&self, model_type: &str) -> Map<String, Value> {
        object(json!({
            "model_type": model_type,
            "vocab_size": self.vocabulary,
            "hidden_size": self.width,
            "num_hidden_layers": self.layers,
            "num_attention_heads": self.heads,
            "max_position_embeddings": self.context,
            "tie_word_embeddings": self.tied,
        }))
    }
}

/// Returns the entries of a JSON object.
pub(super) fn object(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(entries) => entries,
        _ => Map::new(),
    }
}

/// Reads the number of experts of a mixture.
///
/// It is bounded because every expert gets its own original tensors.
pub(super) fn experts(fields: &mut Fields<'_>) -> Result<u64> {
    /// Number of routed experts.
    const COUNT: &str = "expert_count";
    let experts = fields.count(COUNT)?;
    if experts == 0 {
        return Err(fields.invalid(COUNT, "a mixture needs experts"));
    }
    if experts > MAX_EXPERTS as u64 {
        return Err(fields.invalid(COUNT, format!("{experts} exceeds {MAX_EXPERTS}")));
    }
    Ok(experts)
}

/// Reads the factor of the weights with which experts are combined.
///
/// llama.cpp reads zero, which old converters wrote, as "not stated".
pub(super) fn expert_scale(fields: &mut Fields<'_>) -> Result<Option<f64>> {
    let scale = fields.optional_number("expert_weights_scale")?;
    Ok(scale.filter(|&scale| scale != 0.0))
}

/// Router scores that a mixture of experts can use, as the format counts them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Gating {
    /// Probabilities over all experts.
    Softmax,
    /// An independent probability for every expert.
    Sigmoid,
}

/// Reads the router's scoring function, if the file states it.
pub(super) fn gating(fields: &mut Fields<'_>) -> Result<Option<Gating>> {
    match fields.optional_count("expert_gating_func")? {
        // Zero is llama.cpp's "not stated".
        None | Some(0) => Ok(None),
        Some(1) => Ok(Some(Gating::Softmax)),
        Some(2) => Ok(Some(Gating::Sigmoid)),
        Some(other) => Err(fields.unsupported(format!(
            "router scoring function {other} is neither softmax nor sigmoid"
        ))),
    }
}

/// Returns which of `blocks` attention layers use a sliding window.
///
/// The file states one value per block or a period `p`: every `p`-th layer
/// then sees the whole context, and a period of zero lets every layer slide.
/// Without either, the default period is an assumption about `layer_types`.
pub(super) fn sliding_layers(
    fields: &mut Fields<'_>,
    blocks: u64,
    default_period: u64,
) -> Result<Vec<bool>> {
    /// Pattern of sliding and global layers.
    const PATTERN: &str = "attention.sliding_window_pattern";
    if fields.is_array(PATTERN) {
        let sliding = fields.flags(PATTERN, blocks)?;
        return fields.required(PATTERN, sliding);
    }
    let period = fields.optional_count(PATTERN)?;
    let period = fields.or_assume("layer_types", period, default_period);
    Ok((0..blocks)
        .map(|block| period == 0 || block % period + 1 < period)
        .collect())
}

/// Names the attention of every layer as `layer_types` does.
pub(super) fn layer_types(sliding: &[bool]) -> Vec<&'static str> {
    sliding
        .iter()
        .map(|&sliding| {
            if sliding {
                "sliding_attention"
            } else {
                "full_attention"
            }
        })
        .collect()
}

/// Rotary base of llama.cpp and of most families without a stated one.
pub(super) const DEFAULT_THETA: f64 = 10_000.0;

/// Path of the rotary embedding in the configuration of most families.
pub(super) const ROPE: &str = "rope_parameters";

/// Reads the rotary embedding of `width` dimensions as the object at the path
/// `at` of the configuration, which is [`ROPE`] or a part of it.
///
/// llama.cpp's defaults apply: no scaling, base 10,000, and for `YaRN` the
/// model's context as the original one. Its slopes and magnitudes have the
/// same defaults as in Hugging Face, so they are stated only if the file does.
///
/// The converter writes nothing for a scaling that llama.cpp does not know,
/// such as dynamic NTK, and it has no entry for the two parameters from which
/// `YaRN`'s magnitude can follow. So the absence of a scaling and of these
/// parameters are assumptions, like the default base.
pub(super) fn rope_parameters(
    fields: &mut Fields<'_>,
    at: &str,
    width: u64,
    context: u64,
) -> Result<Map<String, Value>> {
    if let Some(dimensions) = fields.optional_count("rope.dimension_count")?
        && dimensions != width
    {
        return Err(fields.unsupported(format!(
            "rotary embedding of {dimensions} dimensions in heads of width {width}"
        )));
    }
    let theta = fields.optional_number("rope.freq_base")?;
    let theta = fields.or_assume(format!("{at}.rope_theta"), theta, DEFAULT_THETA);
    let mut rope = scaling(fields, at, context)?;
    rope.insert("rope_theta".into(), json!(theta));
    Ok(rope)
}

/// Reads the scaling of a rotary embedding, without its base.
///
/// Only `YaRN` uses the original context, so elsewhere that entry has no
/// effect. Its other settings are read for `YaRN` only, which makes them an
/// error elsewhere.
fn scaling(fields: &mut Fields<'_>, at: &str, context: u64) -> Result<Map<String, Value>> {
    /// Context of the model before it was extended.
    const ORIGINAL_CONTEXT: &str = "rope.scaling.original_context_length";
    let kind = fields.optional_text("rope.scaling.type")?;
    let factor = fields.optional_number("rope.scaling.factor")?;
    // The name of the factor before the scaling had a type.
    let factor = factor.or(fields.optional_number("rope.scale_linear")?);
    if kind.is_none() && factor.is_none() {
        fields.assume(format!("{at}.rope_type"));
    }
    // llama.cpp reads zero as "not scaled".
    let factor = factor.filter(|&factor| factor != 0.0);
    fields.only_number(
        "rope.scaling.attn_factor",
        1.0,
        "a magnitude factor of the rotary embedding is not supported",
    )?;
    match (kind.unwrap_or("linear"), factor) {
        ("none", _) | ("linear", None | Some(1.0)) => {
            fields.without_effect(ORIGINAL_CONTEXT);
            Ok(object(json!({ "rope_type": "default" })))
        }
        ("linear", Some(factor)) => {
            fields.without_effect(ORIGINAL_CONTEXT);
            Ok(object(json!({ "rope_type": "linear", "factor": factor })))
        }
        ("yarn", factor) => {
            let original = fields.optional_count(ORIGINAL_CONTEXT)?;
            fields.only_number(
                "rope.scaling.yarn_ext_factor",
                1.0,
                "partial extrapolation in YaRN is not supported",
            )?;
            let mut rope = object(json!({
                "rope_type": "yarn",
                "factor": factor.unwrap_or(1.0),
                "original_max_position_embeddings": original.unwrap_or(context),
            }));
            for (key, name) in [
                ("rope.scaling.yarn_attn_factor", "attention_factor"),
                ("rope.scaling.yarn_beta_fast", "beta_fast"),
                ("rope.scaling.yarn_beta_slow", "beta_slow"),
            ] {
                if let Some(number) = fields.optional_number(key)? {
                    rope.insert(name.into(), json!(number));
                }
            }
            if !rope.contains_key("attention_factor") {
                for name in ["mscale", "mscale_all_dim"] {
                    fields.assume(format!("{at}.{name}"));
                }
            }
            if let Some(truncate) = fields.optional_flag("rope.scaling.yarn_truncate")? {
                rope.insert("truncate".into(), json!(truncate));
            }
            Ok(rope)
        }
        (other, _) => Err(fields.unsupported(format!(
            "`{other}` scaling of the rotary embedding is not supported"
        ))),
    }
}

#[cfg(test)]
#[path = "decoder_tests.rs"]
mod tests;
