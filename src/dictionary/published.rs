//! From published hook names to activation points.
//!
//! A dictionary is only meaningful at the activation it was trained on, which
//! its publisher names in the terms of the training software:
//!
//! | source | example | meaning |
//! | --- | --- | --- |
//! | TransformerLens (SAELens, Gemma Scope, circuit-tracer) | `blocks.8.hook_resid_pre` | a hook of its own model code |
//! | circuit-tracer (also SAELens) | `blocks.8.mlp.hook_in` | a hook that it adds around TransformerLens' MLP |
//! | Hugging Face modules (Gemma Scope 2) | `model.layers.12.self_attn.o_proj.input` | input or output of a module |
//! | Hugging Face modules (`sparsify`) | `layers.5.mlp` | output of a module; a transcoder also reads its input |
//! | Gemma Scope folders | `gemma-scope-2b-pt-mlp`, `layer_12/...` | kind of repository and layer |
//!
//! [`PublishedSite`] says what a name means. Whether this library has an equal
//! activation depends on the structure of the model's blocks, not on its name:
//! a feed-forward module followed by its own normalization outputs something
//! else than what reaches the residual stream. [`BlockLayout`] describes that
//! structure as data, and [`BlockLayout::site`] returns the equal
//! [`ActivationSite`] or an error that says why there is none. It never
//! returns a merely similar activation.
//!
//! Names follow TransformerLens 2.16.1 (commit `a634e5757cd2`) and the module
//! names of Hugging Face Transformers. Only `mlp.hook_in` and `mlp.hook_out`
//! come from circuit-tracer (commit `61bb62fea3e1`,
//! `replacement_model_transformerlens.py`); SAELens adds the first one too.

use core::{fmt, str::FromStr};

use crate::{
    Error, Result,
    architecture::{
        AttentionSpec, DecoderLayerSpec, DecoderSpec, FeedForwardSpec, MixerSpec, NormPlacement,
        NormalizationSpec,
    },
    intervention::{Layer, Stack},
};

use super::site::ActivationSite;

// Names.

/// Activation on which a dictionary was trained, independent of the naming scheme.
///
/// `L` is a zero-based layer index. Parse a hook name with
/// [`str::parse`], a module path with [`Self::from_module`], and a Gemma Scope
/// repository with [`Self::from_gemma_scope`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PublishedSite {
    /// Token embeddings, multiplied by the model's embedding scale but without
    /// learned positions: `hook_embed`.
    TokenEmbedding,
    /// Rows of the embedding matrix: output of the module `embed_tokens`.
    EmbeddingModule,
    /// Residual stream entering a block: `blocks.L.hook_resid_pre`, `layers.L.input`.
    ResidualPre(
        /// Layer.
        usize,
    ),
    /// Residual stream between a block's attention and its MLP: `blocks.L.hook_resid_mid`.
    ResidualMid(
        /// Layer.
        usize,
    ),
    /// Residual stream leaving a block: `blocks.L.hook_resid_post`, `layers.L.output`.
    ResidualPost(
        /// Layer.
        usize,
    ),
    /// Input of the attention module, after its normalization: `layers.L.self_attn.input`.
    AttentionInput(
        /// Layer.
        usize,
    ),
    /// Head outputs before the output projection: `blocks.L.attn.hook_z`,
    /// `layers.L.self_attn.o_proj.input`.
    AttentionHeads {
        /// Layer.
        layer: usize,
        /// One head, or all heads side by side.
        head: Option<usize>,
    },
    /// Output of the attention module, before any normalization of its own:
    /// `layers.L.self_attn.output`.
    AttentionModule(
        /// Layer.
        usize,
    ),
    /// What attention adds to the residual stream: `blocks.L.hook_attn_out`.
    AttentionContribution(
        /// Layer.
        usize,
    ),
    /// Output of the module named `post_attention_layernorm`.
    ///
    /// Blocks with an output normalization use the name for the attention's
    /// output; all others use it for the MLP's input.
    PostAttentionNorm(
        /// Layer.
        usize,
    ),
    /// Residual stream that the MLP's normalization reads: `blocks.L.hook_mlp_in`.
    MlpResidualInput(
        /// Layer.
        usize,
    ),
    /// The same stream normalized without learned scale: `blocks.L.ln2.hook_normalized`.
    MlpNormalizedInput(
        /// Layer.
        usize,
    ),
    /// Input of the MLP module, after its normalization: `blocks.L.mlp.hook_in`,
    /// `layers.L.mlp.input`, `layers.L.pre_feedforward_layernorm.output`.
    MlpInput(
        /// Layer.
        usize,
    ),
    /// Hidden MLP values before the nonlinearity: `blocks.L.mlp.hook_pre`.
    MlpPreActivation(
        /// Layer.
        usize,
    ),
    /// Hidden MLP values that the output projection reads: `blocks.L.mlp.hook_post`.
    MlpActivation(
        /// Layer.
        usize,
    ),
    /// Output of the MLP module, before any normalization of its own:
    /// `blocks.L.mlp.hook_out`, `layers.L.mlp.output`.
    MlpModule(
        /// Layer.
        usize,
    ),
    /// What the MLP adds to the residual stream: `blocks.L.hook_mlp_out`,
    /// `layers.L.post_feedforward_layernorm.output`.
    MlpContribution(
        /// Layer.
        usize,
    ),
}

/// Which side of a module a path refers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModuleSide {
    /// The module's first argument.
    Input,
    /// The module's (first) result.
    Output,
}

/// Error for a name outside the supported schemes.
fn unknown_name(name: &str, supported: &str) -> Error {
    Error::configuration(
        "dictionary.site",
        format!("`{name}` is not a known activation name; supported are {supported}"),
    )
}

/// Parses a decimal layer or head index without sign or leading zeros.
fn index(text: &str) -> Option<usize> {
    let canonical = text == "0" || !text.starts_with('0');
    (canonical && !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit()))
        .then(|| text.parse().ok())
        .flatten()
}

impl PublishedSite {
    /// The hook `suffix` of block `layer` in TransformerLens' naming.
    ///
    /// circuit-tracer configurations name hooks this way, without the
    /// `blocks.L.` prefix.
    ///
    /// # Errors
    ///
    /// Returns a configuration error that lists the supported hooks.
    pub fn from_block_hook(layer: usize, suffix: &str) -> Result<Self> {
        Ok(match suffix {
            "hook_resid_pre" => Self::ResidualPre(layer),
            "hook_resid_mid" => Self::ResidualMid(layer),
            "hook_resid_post" => Self::ResidualPost(layer),
            "hook_attn_out" => Self::AttentionContribution(layer),
            "attn.hook_z" => Self::AttentionHeads { layer, head: None },
            "hook_mlp_in" => Self::MlpResidualInput(layer),
            "ln2.hook_normalized" => Self::MlpNormalizedInput(layer),
            "mlp.hook_in" => Self::MlpInput(layer),
            "mlp.hook_pre" => Self::MlpPreActivation(layer),
            "mlp.hook_post" => Self::MlpActivation(layer),
            "mlp.hook_out" => Self::MlpModule(layer),
            "hook_mlp_out" => Self::MlpContribution(layer),
            _ => {
                return Err(unknown_name(
                    suffix,
                    "hook_resid_pre, hook_resid_mid, hook_resid_post, hook_attn_out, attn.hook_z, hook_mlp_in, ln2.hook_normalized, mlp.hook_in, mlp.hook_pre, mlp.hook_post, mlp.hook_out, and hook_mlp_out",
                ));
            }
        })
    }

    /// One side of a Hugging Face module, such as (`model.layers.5.mlp`, output).
    ///
    /// Blocks may be called `layers.L` or `h.L`, below any of the usual
    /// containers (`model`, `transformer`, `gpt_neox`, `language_model`).
    ///
    /// # Errors
    ///
    /// Returns a configuration error for another path or an untracked module.
    pub fn from_module(path: &str, side: ModuleSide) -> Result<Self> {
        let unknown = || {
            unknown_name(
                path,
                "`embed_tokens`, a block `layers.L` or `h.L`, and its modules `self_attn`, `attention`, `attn` (and their output projections), `mlp`, `input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm`, `ln_1`, and `ln_2`",
            )
        };
        let mut rest = path;
        while let Some((container, inner)) = rest.split_once('.') {
            if !matches!(
                container,
                "model" | "transformer" | "gpt_neox" | "language_model"
            ) {
                break;
            }
            rest = inner;
        }
        if rest == "embed_tokens" && side == ModuleSide::Output {
            return Ok(Self::EmbeddingModule);
        }
        let mut parts = rest.splitn(3, '.');
        let (Some("layers" | "h"), Some(layer)) = (parts.next(), parts.next().and_then(index))
        else {
            return Err(unknown());
        };
        Ok(match (parts.next(), side) {
            (None, ModuleSide::Input) => Self::ResidualPre(layer),
            (None, ModuleSide::Output) => Self::ResidualPost(layer),
            (Some("input_layernorm" | "ln_1"), ModuleSide::Output)
            | (Some("self_attn" | "attention" | "attn"), ModuleSide::Input) => {
                Self::AttentionInput(layer)
            }
            (Some("self_attn.o_proj" | "attention.dense" | "attn.c_proj"), ModuleSide::Input) => {
                Self::AttentionHeads { layer, head: None }
            }
            (
                Some(
                    "self_attn" | "attention" | "attn" | "self_attn.o_proj" | "attention.dense"
                    | "attn.c_proj",
                ),
                ModuleSide::Output,
            ) => Self::AttentionModule(layer),
            (Some("post_attention_layernorm"), ModuleSide::Output) => {
                Self::PostAttentionNorm(layer)
            }
            (Some("pre_feedforward_layernorm" | "ln_2"), ModuleSide::Output)
            | (Some("mlp"), ModuleSide::Input) => Self::MlpInput(layer),
            (Some("mlp"), ModuleSide::Output) => Self::MlpModule(layer),
            (Some("post_feedforward_layernorm"), ModuleSide::Output) => {
                Self::MlpContribution(layer)
            }
            _ => return Err(unknown()),
        })
    }

    /// Input and output activation of a Gemma Scope dictionary.
    ///
    /// Its `params.npz` files name no activation; the repository and the
    /// folder do. `repository` is, for example, `gemma-scope-2b-pt-res`, and
    /// `folder` a path below it such as `layer_12/width_16k/average_l0_82` or
    /// `embedding/width_4k/average_l0_6`. Autoencoders return the same
    /// activation twice.
    ///
    /// # Errors
    ///
    /// Returns a configuration error unless the repository name ends in
    /// `-res`, `-mlp`, `-att`, or `-transcoders` and the folder starts with a
    /// layer (or with `embedding`, for a residual autoencoder).
    pub fn from_gemma_scope(repository: &str, folder: &str) -> Result<(Self, Self)> {
        let name = repository.rsplit('/').next().unwrap_or(repository);
        let known = "repositories `gemma-scope-…` ending in `-res`, `-mlp`, `-att`, or `-transcoders`, with folders `layer_L/…`";
        let kind = name
            .starts_with("gemma-scope-")
            .then(|| name.rsplit('-').next())
            .flatten();
        let first = folder.split('/').next().unwrap_or(folder);
        if kind == Some("res") && first == "embedding" {
            return Ok((Self::TokenEmbedding, Self::TokenEmbedding));
        }
        let layer = first
            .strip_prefix("layer_")
            .and_then(index)
            .ok_or_else(|| unknown_name(folder, known))?;
        Ok(match kind {
            Some("res") => (Self::ResidualPost(layer), Self::ResidualPost(layer)),
            Some("mlp") => (Self::MlpContribution(layer), Self::MlpContribution(layer)),
            Some("att") => {
                let heads = Self::AttentionHeads { layer, head: None };
                (heads, heads)
            }
            Some("transcoders") => (
                Self::MlpNormalizedInput(layer),
                Self::MlpContribution(layer),
            ),
            _ => return Err(unknown_name(repository, known)),
        })
    }

    /// Selects one attention head, the meaning of SAELens' `hook_head_index`.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for an activation without a head axis.
    pub fn with_head(self, head: usize) -> Result<Self> {
        match self {
            Self::AttentionHeads { layer, .. } => Ok(Self::AttentionHeads {
                layer,
                head: Some(head),
            }),
            _ => Err(Error::configuration(
                "dictionary.site.head",
                format!("{self} has no head axis from which to select head {head}"),
            )),
        }
    }

    /// Whether the activation exists only in blocks with a feed-forward sublayer.
    const fn belongs_to_mlp(&self) -> bool {
        matches!(
            self,
            Self::MlpResidualInput(_)
                | Self::MlpNormalizedInput(_)
                | Self::MlpInput(_)
                | Self::MlpPreActivation(_)
                | Self::MlpActivation(_)
                | Self::MlpModule(_)
                | Self::MlpContribution(_)
        )
    }

    /// Whether the activation exists only in blocks with an attention sublayer.
    const fn belongs_to_attention(&self) -> bool {
        matches!(
            self,
            Self::AttentionInput(_)
                | Self::AttentionHeads { .. }
                | Self::AttentionModule(_)
                | Self::AttentionContribution(_)
        )
    }

    /// Layer of the activation, or `None` for embeddings.
    #[must_use]
    pub const fn layer(&self) -> Option<usize> {
        match self {
            Self::TokenEmbedding | Self::EmbeddingModule => None,
            Self::ResidualPre(layer)
            | Self::ResidualMid(layer)
            | Self::ResidualPost(layer)
            | Self::AttentionInput(layer)
            | Self::AttentionHeads { layer, .. }
            | Self::AttentionModule(layer)
            | Self::AttentionContribution(layer)
            | Self::PostAttentionNorm(layer)
            | Self::MlpResidualInput(layer)
            | Self::MlpNormalizedInput(layer)
            | Self::MlpInput(layer)
            | Self::MlpPreActivation(layer)
            | Self::MlpActivation(layer)
            | Self::MlpModule(layer)
            | Self::MlpContribution(layer) => Some(*layer),
        }
    }
}

impl FromStr for PublishedSite {
    /// Names the part of the text that is not understood.
    type Err = Error;

    /// Parses a TransformerLens hook or a module path that ends in `.input` or `.output`.
    ///
    /// A path without a side is refused, because it does not say which of the
    /// two activations it means; use [`PublishedSite::from_module`].
    fn from_str(name: &str) -> Result<Self> {
        if name == "hook_embed" {
            return Ok(Self::TokenEmbedding);
        }
        if let Some(rest) = name.strip_prefix("blocks.") {
            let parsed = rest
                .split_once('.')
                .and_then(|(layer, suffix)| Some((index(layer)?, suffix)));
            let Some((layer, suffix)) = parsed else {
                return Err(unknown_name(name, "`blocks.L.<hook>`"));
            };
            return Self::from_block_hook(layer, suffix);
        }
        if let Some(path) = name.strip_suffix(".input") {
            return Self::from_module(path, ModuleSide::Input);
        }
        if let Some(path) = name.strip_suffix(".output") {
            return Self::from_module(path, ModuleSide::Output);
        }
        Err(unknown_name(
            name,
            "TransformerLens hooks (`hook_embed`, `blocks.L.<hook>`) and module paths ending in `.input` or `.output`",
        ))
    }
}

impl fmt::Display for PublishedSite {
    /// Describes the activation in words.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let what = match self {
            Self::TokenEmbedding => return formatter.write_str("the token embedding"),
            Self::EmbeddingModule => return formatter.write_str("the embedding module's output"),
            Self::ResidualPre(_) => "the residual stream entering",
            Self::ResidualMid(_) => "the residual stream between attention and MLP of",
            Self::ResidualPost(_) => "the residual stream leaving",
            Self::AttentionInput(_) => "the attention input of",
            Self::AttentionHeads { head: None, .. } => "the attention head outputs of",
            Self::AttentionHeads {
                head: Some(head),
                layer,
            } => {
                return write!(
                    formatter,
                    "the output of attention head {head} of layer {layer}"
                );
            }
            Self::AttentionModule(_) => "the attention module's output of",
            Self::AttentionContribution(_) => "the attention contribution of",
            Self::PostAttentionNorm(_) => "the post-attention normalization of",
            Self::MlpResidualInput(_) => "the residual stream read by the MLP of",
            Self::MlpNormalizedInput(_) => "the normalized residual stream read by the MLP of",
            Self::MlpInput(_) => "the MLP input of",
            Self::MlpPreActivation(_) => "the MLP pre-activations of",
            Self::MlpActivation(_) => "the MLP activations of",
            Self::MlpModule(_) => "the MLP module's output of",
            Self::MlpContribution(_) => "the MLP contribution of",
        };
        write!(formatter, "{what} layer {}", self.layer().unwrap_or(0))
    }
}

// Structure.

/// Order in which a block's sublayers read the residual stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidualOrder {
    /// The MLP reads the residual stream after attention was added to it.
    Sequential,
    /// Attention and MLP read the same residual stream (GPT-J, Pythia).
    Parallel,
    /// The block has one sublayer (Nemotron-H): a feed-forward network, or a
    /// mixer if [`BlockLayout::mlp`] is [`MlpForm::Absent`].
    Single,
}

/// Position of a sublayer's own output normalization relative to its output point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputNorm {
    /// Sublayer outputs are added to the residual stream as they are.
    Absent,
    /// The model normalizes first and then emits `attention_output` and
    /// `mlp_output`, so the points are what the residual stream receives.
    BeforePoint,
    /// The model emits the module's own output and normalizes it afterwards,
    /// alone (`x + N(F(x))`) or together with the residual stream (`N(x + F(x))`).
    AfterPoint,
}

/// Structure of the feed-forward sublayer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MlpForm {
    /// `down(act(up(x)))`.
    Plain,
    /// `down(act(gate(x)) ⊙ up(x))`.
    Gated,
    /// Mixture of experts, without a single hidden activation.
    Experts,
    /// The block has no feed-forward sublayer.
    Absent,
}

/// Structure of the attention sublayer's output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeadForm {
    /// Head outputs go straight into the output projection.
    Direct,
    /// A gate multiplies the head outputs before the output projection.
    Gated,
    /// The mixer does not emit head outputs.
    Absent,
}

/// Contents of the stack's embedding point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingForm {
    /// Rows of the embedding matrix.
    Tokens,
    /// Rows of the embedding matrix, multiplied by a constant (Gemma) or
    /// scaled to unit root mean square (Muse Glimmer).
    ScaledTokens,
    /// Token embeddings plus learned position embeddings.
    TokensAndPositions,
}

/// Structure of a decoder block, as far as it decides what published names mean.
///
/// The library's causal models state theirs through [`BlockLayouts`]. For a
/// model of your own start from [`Self::pre_norm`] and change the fields that
/// differ, or derive the layout from a specification with [`Self::from_spec`].
///
/// ```
/// use transformers::{
///     architecture::NormalizationSpec,
///     dictionary::{BlockLayout, OutputNorm, PublishedSite},
///     intervention::Layer,
/// };
///
/// # fn main() -> transformers::Result<()> {
/// let norm = NormalizationSpec::Rms { epsilon: 1e-6, zero_centered: false };
/// let layout = BlockLayout::pre_norm(norm);
/// let published: PublishedSite = "blocks.8.hook_mlp_out".parse()?;
/// assert_eq!(layout.site(published)?, Layer::decoder(8).mlp_output().into());
///
/// // A block that normalizes MLP outputs after emitting them has no equal point.
/// let layout = BlockLayout { output_norm: OutputNorm::AfterPoint, ..layout };
/// assert!(layout.site(published).is_err());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BlockLayout {
    /// Order of the two sublayers.
    pub residual: ResidualOrder,
    /// Normalization of sublayer outputs.
    pub output_norm: OutputNorm,
    /// Normalization of the MLP's input, or `None` if the MLP reads the
    /// residual stream directly.
    pub mlp_norm: Option<NormalizationSpec>,
    /// Feed-forward structure.
    pub mlp: MlpForm,
    /// Attention output structure.
    pub heads: HeadForm,
    /// Contents of the embedding point.
    pub embedding: EmbeddingForm,
}

impl BlockLayout {
    /// A sequential block with input normalization only, a gated MLP, ungated
    /// heads, and unscaled token embeddings: Llama, Mistral, and Qwen3.
    #[must_use]
    pub const fn pre_norm(norm: NormalizationSpec) -> Self {
        Self {
            residual: ResidualOrder::Sequential,
            output_norm: OutputNorm::Absent,
            mlp_norm: Some(norm),
            mlp: MlpForm::Gated,
            heads: HeadForm::Direct,
            embedding: EmbeddingForm::Tokens,
        }
    }

    /// Layout of block `layer` of a composed model
    /// ([`ModularCausalLm`](crate::models::custom::ModularCausalLm)).
    ///
    /// # Errors
    ///
    /// Returns a configuration error for a layer outside the specification.
    pub fn from_spec(spec: &DecoderSpec, layer: usize) -> Result<Self> {
        let block = block_at(&spec.layers, layer)?;
        let embedding = match spec.embedding_scale {
            Some(_) => EmbeddingForm::ScaledTokens,
            None => EmbeddingForm::Tokens,
        };
        Ok(Self {
            embedding,
            ..Self::from_layer_spec(block)
        })
    }

    /// Layout of a composed block below an unscaled embedding.
    ///
    /// A composed block emits what the residual stream receives. A norm that follows
    /// the branch (`x + N(F(x))`) comes before the point, and one that follows the sum
    /// (`N(x + F(x))`) after it.
    #[must_use]
    pub fn from_layer_spec(spec: &DecoderLayerSpec) -> Self {
        let mlp = match &spec.feed_forward {
            FeedForwardSpec::Dense(_) | FeedForwardSpec::ClampedSwiGlu(_) => MlpForm::Gated,
            FeedForwardSpec::Ungated(_) => MlpForm::Plain,
            FeedForwardSpec::MixtureOfExperts(_)
            | FeedForwardSpec::ClampedMixtureOfExperts { .. } => MlpForm::Experts,
            FeedForwardSpec::None => MlpForm::Absent,
        };
        let reads_normalized = spec.norm_placement != NormPlacement::Post;
        Self {
            residual: ResidualOrder::Sequential,
            output_norm: match spec.norm_placement {
                NormPlacement::Pre => OutputNorm::Absent,
                NormPlacement::Sandwich => OutputNorm::BeforePoint,
                NormPlacement::Post => OutputNorm::AfterPoint,
            },
            mlp_norm: reads_normalized.then_some(spec.feed_forward_norm),
            mlp,
            heads: head_form(&spec.mixer),
            embedding: EmbeddingForm::Tokens,
        }
    }

    /// The activation of this library that equals a published one.
    ///
    /// Residual streams, module inputs, and module or residual contributions
    /// resolve to points. `hook_resid_mid`, `hook_mlp_in`, and
    /// `ln2.hook_normalized` have no point of their own and resolve to sites
    /// computed from the block's input and its attention output. The last two
    /// are read-only: publishers' edits there reach only the MLP, while the
    /// points also carry the residual stream of all later layers.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when no equal activation exists for this
    /// layout. The message says which activation is closest, so that you can
    /// decide whether using it is acceptable.
    pub fn site(&self, published: PublishedSite) -> Result<ActivationSite> {
        let point = published.layer().map(Layer::decoder);
        let layer = point.unwrap_or(Layer::decoder(0));
        let missing = |reason: &str| {
            Err(Error::configuration(
                "dictionary.site",
                format!("no activation point equals {published}: {reason}"),
            ))
        };
        if published.belongs_to_mlp() && self.mlp == MlpForm::Absent {
            return missing("the block has no feed-forward sublayer");
        }
        let single = self.residual == ResidualOrder::Single;
        if published.belongs_to_attention() && single && self.mlp != MlpForm::Absent {
            return missing("the block has no attention sublayer");
        }
        Ok(match published {
            PublishedSite::TokenEmbedding => match self.embedding {
                EmbeddingForm::Tokens | EmbeddingForm::ScaledTokens => {
                    Stack::Decoder.embedding().into()
                }
                EmbeddingForm::TokensAndPositions => {
                    return missing(
                        "the embedding point already contains the learned position embeddings",
                    );
                }
            },
            PublishedSite::EmbeddingModule => match self.embedding {
                EmbeddingForm::Tokens => Stack::Decoder.embedding().into(),
                EmbeddingForm::ScaledTokens => {
                    return missing("the embedding point holds the scaled embeddings");
                }
                EmbeddingForm::TokensAndPositions => {
                    return missing(
                        "the embedding point already contains the learned position embeddings",
                    );
                }
            },
            PublishedSite::ResidualPre(_) => layer.residual_pre().into(),
            PublishedSite::ResidualPost(_) => layer.residual_post().into(),
            PublishedSite::ResidualMid(_) => match self.residual {
                ResidualOrder::Sequential => return self.residual_mid(published, layer),
                ResidualOrder::Parallel => {
                    return missing("attention and MLP read the same residual stream in parallel");
                }
                ResidualOrder::Single => return missing("the block has a single sublayer"),
            },
            PublishedSite::AttentionInput(_) => layer.attention_input().into(),
            PublishedSite::AttentionHeads { head, .. } => {
                let context = layer.self_attention().head_context();
                match (self.heads, head) {
                    (HeadForm::Direct, Some(head)) => ActivationSite::head(context, head),
                    (HeadForm::Direct, None) => ActivationSite::heads(context),
                    (HeadForm::Gated, _) => {
                        return missing(
                            "a gate multiplies the head outputs after `head_context` and before the output projection",
                        );
                    }
                    (HeadForm::Absent, _) => {
                        return missing("the mixer does not emit head outputs");
                    }
                }
            }
            PublishedSite::AttentionModule(_) => match self.output_norm {
                OutputNorm::Absent | OutputNorm::AfterPoint => layer.attention_output().into(),
                OutputNorm::BeforePoint => {
                    return missing("`attention_output` is taken after the output normalization");
                }
            },
            PublishedSite::AttentionContribution(_) => match self.output_norm {
                OutputNorm::Absent | OutputNorm::BeforePoint => layer.attention_output().into(),
                OutputNorm::AfterPoint => {
                    return missing("`attention_output` is taken before the output normalization");
                }
            },
            PublishedSite::PostAttentionNorm(_) if single => {
                return missing("the block has a single sublayer");
            }
            PublishedSite::PostAttentionNorm(_) => {
                return self.site(match self.output_norm {
                    OutputNorm::Absent => PublishedSite::MlpInput(layer.index()),
                    _ => PublishedSite::AttentionContribution(layer.index()),
                });
            }
            PublishedSite::MlpResidualInput(_) => return self.mlp_residual(published, layer),
            PublishedSite::MlpNormalizedInput(_) => match self.mlp_norm {
                Some(norm @ NormalizationSpec::Rms { .. }) => {
                    return self.mlp_residual(published, layer)?.normalized(norm);
                }
                Some(NormalizationSpec::Layer { .. }) => {
                    return missing(
                        "it depends on whether TransformerLens folded the LayerNorm weights. Folded (its default): `ActivationSite::residual_mid(layer).normalized(norm)`; not folded: `mlp_input`",
                    );
                }
                None => return missing("the MLP reads the residual stream without normalization"),
            },
            PublishedSite::MlpInput(_) => layer.mlp_input().into(),
            PublishedSite::MlpPreActivation(_) => match self.mlp {
                MlpForm::Plain | MlpForm::Gated => layer.mlp_pre_activation().into(),
                _ => return missing("every expert has its own hidden activation"),
            },
            PublishedSite::MlpActivation(_) => match self.mlp {
                MlpForm::Plain => layer.mlp_activation().into(),
                MlpForm::Gated => {
                    return missing(
                        "it is the product of the gated MLP's two branches, and `mlp_activation` is only the gate",
                    );
                }
                _ => return missing("every expert has its own hidden activation"),
            },
            PublishedSite::MlpModule(_) => match self.output_norm {
                OutputNorm::Absent | OutputNorm::AfterPoint => layer.mlp_output().into(),
                OutputNorm::BeforePoint => {
                    return missing("`mlp_output` is taken after the output normalization");
                }
            },
            PublishedSite::MlpContribution(_) => match self.output_norm {
                OutputNorm::Absent | OutputNorm::BeforePoint => layer.mlp_output().into(),
                OutputNorm::AfterPoint => {
                    return missing("`mlp_output` is taken before the output normalization");
                }
            },
        })
    }

    /// The residual stream after a sequential block's attention.
    fn residual_mid(&self, published: PublishedSite, layer: Layer) -> Result<ActivationSite> {
        if self.output_norm == OutputNorm::AfterPoint {
            return Err(Error::configuration(
                "dictionary.site",
                format!(
                    "no activation point equals {published}: a normalization follows `attention_output`, so the residual stream is not the block's input plus that activation"
                ),
            ));
        }
        Ok(ActivationSite::residual_mid(layer))
    }

    /// The residual stream that the MLP, or its normalization, reads.
    fn mlp_residual(&self, published: PublishedSite, layer: Layer) -> Result<ActivationSite> {
        Ok(match (self.residual, self.mlp_norm) {
            // Without a normalization the MLP's own input is that stream.
            (_, None) => layer.mlp_input().into(),
            (ResidualOrder::Parallel | ResidualOrder::Single, Some(_)) => {
                ActivationSite::from(layer.residual_pre()).read_only()
            }
            (ResidualOrder::Sequential, Some(_)) => {
                self.residual_mid(published, layer)?.read_only()
            }
        })
    }
}

/// Description of every block of a model, by layer.
///
/// The causal families of the library implement it, as do
/// [`AutoCausalLm`](crate::AutoCausalLm) and
/// [`LoadedModel`](crate::LoadedModel). A [`DecoderSpec`] describes the model
/// composed from it, and a [`BlockLayout`] a model whose blocks are all alike.
/// Implement it for your own model to attach published dictionaries to it.
///
/// ```
/// # use burn::backend::Flex;
/// # use transformers::{AutoCausalLm, Result, intervention::Layer};
/// use transformers::dictionary::BlockLayouts;
///
/// # fn main() -> Result<()> {
/// # let json = r#"{"model_type": "llama", "vocab_size": 16, "hidden_size": 8,
/// #     "intermediate_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2,
/// #     "num_key_value_heads": 1, "head_dim": 4, "max_position_embeddings": 16}"#;
/// # let model = AutoCausalLm::<Flex<f32, i32>>::from_config_json(json, &Default::default())?;
/// let site = model.published_site("blocks.1.hook_mlp_out".parse()?)?;
/// assert_eq!(site, Layer::decoder(1).mlp_output().into());
/// // The model has two layers.
/// assert!(model.published_site("blocks.2.hook_mlp_out".parse()?).is_err());
/// # Ok(())
/// # }
/// ```
pub trait BlockLayouts {
    /// Layout of decoder block `layer`.
    ///
    /// # Errors
    ///
    /// Returns a configuration error if the model has no such layer.
    fn block_layout(&self, layer: usize) -> Result<BlockLayout>;

    /// The activation of this model that equals a published one.
    ///
    /// Embeddings resolve through the first block's layout.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::block_layout`] and [`BlockLayout::site`].
    fn published_site(&self, published: PublishedSite) -> Result<ActivationSite> {
        self.block_layout(published.layer().unwrap_or(0))?
            .site(published)
    }
}

impl BlockLayouts for BlockLayout {
    /// The same layout for every layer.
    fn block_layout(&self, _layer: usize) -> Result<BlockLayout> {
        Ok(*self)
    }
}

impl BlockLayouts for DecoderSpec {
    /// Derives the layout as [`BlockLayout::from_spec`] does.
    fn block_layout(&self, layer: usize) -> Result<BlockLayout> {
        BlockLayout::from_spec(self, layer)
    }
}

/// Selects a block's description, naming the problem if the model has no such layer.
pub(crate) fn block_at<T>(blocks: &[T], layer: usize) -> Result<&T> {
    blocks.get(layer).ok_or_else(|| {
        Error::configuration(
            "dictionary.layout.layer",
            format!(
                "layer {layer} does not exist; the model has {}",
                blocks.len()
            ),
        )
    })
}

/// Attention output structure of a composed mixer.
fn head_form(mixer: &MixerSpec) -> HeadForm {
    let form = |attention: &AttentionSpec| {
        if attention.output_gate {
            HeadForm::Gated
        } else {
            HeadForm::Direct
        }
    };
    match mixer {
        MixerSpec::Attention(attention) => form(attention),
        MixerSpec::SlidingAttention(sliding) => form(&sliding.attention),
        MixerSpec::AttentionWithOptions { attention, .. } => form(attention),
        MixerSpec::Mla(_) => HeadForm::Direct,
        MixerSpec::DifferentialAttention(_) | MixerSpec::DeltaNet { .. } | MixerSpec::Mamba2(_) => {
            HeadForm::Absent
        }
    }
}

#[cfg(test)]
#[path = "published_tests.rs"]
mod tests;
