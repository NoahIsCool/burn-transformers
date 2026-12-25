//! Multi-latent-attention and sparse-expert topology of DeepSeek-V2 and DeepSeek-V3.
//!
//! One configuration type covers both generations (`model_type` `deepseek_v2`
//! and `deepseek_v3`), because they build the same graph. DeepSeek-V3, V3.1,
//! R1, and Moonlight differ in how a token chooses its experts: independent
//! sigmoid scores, a learned correction bias that only selects, and groups
//! that are ranked by the sum of their two best scores. A V3 file also has its
//! own defaults, see [`DeepseekV2Config::deepseek_v3`]. It is refused where
//! DeepSeek's own code and Transformers would compute different things from it.
//! `ARCHITECTURE_COMPATIBILITY.md` lists these settings.
//!
//! Multi-latent attention (MLA) compresses the cached key/value representation to
//! `kv_lora_rank`, then expands it into a content subspace of width
//! `qk_nope_head_dim` and a rotary subspace of width `qk_rope_head_dim`. Queries may
//! use the analogous `q_lora_rank` bottleneck or a direct projection. These ranks
//! must remain explicit: inferring ordinary QKV shapes from `hidden_size` would load
//! valid DeepSeek weights into the wrong matrices.
//!
//! # Numeric types
//!
//! The correction bias of V3's experts is an F32 parameter under every
//! [`DTypePolicy`](crate::checkpoint::DTypePolicy), as in both references.
//! Moonlight stores it in BF16, like its other weights. It therefore needs
//! [`DTypePolicy::Auto`](crate::checkpoint::DTypePolicy::Auto), the default, or
//! [`DTypePolicy::Cast`](crate::checkpoint::DTypePolicy::Cast).
//! [`DTypePolicy::Preserve`](crate::checkpoint::DTypePolicy::Preserve) never
//! converts a tensor and refuses this file.

use serde::{Deserialize, Serialize};

mod adapter;
/// Strict tensor inventory and mapping derived from the validated DeepSeek topology.
mod checkpoint;
/// Streamed installation of validated DeepSeek tensors into Burn parameters.
mod load;
/// DeepSeek-specific composition of the shared latent-attention primitives.
pub mod mla;
// Executable DeepSeek decoder blocks, language-model graph, and compressed decode state;
// the module documents itself with `//!` so its intra-doc links resolve there.
pub mod model;
// Dependency-free schedule, routing, and latent-cache arithmetic (Verus-verified);
// the module documents itself with `//!` so its intra-doc links resolve there.
pub(crate) mod plan;
// The keys of a `config.json` and the defaults of its `model_type`;
// the module documents itself with `//!` so its intra-doc links resolve there.
mod serialized;

pub use checkpoint::{DeepseekV2CheckpointContract, DeepseekV2CheckpointOptions};
pub use load::{DeepseekV2CheckpointLoadError, DeepseekV2LoadError};
pub use model::{
    DeepseekV2DecodeState, DeepseekV2DecoderLayer, DeepseekV2ForCausalLm, DeepseekV2Model,
    MlaExecutionPath,
};

use super::config::{
    ConfigError, ModelConfig, RopeParameters, RopeType, TokenIds, Validate,
    checkpoint_tensor_count, divisible, expert_count, layer_count, model_type, nonzero,
    positive_finite, probability, token_ids, yarn_mscale,
};

/// `model_type` of DeepSeek-V2 and V2.5.
const V2: &str = "deepseek_v2";
/// `model_type` of DeepSeek-V3, V3.1, R1, and Moonlight.
const V3: &str = "deepseek_v3";

/// Function used to convert router logits into expert weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeepseekScoringFunction {
    /// Exponential normalization across all experts.
    #[serde(rename = "softmax")]
    Softmax,
    /// Independent logistic scores (DeepSeek-V3).
    #[serde(rename = "sigmoid")]
    Sigmoid,
}

/// Algorithm used to restrict expert selection to routing groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeepseekTopKMethod {
    /// Global top-k expert selection; `gready` accepts the upstream historic typo.
    #[serde(rename = "greedy", alias = "gready")]
    Greedy,
    /// Select top groups, then select experts only from those groups.
    #[serde(rename = "group_limited_greedy")]
    GroupLimitedGreedy,
    /// Bias-corrected group routing (DeepSeek-V3).
    #[serde(rename = "noaux_tc")]
    NoAuxTc,
}

/// Text-decoder topology of DeepSeek-V2 and DeepSeek-V3.
///
/// A key that a file leaves out takes the default of the file's own
/// `model_type`: [`Self::default`] or [`Self::deepseek_v3`].
///
/// A stack may consist of dense blocks only: `first_k_dense_replace` then
/// reaches the number of layers. The keys about experts and their selection are
/// not checked in that case, because nothing reads them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "serialized::SerializedConfig")]
pub struct DeepseekV2Config {
    /// Hugging Face model discriminator, `deepseek_v2` or `deepseek_v3`.
    pub model_type: String,
    /// Vocabulary and embedding row count.
    pub vocab_size: usize,
    /// Residual-stream width.
    pub hidden_size: usize,
    /// Dense SwiGLU hidden width in the initial dense layers.
    pub intermediate_size: usize,
    /// Hidden width of every routed and shared expert.
    pub moe_intermediate_size: usize,
    /// Number of causal decoder blocks.
    pub num_hidden_layers: usize,
    /// Number of draft (multi-token prediction) layers stored behind the decoder blocks.
    ///
    /// They belong to a speculative decoder and not to the language model, so
    /// they are not built. A checkpoint that declares them may contain their
    /// tensors, which are then skipped.
    pub num_nextn_predict_layers: usize,
    /// Number of query heads after MLA expansion.
    pub num_attention_heads: usize,
    /// Compatibility count for non-MLA grouped-query attention.
    ///
    /// Latent attention has one key and value head for every query head, so a
    /// `deepseek_v3` file must state that number here.
    pub num_key_value_heads: usize,
    /// Number of shared experts evaluated for every token.
    ///
    /// A stated `null` is read as 0, like that of [`Self::n_routed_experts`]
    /// and [`Self::num_experts_per_tok`]. All three must be nonzero if a layer
    /// has experts.
    pub n_shared_experts: usize,
    /// Total bank of routed experts; 0 or `null` in a file for a model without experts.
    pub n_routed_experts: usize,
    /// Number of processes that share the experts; only 1 is supported.
    pub ep_size: usize,
    /// Multiplier applied after combining routed expert outputs.
    pub routed_scaling_factor: f64,
    /// Rank of the compressed key/value latent cached per token.
    pub kv_lora_rank: usize,
    /// Optional query bottleneck; `None` means a direct query projection.
    pub q_lora_rank: Option<usize>,
    /// Per-head query/key channels that do not receive RoPE.
    pub qk_nope_head_dim: usize,
    /// Per-head query/key channels that receive RoPE.
    pub qk_rope_head_dim: usize,
    /// Per-head value width, independent of total query/key width.
    pub v_head_dim: usize,
    /// Router's top-k/group-selection method.
    pub topk_method: DeepseekTopKMethod,
    /// Number of equally sized expert groups, or `None` when the file states none.
    ///
    /// Only the group-limited methods read the groups. A greedy file may
    /// therefore leave them out or write `null`, which is what Transformers
    /// saves for its own default. An absent key of a `deepseek_v2` file does
    /// not take the V2-Lite preset: a group-limited file that lacks its groups
    /// must be refused, not run with a single group, which would be plain
    /// greedy selection.
    pub n_group: Option<usize>,
    /// Number of groups eligible for a token under group-limited routing.
    ///
    /// Absent and `null` keys mean the same as for [`Self::n_group`]. It cannot
    /// exceed that count when the file states one.
    pub topk_group: Option<usize>,
    /// Routed experts selected per token.
    ///
    /// The weight of a single expert is its score times
    /// [`Self::routed_scaling_factor`]. A V3 file that also asks for
    /// [`Self::norm_topk_prob`] is refused, because its two references disagree:
    /// DeepSeek's code leaves this weight alone, and Transformers divides it by
    /// itself.
    pub num_experts_per_tok: usize,
    /// Frequency of MoE blocks after the initial dense prefix.
    pub moe_layer_freq: usize,
    /// Number of shallow blocks forced to use dense SwiGLU.
    ///
    /// No block has experts if this number reaches [`Self::num_hidden_layers`].
    pub first_k_dense_replace: usize,
    /// Whether selected route weights are normalized after top-k.
    ///
    /// With V3's routing it cannot be combined with one expert per token (see
    /// [`Self::num_experts_per_tok`]).
    pub norm_topk_prob: bool,
    /// Router scoring function.
    pub scoring_func: DeepseekScoringFunction,
    /// Training-only auxiliary routing loss multiplier.
    pub aux_loss_alpha: f64,
    /// Whether auxiliary balance is computed independently per sequence.
    pub seq_aux: bool,
    /// Dense/expert gate activation.
    pub hidden_act: String,
    /// Maximum indexed sequence length.
    pub max_position_embeddings: usize,
    /// New-weight initialization standard deviation.
    pub initializer_range: f64,
    /// Epsilon of the norms before attention, before the feed-forward part, and at the end.
    ///
    /// The norms of the compressed query and of the compressed key/value do not
    /// read it. Their epsilon is always 1e-6, as in both references. Version 0.1
    /// of this crate used `rms_norm_eps` there too, which gave other logits for
    /// a file that states another value than 1e-6.
    pub rms_norm_eps: f64,
    /// Whether inference maintains attention caches.
    pub use_cache: bool,
    /// Legacy tensor-parallel conversion factor.
    pub pretraining_tp: usize,
    /// Whether input embedding and output projection are tied.
    pub tie_word_embeddings: bool,
    /// Top-level rotary base before optional scaling, as DeepSeek's own files write it.
    ///
    /// Transformers 5.x states the base only inside the RoPE mapping, so an
    /// absent key stays `None` instead of being filled with a preset number: a
    /// preset would look like a second, contradicting statement. With neither
    /// key the base is 10,000, as in the reference. `None` is not serialized,
    /// because the reference cannot run a `null` base.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rope_theta: Option<f64>,
    /// RoPE mapping: `rope_scaling` in DeepSeek's files, `rope_parameters` in Transformers 5.x.
    ///
    /// An absent key is `None`, which is default RoPE as in the reference, and
    /// not the YaRN setting of the V2-Lite preset. A model that never asked for
    /// scaling would silently run with that.
    pub rope_scaling: Option<RopeParameters>,
    /// Whether RoPE turns pairs of neighbouring channels, the only supported layout.
    ///
    /// The V3 class of Transformers can also turn channel `i` together with
    /// channel `i + w/2` of a rotary width `w`. DeepSeek's code cannot, and a V3
    /// file that asks for it is refused. A `null` means `false` to Transformers
    /// and is read like that here. The code of DeepSeek-V2 never reads this key,
    /// so it has no effect in a `deepseek_v2` file.
    pub rope_interleave: bool,
    /// Whether MLA projection matrices contain bias.
    pub attention_bias: bool,
    /// Attention probability dropout, which must be 0.
    pub attention_dropout: f64,
    /// Whether attention is latent; the ordinary attention of `false` is not built.
    pub use_mla: bool,
    /// Optional padding token ID.
    pub pad_token_id: Option<TokenIds>,
    /// Beginning-of-sequence token ID.
    pub bos_token_id: Option<TokenIds>,
    /// One or more end-of-sequence token IDs.
    pub eos_token_id: Option<TokenIds>,
}

impl Default for DeepseekV2Config {
    /// Supplies the pinned DeepSeek-V2-Lite topology used by the v1 acceptance target.
    ///
    /// This includes V2-Lite's YaRN setting, which a `config.json` without a RoPE
    /// mapping does not get (see [`DeepseekV2Config::rope_scaling`]).
    fn default() -> Self {
        Self {
            model_type: V2.into(),
            vocab_size: 102_400,
            hidden_size: 2048,
            intermediate_size: 10_944,
            moe_intermediate_size: 1408,
            num_hidden_layers: 27,
            num_nextn_predict_layers: 0,
            num_attention_heads: 16,
            num_key_value_heads: 16,
            n_shared_experts: 2,
            n_routed_experts: 64,
            ep_size: 1,
            routed_scaling_factor: 1.0,
            kv_lora_rank: 512,
            q_lora_rank: None,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
            topk_method: DeepseekTopKMethod::Greedy,
            n_group: Some(1),
            topk_group: Some(1),
            num_experts_per_tok: 6,
            moe_layer_freq: 1,
            first_k_dense_replace: 1,
            norm_topk_prob: false,
            scoring_func: DeepseekScoringFunction::Softmax,
            aux_loss_alpha: 0.001,
            seq_aux: true,
            hidden_act: "silu".into(),
            max_position_embeddings: 163_840,
            initializer_range: 0.02,
            rms_norm_eps: 1e-6,
            use_cache: true,
            pretraining_tp: 1,
            tie_word_embeddings: false,
            rope_theta: None,
            rope_scaling: Some(RopeParameters {
                rope_type: RopeType::Yarn,
                factor: Some(40.0),
                original_max_position_embeddings: Some(4096),
                beta_fast: Some(32.0),
                beta_slow: Some(1.0),
                mscale: Some(0.707),
                mscale_all_dim: Some(0.707),
                ..RopeParameters::default()
            }),
            rope_interleave: true,
            attention_bias: false,
            attention_dropout: 0.0,
            use_mla: true,
            pad_token_id: None,
            bos_token_id: Some(TokenIds::One(100_000)),
            eos_token_id: Some(TokenIds::One(100_001)),
        }
    }
}

impl DeepseekV2Config {
    /// Supplies the values that a `deepseek_v3` file means when it leaves a key out.
    ///
    /// They are the defaults of `DeepseekV3Config` in Transformers 5.2.0. For
    /// the keys that this class does not have, they are the only choice that
    /// it implements: sigmoid scores, `noaux_tc` selection, and experts in
    /// every layer behind the dense prefix.
    ///
    /// This is the 671B topology of DeepSeek-V3, but without YaRN and with
    /// only 4,096 positions. The published files state both, and their one
    /// draft layer.
    #[must_use]
    pub fn deepseek_v3() -> Self {
        Self {
            model_type: V3.into(),
            vocab_size: 129_280,
            hidden_size: 7168,
            intermediate_size: 18_432,
            moe_intermediate_size: 2048,
            num_hidden_layers: 61,
            num_attention_heads: 128,
            num_key_value_heads: 128,
            n_shared_experts: 1,
            n_routed_experts: 256,
            routed_scaling_factor: 2.5,
            kv_lora_rank: 512,
            q_lora_rank: Some(1536),
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
            topk_method: DeepseekTopKMethod::NoAuxTc,
            n_group: Some(8),
            topk_group: Some(4),
            num_experts_per_tok: 8,
            moe_layer_freq: 1,
            first_k_dense_replace: 3,
            norm_topk_prob: true,
            scoring_func: DeepseekScoringFunction::Sigmoid,
            max_position_embeddings: 4096,
            rms_norm_eps: 1e-6,
            rope_scaling: None,
            pad_token_id: None,
            bos_token_id: Some(TokenIds::One(0)),
            eos_token_id: Some(TokenIds::One(1)),
            ..Self::default()
        }
    }

    /// Returns the family name that errors about this configuration use.
    fn family(&self) -> &'static str {
        if self.model_type == V3 { V3 } else { V2 }
    }

    /// Returns the concatenated content-plus-rotary query/key width per head.
    ///
    /// Invalid configurations whose dimensions overflow saturate here and are
    /// rejected by [`Validate::validate`]. This keeps the convenience accessor
    /// non-panicking even when it is used while reporting a malformed artifact.
    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim.saturating_add(self.qk_rope_head_dim)
    }

    /// Reports whether any decoder block uses shared and routed experts.
    pub(crate) fn has_experts(&self) -> bool {
        // Verified: true exactly when some layer satisfies `is_moe_layer`.
        plan::any_sparse_layer(
            self.num_hidden_layers,
            self.first_k_dense_replace,
            self.moe_layer_freq,
        )
    }

    /// Reports whether the configuration is held to the rules of DeepSeek-V3.
    ///
    /// This is so for every `deepseek_v3` file, and for a `deepseek_v2` file
    /// whose experts are chosen as in V3, by sigmoid scores and `noaux_tc`. No
    /// reference for V2 runs such a file: DeepSeek's V2 code knows only softmax
    /// scores, and the V2 class of Transformers ignores the key. The crate then
    /// computes what the V3 class computes, so the same rules must hold.
    fn runs_as_v3(&self) -> bool {
        self.model_type == V3
            || (self.first_k_dense_replace < self.num_hidden_layers
                && self.scoring_func == DeepseekScoringFunction::Sigmoid
                && self.topk_method == DeepseekTopKMethod::NoAuxTc)
    }

    /// Reports whether a decoder index uses shared+routed experts.
    ///
    /// Layer `i` is sparse when `moe_layer_freq != 0`, `i >=
    /// first_k_dense_replace`, and `i mod moe_layer_freq = 0`; the predicate
    /// is verified in `verus/deepseek_muse.rs`.
    pub fn is_moe_layer(&self, layer_index: usize) -> bool {
        plan::sparse_layer(layer_index, self.first_k_dense_replace, self.moe_layer_freq)
    }

    /// Returns `(n_group, topk_group)`, which group-limited routing cannot do without.
    ///
    /// # Errors
    ///
    /// Names the first of the two fields that the configuration does not state.
    pub(crate) fn routing_groups(&self) -> Result<(usize, usize), ConfigError> {
        let required = |field, value: Option<usize>| {
            value.ok_or_else(|| {
                ConfigError::new(
                    self.family(),
                    field,
                    "is required by group-limited expert selection",
                )
            })
        };
        Ok((
            required("n_group", self.n_group)?,
            required("topk_group", self.topk_group)?,
        ))
    }

    /// Refuses settings of a V3 model that its two references do not read alike.
    ///
    /// The rule is: the family follows the V3 class of Transformers. It refuses
    /// a setting if a file in DeepSeek's published form could state it and
    /// DeepSeek's own code would compute something else, or if no reference can
    /// run it. A `null` inside the RoPE mapping counts as an absent key.
    ///
    /// * The V3 class always scores experts with a sigmoid, selects them with
    ///   `noaux_tc`, and has experts in every layer behind the dense prefix. It
    ///   does not read the keys that say otherwise ([`Self::validate_experts`]).
    /// * It would repeat keys and values for a smaller `num_key_value_heads`,
    ///   although latent attention already has them for every head.
    /// * It can turn other channel pairs, see [`Self::rope_interleave`].
    /// * It knows RoPE types that DeepSeek's code does not know, and it reads two
    ///   more keys of `YaRN` ([`Self::validate_v3_rope`]).
    /// * It reads four keys that restate other settings. [`serialized`] refuses
    ///   them where they contradict the rest of the file.
    ///
    /// Only Transformers runs a file in its own form, and the crate follows it
    /// there: the names `rope_parameters`, `rope_type`, and `num_local_experts`,
    /// and a RoPE base inside the mapping. DeepSeek's code does not know them.
    fn validate_v3(&self) -> Result<(), ConfigError> {
        let refuse = |field, reason: &str| Err(ConfigError::new(self.family(), field, reason));
        if self.num_key_value_heads != self.num_attention_heads {
            return refuse(
                "num_key_value_heads",
                "must equal num_attention_heads, because latent attention expands to all heads",
            );
        }
        if !self.rope_interleave {
            return refuse(
                "rope_interleave",
                "must be true, because DeepSeek's code always turns neighbouring channels \
                 together and Transformers would not",
            );
        }
        self.validate_v3_rope()
    }

    /// Refuses a RoPE mapping that only one of the two V3 references can run or that they read differently.
    ///
    /// DeepSeek's code knows no scaling except `linear`, `dynamic`, and `yarn`.
    /// It always rounds the range in which `YaRN` blends its frequencies. It has
    /// no `attention_factor` either, but one that states the amplitude which that
    /// code computes changes nothing.
    fn validate_v3_rope(&self) -> Result<(), ConfigError> {
        let refuse = |reason: String| Err(ConfigError::new(self.family(), "rope_scaling", reason));
        let Some(rope) = &self.rope_scaling else {
            return Ok(());
        };
        match rope.rope_type {
            RopeType::Default | RopeType::Linear | RopeType::Dynamic => Ok(()),
            RopeType::Yarn if rope.truncate == Some(false) => refuse(
                "`truncate` must not be false, because DeepSeek's code always rounds the range \
                 in which YaRN blends its frequencies"
                    .into(),
            ),
            RopeType::Yarn if !magnitudes_agree(rope) => refuse(
                if rope.attention_factor.is_some() {
                    "`attention_factor` differs from the amplitude that DeepSeek's code computes \
                     from `mscale` and `mscale_all_dim`"
                } else {
                    "DeepSeek's code and Transformers read this `mscale` and `mscale_all_dim` \
                     differently, unless both are stated and nonzero"
                }
                .into(),
            ),
            RopeType::Yarn => Ok(()),
            unknown @ (RopeType::LongRope | RopeType::Llama3 | RopeType::Proportional) => {
                refuse(format!(
                    "the type `{}` is unknown to DeepSeek's code, which runs only `linear`, \
                     `dynamic`, and `yarn`",
                    unknown.as_str()
                ))
            }
        }
    }

    /// Checks the settings of the expert layers, if the stack has any.
    ///
    /// Every rule here is about the experts. In a stack without experts none of
    /// these keys is read, so none is checked. The bound on the number of layers
    /// alone keeps the tensor list of such a stack below the artifact limit.
    fn validate_experts(&self) -> Result<(), ConfigError> {
        let family = self.family();
        let refuse = |field, reason: &str| Err(ConfigError::new(family, field, reason));
        if self.first_k_dense_replace >= self.num_hidden_layers {
            return Ok(());
        }
        nonzero(family, "moe_layer_freq", self.moe_layer_freq)?;
        let v3 = self.runs_as_v3();
        if v3 && self.moe_layer_freq != 1 {
            return refuse(
                "moe_layer_freq",
                "must be 1, because every layer behind the dense prefix has experts",
            );
        }
        if !self.has_experts() {
            return Ok(());
        }
        if self.n_routed_experts == 0 {
            return refuse(
                "n_routed_experts",
                "must be nonzero, because the layers from `first_k_dense_replace` on have \
                 experts; a model without experts states at least `num_hidden_layers` there",
            );
        }
        // Greedy selection never reads the groups. Without a group count every
        // expert is eligible, which the checks below express as one group of
        // all experts. A `topk_group` stated alone has no count to exceed, so it
        // is capped at that one group and only has to be nonzero. Groups that
        // are stated together are checked under every method.
        let (groups, top_groups) = match (self.topk_method, self.n_group) {
            (DeepseekTopKMethod::Greedy, None) => (1, self.topk_group.unwrap_or(1).min(1)),
            (DeepseekTopKMethod::Greedy, Some(groups)) => {
                (groups, self.topk_group.unwrap_or(groups))
            }
            _ => self.routing_groups()?,
        };
        for (field, value) in [
            ("moe_intermediate_size", self.moe_intermediate_size),
            ("n_shared_experts", self.n_shared_experts),
            ("num_experts_per_tok", self.num_experts_per_tok),
            ("n_group", groups),
            ("topk_group", top_groups),
        ] {
            nonzero(family, field, value)?;
        }
        if self.ep_size != 1 {
            return refuse(
                "ep_size",
                "must be 1, because one process evaluates all experts",
            );
        }
        expert_count(family, "n_routed_experts", self.n_routed_experts)?;
        divisible(
            family,
            "n_routed_experts",
            self.n_routed_experts,
            "n_group",
            groups,
        )?;
        if self.topk_method == DeepseekTopKMethod::NoAuxTc && self.n_routed_experts / groups < 2 {
            return refuse(
                "n_group",
                "leaves one expert per group, but `noaux_tc` ranks a group by its two best scores",
            );
        }
        if self.num_experts_per_tok > self.n_routed_experts {
            return refuse("num_experts_per_tok", "cannot exceed n_routed_experts");
        }
        if top_groups > groups {
            return refuse("topk_group", "cannot exceed n_group");
        }
        // Verified: exactly `(n_routed_experts / n_group) * topk_group`.
        let Some(eligible) = plan::eligible_experts(self.n_routed_experts, groups, top_groups)
        else {
            return refuse("topk_group", "eligible expert count overflows usize");
        };
        if self.num_experts_per_tok > eligible {
            return refuse(
                "num_experts_per_tok",
                "exceeds the experts available in selected routing groups",
            );
        }
        positive_finite(family, "routed_scaling_factor", self.routed_scaling_factor)?;
        if !self.aux_loss_alpha.is_finite() || self.aux_loss_alpha < 0.0 {
            return refuse("aux_loss_alpha", "must be finite and non-negative");
        }
        if v3 {
            if self.scoring_func != DeepseekScoringFunction::Sigmoid {
                return refuse("scoring_func", "must be `sigmoid`");
            }
            if self.topk_method != DeepseekTopKMethod::NoAuxTc {
                return refuse("topk_method", "must be `noaux_tc`");
            }
            if self.num_experts_per_tok == 1 && self.norm_topk_prob {
                return refuse(
                    "num_experts_per_tok",
                    "is 1 while `norm_topk_prob` is true: DeepSeek's code leaves the weight of a \
                     single expert as it is, and Transformers divides it by itself; both read \
                     `norm_topk_prob: false` alike",
                );
            }
        }
        // The contract and the graph hold one tensor set per routed expert of
        // every MoE layer, so their product is bounded as a whole.
        checkpoint_tensor_count(family, "n_routed_experts", self.checkpoint_tensor_count())
    }
}

/// Reports whether DeepSeek's code and Transformers give `YaRN` the same amplitude.
///
/// Let `m(k) = 1 + 0.1 k ln f` for the scaling factor `f`, let `s` be `mscale`,
/// and let `a` be `mscale_all_dim`. DeepSeek's code multiplies the rotary tables
/// by `m(s) / m(a)` and assumes `s = 1` and `a = 0` for absent keys.
/// Transformers takes a stated `attention_factor` instead. Without one it uses
/// the same quotient if `s` and `a` are stated and nonzero, and `m(1)` in every
/// other case. As `m(0) = 1`, that agrees with DeepSeek's code for `s = 1` and
/// `a = 0`.
///
/// A stated amplitude may differ by the rounding of the F32 tables that it
/// multiplies.
fn magnitudes_agree(rope: &RopeParameters) -> bool {
    let Some(amplitude) = rope.attention_factor else {
        return match (rope.mscale, rope.mscale_all_dim) {
            (Some(s), Some(a)) if s != 0.0 && a != 0.0 => true,
            (s, a) => s.unwrap_or(1.0) == 1.0 && a.unwrap_or(0.0) == 0.0,
        };
    };
    let magnitude = |scale| yarn_mscale(rope.factor.unwrap_or(1.0), scale);
    let quotient =
        magnitude(rope.mscale.unwrap_or(1.0)) / magnitude(rope.mscale_all_dim.unwrap_or(0.0));
    (amplitude - quotient).abs() <= f64::from(f32::EPSILON) * quotient.abs()
}

impl Validate for DeepseekV2Config {
    /// Checks MLA ranks, head spaces, expert grouping/cadence, YaRN, and tokens.
    ///
    /// A model that runs as DeepSeek-V3 must also state only what its two
    /// reference implementations agree on. `ARCHITECTURE_COMPATIBILITY.md` lists
    /// the settings that this refuses.
    ///
    /// RoPE is checked twice. The range checks name the serialized field that
    /// holds an impossible value. The same strict translation as in the graph
    /// constructor then runs, reported at `rope_scaling`, so that a file whose
    /// RoPE settings contradict each other is refused when it is read and not
    /// when the model is built.
    fn validate(&self) -> Result<(), ConfigError> {
        let family = self.family();
        let refuse = |field, reason: &str| Err(ConfigError::new(family, field, reason));
        model_type(family, &self.model_type, Self::MODEL_TYPES)?;
        for (field, value) in [
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("qk_nope_head_dim", self.qk_nope_head_dim),
            ("qk_rope_head_dim", self.qk_rope_head_dim),
            ("v_head_dim", self.v_head_dim),
            ("kv_lora_rank", self.kv_lora_rank),
            ("max_position_embeddings", self.max_position_embeddings),
            ("pretraining_tp", self.pretraining_tp),
        ] {
            nonzero(family, field, value)?;
        }
        if let Some(rank) = self.q_lora_rank {
            nonzero(family, "q_lora_rank", rank)?;
        }
        // Bounded before any per-layer work below.
        layer_count(family, "num_hidden_layers", self.num_hidden_layers)?;
        layer_count(
            family,
            "num_nextn_predict_layers",
            self.num_hidden_layers
                .saturating_add(self.num_nextn_predict_layers),
        )?;
        if !self.qk_rope_head_dim.is_multiple_of(2) {
            return refuse(
                "qk_rope_head_dim",
                "RoPE rotates channel pairs, so this width must be even",
            );
        }
        if self
            .qk_nope_head_dim
            .checked_add(self.qk_rope_head_dim)
            .is_none()
        {
            return refuse(
                "qk_nope_head_dim",
                "content-plus-rotary head width overflows usize",
            );
        }
        if !self.use_mla {
            return refuse(
                "use_mla",
                "must be true, because only latent attention is built",
            );
        }
        self.validate_experts()?;
        if self.hidden_act != "silu" {
            return refuse("hidden_act", "released DeepSeek blocks require SiLU/SwiGLU");
        }
        positive_finite(family, "initializer_range", self.initializer_range)?;
        positive_finite(family, "rms_norm_eps", self.rms_norm_eps)?;
        if let Some(theta) = self.rope_theta {
            positive_finite(family, "rope_theta", theta)?;
        }
        probability(family, "attention_dropout", self.attention_dropout)?;
        if self.attention_dropout != 0.0 {
            return refuse(
                "attention_dropout",
                "must be 0, because attention is evaluated without dropout",
            );
        }
        self.rope_scaling.clone().unwrap_or_default().validate_for(
            family,
            self.qk_rope_head_dim,
            self.max_position_embeddings,
            self.rope_theta,
        )?;
        if self.runs_as_v3() {
            self.validate_v3()?;
        }
        token_ids(
            family,
            "pad_token_id",
            self.pad_token_id.as_ref(),
            self.vocab_size,
        )?;
        token_ids(
            family,
            "bos_token_id",
            self.bos_token_id.as_ref(),
            self.vocab_size,
        )?;
        token_ids(
            family,
            "eos_token_id",
            self.eos_token_id.as_ref(),
            self.vocab_size,
        )?;
        model::rope_and_softmax_scale(self)
            .map_err(|error| ConfigError::new(family, "rope_scaling", error.to_string()))?;
        Ok(())
    }
}

impl ModelConfig for DeepseekV2Config {
    /// Architecture family used when reporting configuration parse failures.
    const FAMILY: &'static str = V2;
    /// Checkpoint discriminators of the two generations.
    const MODEL_TYPES: &'static [&'static str] = &[V2, V3];
}

#[cfg(test)]
#[path = "deepseek_v2_tests.rs"]
/// Configuration defaults, invalid routing policies, and dimension-overflow tests.
mod tests;
