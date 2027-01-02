//! Closed, backend-generic dispatch over executable model families.
//!
//! Checkpoint family selection belongs at the runtime boundary, not inside
//! shared attention or feed-forward implementations. [`AutoCausalLm`] and
//! [`AutoSeq2SeqLm`] therefore contain concrete modules and dispatch each public
//! operation by enum variant. Their matching state enums prevent a cache built
//! for one architecture from being passed to another architecture by accident.
//!
//! The registry advertises only executable graphs. Configuration-only schemas
//! for families still under construction remain available from their family
//! modules, but are intentionally rejected here until their forward and
//! checkpoint paths meet the same contract.
//!
//! The dispatcher does not alter tensor axes, floating precision, masks, or attention
//! equations. Causal inputs remain `[batch, token]`, residuals `[batch, token, hidden]`,
//! and logits `[batch, selected_token, vocabulary]`. Family implementations own
//! validation and numerical contracts. Parameter enums stay separate from external
//! state enums; mismatched causal model/state variants fail before execution.
//!
//! # One list of causal families
//!
//! Every causal family is listed once, in the `causal_registry!` invocation
//! below. The four dispatch enums ([`AutoCausalConfig`],
//! [`AutoCausalConfigRef`], [`AutoCausalDecodeState`], [`AutoCausalLm`]) are
//! written out as plain Rust with one documented variant per family; the macro
//! generates `MODEL_TYPES` and every dispatch `match` from the list. They
//! cannot drift apart: an entry without variants, or a variant without an
//! entry, fails to compile. Adding a dense Llama-style decoder, for example,
//! is one registry entry, its four enum variants, and one `CausalFamily`
//! implementation in `auto/family.rs` describing how its checkpoint is
//! planned.
//!
//! # Experiments through the automatic enums
//!
//! Activation hooks and staged execution dispatch through the family-generic
//! [`HookedModel`] and [`StagedModel`] traits, so a loaded checkpoint is
//! inspected exactly as its concrete family would be:
//!
//! - [`AutoCausalLm`] implements both traits. Each registry entry declares
//!   `experiments: supported` (the family implements both traits and every
//!   call delegates to them) or `experiments: pending` (the family has no hook
//!   implementation yet; every experiment call fails with
//!   [`Error::BackendCapability`] naming its `model_type`, before any
//!   callback runs).
//! - [`AutoCausalLm`] also implements [`HookedCausalLanguageModel`], so hooks
//!   run in cached passes and in
//!   [`generate_causal_with_hooks`](crate::generation::generate_causal_with_hooks).
//!   `cached_hooks: supported` or `pending` declares it per family in the same
//!   way; a pending family fails with [`Error::BackendCapability`].
//! - [`AutoSeq2SeqLm`] implements [`HookedModel`] over the complete
//!   encoder-decoder pass.
//!
//! The dispatch adds no computation: a hooked pass through the enum is the
//! family's own hooked pass, and its catalog is the family's own catalog.

// Dispatch enums hold whole parameter graphs inline (Burn cannot traverse a
// boxed `Module`), so their variants differ in size by design. The allowance is
// module-wide because `#[derive(Module)]` also emits a record enum that an
// item-level attribute cannot reach.
#![allow(clippy::large_enum_variant)]

use std::{ops::Range, path::Path};

use burn::{module::Module, tensor::backend::Backend};

use crate::{
    ArchitectureConfig, CausalLanguageModel, CausalLmInput, CausalLmOutput, DecodeInput,
    DecodeState, EncoderOutput, Error, ForwardOptions, LoadedModel, Result, Seq2SeqInput,
    Seq2SeqLanguageModel, Seq2SeqOutput,
    architecture::{
        HookedCausalLanguageModel, HookedModel, ModelWeights, StagedModel, delegate_model_weights,
    },
    cache::{CacheConfig, RowCopy},
    experiment::HiddenState,
    intervention::{Component, Hooks, PointInfo, Stack},
};

use super::{
    deepseek_v2::{DeepseekV2Config, DeepseekV2DecodeState, DeepseekV2ForCausalLm},
    gemma::{GemmaConfig, GemmaDecodeState, GemmaForCausalLm},
    gpt_oss::{GptOssConfig, GptOssDecodeState, GptOssForCausalLm},
    llama::{LlamaDecodeState, LlamaFamilyConfig, LlamaForCausalLm},
    muse_glimmer::{MuseGlimmerDecodeState, MuseGlimmerForCausalLm, MuseGlimmerTextConfig},
    nemotron_h::{NemotronHConfig, NemotronHDecodeState, NemotronHForCausalLm},
    qwen3_5::{Qwen3_5DecodeState, Qwen3_5ForCausalLm, Qwen3_5TextConfig},
    qwen3_moe::{Qwen3MoeConfig, Qwen3MoeDecodeState, Qwen3MoeForCausalLm},
    t5::{T5Config, T5DecodeState, T5ForConditionalGeneration},
};
use crate::models::config::{
    ConfigError, ConfigLoadError, ModelConfig, Validate, parse_text_config,
};

// Submodules document themselves with `//!`; an outer `///` here would make
// rustdoc resolve their intra-doc links from this module's scope.
mod defaults; // Verified Hugging Face generation-default arithmetic.
mod family; // Family-specific steps of strict automatic causal loading.
mod load; // Local artifact loading and generation-default normalization.

pub use load::AutoLoadOptions;

// The causal registry.

/// Selects one of two expansions by a registry entry's capability word.
///
/// `supported` keeps the first block and `pending` the second, so a generated
/// `match` arm either delegates to the family's [`HookedModel`],
/// [`StagedModel`], or [`HookedCausalLanguageModel`] implementation or reports
/// the capability gap. The kept tokens expand as one block expression. Any
/// other word is a compile-time error, which keeps the registry's vocabulary
/// closed.
macro_rules! by_capability {
    (supported { $($supported:tt)* } else { $($pending:tt)* }) => {{ $($supported)* }};
    (pending { $($supported:tt)* } else { $($pending:tt)* }) => {{ $($pending)* }};
}

// The registry's dispatch enums, one variant per executable family.
//
// They are written out so each reads as plain Rust; `causal_registry!` below
// generates their per-family `match` methods. The compiler keeps the two in
// step: an entry without a variant names a missing `Self::Variant`, and a
// variant without an entry leaves every generated `match` non-exhaustive.

/// Registry-level configuration associated with [`CausalLanguageModel`].
///
/// The detailed checkpoint configuration remains available through
/// [`AutoCausalLm::config`]. This lightweight discriminator lets generic
/// code use the architecture trait without duplicating a model's complete
/// config inside the dispatch enum. Each variant names one executable
/// causal family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AutoCausalConfig {
    /// DeepSeek-V2 or V3 decoder with multi-head latent attention and sparse experts.
    DeepseekV2,
    /// Muse Glimmer dense decoder with sliding/full hybrid attention.
    MuseGlimmer,
    /// NVIDIA Nemotron-H decoder with interleaved Mamba2, attention, dense, and MoE blocks.
    NemotronH,
    /// Qwen3.5/Qwen3.8 gated-DeltaNet and full-attention hybrid decoder.
    Qwen3_5,
    /// Qwen3 decoder with token-routed sparse SwiGLU experts.
    Qwen3Moe,
    /// OpenAI gpt-oss sparse decoder with attention sinks and MXFP4 experts.
    GptOss,
    /// Llama-family dense decoder: Llama 2/3.x, Mistral, Qwen2/2.5, Qwen3, SmolLM3, and OLMo 2.
    Llama,
    /// Gemma 2 and Gemma 3 text decoders, including the text tower of multimodal Gemma 3.
    Gemma,
}

/// Immutable architecture configuration borrowed from an automatic causal model.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum AutoCausalConfigRef<'a> {
    /// DeepSeek-V2 or V3 decoder with multi-head latent attention and sparse experts.
    DeepseekV2(
        /// Borrowed configuration owned by the selected model.
        &'a DeepseekV2Config,
    ),
    /// Muse Glimmer dense decoder with sliding/full hybrid attention.
    MuseGlimmer(
        /// Borrowed configuration owned by the selected model.
        &'a MuseGlimmerTextConfig,
    ),
    /// NVIDIA Nemotron-H decoder with interleaved Mamba2, attention, dense, and MoE blocks.
    NemotronH(
        /// Borrowed configuration owned by the selected model.
        &'a NemotronHConfig,
    ),
    /// Qwen3.5/Qwen3.8 gated-DeltaNet and full-attention hybrid decoder.
    Qwen3_5(
        /// Borrowed configuration owned by the selected model.
        &'a Qwen3_5TextConfig,
    ),
    /// Qwen3 decoder with token-routed sparse SwiGLU experts.
    Qwen3Moe(
        /// Borrowed configuration owned by the selected model.
        &'a Qwen3MoeConfig,
    ),
    /// OpenAI gpt-oss sparse decoder with attention sinks and MXFP4 experts.
    GptOss(
        /// Borrowed configuration owned by the selected model.
        &'a GptOssConfig,
    ),
    /// Llama-family dense decoder: Llama 2/3.x, Mistral, Qwen2/2.5, Qwen3, SmolLM3, and OLMo 2.
    Llama(
        /// Borrowed configuration owned by the selected model.
        &'a LlamaFamilyConfig,
    ),
    /// Gemma 2 and Gemma 3 text decoders, including the text tower of multimodal Gemma 3.
    Gemma(
        /// Borrowed configuration owned by the selected model.
        &'a GemmaConfig,
    ),
}

/// External decode state paired with an [`AutoCausalLm`] variant.
///
/// States are boxed so the enum stays small however large one family's
/// cache bookkeeping is. No cache participates in Burn parameter traversal.
#[derive(Debug)]
#[non_exhaustive]
pub enum AutoCausalDecodeState<B: Backend> {
    /// DeepSeek-V2 or V3 decoder with multi-head latent attention and sparse experts.
    DeepseekV2(
        /// The family's own cache and sequence-length state.
        Box<DeepseekV2DecodeState<B>>,
    ),
    /// Muse Glimmer dense decoder with sliding/full hybrid attention.
    MuseGlimmer(
        /// The family's own cache and sequence-length state.
        Box<MuseGlimmerDecodeState<B>>,
    ),
    /// NVIDIA Nemotron-H decoder with interleaved Mamba2, attention, dense, and MoE blocks.
    NemotronH(
        /// The family's own cache and sequence-length state.
        Box<NemotronHDecodeState<B>>,
    ),
    /// Qwen3.5/Qwen3.8 gated-DeltaNet and full-attention hybrid decoder.
    Qwen3_5(
        /// The family's own cache and sequence-length state.
        Box<Qwen3_5DecodeState<B>>,
    ),
    /// Qwen3 decoder with token-routed sparse SwiGLU experts.
    Qwen3Moe(
        /// The family's own cache and sequence-length state.
        Box<Qwen3MoeDecodeState<B>>,
    ),
    /// OpenAI gpt-oss sparse decoder with attention sinks and MXFP4 experts.
    GptOss(
        /// The family's own cache and sequence-length state.
        Box<GptOssDecodeState<B>>,
    ),
    /// Llama-family dense decoder: Llama 2/3.x, Mistral, Qwen2/2.5, Qwen3, SmolLM3, and OLMo 2.
    Llama(
        /// The family's own cache and sequence-length state.
        Box<LlamaDecodeState<B>>,
    ),
    /// Gemma 2 and Gemma 3 text decoders, including the text tower of multimodal Gemma 3.
    Gemma(
        /// The family's own cache and sequence-length state.
        Box<GemmaDecodeState<B>>,
    ),
}

/// Automatic dispatch over all causal architectures with executable graphs.
///
/// Variants hold their parameter graphs inline: Burn 0.21 does not
/// implement `Module` for `Box<M>`, so boxing them would prevent
/// derive-generated device, dtype, and parameter traversal.
#[derive(Module, Debug)]
#[non_exhaustive]
pub enum AutoCausalLm<B: Backend> {
    /// DeepSeek-V2 or V3 decoder with multi-head latent attention and sparse experts.
    DeepseekV2(
        /// Parameter graph of the selected family.
        DeepseekV2ForCausalLm<B>,
    ),
    /// Muse Glimmer dense decoder with sliding/full hybrid attention.
    MuseGlimmer(
        /// Parameter graph of the selected family.
        MuseGlimmerForCausalLm<B>,
    ),
    /// NVIDIA Nemotron-H decoder with interleaved Mamba2, attention, dense, and MoE blocks.
    NemotronH(
        /// Parameter graph of the selected family.
        NemotronHForCausalLm<B>,
    ),
    /// Qwen3.5/Qwen3.8 gated-DeltaNet and full-attention hybrid decoder.
    Qwen3_5(
        /// Parameter graph of the selected family.
        Qwen3_5ForCausalLm<B>,
    ),
    /// Qwen3 decoder with token-routed sparse SwiGLU experts.
    Qwen3Moe(
        /// Parameter graph of the selected family.
        Qwen3MoeForCausalLm<B>,
    ),
    /// OpenAI gpt-oss sparse decoder with attention sinks and MXFP4 experts.
    GptOss(
        /// Parameter graph of the selected family.
        GptOssForCausalLm<B>,
    ),
    /// Llama-family dense decoder: Llama 2/3.x, Mistral, Qwen2/2.5, Qwen3, SmolLM3, and OLMo 2.
    Llama(
        /// Parameter graph of the selected family.
        LlamaForCausalLm<B>,
    ),
    /// Gemma 2 and Gemma 3 text decoders, including the text tower of multimodal Gemma 3.
    Gemma(
        /// Parameter graph of the selected family.
        GemmaForCausalLm<B>,
    ),
}

/// Generates the causal registry's per-family dispatch from one list.
///
/// Each entry names the family's variant in the dispatch enums above, its
/// checkpoint `model_type`, optional `aliases` (further `model_type` values
/// executed by the same family, such as `mistral` for the Llama family), the
/// family's model, configuration, and decode-state types, and its
/// `experiments` and `cached_hooks` capabilities (`supported` or `pending`, see
/// the module documentation). The expansion implements every method whose body
/// is a per-family `match` on [`AutoCausalConfig`], [`AutoCausalConfigRef`],
/// [`AutoCausalDecodeState`], and [`AutoCausalLm`], including the
/// [`HookedModel`], [`StagedModel`], and [`HookedCausalLanguageModel`] dispatch.
macro_rules! causal_registry {
    ($(
        $variant:ident {
            model_type: $model_type:literal,
            $(aliases: [$($alias:literal),+ $(,)?],)?
            model: $model:ident,
            config: $config:ident,
            state: $state:ident,
            experiments: $experiments:ident,
            cached_hooks: $cached_hooks:ident $(,)?
        }
    ),+ $(,)?) => {
        impl AutoCausalConfig {
            /// Every registered causal family, in registry order.
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];

            /// Returns the family's primary checkpoint `model_type` discriminator.
            ///
            /// A family registered under aliases reports its primary type; the
            /// exact checkpoint value is in its concrete configuration.
            pub const fn model_type(self) -> &'static str {
                match self {
                    $(Self::$variant => $model_type,)+
                }
            }

            /// Returns the family registered for a checkpoint `model_type` or alias, if any.
            pub fn from_model_type(model_type: &str) -> Option<Self> {
                match model_type {
                    $($model_type $($(| $alias)+)? => Some(Self::$variant),)+
                    _ => None,
                }
            }

            /// Whether the family's activation hooks and staged execution are available
            /// through [`AutoCausalLm`] ([`HookedModel`] and [`StagedModel`]).
            ///
            /// Families without them fail every experiment call with
            /// [`Error::BackendCapability`]; ordinary inference is unaffected.
            pub const fn supports_experiments(self) -> bool {
                match self {
                    $(Self::$variant => by_capability!($experiments { true } else { false }),)+
                }
            }

            /// Whether hooks run in the family's cached passes and in generation
            /// ([`HookedCausalLanguageModel`]).
            ///
            /// Families without them fail those calls with
            /// [`Error::BackendCapability`]; [`HookedModel::forward_with_hooks`]
            /// over the complete text remains available.
            pub const fn supports_cached_hooks(self) -> bool {
                match self {
                    $(Self::$variant => by_capability!($cached_hooks { true } else { false }),)+
                }
            }
        }

        impl ArchitectureConfig for AutoCausalConfig {
            /// Checkpoint discriminators (primary types and aliases) accepted by the registry.
            const MODEL_TYPES: &'static [&'static str] = &[$($model_type, $($($alias,)+)?)+];

            /// Registry discriminators are constructed only for executable families.
            fn validate(&self) -> Result<()> {
                Ok(())
            }
        }

        impl AutoCausalConfigRef<'_> {
            /// Returns the registered family of the borrowed configuration.
            pub fn family(self) -> AutoCausalConfig {
                match self {
                    $(Self::$variant(_) => AutoCausalConfig::$variant,)+
                }
            }

            /// Returns the family's primary checkpoint `model_type` discriminator.
            ///
            /// See [`AutoCausalConfig::model_type`] for families with aliases.
            pub fn model_type(self) -> &'static str {
                self.family().model_type()
            }

            /// Returns the model vocabulary size.
            pub fn vocabulary_size(self) -> usize {
                match self {
                    $(Self::$variant(config) => config.vocab_size,)+
                }
            }

            /// Returns the most tokens that one sequence may have.
            ///
            /// This is the checkpoint's `max_position_embeddings`: every
            /// family refuses a decode state of a larger capacity.
            pub fn maximum_positions(self) -> usize {
                match self {
                    $(Self::$variant(config) => config.max_position_embeddings,)+
                }
            }
        }

        // External state dispatch; no caches participate in Burn parameter traversal.

        impl<B: Backend> DecodeState<B> for AutoCausalDecodeState<B> {
            /// Returns the selected state's batch width, without inspecting parameter tensors.
            fn batch_size(&self) -> usize {
                match self {
                    $(Self::$variant(state) => state.batch_size(),)+
                }
            }

            /// Returns the selected architecture's declared decode capacity in tokens.
            fn capacity(&self) -> usize {
                match self {
                    $(Self::$variant(state) => state.capacity(),)+
                }
            }

            /// Borrows committed per-row logical lengths from the concrete decode state.
            fn lengths(&self) -> &[usize] {
                match self {
                    $(Self::$variant(state) => state.lengths(),)+
                }
            }

            /// Delegates reset to the concrete state, preserving its architecture-specific invariants.
            fn reset(&mut self) -> Result<()> {
                match self {
                    $(Self::$variant(state) => state.reset(),)+
                }
            }

            /// Reorders batch rows through the concrete state's validation and update path.
            fn reorder(&mut self, indices: &[usize]) -> Result<()> {
                match self {
                    $(Self::$variant(state) => state.reorder(indices),)+
                }
            }

            /// Forwards a group-preserving reorder to the concrete state.
            ///
            /// Relying on the trait default here would turn every call into a
            /// full [`DecodeState::reorder`] and silently discard any cheaper
            /// path a family provides for state shared within a group.
            fn reorder_within_groups(&mut self, indices: &[usize], group_size: usize) -> Result<()> {
                match self {
                    $(Self::$variant(state) => state.reorder_within_groups(indices, group_size),)+
                }
            }

            /// Delegates truncation to the architecture; unsupported recurrent rewinds remain errors.
            fn truncate(&mut self, lengths: &[usize]) -> Result<()> {
                match self {
                    $(Self::$variant(state) => state.truncate(lengths),)+
                }
            }

            /// Borrows the device on which the concrete decode state is allocated.
            fn device(&self) -> &B::Device {
                match self {
                    $(Self::$variant(state) => state.device(),)+
                }
            }

            /// Forks the concrete state inside the same variant.
            fn fork(&self) -> Result<Self> {
                match self {
                    $(Self::$variant(state) => state.fork().map(|fork| Self::$variant(Box::new(fork))),)+
                }
            }

            /// Copies rows between states of one family; the concrete state checks the geometry.
            fn copy_rows(&mut self, source: &Self, copies: &[RowCopy]) -> Result<()> {
                match (self, source) {
                    $((Self::$variant(state), Self::$variant(source)) => state.copy_rows(source, copies),)+
                    _ => Err(Error::Cache(
                        "rows can only be copied between decode states of one model family".into(),
                    )),
                }
            }

            /// Copies rows or prefixes of rows within the concrete state.
            fn copy_rows_within(&mut self, copies: &[RowCopy]) -> Result<()> {
                match self {
                    $(Self::$variant(state) => state.copy_rows_within(copies),)+
                }
            }

            /// Empties rows of the concrete state.
            fn clear_rows(&mut self, rows: &[usize]) -> Result<()> {
                match self {
                    $(Self::$variant(state) => state.clear_rows(rows),)+
                }
            }

            /// Asks the concrete state how much of a row's prefix it still represents.
            fn reusable_prefix(&self, row: usize, limit: usize) -> Result<usize> {
                match self {
                    $(Self::$variant(state) => state.reusable_prefix(row, limit),)+
                }
            }

            /// Asks the concrete state whether its rows ever forget a prefix.
            fn keeps_every_prefix(&self) -> bool {
                match self {
                    $(Self::$variant(state) => state.keeps_every_prefix(),)+
                }
            }

            /// Asks the concrete state whether its decode and prefill paths agree.
            fn decode_matches_prefill(&self) -> bool {
                match self {
                    $(Self::$variant(state) => state.decode_matches_prefill(),)+
                }
            }

            /// Returns the number of allocated rows of the concrete state.
            fn allocated_rows(&self) -> usize {
                match self {
                    $(Self::$variant(state) => state.allocated_rows(),)+
                }
            }

            /// Returns the rows of the concrete state that model calls see.
            fn focused_rows(&self) -> Range<usize> {
                match self {
                    $(Self::$variant(state) => state.focused_rows(),)+
                }
            }

            /// Narrows or widens the rows that model calls see.
            fn focus_rows(&mut self, rows: Range<usize>) -> Result<()> {
                match self {
                    $(Self::$variant(state) => state.focus_rows(rows),)+
                }
            }

            /// Saves the concrete state; the file does not name the family, so `identity` must.
            fn save(&self, path: &Path, identity: &str) -> Result<()> {
                match self {
                    $(Self::$variant(state) => state.save(path, identity),)+
                }
            }

            /// Restores the concrete state from a file of the same identity and geometry.
            fn load(&mut self, path: &Path, identity: &str) -> Result<()> {
                match self {
                    $(Self::$variant(state) => state.load(path, identity),)+
                }
            }
        }

        // Executable module dispatch and architecture-trait adapters.

        impl<B: Backend> AutoCausalLm<B> {
            /// Checkpoint model types (primary types and aliases) accepted by this executable registry.
            pub const MODEL_TYPES: &'static [&'static str] =
                <AutoCausalConfig as ArchitectureConfig>::MODEL_TYPES;

            /// Parses a direct or wrapped configuration and initializes its lazy graph.
            ///
            /// Parameters are lazy, but the graph allocates host-side module
            /// structures in proportion to the declared depth. Validation caps
            /// the depth at [`MAX_LAYERS`](crate::models::config::MAX_LAYERS)
            /// (2^18) blocks. A Llama graph measured 8.7 GB of host memory at the
            /// former 2^20 bound, so one near the current bound needs roughly a
            /// quarter of that (extrapolated, not measured). Screen untrusted
            /// configurations before calling this, or use
            /// [`Self::load_local`], which checks the depth against the
            /// checkpoint before it builds the graph.
            pub fn from_config_json(json: &str, device: &B::Device) -> Result<Self> {
                match detect_model_type(json)?.as_str() {
                    $(
                        $model_type $($(| $alias)+)? => {
                            let config = <$config as ModelConfig>::from_json_str(json)?;
                            $model::init(config, device).map(Self::$variant)
                        }
                    )+
                    model_type => Err(unsupported_causal_model_type(model_type)),
                }
            }

            /// Returns the registered family of the selected model.
            pub fn family(&self) -> AutoCausalConfig {
                match self {
                    $(Self::$variant(_) => AutoCausalConfig::$variant,)+
                }
            }

            /// Returns the concrete architecture configuration without cloning it.
            pub fn config(&self) -> AutoCausalConfigRef<'_> {
                match self {
                    $(Self::$variant(model) => AutoCausalConfigRef::$variant(model.config()),)+
                }
            }

            /// Borrows the concrete model as the source of its parameters.
            fn weights(&self) -> &dyn ModelWeights<B> {
                match self {
                    $(Self::$variant(model) => model,)+
                }
            }

            /// Evaluates a stateless causal forward pass through the selected variant.
            pub fn forward(
                &self,
                input: CausalLmInput<B>,
                options: &ForwardOptions,
            ) -> Result<CausalLmOutput<B>> {
                match self {
                    $(Self::$variant(model) => CausalLanguageModel::forward(model, input, options),)+
                }
            }

            /// Allocates architecture-matched external decode state.
            pub fn new_decode_state(
                &self,
                config: CacheConfig,
                batch_size: usize,
                device: &B::Device,
            ) -> Result<AutoCausalDecodeState<B>> {
                match self {
                    $(
                        Self::$variant(model) => {
                            CausalLanguageModel::new_decode_state(model, config, batch_size, device)
                                .map(|state| AutoCausalDecodeState::$variant(Box::new(state)))
                        }
                    )+
                }
            }

            /// Prefills architecture-matched state from a prompt.
            // With a single registered family the mismatch arm is unreachable.
            #[allow(unreachable_patterns)]
            pub fn prefill(
                &self,
                input: CausalLmInput<B>,
                state: &mut AutoCausalDecodeState<B>,
                options: &ForwardOptions,
            ) -> Result<CausalLmOutput<B>> {
                match (self, state) {
                    $(
                        (Self::$variant(model), AutoCausalDecodeState::$variant(state)) => {
                            CausalLanguageModel::prefill(model, input, state.as_mut(), options)
                        }
                    )+
                    _ => Err(foreign_causal_state_error()),
                }
            }

            /// Decodes one or more continuation tokens against matched state.
            // With a single registered family the mismatch arm is unreachable.
            #[allow(unreachable_patterns)]
            pub fn decode(
                &self,
                input: DecodeInput<B>,
                state: &mut AutoCausalDecodeState<B>,
                options: &ForwardOptions,
            ) -> Result<CausalLmOutput<B>> {
                match (self, state) {
                    $(
                        (Self::$variant(model), AutoCausalDecodeState::$variant(state)) => {
                            CausalLanguageModel::decode(model, input, state.as_mut(), options)
                        }
                    )+
                    _ => Err(foreign_causal_state_error()),
                }
            }

            /// Runs the shared strict loading pipeline for the family named by `model_type`.
            fn load_registered_family(
                model_type: &str,
                root: &Path,
                json: &str,
                options: &AutoLoadOptions,
                device: &B::Device,
            ) -> Result<LoadedModel<Self>> {
                match model_type {
                    $(
                        $model_type $($(| $alias)+)? => load::load_causal_family::<B, $model<B>>(
                            root, json, model_type, options, device,
                        ),
                    )+
                    model_type => Err(unsupported_causal_model_type(model_type)),
                }
            }

            /// Lists the selected model's stateless activation points, in emission order.
            ///
            /// This is the family's own [`HookedModel`] catalog. A family whose
            /// registry entry is `experiments: pending` returns
            /// [`Error::BackendCapability`] naming its `model_type` rather than an
            /// empty, misleading catalog (see
            /// [`AutoCausalConfig::supports_experiments`]). Loaded checkpoints
            /// expose this method through `loaded.model()`.
            pub fn activation_points(&self) -> Result<Vec<PointInfo>> {
                match self {
                    $(Self::$variant(model) => by_capability!($experiments {
                        HookedModel::<B>::activation_points(model)
                    } else {
                        let _ = model;
                        Err(self.experiments_unavailable())
                    }),)+
                }
            }

            /// Lists the computations of the selected model that an added layer can replace.
            ///
            /// This is the family's own [`HookedModel::components`], which is
            /// empty for a family that offers none. A family without hooks
            /// returns the error of [`Self::activation_points`].
            pub fn components(&self) -> Result<Vec<Component>> {
                match self {
                    $(Self::$variant(model) => by_capability!($experiments {
                        HookedModel::<B>::components(model)
                    } else {
                        let _ = model;
                        Err(self.experiments_unavailable())
                    }),)+
                }
            }

            /// Observes or changes activations during the selected model's stateless forward.
            ///
            /// Delegates to the family's [`HookedModel::forward_with_hooks`], so
            /// its catalog, edit constraints, and numerics apply unchanged. A
            /// family without hook support fails before any callback or model
            /// computation, even for an empty collection. Use [`Self::forward`]
            /// for ordinary execution. Failed calls invalidate captures left from
            /// earlier runs of these hooks.
            pub fn forward_with_hooks(
                &self,
                input: CausalLmInput<B>,
                options: &ForwardOptions,
                hooks: &mut Hooks<'_, B>,
            ) -> Result<CausalLmOutput<B>> {
                match self {
                    $(Self::$variant(model) => by_capability!($experiments {
                        HookedModel::<B>::forward_with_hooks(model, input, options, hooks)
                    } else {
                        let _ = model;
                        reject_hooks(hooks, self.experiments_unavailable())
                    }),)+
                }
            }
        }

        impl<B: Backend> StagedModel<B> for AutoCausalLm<B> {
            /// Number of blocks the selected family can stage; zero without staged support.
            fn num_layers(&self) -> usize {
                match self {
                    $(Self::$variant(model) => by_capability!($experiments {
                        StagedModel::<B>::num_layers(model)
                    } else {
                        let _ = model;
                        0
                    }),)+
                }
            }

            /// The family's staged stack; every registered causal family is a decoder.
            fn stack(&self) -> Stack {
                match self {
                    $(Self::$variant(model) => by_capability!($experiments {
                        StagedModel::<B>::stack(model)
                    } else {
                        let _ = model;
                        Stack::Decoder
                    }),)+
                }
            }

            /// Delegates to the family's [`StagedModel::embed_with_hooks`].
            fn embed_with_hooks(
                &self,
                input: CausalLmInput<B>,
                hooks: &mut Hooks<'_, B>,
            ) -> Result<HiddenState<B>> {
                match self {
                    $(Self::$variant(model) => by_capability!($experiments {
                        StagedModel::<B>::embed_with_hooks(model, input, hooks)
                    } else {
                        let _ = model;
                        reject_hooks(hooks, self.experiments_unavailable())
                    }),)+
                }
            }

            /// Delegates to the family's [`StagedModel::run_layers_with_hooks`].
            fn run_layers_with_hooks(
                &self,
                state: HiddenState<B>,
                range: Range<usize>,
                hooks: &mut Hooks<'_, B>,
            ) -> Result<HiddenState<B>> {
                match self {
                    $(Self::$variant(model) => by_capability!($experiments {
                        StagedModel::<B>::run_layers_with_hooks(model, state, range, hooks)
                    } else {
                        let _ = model;
                        reject_hooks(hooks, self.experiments_unavailable())
                    }),)+
                }
            }

            /// Delegates to the family's [`StagedModel::normalize_with_hooks`].
            fn normalize_with_hooks(
                &self,
                state: HiddenState<B>,
                hooks: &mut Hooks<'_, B>,
            ) -> Result<HiddenState<B>> {
                match self {
                    $(Self::$variant(model) => by_capability!($experiments {
                        StagedModel::<B>::normalize_with_hooks(model, state, hooks)
                    } else {
                        let _ = model;
                        reject_hooks(hooks, self.experiments_unavailable())
                    }),)+
                }
            }
        }

        impl<B: Backend> HookedCausalLanguageModel<B> for AutoCausalLm<B> {
            /// The family's own [`HookedCausalLanguageModel::cached_activation_points`].
            fn cached_activation_points(&self) -> Result<Vec<PointInfo>> {
                match self {
                    $(Self::$variant(model) => by_capability!($cached_hooks {
                        HookedCausalLanguageModel::<B>::cached_activation_points(model)
                    } else {
                        let _ = model;
                        Err(self.cached_hooks_unavailable())
                    }),)+
                }
            }

            /// Delegates to the family's [`HookedCausalLanguageModel::prefill_with_hooks`].
            // With a single registered family the mismatch arm is unreachable.
            #[allow(unreachable_patterns)]
            fn prefill_with_hooks(
                &self,
                input: CausalLmInput<B>,
                state: &mut Self::State,
                options: &ForwardOptions,
                hooks: &mut Hooks<'_, B>,
            ) -> Result<CausalLmOutput<B>> {
                // Not every arm below reaches a model that would do this.
                hooks.discard_results();
                match (self, state) {
                    $(
                        (Self::$variant(model), AutoCausalDecodeState::$variant(state)) => {
                            by_capability!($cached_hooks {
                                HookedCausalLanguageModel::<B>::prefill_with_hooks(
                                    model, input, state.as_mut(), options, hooks,
                                )
                            } else {
                                let _ = (model, state);
                                Err(self.cached_hooks_unavailable())
                            })
                        }
                    )+
                    _ => Err(foreign_causal_state_error()),
                }
            }

            /// Delegates to the family's [`HookedCausalLanguageModel::decode_with_hooks`].
            // With a single registered family the mismatch arm is unreachable.
            #[allow(unreachable_patterns)]
            fn decode_with_hooks(
                &self,
                input: DecodeInput<B>,
                state: &mut Self::State,
                options: &ForwardOptions,
                hooks: &mut Hooks<'_, B>,
            ) -> Result<CausalLmOutput<B>> {
                hooks.discard_results();
                match (self, state) {
                    $(
                        (Self::$variant(model), AutoCausalDecodeState::$variant(state)) => {
                            by_capability!($cached_hooks {
                                HookedCausalLanguageModel::<B>::decode_with_hooks(
                                    model, input, state.as_mut(), options, hooks,
                                )
                            } else {
                                let _ = (model, state);
                                Err(self.cached_hooks_unavailable())
                            })
                        }
                    )+
                    _ => Err(foreign_causal_state_error()),
                }
            }
        }

        $(
            impl<B: Backend> From<$model<B>> for AutoCausalLm<B> {
                /// Wraps the concrete module without copying, loading, or transforming its parameters.
                fn from(model: $model<B>) -> Self {
                    Self::$variant(model)
                }
            }
        )+
    };
}

// `experiments: pending` marks a family whose `HookedModel`/`StagedModel`
// implementation has not landed, and `cached_hooks: pending` one without
// `HookedCausalLanguageModel`; switching the word to `supported` is the whole
// integration step once it has.
causal_registry! {
    // DeepSeek-V2 and DeepSeek-V3 decoder with multi-head latent attention and sparse experts.
    DeepseekV2 {
        model_type: "deepseek_v2",
        aliases: ["deepseek_v3"],
        model: DeepseekV2ForCausalLm,
        config: DeepseekV2Config,
        state: DeepseekV2DecodeState,
        experiments: supported,
        cached_hooks: supported,
    },
    // Muse Glimmer dense decoder with sliding/full hybrid attention.
    MuseGlimmer {
        model_type: "muse_glimmer_text",
        model: MuseGlimmerForCausalLm,
        config: MuseGlimmerTextConfig,
        state: MuseGlimmerDecodeState,
        experiments: supported,
        cached_hooks: pending,
    },
    // NVIDIA Nemotron-H decoder with interleaved Mamba2, attention, dense, and MoE blocks.
    NemotronH {
        model_type: "nemotron_h",
        model: NemotronHForCausalLm,
        config: NemotronHConfig,
        state: NemotronHDecodeState,
        experiments: supported,
        cached_hooks: supported,
    },
    // Qwen3.5/Qwen3.8 gated-DeltaNet and full-attention hybrid decoder.
    Qwen3_5 {
        model_type: "qwen3_5_text",
        model: Qwen3_5ForCausalLm,
        config: Qwen3_5TextConfig,
        state: Qwen3_5DecodeState,
        experiments: supported,
        cached_hooks: supported,
    },
    // Qwen3 decoder with token-routed sparse SwiGLU experts.
    Qwen3Moe {
        model_type: "qwen3_moe",
        model: Qwen3MoeForCausalLm,
        config: Qwen3MoeConfig,
        state: Qwen3MoeDecodeState,
        experiments: supported,
        cached_hooks: supported,
    },
    // OpenAI gpt-oss sparse decoder with attention sinks and MXFP4 experts.
    GptOss {
        model_type: "gpt_oss",
        model: GptOssForCausalLm,
        config: GptOssConfig,
        state: GptOssDecodeState,
        experiments: supported,
        cached_hooks: supported,
    },
    // Llama-family dense decoder: Llama 2/3.x, Mistral, Qwen2/2.5, Qwen3, SmolLM3, and OLMo 2.
    Llama {
        model_type: "llama",
        aliases: ["mistral", "qwen2", "qwen3", "smollm3", "olmo2"],
        model: LlamaForCausalLm,
        config: LlamaFamilyConfig,
        state: LlamaDecodeState,
        experiments: supported,
        cached_hooks: supported,
    },
    // Gemma 2 and Gemma 3 text decoders, including the text tower of multimodal Gemma 3.
    Gemma {
        model_type: "gemma2",
        aliases: ["gemma3_text"],
        model: GemmaForCausalLm,
        config: GemmaConfig,
        state: GemmaDecodeState,
        experiments: supported,
        cached_hooks: supported,
    },
}

/// Reports a causal `model_type` with no executable registry entry.
fn unsupported_causal_model_type(model_type: &str) -> Error {
    Error::UnsupportedArchitecture(format!(
        "causal model_type `{model_type}` is not executable; supported values: {}",
        <AutoCausalConfig as ArchitectureConfig>::MODEL_TYPES.join(", ")
    ))
}

/// Reports a decode state allocated by a different causal family.
fn foreign_causal_state_error() -> Error {
    Error::Cache("automatic causal decode state belongs to a different architecture".into())
}

impl<B: Backend> AutoCausalLm<B> {
    /// Names the selected family when hooks are unavailable in its cached passes.
    #[allow(
        dead_code,
        reason = "called only from `cached_hooks: pending` registry entries, which may be none"
    )]
    fn cached_hooks_unavailable(&self) -> Error {
        let supported = AutoCausalConfig::MODEL_TYPES
            .iter()
            .copied()
            .filter(|model_type| {
                AutoCausalConfig::from_model_type(model_type)
                    .is_some_and(AutoCausalConfig::supports_cached_hooks)
            })
            .collect::<Vec<_>>();
        Error::BackendCapability(format!(
            "hooks in cached passes are not implemented for model_type `{}`; run forward_with_hooks over the complete text instead, or use one of: {}",
            self.config().model_type(),
            supported.join(", ")
        ))
    }

    /// Names the selected family when its hooks and staged execution are unavailable.
    #[allow(
        dead_code,
        reason = "called only from `experiments: pending` registry entries, which may be none"
    )]
    fn experiments_unavailable(&self) -> Error {
        let supported = AutoCausalConfig::ALL
            .iter()
            .filter(|family| family.supports_experiments())
            .map(|family| family.model_type())
            .collect::<Vec<_>>();
        Error::BackendCapability(format!(
            "activation hooks and staged execution are not implemented for model_type `{}`; automatic causal families with experiment support: {}",
            self.config().model_type(),
            supported.join(", ")
        ))
    }
}

/// Fails a hook-scoped call for a family without experiment support.
///
/// An empty scope runs first so captures left in `hooks` by earlier runs are
/// cleared, exactly as any failed hooked pass clears them; its own result (a
/// preflight rejection when actions are registered) is superseded by `error`,
/// which names the family. No callback or model computation runs.
#[allow(
    dead_code,
    reason = "called only from `experiments: pending` registry entries, which may be none"
)]
fn reject_hooks<B: Backend, T>(hooks: &mut Hooks<'_, B>, error: Error) -> Result<T> {
    let _cleared = hooks.run(Vec::new(), |_| Ok(()));
    Err(error)
}

impl<B: Backend> HookedModel<B> for AutoCausalLm<B> {
    /// Token IDs, optional padding mask, and optional positions.
    type Input = CausalLmInput<B>;
    /// Selected logits and requested diagnostics.
    type Output = CausalLmOutput<B>;

    /// Runs [`AutoCausalLm::activation_points`].
    fn activation_points(&self) -> Result<Vec<PointInfo>> {
        AutoCausalLm::activation_points(self)
    }

    /// Runs [`AutoCausalLm::components`].
    fn components(&self) -> Result<Vec<Component>> {
        AutoCausalLm::components(self)
    }

    /// Runs [`AutoCausalLm::forward_with_hooks`].
    fn forward_with_hooks(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        AutoCausalLm::forward_with_hooks(self, input, options, hooks)
    }
}

impl<B: Backend> ModelWeights<B> for AutoCausalLm<B> {
    delegate_model_weights!(self => self.weights());
}

impl<B: Backend> CausalLanguageModel<B> for AutoCausalLm<B> {
    /// Family discriminator used by generic causal-model clients.
    type Config = AutoCausalConfig;
    /// External state tagged with its concrete causal family.
    type State = AutoCausalDecodeState<B>;

    /// Delegates the causal trait entry point to the checked enum dispatch.
    fn forward(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        AutoCausalLm::forward(self, input, options)
    }

    /// Allocates external state through the checked inherent method without registering caches as parameters.
    fn new_decode_state(
        &self,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<Self::State> {
        AutoCausalLm::new_decode_state(self, config, batch_size, device)
    }

    /// Dispatches prompt prefill and rejects a state belonging to another architecture.
    fn prefill(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        AutoCausalLm::prefill(self, input, state, options)
    }

    /// Dispatches continuation tokens with architecture-matched causal decode state.
    fn decode(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        AutoCausalLm::decode(self, input, state, options)
    }
}

// Encoder-decoder registry.

/// Registry-level configuration associated with [`Seq2SeqLanguageModel`].
///
/// The complete checkpoint configuration remains available through
/// [`AutoSeq2SeqLm::config`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AutoSeq2SeqConfig {
    /// T5, FLAN-T5, T5 v1.1, and UL2 runtime.
    T5,
}

impl ArchitectureConfig for AutoSeq2SeqConfig {
    /// Checkpoint discriminator accepted by the encoder-decoder configuration registry.
    const MODEL_TYPES: &'static [&'static str] = &["t5"];

    /// Registry discriminators are constructed only for executable families.
    fn validate(&self) -> Result<()> {
        Ok(())
    }
}

/// Immutable architecture configuration borrowed from an automatic seq2seq model.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum AutoSeq2SeqConfigRef<'a> {
    /// T5, FLAN-T5, T5 v1.1, or UL2 configuration.
    T5(
        /// Borrowed T5 configuration owned by the selected model.
        &'a T5Config,
    ),
}

impl AutoSeq2SeqConfigRef<'_> {
    /// Returns the exact checkpoint `model_type` discriminator.
    pub fn model_type(self) -> &'static str {
        match self {
            Self::T5(_) => "t5",
        }
    }

    /// Returns the model vocabulary size.
    pub fn vocabulary_size(self) -> usize {
        match self {
            Self::T5(config) => config.vocab_size,
        }
    }
}

// External encoder-decoder state dispatch.

/// External decoder/cross-attention state paired with [`AutoSeq2SeqLm`].
#[derive(Debug)]
#[non_exhaustive]
pub enum AutoSeq2SeqDecodeState<B: Backend> {
    /// T5 decoder self-attention and immutable encoder cross-attention state.
    T5(
        /// T5 decoder cache and fixed encoder cross-attention state.
        T5DecodeState<B>,
    ),
}

impl<B: Backend> DecodeState<B> for AutoSeq2SeqDecodeState<B> {
    /// Returns the selected state's batch width, without inspecting parameter tensors.
    fn batch_size(&self) -> usize {
        match self {
            Self::T5(state) => state.batch_size(),
        }
    }

    /// Returns the selected architecture's declared decode capacity in tokens.
    fn capacity(&self) -> usize {
        match self {
            Self::T5(state) => state.capacity(),
        }
    }

    /// Borrows committed per-row logical lengths from the concrete decode state.
    fn lengths(&self) -> &[usize] {
        match self {
            Self::T5(state) => state.lengths(),
        }
    }

    /// Delegates reset to the concrete state, preserving its architecture-specific invariants.
    fn reset(&mut self) -> Result<()> {
        match self {
            Self::T5(state) => DecodeState::reset(state),
        }
    }

    /// Reorders batch rows through the concrete state's validation and update path.
    fn reorder(&mut self, indices: &[usize]) -> Result<()> {
        match self {
            Self::T5(state) => DecodeState::reorder(state, indices),
        }
    }

    /// Forwards a group-preserving reorder to the concrete state.
    ///
    /// T5 then gathers only decoder self-attention history and leaves each
    /// group's encoder output and projected cross-attention keys and values in
    /// place, so a beam step's reorder cost does not grow with source length.
    /// The trait default would instead run the full [`DecodeState::reorder`].
    fn reorder_within_groups(&mut self, indices: &[usize], group_size: usize) -> Result<()> {
        match self {
            Self::T5(state) => DecodeState::reorder_within_groups(state, indices, group_size),
        }
    }

    /// Delegates truncation to the architecture; unsupported recurrent rewinds remain errors.
    fn truncate(&mut self, lengths: &[usize]) -> Result<()> {
        match self {
            Self::T5(state) => DecodeState::truncate(state, lengths),
        }
    }

    /// Borrows the device on which the concrete decode state is allocated.
    fn device(&self) -> &B::Device {
        match self {
            Self::T5(state) => state.device(),
        }
    }

    /// Forks the concrete state inside the same variant.
    fn fork(&self) -> Result<Self> {
        match self {
            Self::T5(state) => DecodeState::fork(state).map(Self::T5),
        }
    }

    /// Copies rows between states of one family; the concrete state checks the geometry.
    fn copy_rows(&mut self, source: &Self, copies: &[RowCopy]) -> Result<()> {
        match (self, source) {
            (Self::T5(state), Self::T5(source)) => DecodeState::copy_rows(state, source, copies),
        }
    }

    /// Copies rows or prefixes of rows within the concrete state.
    fn copy_rows_within(&mut self, copies: &[RowCopy]) -> Result<()> {
        match self {
            Self::T5(state) => DecodeState::copy_rows_within(state, copies),
        }
    }

    /// Empties rows of the concrete state.
    fn clear_rows(&mut self, rows: &[usize]) -> Result<()> {
        match self {
            Self::T5(state) => DecodeState::clear_rows(state, rows),
        }
    }

    /// Asks the concrete state how much of a row's prefix it still represents.
    fn reusable_prefix(&self, row: usize, limit: usize) -> Result<usize> {
        match self {
            Self::T5(state) => DecodeState::reusable_prefix(state, row, limit),
        }
    }

    /// Asks the concrete state whether its rows ever forget a prefix.
    fn keeps_every_prefix(&self) -> bool {
        match self {
            Self::T5(state) => DecodeState::keeps_every_prefix(state),
        }
    }

    /// Asks the concrete state whether its decode and prefill paths agree.
    fn decode_matches_prefill(&self) -> bool {
        match self {
            Self::T5(state) => state.decode_matches_prefill(),
        }
    }

    /// Returns the number of allocated rows of the concrete state.
    fn allocated_rows(&self) -> usize {
        match self {
            Self::T5(state) => state.allocated_rows(),
        }
    }

    /// Returns the rows of the concrete state that model calls see.
    fn focused_rows(&self) -> Range<usize> {
        match self {
            Self::T5(state) => state.focused_rows(),
        }
    }

    /// Forwards a focus, which encoder-decoder states accept only for all rows.
    fn focus_rows(&mut self, rows: Range<usize>) -> Result<()> {
        match self {
            Self::T5(state) => DecodeState::focus_rows(state, rows),
        }
    }

    /// Saves the concrete state; the file does not name the checkpoint, so `identity` must.
    fn save(&self, path: &Path, identity: &str) -> Result<()> {
        match self {
            Self::T5(state) => DecodeState::save(state, path, identity),
        }
    }

    /// Restores the concrete state from a file of the same identity and geometry.
    fn load(&mut self, path: &Path, identity: &str) -> Result<()> {
        match self {
            Self::T5(state) => DecodeState::load(state, path, identity),
        }
    }
}

/// Automatic dispatch over all encoder-decoder architectures with executable graphs.
#[derive(Module, Debug)]
#[non_exhaustive]
pub enum AutoSeq2SeqLm<B: Backend> {
    /// T5, FLAN-T5, T5 v1.1, and UL2 encoder-decoder graph.
    T5(
        /// T5 encoder-decoder parameter graph selected for execution.
        T5ForConditionalGeneration<B>,
    ),
}

impl<B: Backend> AutoSeq2SeqLm<B> {
    /// Checkpoint model types currently accepted by this executable registry.
    pub const MODEL_TYPES: &'static [&'static str] = &["t5"];

    /// Parses a direct configuration and initializes its lazy graph.
    ///
    /// Parameters are lazy, but the graph allocates host-side module
    /// structures in proportion to the declared depth. Validation caps each
    /// stack at [`MAX_LAYERS`](crate::models::config::MAX_LAYERS) (2^18)
    /// blocks. A T5 graph measured 28.8 GB of host memory at the former 2^20
    /// bound per stack, so one near the current bound needs roughly a quarter
    /// of that (extrapolated, not measured). Screen untrusted configurations
    /// before calling this, or use
    /// [`Self::load_local`], which checks the depth against the checkpoint
    /// before it builds the graph.
    pub fn from_config_json(json: &str, device: &B::Device) -> Result<Self> {
        match detect_model_type(json)?.as_str() {
            "t5" => {
                let config = T5Config::from_json_str(json)?;
                T5ForConditionalGeneration::init(config, device).map(Self::T5)
            }
            model_type => Err(Error::UnsupportedArchitecture(format!(
                "seq2seq model_type `{model_type}` is not executable; supported values: {}",
                Self::MODEL_TYPES.join(", ")
            ))),
        }
    }

    /// Returns the concrete architecture configuration without cloning it.
    pub fn config(&self) -> AutoSeq2SeqConfigRef<'_> {
        match self {
            Self::T5(model) => AutoSeq2SeqConfigRef::T5(model.config()),
        }
    }

    /// Encodes source tokens bidirectionally through the selected variant.
    pub fn encode(
        &self,
        source: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<EncoderOutput<B>> {
        match self {
            Self::T5(model) => Seq2SeqLanguageModel::encode(model, source, options),
        }
    }

    /// Evaluates the complete stateless encoder-decoder graph.
    pub fn forward(
        &self,
        input: Seq2SeqInput<B>,
        options: &ForwardOptions,
    ) -> Result<Seq2SeqOutput<B>> {
        match self {
            Self::T5(model) => Seq2SeqLanguageModel::forward(model, input, options),
        }
    }

    /// Lists the selected model's encoder and decoder activation points, in emission order.
    ///
    /// This is the family's own [`HookedModel`] catalog: every encoder point,
    /// then every decoder point. Loaded checkpoints expose this method through
    /// `loaded.model()`.
    pub fn activation_points(&self) -> Result<Vec<PointInfo>> {
        match self {
            Self::T5(model) => HookedModel::<B>::activation_points(model),
        }
    }

    /// Observes or changes tensors during the complete stateless encoder-decoder graph.
    ///
    /// Delegates to the family's [`HookedModel::forward_with_hooks`], including
    /// its documented mask and cache restrictions; see
    /// [`T5ForConditionalGeneration::forward_with_hooks`].
    pub fn forward_with_hooks(
        &self,
        input: Seq2SeqInput<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Seq2SeqOutput<B>> {
        match self {
            Self::T5(model) => HookedModel::<B>::forward_with_hooks(model, input, options, hooks),
        }
    }

    /// Allocates architecture-matched decoder state for the selected model.
    pub fn new_decode_state(
        &self,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<AutoSeq2SeqDecodeState<B>> {
        match self {
            Self::T5(model) => {
                Seq2SeqLanguageModel::new_decode_state(model, config, batch_size, device)
                    .map(AutoSeq2SeqDecodeState::T5)
            }
        }
    }

    /// Prefills an architecture-matched decoder from reusable encoder output.
    pub fn prefill_decoder(
        &self,
        encoder: &EncoderOutput<B>,
        decoder: CausalLmInput<B>,
        state: &mut AutoSeq2SeqDecodeState<B>,
        options: &ForwardOptions,
    ) -> Result<Seq2SeqOutput<B>> {
        match (self, state) {
            (Self::T5(model), AutoSeq2SeqDecodeState::T5(state)) => {
                Seq2SeqLanguageModel::prefill_decoder(model, encoder, decoder, state, options)
            }
        }
    }

    /// Decodes continuation tokens using matched encoder and decoder state.
    pub fn decode(
        &self,
        encoder: &EncoderOutput<B>,
        input: DecodeInput<B>,
        state: &mut AutoSeq2SeqDecodeState<B>,
        options: &ForwardOptions,
    ) -> Result<Seq2SeqOutput<B>> {
        match (self, state) {
            (Self::T5(model), AutoSeq2SeqDecodeState::T5(state)) => {
                Seq2SeqLanguageModel::decode(model, encoder, input, state, options)
            }
        }
    }
}

impl<B: Backend> Seq2SeqLanguageModel<B> for AutoSeq2SeqLm<B> {
    /// Family discriminator used by generic encoder-decoder clients.
    type Config = AutoSeq2SeqConfig;
    /// External decoder state tagged with its encoder-decoder family.
    type State = AutoSeq2SeqDecodeState<B>;

    /// Dispatches bidirectional source encoding through the sequence-to-sequence trait.
    fn encode(
        &self,
        source: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<EncoderOutput<B>> {
        AutoSeq2SeqLm::encode(self, source, options)
    }

    /// Delegates the sequence-to-sequence trait entry point to the concrete graph.
    fn forward(
        &self,
        input: Seq2SeqInput<B>,
        options: &ForwardOptions,
    ) -> Result<Seq2SeqOutput<B>> {
        AutoSeq2SeqLm::forward(self, input, options)
    }

    /// Allocates external state through the checked inherent method without registering caches as parameters.
    fn new_decode_state(
        &self,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<Self::State> {
        AutoSeq2SeqLm::new_decode_state(self, config, batch_size, device)
    }

    /// Dispatches decoder prompt prefill using reusable encoder output and external state.
    fn prefill_decoder(
        &self,
        encoder: &EncoderOutput<B>,
        decoder: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<Seq2SeqOutput<B>> {
        AutoSeq2SeqLm::prefill_decoder(self, encoder, decoder, state, options)
    }

    /// Dispatches continuation tokens with the reusable encoder output and decoder state.
    fn decode(
        &self,
        encoder: &EncoderOutput<B>,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<Seq2SeqOutput<B>> {
        AutoSeq2SeqLm::decode(self, encoder, input, state, options)
    }
}

impl<B: Backend> HookedModel<B> for AutoSeq2SeqLm<B> {
    /// Source and target tokens of one complete pass.
    type Input = Seq2SeqInput<B>;
    /// Encoder states and decoder logits.
    type Output = Seq2SeqOutput<B>;

    /// Runs [`AutoSeq2SeqLm::activation_points`].
    fn activation_points(&self) -> Result<Vec<PointInfo>> {
        AutoSeq2SeqLm::activation_points(self)
    }

    /// The family's own [`HookedModel::components`].
    fn components(&self) -> Result<Vec<Component>> {
        match self {
            Self::T5(model) => HookedModel::<B>::components(model),
        }
    }

    /// Runs [`AutoSeq2SeqLm::forward_with_hooks`].
    fn forward_with_hooks(
        &self,
        input: Seq2SeqInput<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Seq2SeqOutput<B>> {
        AutoSeq2SeqLm::forward_with_hooks(self, input, options, hooks)
    }
}

impl<B: Backend> ModelWeights<B> for AutoSeq2SeqLm<B> {
    delegate_model_weights!(self => match self {
        Self::T5(model) => model,
    });
}

impl<B: Backend> From<T5ForConditionalGeneration<B>> for AutoSeq2SeqLm<B> {
    /// Wraps the concrete module without copying, loading, or transforming its parameters.
    fn from(model: T5ForConditionalGeneration<B>) -> Self {
        Self::T5(model)
    }
}

/// Text configuration selected exactly as a family parser would select it.
///
/// Parsing goes through [`parse_text_config`], the path every family
/// `from_json_str` takes, so wrapper selection (`text_config`,
/// `language_config`, `llm_config`) and normalization of NVIDIA's legacy bare
/// `Infinity` literal cannot drift between family detection and family
/// parsing.
#[derive(serde::Deserialize)]
#[serde(transparent)]
struct SelectedTextConfig(
    /// The selected nested or direct configuration object.
    serde_json::Value,
);

impl Validate for SelectedTextConfig {
    /// Detection checks only the discriminator, after selection.
    fn validate(&self) -> core::result::Result<(), ConfigError> {
        Ok(())
    }
}

/// Extracts the architecture discriminator from direct or text-wrapped JSON.
pub(super) fn detect_model_type(json: &str) -> Result<String> {
    let SelectedTextConfig(candidate) =
        parse_text_config::<SelectedTextConfig>(json).map_err(|error| match error {
            ConfigLoadError::Json(error) => {
                Error::configuration("auto.config_json", format!("invalid JSON: {error}"))
            }
            ConfigLoadError::Validation(error) => {
                Error::configuration("auto.config_json", error.to_string())
            }
        })?;
    candidate
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| {
            Error::configuration(
                "auto.model_type",
                "configuration must contain a string model_type",
            )
        })
}

#[cfg(test)]
#[path = "auto_tests.rs"]
/// Registry parsing, family dispatch, and lifecycle regression tests.
pub(crate) mod tests;
