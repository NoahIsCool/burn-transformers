//! Dictionaries attached to a small model of every causal family.
//!
//! # Names and layouts
//!
//! Each family states the [`BlockLayout`] of its blocks, which decides what
//! the published activation names mean. For every block, the activations to
//! which the names resolve must satisfy the equations that define them in
//! TransformerLens and in Hugging Face modules, with all right-hand sides
//! evaluated by the model's own modules:
//!
//! ```text
//! resid_pre(0)    = embeddings
//! resid_pre(L+1)  = resid_post(L)
//! resid_post(L)   = resid_pre(L) + attn_out(L) + mlp_out(L)
//! resid_mid(L)    = resid_pre(L) + attn_out(L)                sequential blocks
//! attn_out(L)     = N(W_O [z_1 … z_H])                        N: output normalization, if any
//! mlp.input       = norm(hook_mlp_in) = gain ⊙ ln2.hook_normalized     RMSNorm
//! mlp.hook_pre    = W_in mlp.input
//! mlp_out(L)      = N(MLP(mlp.input)) = N(W_out mlp.hook_post)          second form: one branch
//! ```
//!
//! Names without an equal activation must be refused.
//!
//! # Splicing and padding
//!
//! A dictionary that reconstructs exactly, `x = max(x, 0) − max(−x, 0)`, must
//! not change any logit at any site of any family. A random dictionary must
//! change the valid tokens of a left-padded row exactly as in the same row
//! without padding, and must leave padded tokens alone.
//!
//! # Processed weights
//!
//! Many published dictionaries read a model whose weights TransformerLens had
//! rewritten. A model rewritten in the same way must differ from the original
//! exactly as the loaders' documentation says.
//!
//! # Training
//!
//! The last test trains a dictionary on a model's activations.

#![cfg(feature = "flex")]

#[path = "support/backend_numerics.rs"]
mod backend_numerics;
#[path = "support/deterministic_parameters.rs"]
mod deterministic_parameters;
#[path = "support/tiny_goldens.rs"]
mod tiny_goldens;

use burn::{
    backend::Flex,
    module::{Module, ModuleMapper, Param},
    nn::Embedding,
    tensor::{
        Int, Tensor, TensorData,
        backend::{Backend, BackendTypes},
    },
};
use deterministic_parameters::deterministic_parameters;
use transformers::{
    AutoCausalLm, CausalLmInput, CausalLmOutput, ForwardOptions, HookedModel, LogitsSelection,
    Result, TokenMask,
    architecture::{
        Activation, AttentionSpec, DecoderLayerSpec, DecoderSpec, DenseFeedForwardSpec,
        FeedForwardSpec, MixerSpec, NormPlacement, NormalizationSpec, PositionEncodingSpec,
        ResidualTopology, RopeScaling,
    },
    dictionary::{
        ActivationSite, AttachedCrossLayerTranscoder, AttachedDictionary, BlockLayout,
        BlockLayouts, CrossLayerTranscoderConfig, EmbeddingForm, FeatureActivation, FeatureEdit,
        InputPolicy, LayerFeatureEdit, OutputNorm,
        PublishedSite::{self, *},
        ReconstructionStatistics, ResidualOrder, SparseAutoencoder, SparseAutoencoderConfig,
        TranscoderConfig,
    },
    feed_forward::{DenseFeedForward, GatedFeedForward},
    intervention::{Hooks, Layer},
    models::{
        config::TokenIds,
        custom::ModularCausalLm,
        deepseek_v2::{
            DeepseekScoringFunction, DeepseekTopKMethod, DeepseekV2Config, DeepseekV2ForCausalLm,
        },
        gpt_neox::{GptNeoXConfig, GptNeoXForCausalLm},
        gpt2::{Gpt2Config, Gpt2ForCausalLm},
        llama::SublayerNorm,
        muse_glimmer::{MuseGlimmerForCausalLm, MuseGlimmerLayerType, MuseGlimmerTextConfig},
        nemotron_h::{NemotronHBlockType, NemotronHConfig, NemotronHForCausalLm},
        qwen3_5::{Qwen3_5ForCausalLm, Qwen3_5LayerType, Qwen3_5TextConfig},
        qwen3_moe::{Qwen3MoeConfig, Qwen3MoeForCausalLm},
    },
    normalization::{LayerNorm, RmsNorm},
    projection::Projection,
};

/// Deterministic F32 CPU backend.
type Cpu = Flex<f32, i32>;

/// The only device of [`Cpu`].
fn device() -> <Cpu as BackendTypes>::Device {
    Default::default()
}

/// Token IDs below every vocabulary used here.
const TOKENS: [[i64; 8]; 2] = [[1, 5, 9, 13, 17, 21, 25, 29], [2, 4, 8, 16, 31, 7, 14, 28]];
/// Padded columns at the start of the second row in [`padded_input`].
const PADDING: usize = 3;
/// Seed of all weights that are not loaded.
const SEED: u64 = 20_261_224;

/// Largest difference, relative to the largest compared value, between two F32
/// evaluations of the same few operations in another order or batch shape.
const TOLERANCE: f64 = 1e-5;

// Tensors.

/// Row-major values.
fn values<const D: usize>(tensor: Tensor<Cpu, D>) -> Vec<f64> {
    tensor.into_data().iter::<f64>().collect()
}

/// Asserts agreement within [`TOLERANCE`] of the largest expected value.
#[track_caller]
fn assert_close<const D: usize>(actual: Tensor<Cpu, D>, expected: Tensor<Cpu, D>, context: &str) {
    assert_eq!(actual.dims(), expected.dims(), "{context}: shape");
    let (actual, expected) = (values(actual), values(expected));
    let largest = |values: &[f64]| {
        values
            .iter()
            .fold(0.0_f64, |most, value| most.max(value.abs()))
    };
    let gap = actual
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    let scale = largest(&expected);
    assert!(scale > 0.0, "{context}: nothing to compare");
    // Written so that NaN fails.
    assert!(
        gap <= TOLERANCE * scale,
        "{context}: differs by {gap:e} at magnitude {scale:e}"
    );
}

/// Asserts numerically equal values.
#[track_caller]
fn assert_same<const D: usize>(actual: Tensor<Cpu, D>, expected: Tensor<Cpu, D>, context: &str) {
    assert_eq!(actual.dims(), expected.dims(), "{context}: shape");
    assert!(
        values(actual) == values(expected),
        "{context}: values differ"
    );
}

/// Uploads token IDs.
fn ids<const R: usize, const C: usize>(rows: [[i64; C]; R]) -> Tensor<Cpu, 2, Int> {
    Tensor::from_data(TensorData::new(rows.concat(), [R, C]), &device())
}

/// Two complete rows.
fn complete_input() -> CausalLmInput<Cpu> {
    CausalLmInput {
        token_ids: ids(TOKENS),
        token_mask: None,
        position_ids: None,
    }
}

/// The same rows with [`PADDING`] masked columns before the second one's last tokens.
fn padded_input() -> (CausalLmInput<Cpu>, TokenMask<Cpu>) {
    let mut positions = [[0, 1, 2, 3, 4, 5, 6, 7]; 2];
    let mut included = [[1_i64; 8]; 2];
    for column in 0..8 {
        positions[1][column] = column.saturating_sub(PADDING) as i64;
        included[1][column] = i64::from(column >= PADDING);
    }
    let mask = TokenMask::new(ids(included).equal_elem(1));
    let input = CausalLmInput {
        token_ids: ids(TOKENS),
        token_mask: Some(mask.clone()),
        position_ids: Some(ids(positions)),
    };
    (input, mask)
}

/// The valid tokens of the padded row alone.
fn row_without_padding() -> CausalLmInput<Cpu> {
    CausalLmInput {
        token_ids: ids(TOKENS).slice([1..2, PADDING..8]),
        token_mask: None,
        position_ids: None,
    }
}

// Families.

/// Evaluates a module on `[batch, token, channel]`.
type Map = Box<dyn Fn(Tensor<Cpu, 3>) -> Tensor<Cpu, 3>>;
/// Looks up token IDs.
type Embed = Box<dyn Fn(Tensor<Cpu, 2, Int>) -> Tensor<Cpu, 3>>;
/// Runs a model with hooks and returns all logits.
type Run = Box<dyn Fn(CausalLmInput<Cpu>, &mut Hooks<'_, Cpu>) -> Result<Tensor<Cpu, 3>>>;

/// The normalization before a sublayer.
struct InputNorm {
    /// The module.
    apply: Map,
    /// Its learned gain, for RMSNorm.
    gain: Option<Tensor<Cpu, 1>>,
}

/// Modules of a block's attention.
struct Attention {
    /// Normalization of its input; `None` if it reads the residual stream.
    input_norm: Option<Map>,
    /// Output projection of `[z_1 … z_H]`, unless a gate precedes it.
    project_heads: Option<Map>,
    /// Normalization of its output.
    output_norm: Option<Map>,
}

/// Modules of a block's feed-forward sublayer.
struct Mlp {
    /// Normalization of its input; `None` if it reads the residual stream.
    input_norm: Option<InputNorm>,
    /// The network, unless it consists of experts.
    dense: Option<Dense>,
    /// Normalization of its output.
    output_norm: Option<Map>,
}

/// A dense feed-forward network.
struct Dense {
    /// The whole network.
    apply: Map,
    /// Input to `hook_pre`: the gate's projection, or the only one.
    project_in: Map,
    /// `hook_post` to output, for a network with one branch.
    project_out: Option<Map>,
}

/// One block: what the library states about it, and its modules.
struct Block {
    /// Layout under test.
    layout: BlockLayout,
    /// `None` for a block without a mixer, and for a mixer without heads.
    attention: Option<Attention>,
    /// `None` for a block without a feed-forward sublayer.
    mlp: Option<Mlp>,
}

/// A small model of one family.
struct Family {
    /// Name for messages.
    name: String,
    /// The model.
    run: Run,
    /// Residual width.
    width: usize,
    /// What the first block reads for some token IDs, unless positions are added.
    embed: Option<Embed>,
    /// Layouts under test, one per block.
    layouts: Vec<BlockLayout>,
    /// Blocks in order; empty if the modules are private.
    blocks: Vec<Block>,
}

/// Boxes any hooked causal model.
fn run<M>(model: M) -> Run
where
    M: HookedModel<Cpu, Input = CausalLmInput<Cpu>, Output = CausalLmOutput<Cpu>> + 'static,
{
    let options = ForwardOptions {
        logits: LogitsSelection::All,
        ..ForwardOptions::default()
    };
    Box::new(move |input, hooks| Ok(model.forward_with_hooks(input, &options, hooks)?.logits))
}

/// A linear projection, computed by Burn's module instead of this library's.
fn linear(module: &Projection<Cpu>) -> Map {
    let module = module.clone().into_linear().unwrap();
    Box::new(move |input| module.forward(input))
}

/// An RMSNorm with its learned gain.
fn rms(module: &RmsNorm<Cpu>) -> Map {
    let module = module.clone();
    Box::new(move |input| module.forward(input))
}

/// A LayerNorm with gain and bias.
fn layer_norm(module: &LayerNorm<Cpu>) -> Map {
    let module = module.clone();
    Box::new(move |input| module.forward(input))
}

/// An RMSNorm before an MLP.
fn rms_input(module: &RmsNorm<Cpu>) -> Option<InputNorm> {
    let weight = module.weight.val();
    Some(InputNorm {
        apply: rms(module),
        gain: Some(if module.zero_centered {
            weight + 1.0
        } else {
            weight
        }),
    })
}

/// A LayerNorm before an MLP.
fn layer_norm_input(module: &LayerNorm<Cpu>) -> Option<InputNorm> {
    Some(InputNorm {
        apply: layer_norm(module),
        gain: None,
    })
}

/// `down(act(gate(x)) ⊙ up(x))`.
fn gated(module: &GatedFeedForward<Cpu>) -> Dense {
    let network = module.clone();
    Dense {
        apply: Box::new(move |input| network.forward(input).unwrap()),
        project_in: linear(&module.gate_proj),
        project_out: None,
    }
}

/// `down(act(up(x)))`.
fn plain(module: &DenseFeedForward<Cpu>) -> Dense {
    let network = module.clone();
    Dense {
        apply: Box::new(move |input| network.forward(input).unwrap()),
        project_in: linear(&module.up_proj),
        project_out: Some(linear(&module.down_proj)),
    }
}

/// Rows of an embedding matrix times a constant.
fn rows(module: &Embedding<Cpu>, scale: f64) -> Option<Embed> {
    let module = module.clone();
    Some(Box::new(move |ids| module.forward(ids) * scale))
}

/// Attention and MLP that read normalized inputs and add their outputs unchanged.
fn pre_norm(
    attention_norm: &RmsNorm<Cpu>,
    heads: Option<&Projection<Cpu>>,
    mlp_norm: &RmsNorm<Cpu>,
    dense: Option<Dense>,
) -> (Option<Attention>, Option<Mlp>) {
    let attention = Attention {
        input_norm: Some(rms(attention_norm)),
        project_heads: heads.map(linear),
        output_norm: None,
    };
    let mlp = Mlp {
        input_norm: rms_input(mlp_norm),
        dense,
        output_norm: None,
    };
    (Some(attention), Some(mlp))
}

/// The same with a normalization of each output.
fn sandwich(
    attention: [&RmsNorm<Cpu>; 2],
    heads: Option<&Projection<Cpu>>,
    mlp: [&RmsNorm<Cpu>; 2],
    dense: Option<Dense>,
) -> (Option<Attention>, Option<Mlp>) {
    let (first, second) = pre_norm(attention[0], heads, mlp[0], dense);
    let first = first.map(|sublayer| Attention {
        output_norm: Some(rms(attention[1])),
        ..sublayer
    });
    let second = second.map(|sublayer| Mlp {
        output_norm: Some(rms(mlp[1])),
        ..sublayer
    });
    (first, second)
}

/// Embedding, residual width, and the sublayers of every block of a registered model.
type Parts = (Option<Embed>, usize, Vec<(Option<Attention>, Option<Mlp>)>);

/// Takes a registered model apart. A new family belongs here and in `DICTIONARIES.md`.
fn parts(name: &str, model: &AutoCausalLm<Cpu>) -> Parts {
    match model {
        AutoCausalLm::Llama(model) => {
            let blocks = model.model.layers.iter().map(|layer| {
                let heads = Some(&layer.self_attn.o_proj);
                let dense = Some(gated(&layer.mlp));
                match layer.sublayer_norm {
                    SublayerNorm::Input => {
                        pre_norm(&layer.attention_norm, heads, &layer.mlp_norm, dense)
                    }
                    // OLMo 2: x + N(F(x)).
                    SublayerNorm::Output => {
                        let attention = Attention {
                            input_norm: None,
                            project_heads: heads.map(linear),
                            output_norm: Some(rms(&layer.attention_norm)),
                        };
                        let mlp = Mlp {
                            input_norm: None,
                            dense,
                            output_norm: Some(rms(&layer.mlp_norm)),
                        };
                        (Some(attention), Some(mlp))
                    }
                }
            });
            let embed = rows(&model.model.embed_tokens, 1.0);
            (embed, model.config().hidden_size, blocks.collect())
        }
        AutoCausalLm::Gemma(model) => {
            let blocks = model.model.layers.iter().map(|layer| {
                sandwich(
                    [&layer.input_layernorm, &layer.post_attention_layernorm],
                    Some(&layer.self_attn.o_proj),
                    [
                        &layer.pre_feedforward_layernorm,
                        &layer.post_feedforward_layernorm,
                    ],
                    Some(gated(&layer.mlp)),
                )
            });
            let width = model.config().hidden_size;
            let embed = rows(&model.model.embed_tokens, (width as f64).sqrt());
            (embed, width, blocks.collect())
        }
        AutoCausalLm::GptOss(model) => {
            let blocks = model.model.layers.iter().map(|layer| {
                let heads = Some(&layer.self_attn.o_proj);
                let (before, after) = (&layer.input_layernorm, &layer.post_attention_layernorm);
                pre_norm(before, heads, after, None)
            });
            let embed = rows(&model.model.embed_tokens, 1.0);
            (embed, model.config().hidden_size, blocks.collect())
        }
        AutoCausalLm::Qwen3Moe(model) => {
            let blocks = model.model.layers.iter().map(|layer| {
                let heads = Some(&layer.self_attn.o_proj);
                let (before, after) = (&layer.input_layernorm, &layer.post_attention_layernorm);
                pre_norm(before, heads, after, layer.dense_mlp.as_ref().map(gated))
            });
            let embed = rows(&model.model.embed_tokens, 1.0);
            (embed, model.config().hidden_size, blocks.collect())
        }
        AutoCausalLm::DeepseekV2(model) => {
            let blocks = model.model.layers.iter().map(|layer| {
                let heads = Some(&layer.self_attn.o_proj);
                let (before, after) = (&layer.input_layernorm, &layer.post_attention_layernorm);
                pre_norm(before, heads, after, layer.dense_mlp.as_ref().map(gated))
            });
            let embed = rows(&model.model.embed_tokens, 1.0);
            (embed, model.config().hidden_size, blocks.collect())
        }
        AutoCausalLm::Qwen3_5(model) => {
            let blocks = model.model.layers.iter().map(|layer| {
                let (before, after) = (&layer.input_layernorm, &layer.post_attention_layernorm);
                pre_norm(before, None, after, Some(gated(&layer.mlp)))
            });
            let embed = rows(&model.model.embed_tokens, 1.0);
            (embed, model.config().hidden_size, blocks.collect())
        }
        AutoCausalLm::MuseGlimmer(model) => {
            let blocks = model.model.layers.iter().map(|layer| {
                sandwich(
                    [&layer.input_layernorm, &layer.post_attention_layernorm],
                    None,
                    [
                        &layer.pre_feedforward_layernorm,
                        &layer.post_feedforward_layernorm,
                    ],
                    Some(gated(&layer.mlp)),
                )
            });
            // Embeddings are scaled to unit root mean square.
            let (table, epsilon) = (
                model.model.embed_tokens.clone(),
                model.config().rms_norm_eps,
            );
            let embed: Embed = Box::new(move |ids| {
                let rows = table.forward(ids);
                rows.clone() / (rows.square().mean_dim(2) + epsilon).sqrt()
            });
            (Some(embed), model.config().hidden_size, blocks.collect())
        }
        AutoCausalLm::NemotronH(model) => {
            let blocks = model.model.layers.iter().map(|block| {
                let heads = block.attention.as_ref().map(|attention| &attention.o_proj);
                let dense = block.mlp.as_ref().map(plain);
                let (attention, mlp) = pre_norm(&block.norm, heads, &block.norm, dense);
                match block.block_type {
                    NemotronHBlockType::LinearAttention | NemotronHBlockType::FullAttention => {
                        (attention, None)
                    }
                    NemotronHBlockType::Mlp | NemotronHBlockType::Moe => (None, mlp),
                }
            });
            let embed = rows(&model.model.embed_tokens, 1.0);
            (embed, model.config().hidden_size, blocks.collect())
        }
        _ => panic!("{name}: add this family's modules"),
    }
}

/// Combines the modules of a model with the layouts it states.
fn describe<M>(name: &str, model: M, (embed, width, sublayers): Parts) -> Family
where
    M: BlockLayouts
        + HookedModel<Cpu, Input = CausalLmInput<Cpu>, Output = CausalLmOutput<Cpu>>
        + 'static,
{
    let blocks = sublayers
        .into_iter()
        .enumerate()
        .map(|(layer, (attention, mlp))| Block {
            layout: model.block_layout(layer).unwrap(),
            attention,
            mlp,
        })
        .collect::<Vec<_>>();
    // Layers past the end have no layout.
    let error = model.block_layout(blocks.len()).unwrap_err().to_string();
    assert!(error.contains("does not exist"), "{name}: {error}");
    Family {
        name: name.into(),
        run: run(model),
        width,
        embed,
        layouts: blocks.iter().map(|block| block.layout).collect(),
        blocks,
    }
}

/// Describes a model of the automatic registry.
fn registered(name: &str, model: AutoCausalLm<Cpu>) -> Family {
    let model = varied(model);
    let parts = parts(name, &model);
    describe(name, model, parts)
}

/// Loads a committed tiny checkpoint.
fn golden(case: &str) -> Family {
    let model = tiny_goldens::load::<Cpu>(&tiny_goldens::fixture(case), &device());
    registered(case, model)
}

/// Models of all causal families, with committed or seeded weights.
fn families() -> Vec<Family> {
    let goldens = [
        "llama3",
        "llama-bias-tied",
        "mistral-sliding",
        "olmo2",
        "qwen2",
        "qwen3",
        "smollm3",
        "gemma2",
        "gemma3-text",
        "gpt-oss",
    ];
    let mut families = goldens.into_iter().map(golden).collect::<Vec<_>>();
    families.extend([
        registered(
            "Qwen3.5",
            AutoCausalLm::Qwen3_5(seeded(Qwen3_5ForCausalLm::init(qwen3_5(), &device()))),
        ),
        registered(
            "Qwen3-MoE",
            AutoCausalLm::Qwen3Moe(seeded(Qwen3MoeForCausalLm::init(qwen3_moe(), &device()))),
        ),
        registered(
            "DeepSeek-V2",
            AutoCausalLm::DeepseekV2(seeded(DeepseekV2ForCausalLm::init(
                deepseek_v2(),
                &device(),
            ))),
        ),
        registered(
            "Muse Glimmer",
            AutoCausalLm::MuseGlimmer(seeded(MuseGlimmerForCausalLm::init(
                muse_glimmer(),
                &device(),
            ))),
        ),
        registered(
            "Nemotron-H",
            AutoCausalLm::NemotronH(seeded(NemotronHForCausalLm::init(nemotron_h(), &device()))),
        ),
        gpt2(),
        gpt_neox(gpt_neox_model(true), "GPT-NeoX, parallel"),
        gpt_neox(gpt_neox_model(false), "GPT-NeoX, sequential"),
        composed(NormPlacement::Pre),
        composed(NormPlacement::Post),
        composed(NormPlacement::Sandwich),
    ]);
    families
}

/// Gives every gain and bias distinct elements.
///
/// Most are initialized to ones or zeros, which would hide a gain or bias
/// that an equation forgets.
fn varied<M: Module<Cpu>>(model: M) -> M {
    model.map(&mut VaryVectors)
}

/// [`ModuleMapper`] behind [`varied`].
struct VaryVectors;

impl ModuleMapper<Cpu> for VaryVectors {
    /// Adds `0.05 · (7 i mod 11)` to element `i` of a vector.
    fn map_float<const D: usize>(
        &mut self,
        parameter: Param<Tensor<Cpu, D>>,
    ) -> Param<Tensor<Cpu, D>> {
        if D != 1 {
            return parameter;
        }
        parameter.map(|value| {
            let shape = value.dims();
            let added = (0..shape[0]).map(|index| 0.05 * (index * 7 % 11) as f32);
            let added = TensorData::new(added.collect::<Vec<_>>(), shape);
            value.clone() + Tensor::from_data(added, &value.device())
        })
    }
}

/// Replaces random initial weights by values that depend on [`SEED`] alone.
fn seeded<B: Backend, M: Module<B>>(model: Result<M>) -> M {
    deterministic_parameters(model.unwrap(), SEED)
}

/// Attention and MLP that read inputs with LayerNorm.
fn layer_norm_block(
    attention_norm: &LayerNorm<Cpu>,
    heads: &Projection<Cpu>,
    mlp_norm: &LayerNorm<Cpu>,
    mlp: &DenseFeedForward<Cpu>,
) -> (Option<Attention>, Option<Mlp>) {
    let attention = Attention {
        input_norm: Some(layer_norm(attention_norm)),
        project_heads: Some(linear(heads)),
        output_norm: None,
    };
    let mlp = Mlp {
        input_norm: layer_norm_input(mlp_norm),
        dense: Some(plain(mlp)),
        output_norm: None,
    };
    (Some(attention), Some(mlp))
}

/// GPT-2: LayerNorm, an MLP with one branch, and learned positions.
fn gpt2() -> Family {
    let model = varied(seeded(Gpt2ForCausalLm::<Cpu>::init(
        Gpt2Config {
            vocab_size: 32,
            n_embd: 16,
            n_head: 4,
            n_layer: 2,
            n_positions: 16,
            n_inner: Some(24),
            ..Gpt2Config::default()
        },
        &device(),
    )));
    let blocks = model.model.layers.iter().map(|layer| {
        let heads = &layer.attention.o_proj;
        layer_norm_block(&layer.attention_norm, heads, &layer.mlp_norm, &layer.mlp)
    });
    let parts = (None, 16, blocks.collect());
    describe("GPT-2", model, parts)
}

/// GPT-NeoX with sublayers in parallel, as in Pythia, or in sequence.
fn gpt_neox_model(parallel: bool) -> GptNeoXForCausalLm<Cpu> {
    varied(seeded(GptNeoXForCausalLm::<Cpu>::init(
        GptNeoXConfig {
            hidden_size: 16,
            intermediate_size: 24,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            vocab_size: 32,
            max_position_embeddings: 16,
            rotary_pct: Some(0.5),
            use_parallel_residual: parallel,
            ..GptNeoXConfig::default()
        },
        &device(),
    )))
}

/// Describes a GPT-NeoX model.
fn gpt_neox(model: GptNeoXForCausalLm<Cpu>, name: &str) -> Family {
    let blocks = model.layers.iter().map(|layer| {
        let heads = &layer.attention.o_proj;
        let (before, after) = (&layer.input_layernorm, &layer.post_attention_layernorm);
        layer_norm_block(before, heads, after, &layer.mlp)
    });
    let parts = (rows(&model.embed_in, 1.0), 16, blocks.collect());
    describe(name, model, parts)
}

/// Specification of a composed model with two blocks.
fn composed_spec(norm_placement: NormPlacement) -> DecoderSpec {
    let norm = NormalizationSpec::Rms {
        epsilon: 1e-6,
        zero_centered: false,
    };
    let block = DecoderLayerSpec {
        mixer: MixerSpec::Attention(AttentionSpec {
            query_heads: 2,
            key_value_heads: 1,
            head_dim: 4,
            query_key_norm: true,
            output_gate: false,
            position: PositionEncodingSpec::Rope {
                theta: 10_000.0,
                rotary_dim: 4,
                scaling: RopeScaling::None,
            },
        }),
        feed_forward: FeedForwardSpec::Dense(DenseFeedForwardSpec {
            intermediate_size: 12,
            activation: Activation::Silu,
            bias: false,
        }),
        mixer_norm: norm,
        feed_forward_norm: norm,
        norm_placement,
        residual: ResidualTopology::Add,
    };
    DecoderSpec {
        vocabulary_size: 32,
        hidden_size: 8,
        layers: vec![block; 2],
        final_norm: norm,
        tie_word_embeddings: false,
        max_position_embeddings: 32,
        embedding_scale: None,
        final_logit_softcap: None,
    }
}

/// A composed model. Its modules are private, so only its layouts are listed.
fn composed(norm_placement: NormPlacement) -> Family {
    let spec = composed_spec(norm_placement);
    let layouts = (0..2).map(|layer| spec.block_layout(layer).unwrap());
    Family {
        name: format!("composed, {norm_placement:?}"),
        width: 8,
        embed: None,
        layouts: layouts.collect(),
        blocks: Vec::new(),
        run: run(seeded(ModularCausalLm::<Cpu>::init(spec, &device()))),
    }
}

/// Qwen3.5 with one DeltaNet and one gated attention layer.
fn qwen3_5() -> Qwen3_5TextConfig {
    Qwen3_5TextConfig {
        vocab_size: 32,
        hidden_size: 8,
        intermediate_size: 16,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 4,
        max_position_embeddings: 64,
        partial_rotary_factor: Some(0.5),
        layer_types: vec![
            Qwen3_5LayerType::LinearAttention,
            Qwen3_5LayerType::FullAttention,
        ],
        linear_conv_kernel_dim: 2,
        linear_key_head_dim: 2,
        linear_value_head_dim: 2,
        linear_num_key_heads: 2,
        linear_num_value_heads: 2,
        mtp_num_hidden_layers: 0,
        ..Qwen3_5TextConfig::default()
    }
}

/// Qwen3-MoE with a dense and a sparse layer.
fn qwen3_moe() -> Qwen3MoeConfig {
    Qwen3MoeConfig {
        vocab_size: 32,
        hidden_size: 8,
        intermediate_size: 16,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 4,
        max_position_embeddings: 64,
        max_window_layers: 2,
        decoder_sparse_step: 1,
        mlp_only_layers: vec![0],
        moe_intermediate_size: 12,
        num_experts: 4,
        num_experts_per_tok: 2,
        ..Qwen3MoeConfig::default()
    }
}

/// DeepSeek-V2 with a dense and a sparse layer.
fn deepseek_v2() -> DeepseekV2Config {
    DeepseekV2Config {
        vocab_size: 32,
        hidden_size: 8,
        intermediate_size: 12,
        moe_intermediate_size: 6,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        n_shared_experts: 2,
        n_routed_experts: 4,
        ep_size: 1,
        routed_scaling_factor: 1.0,
        kv_lora_rank: 5,
        q_lora_rank: None,
        qk_nope_head_dim: 3,
        qk_rope_head_dim: 2,
        v_head_dim: 4,
        topk_method: DeepseekTopKMethod::Greedy,
        n_group: Some(1),
        topk_group: Some(1),
        num_experts_per_tok: 2,
        moe_layer_freq: 1,
        first_k_dense_replace: 1,
        norm_topk_prob: false,
        scoring_func: DeepseekScoringFunction::Softmax,
        max_position_embeddings: 32,
        tie_word_embeddings: false,
        rope_scaling: None,
        pad_token_id: None,
        bos_token_id: None,
        eos_token_id: None,
        ..DeepseekV2Config::default()
    }
}

/// Muse Glimmer with three sliding layers and one full layer.
fn muse_glimmer() -> MuseGlimmerTextConfig {
    MuseGlimmerTextConfig {
        vocab_size: 32,
        hidden_size: 8,
        intermediate_size: 12,
        num_hidden_layers: 4,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 4,
        max_position_embeddings: 32,
        sliding_window: Some(3),
        bos_token_id: Some(TokenIds::One(1)),
        eos_token_id: Some(TokenIds::One(2)),
        layer_types: vec![
            MuseGlimmerLayerType::SlidingAttention,
            MuseGlimmerLayerType::SlidingAttention,
            MuseGlimmerLayerType::SlidingAttention,
            MuseGlimmerLayerType::FullAttention,
        ],
        ..MuseGlimmerTextConfig::default()
    }
}

/// Nemotron-H with one block of each kind.
fn nemotron_h() -> NemotronHConfig {
    NemotronHConfig {
        vocab_size: 32,
        hidden_size: 8,
        layers_block_type: vec![
            NemotronHBlockType::LinearAttention,
            NemotronHBlockType::FullAttention,
            NemotronHBlockType::Mlp,
            NemotronHBlockType::Moe,
        ],
        num_hidden_layers: Some(4),
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 4,
        max_position_embeddings: 32,
        intermediate_size: 12,
        ssm_state_size: 3,
        mamba_num_heads: 4,
        mamba_head_dim: 2,
        n_groups: 2,
        conv_kernel: 3,
        chunk_size: 2,
        n_routed_experts: 4,
        n_shared_experts: 1,
        moe_shared_expert_intermediate_size: 8,
        moe_intermediate_size: 6,
        num_experts_per_tok: 2,
        n_group: 2,
        topk_group: 1,
        num_nextn_predict_layers: 0,
        ..NemotronHConfig::default()
    }
}

impl Family {
    /// Runs the model without hooks.
    fn logits(&self, input: CausalLmInput<Cpu>) -> Tensor<Cpu, 3> {
        (self.run)(input, &mut Hooks::new()).unwrap()
    }

    /// Reads published activations of one pass over [`complete_input`].
    #[track_caller]
    fn read<const N: usize>(&self, names: [PublishedSite; N]) -> [Tensor<Cpu, 3>; N] {
        let mut hooks = Hooks::new();
        let captured = names.map(|name| {
            let site = self
                .published_site(name)
                .unwrap_or_else(|error| panic!("{}: {error}", self.name));
            site.capture(&mut hooks)
        });
        (self.run)(complete_input(), &mut hooks)
            .unwrap_or_else(|error| panic!("{}: {error}", self.name));
        captured.map(|site| site.get(&hooks).unwrap())
    }

    /// Asserts that no activation is offered for names without an equal one.
    #[track_caller]
    fn refuse(&self, names: impl IntoIterator<Item = PublishedSite>) {
        for name in names {
            let site = self.published_site(name);
            assert!(site.is_err(), "{}: {name} resolves to {site:?}", self.name);
        }
    }
}

impl BlockLayouts for Family {
    /// The layout under test.
    fn block_layout(&self, layer: usize) -> Result<BlockLayout> {
        Ok(self.layouts[layer])
    }
}

// Names.

/// Applies a module if the block has it.
fn apply(module: Option<&Map>, input: Tensor<Cpu, 3>) -> Tensor<Cpu, 3> {
    match module {
        Some(module) => module(input),
        None => input,
    }
}

/// What a sublayer adds to the residual stream, checking which of its two names resolves.
fn contribution(
    family: &Family,
    layout: &BlockLayout,
    [module, contribution]: [PublishedSite; 2],
    output_norm: Option<&Map>,
) -> Tensor<Cpu, 3> {
    match layout.output_norm {
        OutputNorm::Absent => {
            let [output, added] = family.read([module, contribution]);
            assert_same(output, added.clone(), &format!("{}: {module}", family.name));
            added
        }
        OutputNorm::BeforePoint => {
            family.refuse([module]);
            let [added] = family.read([contribution]);
            added
        }
        OutputNorm::AfterPoint => {
            family.refuse([contribution]);
            let [output] = family.read([module]);
            apply(output_norm, output)
        }
    }
}

/// Checks a block's attention and returns what it adds to the residual stream.
fn check_attention(family: &Family, layer: usize, attention: &Attention) -> Tensor<Cpu, 3> {
    let context = |equation: &str| format!("{} layer {layer}: {equation}", family.name);
    let layout = &family.layouts[layer];
    let output_norm = attention.output_norm.as_ref();
    let names = [AttentionModule(layer), AttentionContribution(layer)];
    let added = contribution(family, layout, names, output_norm);
    let [before, input] = family.read([ResidualPre(layer), AttentionInput(layer)]);
    assert_close(
        input,
        apply(attention.input_norm.as_ref(), before),
        &context("self_attn.input = norm(resid_pre)"),
    );
    let heads = AttentionHeads { layer, head: None };
    let Some(project) = &attention.project_heads else {
        family.refuse([heads, heads.with_head(0).unwrap()]);
        return added;
    };
    let [all, second] = family.read([heads, heads.with_head(1).unwrap()]);
    let width = second.dims()[2];
    assert_same(
        second,
        all.clone().slice([0..2, 0..8, width..2 * width]),
        &context("z_1 is the second slice of all heads"),
    );
    assert_close(
        added.clone(),
        apply(output_norm, project(all)),
        &context("attention = W_O hook_z"),
    );
    added
}

/// Checks a block's MLP and returns what it adds to the residual stream.
fn check_mlp(family: &Family, layer: usize, mlp: &Mlp) -> Tensor<Cpu, 3> {
    let context = |equation: &str| format!("{} layer {layer}: {equation}", family.name);
    let layout = &family.layouts[layer];
    let output_norm = mlp.output_norm.as_ref();
    let names = [MlpModule(layer), MlpContribution(layer)];
    let added = contribution(family, layout, names, output_norm);
    let [input] = family.read([MlpInput(layer)]);

    // The residual stream before the MLP, and its normalization without gain.
    let gain = mlp.input_norm.as_ref().and_then(|norm| norm.gain.as_ref());
    if layout.output_norm == OutputNorm::AfterPoint {
        family.refuse([MlpResidualInput(layer), MlpNormalizedInput(layer)]);
    } else {
        let [stream] = family.read([MlpResidualInput(layer)]);
        assert_close(
            apply(mlp.input_norm.as_ref().map(|norm| &norm.apply), stream),
            input.clone(),
            &context("mlp.input = norm(hook_mlp_in)"),
        );
        match gain {
            None => family.refuse([MlpNormalizedInput(layer)]),
            Some(gain) => {
                let [normalized] = family.read([MlpNormalizedInput(layer)]);
                assert_close(
                    normalized * gain.clone().unsqueeze(),
                    input.clone(),
                    &context("mlp.input = gain * ln2.hook_normalized"),
                );
            }
        }
    }

    // The network and its hidden values.
    let Some(dense) = &mlp.dense else {
        family.refuse([MlpPreActivation(layer), MlpActivation(layer)]);
        return added;
    };
    assert_close(
        added.clone(),
        apply(output_norm, (dense.apply)(input.clone())),
        &context("hook_mlp_out = MLP(mlp.input)"),
    );
    let [hidden] = family.read([MlpPreActivation(layer)]);
    assert_close(
        hidden,
        (dense.project_in)(input),
        &context("mlp.hook_pre = W_in mlp.input"),
    );
    match &dense.project_out {
        None => family.refuse([MlpActivation(layer)]),
        Some(project) => {
            let [hidden] = family.read([MlpActivation(layer)]);
            assert_close(
                added.clone(),
                apply(output_norm, project(hidden)),
                &context("hook_mlp_out = W_out mlp.hook_post"),
            );
        }
    }
    added
}

/// Checks the equations of the module documentation for one block.
fn check_block(family: &Family, layer: usize) {
    let context = |equation: &str| format!("{} layer {layer}: {equation}", family.name);
    let Block {
        layout,
        attention,
        mlp,
    } = &family.blocks[layer];
    let [before, after] = family.read([ResidualPre(layer), ResidualPost(layer)]);
    let mut sum = before.clone();
    let mut middle = None;
    match attention {
        Some(attention) => {
            sum = sum + check_attention(family, layer, attention);
            middle = Some(sum.clone());
        }
        None => family.refuse([
            AttentionInput(layer),
            AttentionHeads { layer, head: None },
            AttentionModule(layer),
            AttentionContribution(layer),
        ]),
    }
    match mlp {
        Some(mlp) => sum = sum + check_mlp(family, layer, mlp),
        None => {
            middle = None;
            family.refuse([
                MlpResidualInput(layer),
                MlpNormalizedInput(layer),
                MlpInput(layer),
                MlpPreActivation(layer),
                MlpActivation(layer),
                MlpModule(layer),
                MlpContribution(layer),
            ]);
        }
    }
    assert_close(
        after,
        sum,
        &context("resid_post = resid_pre + attn_out + mlp_out"),
    );

    // The residual stream between the sublayers.
    let sequential = layout.residual == ResidualOrder::Sequential;
    match middle {
        Some(middle) if sequential && layout.output_norm != OutputNorm::AfterPoint => {
            let [found] = family.read([ResidualMid(layer)]);
            assert_close(found, middle, &context("resid_mid = resid_pre + attn_out"));
        }
        _ => family.refuse([ResidualMid(layer)]),
    }
    if layout.residual != ResidualOrder::Sequential && mlp.is_some() {
        let [stream] = family.read([MlpResidualInput(layer)]);
        assert_same(stream, before, &context("hook_mlp_in = resid_pre"));
    }
}

/// The layout that each family states gives every published name its meaning.
#[test]
fn published_names_resolve_to_equal_activations_in_every_family() {
    let mut checked = 0;
    for family in families() {
        for layer in 0..family.blocks.len() {
            check_block(&family, layer);
            checked += 1;
        }
        for layer in 1..family.layouts.len() {
            let [after, before] = family.read([ResidualPost(layer - 1), ResidualPre(layer)]);
            let context = format!("{}: resid_post = next resid_pre", family.name);
            assert_same(after, before, &context);
        }
        // Embeddings.
        let context = format!("{}: hook_embed", family.name);
        let form = family.layouts[0].embedding;
        if form == EmbeddingForm::TokensAndPositions {
            family.refuse([TokenEmbedding, EmbeddingModule]);
        } else {
            let [embedding, before] = family.read([TokenEmbedding, ResidualPre(0)]);
            assert_same(before, embedding.clone(), &context);
            if let Some(embed) = &family.embed {
                assert_close(embedding, embed(ids(TOKENS)), &context);
            }
        }
        let rows = family.published_site(EmbeddingModule);
        assert_eq!(rows.is_ok(), form == EmbeddingForm::Tokens, "{context}");
    }
    // Ten goldens with four layers each, and eight further models.
    assert!(checked >= 56, "only {checked} blocks checked");
}

/// The derived layouts of composed models name the same activations in all three norm placements.
///
/// With the block's input `x`, its attention output `a`, and its MLP output
/// `m`, the placements compute
///
/// ```text
/// pre:       x + a + m
/// post:      N(N(x + a) + m)
/// sandwich:  x + N(a) + N(m)
/// ```
///
/// Only the first one adds a sublayer's output to the residual stream as it is.
#[test]
fn composed_layouts_follow_the_norm_placement() {
    for (placement, output_norm) in [
        (NormPlacement::Pre, OutputNorm::Absent),
        (NormPlacement::Post, OutputNorm::AfterPoint),
        (NormPlacement::Sandwich, OutputNorm::BeforePoint),
    ] {
        let family = composed(placement);
        assert_eq!(family.layouts[1].output_norm, output_norm);
        let modules = [AttentionModule(1), MlpModule(1)];
        let contributions = [AttentionContribution(1), MlpContribution(1)];
        let [before, after] = family.read([ResidualPre(1), ResidualPost(1)]);
        let [attention, mlp] = family.read(match output_norm {
            OutputNorm::BeforePoint => contributions,
            OutputNorm::Absent | OutputNorm::AfterPoint => modules,
        });
        // `deterministic_parameters` leaves gains at one, so the RMS
        // normalization only divides by the root mean square.
        let norm = |x: Tensor<Cpu, 3>| x.clone() / (x.square().mean_dim(2) + 1e-6).sqrt();
        let expected = match placement {
            NormPlacement::Pre | NormPlacement::Sandwich => {
                let middle = before + attention;
                let [found] = family.read([ResidualMid(1)]);
                assert_close(
                    found,
                    middle.clone(),
                    &format!("{}: resid_mid", family.name),
                );
                middle + mlp
            }
            NormPlacement::Post => {
                family.refuse([ResidualMid(1)]);
                norm(norm(before + attention) + mlp)
            }
        };
        assert_close(after, expected, &format!("{}: resid_post", family.name));
        match output_norm {
            OutputNorm::Absent => drop(family.read(contributions)),
            OutputNorm::BeforePoint => family.refuse(modules),
            OutputNorm::AfterPoint => family.refuse(contributions),
        }
    }
}

// Splicing.

/// `x = max(x, 0) − max(−x, 0)`: a dictionary without any error.
fn exact_dictionary(width: usize) -> SparseAutoencoder<Cpu> {
    let identity = Tensor::<Cpu, 2>::eye(width, &device());
    let mut dictionary = SparseAutoencoderConfig::new(width, 2 * width, FeatureActivation::Relu)
        .init::<Cpu>(&device())
        .unwrap();
    let signs = |dimension| Tensor::cat(vec![identity.clone(), -identity.clone()], dimension);
    dictionary.encoder.weight = Param::from_tensor(signs(1));
    dictionary.decoder.weight = Param::from_tensor(signs(0));
    dictionary
}

/// Every activation of one block that can be replaced, whatever it is called.
fn writable_sites(family: &Family, layer: usize) -> Vec<ActivationSite> {
    let heads = AttentionHeads { layer, head: None };
    [
        ResidualPre(layer),
        ResidualMid(layer),
        ResidualPost(layer),
        AttentionInput(layer),
        heads,
        heads.with_head(1).unwrap(),
        AttentionModule(layer),
        AttentionContribution(layer),
        MlpResidualInput(layer),
        MlpNormalizedInput(layer),
        MlpInput(layer),
        MlpPreActivation(layer),
        MlpActivation(layer),
        MlpModule(layer),
        MlpContribution(layer),
    ]
    .into_iter()
    .filter_map(|name| family.published_site(name).ok())
    .filter(ActivationSite::is_writable)
    .collect()
}

/// Replacing all activations of any family by exact reconstructions changes no logit.
///
/// This also proves that every site exists in the model: a hook on a point
/// that the model never emits is an error.
#[test]
fn an_exact_dictionary_changes_nothing_at_any_site_of_any_family() {
    for family in families() {
        let sites = (0..family.layouts.len())
            .flat_map(|layer| writable_sites(&family, layer))
            .collect::<Vec<_>>();
        assert!(sites.len() >= 5 * family.layouts.len(), "{}", family.name);

        // Sites differ in width, which only a run tells.
        let mut hooks = Hooks::new();
        let captured = sites.iter().map(|site| site.capture(&mut hooks));
        let captured = captured.collect::<Vec<_>>();
        let clean = (family.run)(complete_input(), &mut hooks).unwrap();
        let dictionaries = captured
            .iter()
            .map(|site| exact_dictionary(site.get(&hooks).unwrap().dims()[2]))
            .collect::<Vec<_>>();

        let mut hooks = Hooks::new();
        for (site, dictionary) in sites.iter().zip(&dictionaries) {
            let attached = AttachedDictionary::new(dictionary, site.clone());
            attached.replace(&mut hooks, &[]).unwrap();
        }
        let spliced = (family.run)(complete_input(), &mut hooks).unwrap();
        assert_same(spliced, clean, &family.name);
    }
}

/// A random dictionary with a decoder bias, which a padded token must not receive.
fn random_dictionary(width: usize) -> SparseAutoencoder<Cpu> {
    random_dictionary_with(width, InputPolicy::subtracting_decoder_bias())
}

/// The same parameters with another processing of the input.
fn random_dictionary_with(width: usize, input: InputPolicy) -> SparseAutoencoder<Cpu> {
    let config =
        SparseAutoencoderConfig::new(width, 3 * width, FeatureActivation::Relu).with_input(input);
    let mut dictionary = seeded(config.init::<Cpu>(&device()));
    dictionary.decoder.bias = Param::from_tensor(Tensor::full([width], 0.25, &device()));
    dictionary
}

/// Registers edited features, with or without the dictionary's error.
fn register<'d>(
    attached: &AttachedDictionary<'d, Cpu, SparseAutoencoder<Cpu>>,
    hooks: &mut Hooks<'d, Cpu>,
    edits: &[FeatureEdit],
    replace: bool,
) {
    if replace {
        attached.replace(hooks, edits).unwrap();
    } else {
        attached.edit(hooks, edits).unwrap();
    }
}

/// Replacing and steering act on valid tokens as without padding, and not at all on padded ones.
#[test]
fn padded_rows_behave_like_unpadded_rows_in_every_family() {
    let edits = [FeatureEdit::add(1, 1.5), FeatureEdit::scale(2, 3.0)];
    for family in families() {
        let (input, mask) = padded_input();
        let dictionary = random_dictionary(family.width);
        let attached = AttachedDictionary::new(&dictionary, Layer::decoder(0).residual_post());
        let scoped = attached.clone().with_mask(mask);
        for replace in [true, false] {
            let context = format!("{}, replace = {replace}", family.name);
            let mut hooks = Hooks::new();
            let before = scoped.capture(&mut hooks);
            register(&scoped, &mut hooks, &edits, replace);
            let after = scoped.capture(&mut hooks);
            let padded = (family.run)(input.clone(), &mut hooks).unwrap();
            // Padded tokens keep their activation, which is zero in families
            // that zero padded activations.
            let padding = |x: Tensor<Cpu, 3>| x.slice([1..2, 0..PADDING, 0..family.width]);
            let (before, after) = (before.input(&hooks).unwrap(), after.input(&hooks).unwrap());
            assert_same(
                padding(after.clone()),
                padding(before.clone()),
                &format!("{context}: padded activations"),
            );
            // And the dictionary did act on the others.
            assert_ne!(values(after), values(before), "{context}: nothing happened");

            let mut hooks = Hooks::new();
            register(&attached, &mut hooks, &edits, replace);
            let alone = (family.run)(row_without_padding(), &mut hooks).unwrap();
            let vocabulary = alone.dims()[2];
            assert_close(
                padded.slice([1..2, PADDING..8, 0..vocabulary]),
                alone,
                &format!("{context}: logits of the padded row"),
            );
        }
    }
}

// Processed weights.

/// Subtracts the mean over the last axis, the channels of the residual stream.
fn centered<const D: usize>(values: Tensor<Cpu, D>) -> Tensor<Cpu, D> {
    let mean = values.clone().mean_dim(D - 1);
    values - mean
}

/// Replaces the values of a parameter.
fn change<const D: usize>(
    parameter: &mut Param<Tensor<Cpu, D>>,
    change: impl FnOnce(Tensor<Cpu, D>) -> Tensor<Cpu, D>,
) {
    *parameter = parameter.clone().map(change);
}

/// `v W` for a vector `v`.
fn times(vector: Tensor<Cpu, 1>, matrix: &Param<Tensor<Cpu, 2>>) -> Tensor<Cpu, 1> {
    vector.unsqueeze::<2>().matmul(matrix.val()).flatten(0, 1)
}

/// Rewrites a model's weights as TransformerLens does, which changes no logit.
///
/// - `fold_value_biases`: `b_O ← b_O + b_V W_O`, then `b_V ← 0`.
/// - `fold_ln`, for the normalization before the MLP with gain `g` and bias `c`:
///   `b_in ← b_in + c W_in`, `W_in ← diag(g) W_in`, then `g ← 1` and `c ← 0`.
/// - `center_writing_weights`: all rows that are added to the residual stream
///   lose their mean.
fn processed(mut model: GptNeoXForCausalLm<Cpu>) -> GptNeoXForCausalLm<Cpu> {
    change(&mut model.embed_in.weight, centered);
    for layer in &mut model.layers {
        let (values, output) = (&mut layer.attention.v_proj, &mut layer.attention.o_proj);
        let moved = times(values.bias.take().unwrap().val(), &output.weight);
        change(output.bias.as_mut().unwrap(), |bias| bias + moved);

        let (norm, input) = (&mut layer.post_attention_layernorm, &mut layer.mlp.up_proj);
        let moved = times(norm.beta.take().unwrap().val(), &input.weight);
        change(input.bias.as_mut().unwrap(), |bias| bias + moved);
        let gain = norm.gamma.val().unsqueeze_dim::<2>(1);
        change(&mut input.weight, |weight| weight * gain);
        change(&mut norm.gamma, |gain| gain.ones_like());

        for output in [&mut layer.attention.o_proj, &mut layer.mlp.down_proj] {
            change(&mut output.weight, centered);
            change(output.bias.as_mut().unwrap(), centered);
        }
    }
    model
}

/// The activations of a processed model differ from the original ones by the documented terms.
///
/// SAELens trained on processed models by default before version 3.19.2; the
/// table in `src/dictionary/load/saelens.rs` states the differences.
#[test]
fn processed_models_differ_by_the_documented_terms() {
    for parallel in [true, false] {
        let model = gpt_neox_model(parallel);
        let original = gpt_neox(model.clone(), "original");
        let processed = gpt_neox(processed(model.clone()), "processed");
        assert_close(
            processed.logits(complete_input()),
            original.logits(complete_input()),
            "logits",
        );
        for (layer, block) in model.layers.iter().enumerate() {
            let check = |name, expected: &dyn Fn(Tensor<Cpu, 3>) -> Tensor<Cpu, 3>| {
                let ([before], [after]) = (original.read([name]), processed.read([name]));
                assert_close(after, expected(before), &name.to_string());
            };
            for name in [
                ResidualPre(layer),
                ResidualPost(layer),
                AttentionContribution(layer),
                MlpResidualInput(layer),
                MlpContribution(layer),
            ] {
                check(name, &centered);
            }
            let vector = |values: &Param<Tensor<Cpu, 1>>| values.val().unsqueeze::<3>();
            let value_bias = vector(block.attention.v_proj.bias.as_ref().unwrap());
            check(AttentionHeads { layer, head: None }, &|heads| {
                heads - value_bias.clone()
            });
            let norm = &block.post_attention_layernorm;
            let (gain, bias) = (vector(&norm.gamma), vector(norm.beta.as_ref().unwrap()));
            check(MlpInput(layer), &|input| {
                (input - bias.clone()) / gain.clone()
            });
            for name in [MlpPreActivation(layer), MlpActivation(layer)] {
                check(name, &|same| same);
            }
        }
    }
}

/// A dictionary from a processed model finds the same features in the original one, and has the
/// same effect there.
///
/// At the residual stream it needs `center_channels`. At head outputs the value
/// biases must be added to its decoder bias, which it also subtracts from its
/// input.
#[test]
fn dictionaries_from_processed_models_work_on_the_original() {
    let model = gpt_neox_model(true);
    let value_bias = model.layers[1].attention.v_proj.bias.clone().unwrap().val();
    let original = gpt_neox(model.clone(), "original");
    let processed = gpt_neox(processed(model), "processed");
    let steer = |family: &Family, name, dictionary: &SparseAutoencoder<Cpu>| {
        let attached = AttachedDictionary::new(dictionary, family.published_site(name).unwrap());
        let mut hooks = Hooks::new();
        let captured = attached.capture(&mut hooks);
        let edits = [FeatureEdit::scale(2, 3.0)];
        attached.replace(&mut hooks, &edits).unwrap();
        let logits = (family.run)(complete_input(), &mut hooks).unwrap();
        let features = dictionary.encode(captured.input(&hooks).unwrap()).unwrap();
        (features, logits)
    };

    let trained = random_dictionary(original.width);
    let centering = InputPolicy {
        center_channels: true,
        ..InputPolicy::subtracting_decoder_bias()
    };
    let on_residual = random_dictionary_with(original.width, centering);
    let mut on_heads = trained.clone();
    change(&mut on_heads.decoder.bias, |bias| bias + value_bias);
    let layer = 1;
    let heads = AttentionHeads { layer, head: None };
    for (name, adapted) in [(ResidualPre(layer), &on_residual), (heads, &on_heads)] {
        let (features, logits) = steer(&processed, name, &trained);
        let (unadapted, _) = steer(&original, name, &trained);
        assert_ne!(values(unadapted), values(features.clone()), "{name}");
        let (same_features, same_logits) = steer(&original, name, adapted);
        assert_close(same_features, features, &format!("features of {name}"));
        assert_close(same_logits, logits, &format!("logits after {name}"));
    }
}

/// A transcoder with Gemma Scope's names replaces the MLP of a Gemma model by its prediction.
#[test]
fn a_transcoder_replaces_the_mlp_of_a_gemma_model() {
    let family = golden("gemma2");
    let (source, target) =
        PublishedSite::from_gemma_scope("gemma-scope-2b-pt-transcoders", "layer_1/width_16k")
            .unwrap();
    assert_eq!(
        (source, target),
        (MlpNormalizedInput(1), MlpContribution(1))
    );
    let site = |name| family.published_site(name).unwrap();
    let config = TranscoderConfig::new(family.width, 3 * family.width, FeatureActivation::Relu);
    let transcoder = seeded(config.init::<Cpu>(&device()));
    let attached = AttachedDictionary::between(&transcoder, site(source), site(target));
    let clean = family.logits(complete_input());

    let mut hooks = Hooks::new();
    let captured = attached.capture(&mut hooks);
    attached.replace(&mut hooks, &[]).unwrap();
    let replaced = attached.capture(&mut hooks);
    let after = site(ResidualPost(1)).capture(&mut hooks);
    let middle = site(ResidualMid(1)).capture(&mut hooks);
    let logits = (family.run)(complete_input(), &mut hooks).unwrap();
    let prediction = transcoder.predict(captured.input(&hooks).unwrap()).unwrap();
    assert_same(
        replaced.target(&hooks).unwrap(),
        prediction.clone(),
        "the MLP's output",
    );
    assert_close(
        after.get(&hooks).unwrap(),
        middle.get(&hooks).unwrap() + prediction,
        "the residual stream after the block",
    );
    assert_ne!(
        values(logits),
        values(clean.clone()),
        "the MLP had no effect"
    );

    // Without edits, keeping the error term restores the model exactly.
    let mut hooks = Hooks::new();
    attached.edit(&mut hooks, &[]).unwrap();
    assert_same(
        (family.run)(complete_input(), &mut hooks).unwrap(),
        clean,
        "the unedited model",
    );
}

/// A cross-layer transcoder with circuit-tracer's names spans all layers of a Llama model.
#[test]
fn a_cross_layer_transcoder_spans_a_llama_model() {
    let family = golden("llama3");
    let layers = family.layouts.len();
    let config = CrossLayerTranscoderConfig {
        width: family.width,
        layers,
        features_per_layer: 2 * family.width,
        activation: FeatureActivation::Relu,
        skip: false,
    };
    let mut transcoder = seeded(config.init::<Cpu>(&device()));
    // Give every feature a direction in every later layer.
    for (layer, source) in transcoder.layers.iter_mut().enumerate() {
        let shape = [2 * family.width, layers - layer, family.width];
        let count = shape.iter().product::<usize>();
        let directions = (0..count).map(|index| ((index * 37 % 101) as f32 - 50.0) / 5000.0);
        source.decoder = Param::from_tensor(Tensor::from_data(
            TensorData::new(directions.collect::<Vec<_>>(), shape),
            &device(),
        ));
    }
    let site = |layer, name| {
        let name = PublishedSite::from_block_hook(layer, name).unwrap();
        family.published_site(name).unwrap()
    };
    let sites = (0..layers)
        .map(|layer| (site(layer, "hook_resid_mid"), site(layer, "hook_mlp_out")))
        .collect::<Vec<_>>();
    let attached = AttachedCrossLayerTranscoder::new(&transcoder, sites.clone()).unwrap();
    let clean = family.logits(complete_input());

    // Replaced outputs are the predictions from the inputs that the replaced model computes.
    let mut hooks = Hooks::new();
    let sources = sites.iter().map(|(source, _)| source.capture(&mut hooks));
    let sources = sources.collect::<Vec<_>>();
    attached.replace(&mut hooks, &[]).unwrap();
    let targets = sites.iter().map(|(_, target)| target.capture(&mut hooks));
    let targets = targets.collect::<Vec<_>>();
    (family.run)(complete_input(), &mut hooks).unwrap();
    let inputs = sources.iter().map(|site| site.get(&hooks).unwrap());
    let predictions = transcoder.predict(&inputs.collect::<Vec<_>>()).unwrap();
    assert_eq!(predictions.len(), layers);
    for (layer, (target, prediction)) in targets.iter().zip(predictions).enumerate() {
        assert_close(
            target.get(&hooks).unwrap(),
            prediction,
            &format!("MLP output {layer}"),
        );
    }

    // Without edits, keeping the errors restores the model exactly; an edit in
    // the first layer changes the logits.
    let edited = |edits: &[LayerFeatureEdit]| {
        let mut hooks = Hooks::new();
        attached.edit(&mut hooks, edits).unwrap();
        (family.run)(complete_input(), &mut hooks).unwrap()
    };
    assert_same(edited(&[]), clean.clone(), "the unedited model");
    let steer = LayerFeatureEdit {
        layer: 0,
        edit: FeatureEdit::add(3, 100.0),
    };
    assert_ne!(
        values(edited(&[steer])),
        values(clean),
        "steering had no effect"
    );
}

/// Mean squared difference of a run's logits from the unmodified model's.
fn logit_change(family: &Family, input: &CausalLmInput<Cpu>, hooks: &mut Hooks<'_, Cpu>) -> f64 {
    let changed = (family.run)(input.clone(), hooks).unwrap();
    let difference = changed - family.logits(input.clone());
    f64::from(difference.square().mean().into_scalar())
}

/// Explained variance and fraction of [`logit_change`] recovered by a dictionary.
fn fidelity(
    family: &Family,
    input: &CausalLmInput<Cpu>,
    dictionary: &SparseAutoencoder<Cpu>,
    site: impl Into<ActivationSite>,
) -> (f64, f64) {
    let attached = AttachedDictionary::new(dictionary, site);
    let loss = attached.spliced_loss(|hooks| Ok(logit_change(family, input, hooks)));
    let mut hooks = Hooks::new();
    let captured = attached.capture(&mut hooks);
    (family.run)(input.clone(), &mut hooks).unwrap();
    let mut statistics = ReconstructionStatistics::new();
    captured.record(&hooks, &mut statistics).unwrap();
    let [batch, tokens] = input.token_ids.dims();
    assert_eq!(statistics.tokens(), batch * tokens);
    (
        statistics.explained_variance().unwrap(),
        loss.unwrap().recovered().unwrap(),
    )
}

/// The measures are one for an exact dictionary and lower for a random one.
#[test]
fn fidelity_orders_an_exact_and_a_random_dictionary() {
    let family = golden("llama3");
    let point = Layer::decoder(1).residual_post();
    let measure = |dictionary: &SparseAutoencoder<Cpu>| {
        fidelity(&family, &complete_input(), dictionary, point.clone())
    };
    assert_eq!(measure(&exact_dictionary(family.width)), (1.0, 1.0));
    let (variance, recovered) = measure(&random_dictionary(family.width));
    assert!(variance < 0.9 && recovered < 0.9, "{variance}, {recovered}");
}

// Training.

/// A dictionary trained on a model's activations explains them and preserves the model's output.
#[cfg(feature = "autodiff")]
#[test]
fn a_dictionary_learns_the_activations_of_a_model() {
    use burn::{
        backend::Autodiff,
        module::AutodiffModule,
        optim::{AdamConfig, GradientsParams, Optimizer},
    };
    use transformers::SplitMix64;

    let family = golden("llama3");
    let point = Layer::decoder(1).residual_post();
    // Uniform random sequences over the vocabulary of 96 tokens.
    let mut random = SplitMix64::new(SEED);
    let mut batch = || {
        let tokens = (0..16 * 12).map(|_| (random.next_u64() % 96) as i64);
        CausalLmInput {
            token_ids: Tensor::from_data(
                TensorData::new(tokens.collect::<Vec<_>>(), [16, 12]),
                &device(),
            ),
            token_mask: None,
            position_ids: None,
        }
    };
    let held_out = batch();
    let config = SparseAutoencoderConfig::new(
        family.width,
        4 * family.width,
        FeatureActivation::TopK { k: 12 },
    )
    .with_input(InputPolicy::subtracting_decoder_bias());
    let mut dictionary = seeded(config.init::<Autodiff<Cpu>>(&device()));
    let measure =
        |dictionary: &SparseAutoencoder<_>| fidelity(&family, &held_out, dictionary, point.clone());
    let before = measure(&dictionary.valid());

    // Activations of a few batches are enough, so the model runs only once for each.
    let activations = std::array::from_fn::<_, 8, _>(|_| {
        let mut hooks = Hooks::new();
        let captured = hooks.capture(&point);
        (family.run)(batch(), &mut hooks).unwrap();
        Tensor::<Autodiff<Cpu>, 3>::from_inner(hooks.get(&captured).unwrap())
    });
    let mut adam = AdamConfig::new().init();
    for activation in activations.iter().cycle().take(200) {
        let loss = dictionary.loss(activation.clone(), None, 0.0).unwrap();
        let gradients = GradientsParams::from_grads(loss.total.backward(), &dictionary);
        dictionary = adam.step(1e-2, dictionary, gradients);
    }
    let after = measure(&dictionary.valid());
    eprintln!("explained variance and loss recovered: {before:?} before, {after:?} after training");
    assert!(
        before.0 < 0.5 && after.0 > 0.8,
        "explained variance {before:?} -> {after:?}"
    );
    assert!(after.1 > 0.8, "loss recovered {before:?} -> {after:?}");
}
