//! Tiny models of every family behind one interface, and checkpoints for them.
//!
//! Tests of whole-model adapters run over all families. [`families`] returns models
//! whose configurations cover every kind of projection and use different widths
//! wherever the architecture allows it, so that a transposed or exchanged matrix
//! rarely fits by accident. Their weights come from a written checkpoint, which goes
//! through the family's own loader. [`Family::packed`] packs the matrices afterwards.

use std::{fs, path::Path};

use burn::{
    backend::Flex,
    module::{Module, ModuleMapper, ModuleVisitor, Param},
    tensor::{DType, Int, Tensor, TensorData, backend::Backend},
};
use serde_json::{Map, Value, json};

use super::{
    AdapterFactors, AdapterLayout, AdapterSet, AdapterTargets, ModulePath, ModuleTarget, StackAxes,
};
use crate::{
    Result,
    architecture::{
        Activation, AttentionOptions, AttentionSpec, CausalLanguageModel, CausalLmInput,
        DecodeInput, DecoderLayerSpec, DecoderSpec, DenseFeedForwardSpec,
        DifferentialAttentionSpec, FeedForwardSpec, ForwardOptions, LogitsSelection, Mamba2Spec,
        MixerSpec, MixtureOfExpertsSpec, MlaSpec, NormPlacement, NormalizationSpec,
        PositionEncodingSpec, ResidualTopology, RopeScaling, Seq2SeqInput, Seq2SeqLanguageModel,
        Seq2SeqSpec,
    },
    cache::CacheConfig,
    checkpoint::{ExpectedTensor, LoadOptions, MappingPlan, TensorOperation, TensorTransform},
    models::{
        config::RopeParameters,
        custom::{ModularCausalLm, ModularSeq2SeqLm},
        deepseek_v2::{self, DeepseekV2CheckpointOptions, DeepseekV2ForCausalLm},
        gemma::{
            GemmaCheckpointOptions, GemmaCheckpointSource, GemmaConfig, GemmaForCausalLm,
            GemmaVariant,
        },
        gpt_neox::{GptNeoXConfig, GptNeoXForCausalLm},
        gpt_oss::{GptOssCheckpointOptions, GptOssConfig, GptOssForCausalLm},
        gpt2::{Gpt2CheckpointContract, Gpt2CheckpointLayout, Gpt2Config, Gpt2ForCausalLm},
        llama::{LlamaCheckpointOptions, LlamaFamilyConfig, LlamaForCausalLm, LlamaVariant},
        muse_glimmer::{
            MuseGlimmerCheckpointOptions, MuseGlimmerCheckpointSource, MuseGlimmerForCausalLm,
            MuseGlimmerLayerType, MuseGlimmerTextConfig,
        },
        nemotron_h::{
            NemotronHBlockType, NemotronHCheckpointOptions, NemotronHConfig, NemotronHForCausalLm,
        },
        qwen3_5::{
            Qwen3_5CheckpointOptions, Qwen3_5CheckpointSource, Qwen3_5ForCausalLm,
            Qwen3_5LayerType, Qwen3_5TextConfig,
        },
        qwen3_moe::{Qwen3MoeCheckpointOptions, Qwen3MoeConfig, Qwen3MoeForCausalLm},
        shared::test_support::deterministic_parameters,
        t5::{T5Config, T5FeedForwardProjection, T5ForConditionalGeneration},
    },
    operations::unpack,
    projection::{
        Projection,
        test_support::{matrix, pack_rows},
    },
    projection_tree,
};

/// Deterministic CPU backend with F32 weights.
pub(crate) type TestBackend = Flex<f32, i32>;

/// Token ids, `[batch, sequence]`.
type Tokens = Tensor<TestBackend, 2, Int>;

/// Vocabulary logits, `[batch, sequence, vocabulary]`.
type Logits = Tensor<TestBackend, 3>;

/// Tensors that a checkpoint must have, with the plan that maps them to the model.
type Contract = (Vec<ExpectedTensor>, MappingPlan);

/// Describes the checkpoint of a model.
type Describe<M> = fn(&M) -> Contract;

/// Loads a checkpoint folder strictly.
type Load<M> = fn(&mut M, &Path);

/// Columns that cached decoding processes at once before it continues one by one.
const PROMPT: usize = 3;

/// Projections in a list, as the smallest model that adapters can be attached to.
///
/// Its modules are named `layers.0`, `layers.1` and so on. Tests of weights that are
/// packed as in a quantized checkpoint use it, because such blocks need widths that the
/// tiny families do not have.
#[derive(Module, Debug)]
pub(crate) struct Chain<B: Backend> {
    /// The projections, applied one after the other.
    pub(crate) layers: Vec<Projection<B>>,
    /// Dtype that the model claims to compute in.
    #[module(skip)]
    pub(crate) dtype: DType,
}

projection_tree!(Chain { layers });

impl<B: Backend> AdapterTargets<B> for Chain<B> {
    /// Returns the claimed dtype.
    fn activation_dtype(&self) -> DType {
        self.dtype
    }
}

impl<B: Backend> Chain<B> {
    /// Builds a chain that computes in F32.
    pub(crate) fn new(layers: Vec<Projection<B>>) -> Self {
        Self {
            layers,
            dtype: DType::F32,
        }
    }
}

/// A tiny model with the few operations that differ between families.
#[derive(Clone)]
struct Tiny<M> {
    /// Name for failure messages.
    name: &'static str,
    /// The parameter graph.
    model: M,
    /// Runs the stateless forward pass.
    run: fn(&M, Tokens) -> Result<Logits>,
    /// Runs a prompt and single-token steps against a cache, if the family has one.
    decode: Option<fn(&M, Tokens) -> Result<Logits>>,
    /// Describes the checkpoint that `load` reads, if there is a format.
    contract: Option<Describe<M>>,
    /// Loads a checkpoint folder strictly.
    load: Load<M>,
}

/// A tiny model of any family.
pub(crate) trait Family {
    /// Returns the name of the family for failure messages.
    fn name(&self) -> &'static str;

    /// Returns the model as adapters see it.
    fn targets(&self) -> &dyn AdapterTargets<TestBackend>;

    /// Returns the model as adapters change it.
    fn targets_mut(&mut self) -> &mut dyn AdapterTargets<TestBackend>;

    /// Runs the stateless forward pass.
    fn logits(&self, tokens: Tokens) -> Result<Logits>;

    /// Returns the logits of cached decoding, or `None` for stateless families.
    fn decoded(&self, tokens: Tokens) -> Option<Result<Logits>>;

    /// Returns the tensors of the family's checkpoint, or `None` without a format.
    fn contract(&self) -> Option<Contract>;

    /// Loads a checkpoint folder strictly.
    fn load(&mut self, root: &Path);

    /// Returns a copy with the same weights and adapters.
    fn copy(&self) -> Box<dyn Family>;

    /// Returns a copy whose projection matrices are packed to 8 bits.
    fn packed(&self) -> Box<dyn Family>;

    /// Returns a copy whose packed matrices are the numbers that their codes stand for.
    fn unpacked(&self) -> Box<dyn Family>;

    /// Returns the paths of all projections as Burn's own visitor finds them.
    fn module_paths(&self) -> Vec<String>;

    /// Returns every parameter's values in visiting order, adapters included.
    fn parameters(&self) -> Vec<TensorData>;
}

impl<M> Family for Tiny<M>
where
    M: Module<TestBackend> + AdapterTargets<TestBackend> + 'static,
{
    /// Returns the stored name.
    fn name(&self) -> &'static str {
        self.name
    }

    /// Borrows the parameter graph.
    fn targets(&self) -> &dyn AdapterTargets<TestBackend> {
        &self.model
    }

    /// Borrows the parameter graph for changes.
    fn targets_mut(&mut self) -> &mut dyn AdapterTargets<TestBackend> {
        &mut self.model
    }

    /// Calls the stored forward pass.
    fn logits(&self, tokens: Tokens) -> Result<Logits> {
        (self.run)(&self.model, tokens)
    }

    /// Calls the stored cached pass, if there is one.
    fn decoded(&self, tokens: Tokens) -> Option<Result<Logits>> {
        self.decode.map(|decode| decode(&self.model, tokens))
    }

    /// Describes the checkpoint of this configuration, if there is a format.
    fn contract(&self) -> Option<Contract> {
        self.contract.map(|contract| contract(&self.model))
    }

    /// Calls the family's own loader.
    fn load(&mut self, root: &Path) {
        (self.load)(&mut self.model, root);
    }

    /// Clones the parameter graph and keeps the functions.
    fn copy(&self) -> Box<dyn Family> {
        Box::new(Self {
            model: self.model.clone(),
            ..*self
        })
    }

    /// Packs the matrices of a clone.
    fn packed(&self) -> Box<dyn Family> {
        Box::new(Self {
            model: packed_matrices(&self.model),
            ..*self
        })
    }

    /// Unpacks the matrices of a clone.
    fn unpacked(&self) -> Box<dyn Family> {
        Box::new(Self {
            model: unpacked_matrices(&self.model),
            ..*self
        })
    }

    /// Walks the module with Burn's visitor, which knows nothing about adapters.
    fn module_paths(&self) -> Vec<String> {
        let mut paths = Paths::default();
        self.model.visit(&mut paths);
        paths.found
    }

    /// Reads every floating parameter back to the host.
    fn parameters(&self) -> Vec<TensorData> {
        let mut values = Values::default();
        self.model.visit(&mut values);
        values.0
    }
}

/// Finds projections by the container name of their fields.
#[derive(Default)]
struct Paths {
    /// Fields entered and not yet left.
    stack: Vec<String>,
    /// Paths of the projections found so far.
    found: Vec<String>,
}

impl ModuleVisitor<TestBackend> for Paths {
    /// Records the enclosing path when the weight of a linear layer is entered.
    fn enter_module(&mut self, name: &str, container: &str) {
        if container == "Struct:Linear" && name == "weight" {
            self.found.push(self.stack.join("."));
        }
        self.stack.push(name.to_owned());
    }

    /// Leaves the current field.
    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.stack.pop();
    }
}

/// Returns a copy whose projection matrices are packed to 8 bits.
pub(crate) fn packed_matrices<M: Module<TestBackend>>(model: &M) -> M {
    model.clone().map(&mut Matrices::new(pack_rows))
}

/// Replaces the matrix of every projection and nothing else.
struct Matrices {
    /// Computes the new matrix.
    change: fn(Tensor<TestBackend, 2>) -> Tensor<TestBackend, 2>,
    /// Whether the mapper is at the weight of a projection.
    at_weight: bool,
}

impl Matrices {
    /// Creates a mapper that applies one function.
    fn new(change: fn(Tensor<TestBackend, 2>) -> Tensor<TestBackend, 2>) -> Self {
        Self {
            change,
            at_weight: false,
        }
    }
}

impl ModuleMapper<TestBackend> for Matrices {
    /// Notes whether the parameter that follows is the weight of a projection.
    fn enter_module(&mut self, name: &str, container: &str) {
        self.at_weight = container == "Struct:Linear" && name == "weight";
    }

    /// Leaves the current field.
    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.at_weight = false;
    }

    /// Changes the matrix; the rank in the type is that of every parameter's visit.
    fn map_float<const D: usize>(
        &mut self,
        param: Param<Tensor<TestBackend, D>>,
    ) -> Param<Tensor<TestBackend, D>> {
        if !self.at_weight {
            return param;
        }
        param.map(|weight| {
            let matrix = Tensor::from_primitive(weight.into_primitive());
            Tensor::from_primitive((self.change)(matrix).into_primitive())
        })
    }
}

/// Returns a copy whose packed projection matrices are the numbers that their codes stand for.
pub(crate) fn unpacked_matrices<M: Module<TestBackend>>(model: &M) -> M {
    let numbers = |matrix| unpack(matrix, DType::F32).expect("a CPU matrix");
    model.clone().map(&mut Matrices::new(numbers))
}

/// Collects the values of all floating parameters.
#[derive(Default)]
struct Values(
    /// Values in visiting order.
    Vec<TensorData>,
);

impl ModuleVisitor<TestBackend> for Values {
    /// Records one parameter.
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<TestBackend, D>>) {
        self.0.push(param.val().into_data());
    }
}

/// Wraps an input without mask and positions.
fn tokens(token_ids: Tokens) -> CausalLmInput<TestBackend> {
    CausalLmInput {
        token_ids,
        token_mask: None,
        position_ids: None,
    }
}

/// Requests the logits of every position.
fn all_logits() -> ForwardOptions {
    ForwardOptions {
        logits: LogitsSelection::All,
        ..ForwardOptions::default()
    }
}

/// Returns the columns `start..start + count` of a batch of tokens.
fn columns(token_ids: &Tokens, start: usize, count: usize) -> Tokens {
    token_ids.clone().narrow(1, start, count)
}

/// Runs a causal model without a cache.
fn run_causal<M: CausalLanguageModel<TestBackend>>(model: &M, token_ids: Tokens) -> Result<Logits> {
    Ok(model.forward(tokens(token_ids), &all_logits())?.logits)
}

/// Runs a causal model without a cache, and then its next-token head.
///
/// `head` predicts from the tokens `x_(t+1)` and the final hidden states `h_t`. Its
/// logits follow those of the model along the sequence, so whatever a test compares, it
/// compares for the head as well.
fn run_with_head<M: CausalLanguageModel<TestBackend>>(
    model: &M,
    token_ids: Tokens,
    head: impl Fn(&M, Tokens, Tensor<TestBackend, 3>) -> Result<Logits>,
) -> Result<Logits> {
    let options = ForwardOptions {
        hidden_states: true,
        ..all_logits()
    };
    let output = model.forward(tokens(token_ids.clone()), &options)?;
    let hidden = output.final_hidden_state.expect("requested hidden states");
    let pairs = token_ids.dims()[1] - 1;
    let predicted = head(
        model,
        columns(&token_ids, 1, pairs),
        hidden.narrow(1, 0, pairs),
    )?;
    Ok(Tensor::cat(vec![output.logits, predicted], 1))
}

/// Runs a causal model with a cache: a prompt, then one token at a time.
fn decode_causal<M: CausalLanguageModel<TestBackend>>(
    model: &M,
    token_ids: Tokens,
) -> Result<Logits> {
    let [batch, sequence] = token_ids.dims();
    let options = all_logits();
    let cache = CacheConfig::new(batch, sequence)?;
    let mut state = model.new_decode_state_for(cache, &token_ids.device())?;
    let prompt = tokens(columns(&token_ids, 0, PROMPT));
    let mut logits = vec![model.prefill(prompt, &mut state, &options)?.logits];
    for column in PROMPT..sequence {
        let input = DecodeInput {
            token_ids: columns(&token_ids, column, 1),
            position_ids: None,
            token_mask: None,
        };
        logits.push(model.decode(input, &mut state, &options)?.logits);
    }
    Ok(Tensor::cat(logits, 1))
}

/// Runs an encoder-decoder model on the same tokens for source and target.
fn run_seq2seq<M: Seq2SeqLanguageModel<TestBackend>>(
    model: &M,
    token_ids: Tokens,
) -> Result<Logits> {
    let input = Seq2SeqInput {
        encoder: tokens(token_ids.clone()),
        decoder: tokens(token_ids),
    };
    Ok(model.forward(input, &all_logits())?.decoder.logits)
}

/// Runs an encoder-decoder model with a cache for the target.
fn decode_seq2seq<M: Seq2SeqLanguageModel<TestBackend>>(
    model: &M,
    token_ids: Tokens,
) -> Result<Logits> {
    let [batch, sequence] = token_ids.dims();
    let options = all_logits();
    let encoder = model.encode(tokens(token_ids.clone()), &options)?;
    let cache = CacheConfig::new(batch, sequence)?;
    let mut state = model.new_decode_state_for(cache, &token_ids.device())?;
    let prompt = tokens(columns(&token_ids, 0, PROMPT));
    let first = model.prefill_decoder(&encoder, prompt, &mut state, &options)?;
    let mut logits = vec![first.decoder.logits];
    for column in PROMPT..sequence {
        let input = DecodeInput {
            token_ids: columns(&token_ids, column, 1),
            position_ids: None,
            token_mask: None,
        };
        let output = model.decode(&encoder, input, &mut state, &options)?;
        logits.push(output.decoder.logits);
    }
    Ok(Tensor::cat(logits, 1))
}

/// Defines how a family's checkpoint is described and loaded.
macro_rules! checkpoint {
    ($model:ty, $contract:expr) => {
        (
            Some(
                (|model: &$model| -> Contract {
                    let contract = $contract(model);
                    (
                        contract.expected_tensors().to_vec(),
                        contract.mappings().clone(),
                    )
                }) as Describe<$model>,
            ),
            (|model: &mut $model, root: &Path| {
                model
                    .load_checkpoint(root, &LoadOptions::default())
                    .expect("strict load of a written checkpoint");
            }) as Load<$model>,
        )
    };
}

/// Wraps a causal model whose weights will come from a checkpoint.
fn causal<M>(
    name: &'static str,
    model: M,
    checkpoint: (Option<Describe<M>>, Load<M>),
) -> Box<dyn Family>
where
    M: CausalLanguageModel<TestBackend> + AdapterTargets<TestBackend> + 'static,
{
    causal_run_by(run_causal::<M>, name, model, checkpoint)
}

/// Wraps a causal model whose stateless pass is `run`.
fn causal_run_by<M>(
    run: fn(&M, Tokens) -> Result<Logits>,
    name: &'static str,
    model: M,
    (contract, load): (Option<Describe<M>>, Load<M>),
) -> Box<dyn Family>
where
    M: CausalLanguageModel<TestBackend> + AdapterTargets<TestBackend> + 'static,
{
    loaded(Tiny {
        name,
        model,
        run,
        decode: Some(decode_causal::<M>),
        contract,
        load,
    })
}

/// Gives a model reproducible weights through its own checkpoint loader.
fn loaded<M>(mut tiny: Tiny<M>) -> Box<dyn Family>
where
    M: Module<TestBackend> + AdapterTargets<TestBackend> + 'static,
{
    let folder = tempfile::tempdir().expect("temporary folder");
    write_checkpoint(folder.path(), &checkpoint_tensors(&tiny));
    tiny.load(folder.path());
    Box::new(tiny)
}

/// Returns one or more tiny models of every family.
///
/// A test compares this list with the registered model types, so a new family cannot be
/// left out.
pub(crate) fn families() -> Vec<Box<dyn Family>> {
    let mut families = vec![
        llama(),
        llama_tied(),
        gemma(),
        gpt2(),
        gpt_neox(),
        gpt_oss(),
        deepseek_v2(),
        deepseek_v3(),
        qwen3_moe(),
        qwen3_5(),
        nemotron_h(),
        muse_glimmer(),
    ];
    families.extend(t5());
    families.extend(custom_causal());
    families.push(custom_seq2seq());
    families
}

/// Llama with biases and an untied vocabulary head.
pub(crate) fn llama() -> Box<dyn Family> {
    let config = LlamaFamilyConfig {
        attention_bias: Some(true),
        mlp_bias: Some(true),
        tie_word_embeddings: false,
        ..llama_config(LlamaVariant::Llama)
    };
    llama_family("Llama", config)
}

/// Qwen3 with a vocabulary head tied to the embedding.
fn llama_tied() -> Box<dyn Family> {
    let config = LlamaFamilyConfig {
        tie_word_embeddings: true,
        ..llama_config(LlamaVariant::Qwen3)
    };
    llama_family("Qwen3 with tied head", config)
}

/// Two layers whose projections all have different widths.
pub(crate) fn llama_config(variant: LlamaVariant) -> LlamaFamilyConfig {
    LlamaFamilyConfig {
        vocab_size: 32,
        hidden_size: 12,
        intermediate_size: 18,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 4,
        max_position_embeddings: 32,
        eos_token_id: None,
        pad_token_id: None,
        bos_token_id: None,
        ..LlamaFamilyConfig::new(variant)
    }
}

/// Wraps a member of the Llama family.
fn llama_family(name: &'static str, config: LlamaFamilyConfig) -> Box<dyn Family> {
    let model = LlamaForCausalLm::init(config, &Default::default()).expect("tiny Llama");
    causal(
        name,
        model,
        checkpoint!(LlamaForCausalLm<TestBackend>, |model: &LlamaForCausalLm<
            TestBackend,
        >| model
            .config()
            .checkpoint_contract(LlamaCheckpointOptions::default())
            .expect("contract")),
    )
}

/// Gemma 3 text model with one local and one global layer and an untied head.
pub(crate) fn gemma_config() -> GemmaConfig {
    GemmaConfig {
        vocab_size: 32,
        hidden_size: 12,
        intermediate_size: 18,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 4,
        max_position_embeddings: 32,
        sliding_window: 4,
        tie_word_embeddings: false,
        pad_token_id: None,
        bos_token_id: None,
        eos_token_id: None,
        ..GemmaConfig::new(GemmaVariant::Gemma3Text)
    }
}

/// Wraps the Gemma 3 text model.
fn gemma() -> Box<dyn Family> {
    causal(
        "Gemma 3",
        GemmaForCausalLm::init(gemma_config(), &Default::default()).expect("tiny Gemma"),
        checkpoint!(GemmaForCausalLm<TestBackend>, |model: &GemmaForCausalLm<
            TestBackend,
        >| model
            .config()
            .checkpoint_contract(GemmaCheckpointOptions {
                source: GemmaCheckpointSource::TextOnly
            })
            .expect("contract")),
    )
}

/// GPT-2, whose checkpoint fuses query, key and value side by side.
fn gpt2() -> Box<dyn Family> {
    let config = Gpt2Config {
        vocab_size: 32,
        n_embd: 8,
        n_layer: 2,
        n_head: 2,
        n_positions: 16,
        n_inner: Some(14),
        ..Gpt2Config::default()
    };
    let (contract, load) = checkpoint!(Gpt2ForCausalLm<TestBackend>, |model: &Gpt2ForCausalLm<
        TestBackend,
    >| {
        Gpt2CheckpointContract::new(&model.model.config, Gpt2CheckpointLayout::LanguageModel)
            .expect("contract")
    });
    loaded(Tiny {
        name: "GPT-2",
        model: Gpt2ForCausalLm::init(config, &Default::default()).expect("tiny GPT-2"),
        run: |model, token_ids| Ok(model.forward(tokens(token_ids), &all_logits())?.logits),
        decode: None,
        contract,
        load,
    })
}

/// GPT-NeoX, whose checkpoint interleaves query, key and value head by head.
fn gpt_neox() -> Box<dyn Family> {
    let config = GptNeoXConfig {
        hidden_size: 12,
        intermediate_size: 18,
        num_hidden_layers: 2,
        num_attention_heads: 3,
        vocab_size: 32,
        max_position_embeddings: 16,
        rotary_pct: Some(0.5),
        ..GptNeoXConfig::default()
    };
    let (contract, load) = checkpoint!(
        GptNeoXForCausalLm<TestBackend>,
        |model: &GptNeoXForCausalLm<TestBackend>| model
            .config()
            .checkpoint_contract()
            .expect("contract")
    );
    loaded(Tiny {
        name: "GPT-NeoX",
        model: GptNeoXForCausalLm::init(config, &Default::default()).expect("tiny GPT-NeoX"),
        run: |model, token_ids| Ok(model.forward(tokens(token_ids), &all_logits())?.logits),
        decode: None,
        contract,
        load,
    })
}

/// gpt-oss with one sliding and one global layer, both sparse.
pub(crate) fn gpt_oss_config() -> GptOssConfig {
    GptOssConfig {
        vocab_size: 32,
        hidden_size: 12,
        intermediate_size: 10,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 4,
        num_local_experts: 3,
        num_experts_per_tok: 2,
        sliding_window: Some(2),
        layer_types: GptOssConfig::default_layer_types(2),
        max_position_embeddings: 32,
        rope_parameters: RopeParameters {
            factor: Some(4.0),
            original_max_position_embeddings: Some(8),
            ..GptOssConfig::default_rope_parameters()
        },
        ..GptOssConfig::default()
    }
}

/// Wraps gpt-oss, whose checkpoint stacks the matrices of all experts.
fn gpt_oss() -> Box<dyn Family> {
    causal(
        "gpt-oss",
        GptOssForCausalLm::init(gpt_oss_config(), &Default::default()).expect("tiny gpt-oss"),
        checkpoint!(
            GptOssForCausalLm<TestBackend>,
            |model: &GptOssForCausalLm<TestBackend>| model
                .config()
                .checkpoint_contract(GptOssCheckpointOptions::default())
                .expect("contract")
        ),
    )
}

/// DeepSeek-V2 with compressed queries, one dense and one sparse layer.
fn deepseek_v2() -> Box<dyn Family> {
    let config = deepseek_v2::DeepseekV2Config {
        q_lora_rank: Some(7),
        ..deepseek_v2::model::tests_support::tiny_config()
    };
    deepseek("DeepSeek-V2", config)
}

/// DeepSeek-V3, whose router adds a bias to the scores of its experts.
fn deepseek_v3() -> Box<dyn Family> {
    let config = deepseek_v2::model::tests_support::reference_v3_config();
    deepseek("DeepSeek-V3", config)
}

/// Wraps a member of the DeepSeek family.
fn deepseek(name: &'static str, config: deepseek_v2::DeepseekV2Config) -> Box<dyn Family> {
    causal(
        name,
        DeepseekV2ForCausalLm::init(config, &Default::default()).expect("tiny DeepSeek"),
        checkpoint!(
            DeepseekV2ForCausalLm<TestBackend>,
            |model: &DeepseekV2ForCausalLm<TestBackend>| model
                .config()
                .checkpoint_contract(DeepseekV2CheckpointOptions::default())
                .expect("contract")
        ),
    )
}

/// Qwen3-MoE with one dense and one sparse layer.
pub(crate) fn qwen3_moe_config() -> Qwen3MoeConfig {
    Qwen3MoeConfig {
        vocab_size: 32,
        hidden_size: 12,
        intermediate_size: 18,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 4,
        max_position_embeddings: 32,
        max_window_layers: 2,
        decoder_sparse_step: 1,
        mlp_only_layers: vec![0],
        moe_intermediate_size: 10,
        num_experts: 3,
        num_experts_per_tok: 2,
        ..Qwen3MoeConfig::default()
    }
}

/// Wraps Qwen3-MoE.
fn qwen3_moe() -> Box<dyn Family> {
    causal(
        "Qwen3-MoE",
        Qwen3MoeForCausalLm::init(qwen3_moe_config(), &Default::default()).expect("tiny Qwen3-MoE"),
        checkpoint!(
            Qwen3MoeForCausalLm<TestBackend>,
            |model: &Qwen3MoeForCausalLm<TestBackend>| model
                .config()
                .checkpoint_contract(Qwen3MoeCheckpointOptions::default())
                .expect("contract")
        ),
    )
}

/// One linear and one full attention layer and a next-token head.
pub(crate) fn qwen3_5_config() -> Qwen3_5TextConfig {
    Qwen3_5TextConfig {
        vocab_size: 32,
        hidden_size: 12,
        intermediate_size: 18,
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
        linear_key_head_dim: 3,
        linear_value_head_dim: 5,
        linear_num_key_heads: 2,
        linear_num_value_heads: 2,
        mtp_num_hidden_layers: 1,
        ..Qwen3_5TextConfig::default()
    }
}

/// Qwen3.5 of [`qwen3_5_config`].
fn qwen3_5() -> Box<dyn Family> {
    let run = |model: &Qwen3_5ForCausalLm<TestBackend>, token_ids| {
        run_with_head(model, token_ids, |model, token_ids, hidden| {
            let [batch, sequence] = token_ids.dims();
            let positions = Tensor::arange(0..sequence as i64, &token_ids.device());
            let positions = positions.reshape([1, sequence]).expand([batch, sequence]);
            Ok(model.forward_mtp(token_ids, hidden, positions, 0)?.logits)
        })
    };
    causal_run_by(
        run,
        "Qwen3.5",
        Qwen3_5ForCausalLm::init(qwen3_5_config(), &Default::default()).expect("tiny Qwen3.5"),
        checkpoint!(
            Qwen3_5ForCausalLm<TestBackend>,
            |model: &Qwen3_5ForCausalLm<TestBackend>| model
                .config()
                .checkpoint_contract(Qwen3_5CheckpointOptions {
                    source: Qwen3_5CheckpointSource::TextOnly,
                    include_mtp: true,
                })
                .expect("contract")
        ),
    )
}

/// Every kind of Nemotron-H block, latent experts and a next-token head.
pub(crate) fn nemotron_h_config() -> NemotronHConfig {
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
        head_dim: 6,
        max_position_embeddings: 32,
        intermediate_size: 14,
        ssm_state_size: 3,
        mamba_num_heads: 4,
        mamba_head_dim: 4,
        n_groups: 2,
        conv_kernel: 3,
        chunk_size: 2,
        n_routed_experts: 4,
        n_shared_experts: 1,
        moe_intermediate_size: 10,
        moe_shared_expert_intermediate_size: 11,
        moe_latent_size: Some(5),
        num_experts_per_tok: 2,
        n_group: 2,
        topk_group: 1,
        num_nextn_predict_layers: 1,
        ..NemotronHConfig::default()
    }
}

/// Nemotron-H of [`nemotron_h_config`].
fn nemotron_h() -> Box<dyn Family> {
    let run = |model: &NemotronHForCausalLm<TestBackend>, token_ids| {
        run_with_head(
            model,
            token_ids,
            NemotronHForCausalLm::predict_next_token_logits,
        )
    };
    causal_run_by(
        run,
        "Nemotron-H",
        NemotronHForCausalLm::init(nemotron_h_config(), &Default::default())
            .expect("tiny Nemotron-H"),
        checkpoint!(
            NemotronHForCausalLm<TestBackend>,
            |model: &NemotronHForCausalLm<TestBackend>| model
                .config()
                .checkpoint_contract(NemotronHCheckpointOptions::default())
                .expect("contract")
        ),
    )
}

/// Muse Glimmer with local and global attention.
fn muse_glimmer() -> Box<dyn Family> {
    let config = MuseGlimmerTextConfig {
        vocab_size: 32,
        hidden_size: 12,
        intermediate_size: 18,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 4,
        max_position_embeddings: 32,
        sliding_window: Some(3),
        layer_types: vec![
            MuseGlimmerLayerType::SlidingAttention,
            MuseGlimmerLayerType::FullAttention,
        ],
        bos_token_id: None,
        eos_token_id: None,
        ..MuseGlimmerTextConfig::default()
    };
    causal(
        "Muse Glimmer",
        MuseGlimmerForCausalLm::init(config, &Default::default()).expect("tiny Muse Glimmer"),
        checkpoint!(
            MuseGlimmerForCausalLm<TestBackend>,
            |model: &MuseGlimmerForCausalLm<TestBackend>| model
                .config()
                .checkpoint_contract(MuseGlimmerCheckpointOptions {
                    source: MuseGlimmerCheckpointSource::Multimodal
                })
                .expect("contract")
        ),
    )
}

/// T5 with each kind of feed-forward layer; the gated one has its own head.
fn t5() -> [Box<dyn Family>; 2] {
    let model = |name, feed_forward_proj, tie_word_embeddings| {
        let config = T5Config {
            vocab_size: 32,
            d_model: 12,
            d_kv: 4,
            d_ff: 18,
            num_layers: 1,
            num_decoder_layers: Some(2),
            num_heads: 2,
            relative_attention_num_buckets: 8,
            relative_attention_max_distance: 16,
            dropout_rate: 0.0,
            feed_forward_proj,
            tie_word_embeddings,
            ..T5Config::default()
        };
        let (contract, load) = checkpoint!(
            T5ForConditionalGeneration<TestBackend>,
            |model: &T5ForConditionalGeneration<TestBackend>| model
                .config()
                .checkpoint_contract()
                .expect("contract")
        );
        loaded(Tiny {
            name,
            model: T5ForConditionalGeneration::init(config, &Default::default()).expect("tiny T5"),
            run: run_seq2seq,
            decode: Some(decode_seq2seq),
            contract,
            load,
        })
    };
    [
        model("T5", T5FeedForwardProjection::Relu, true),
        model("FLAN-T5", T5FeedForwardProjection::GatedGelu, false),
    ]
}

/// Scale-only normalization of the custom models.
const NORM: NormalizationSpec = NormalizationSpec::Rms {
    epsilon: 1e-6,
    zero_centered: false,
};

/// Rotary positions for `width` channels of every head.
fn rotary(width: usize) -> PositionEncodingSpec {
    PositionEncodingSpec::Rope {
        theta: 10_000.0,
        rotary_dim: width,
        scaling: RopeScaling::None,
    }
}

/// Grouped-query attention of the custom models.
fn attention(position: PositionEncodingSpec) -> AttentionSpec {
    AttentionSpec {
        query_heads: 2,
        key_value_heads: 1,
        head_dim: 6,
        query_key_norm: true,
        output_gate: false,
        position,
    }
}

/// One block of a custom model.
fn block(mixer: MixerSpec, feed_forward: FeedForwardSpec) -> DecoderLayerSpec {
    DecoderLayerSpec {
        mixer,
        feed_forward,
        mixer_norm: NORM,
        feed_forward_norm: NORM,
        norm_placement: NormPlacement::Pre,
        residual: ResidualTopology::Add,
    }
}

/// A stack of blocks with its own vocabulary head.
fn stack(layers: Vec<DecoderLayerSpec>) -> DecoderSpec {
    DecoderSpec {
        vocabulary_size: 32,
        hidden_size: 8,
        layers,
        final_norm: NORM,
        tie_word_embeddings: false,
        max_position_embeddings: 32,
        embedding_scale: None,
        final_logit_softcap: None,
    }
}

/// A dense feed-forward layer of the custom models.
const DENSE: DenseFeedForwardSpec = DenseFeedForwardSpec {
    intermediate_size: 14,
    activation: Activation::Silu,
    bias: true,
};

/// Sparse experts of the custom models.
fn experts(shared_expert_gate: bool) -> MixtureOfExpertsSpec {
    MixtureOfExpertsSpec {
        routed_experts: 3,
        experts_per_token: 2,
        shared_experts: 1,
        expert_intermediate_size: 10,
        activation: Activation::Silu,
        renormalize_selected: true,
        routed_scale: 1.0,
        routing: Default::default(),
        shared_expert_gate,
        expert_bias: false,
    }
}

/// Two custom decoders that together have every mixer and every feed-forward layer.
///
/// Mamba-2 has a model of its own. It always scans 256 tokens, which takes more time than
/// everything else together.
fn custom_causal() -> [Box<dyn Family>; 2] {
    let layers = vec![
        block(
            MixerSpec::Attention(attention(rotary(6))),
            FeedForwardSpec::Dense(DENSE),
        ),
        block(
            MixerSpec::Mla(MlaSpec {
                query_heads: 2,
                content_head_dim: 3,
                rotary_head_dim: 2,
                value_head_dim: 4,
                key_value_lora_rank: 5,
                query_lora_rank: None,
                latent_norm_epsilon: None,
                position: rotary(2),
                score_scale: Default::default(),
                connectivity: Default::default(),
            }),
            FeedForwardSpec::MixtureOfExperts(experts(true)),
        ),
        block(
            MixerSpec::DeltaNet {
                key_heads: 1,
                value_heads: 2,
                key_head_dim: 4,
                value_head_dim: 5,
                convolution_kernel: 2,
            },
            FeedForwardSpec::Ungated(DENSE),
        ),
        block(
            MixerSpec::DifferentialAttention(DifferentialAttentionSpec {
                query_heads: 2,
                key_value_heads: 1,
                head_dim: 4,
                lambda_init: 0.8,
                position: rotary(4),
                connectivity: Default::default(),
                bias: false,
            }),
            FeedForwardSpec::ClampedSwiGlu(crate::architecture::ClampedSwiGluSpec {
                intermediate_size: 10,
                bias: false,
                limit: 7.0,
                alpha: 1.0,
                up_offset: 0.0,
            }),
        ),
    ];
    let recurrent = vec![block(
        MixerSpec::Mamba2(Mamba2Spec {
            heads: 4,
            head_dim: 4,
            state_dim: 3,
            convolution_kernel: 3,
            group_size: 2,
        }),
        FeedForwardSpec::ClampedMixtureOfExperts {
            experts: experts(false),
            limit: 7.0,
            alpha: 1.702,
            up_offset: 1.0,
        },
    )];
    let model = |name, layers| -> Box<dyn Family> {
        let model = ModularCausalLm::init(stack(layers), &Default::default()).expect(name);
        Box::new(Tiny {
            name,
            model: deterministic_parameters(model, 7),
            run: run_causal,
            decode: Some(decode_causal),
            contract: None,
            load: |_, _| panic!("custom models have no foreign checkpoint"),
        })
    };
    [
        model("custom decoder", layers),
        model("custom Mamba-2 decoder", recurrent),
    ]
}

/// A custom encoder-decoder with cross-attention.
fn custom_seq2seq() -> Box<dyn Family> {
    let layers = || {
        stack(vec![block(
            MixerSpec::Attention(attention(PositionEncodingSpec::None)),
            FeedForwardSpec::Dense(DENSE),
        )])
    };
    let spec = Seq2SeqSpec {
        encoder: layers(),
        decoder: layers(),
        cross_attention_heads: 2,
        cross_attention_head_dim: 5,
        cross_attention_options: AttentionOptions::default(),
    };
    let model = ModularSeq2SeqLm::init(spec, &Default::default()).expect("tiny custom seq2seq");
    Box::new(Tiny {
        name: "custom encoder-decoder",
        model: deterministic_parameters(model, 8),
        run: run_seq2seq,
        decode: Some(decode_seq2seq),
        contract: None,
        load: |_, _| panic!("custom models have no foreign checkpoint"),
    })
}

/// A batch of `rows` token rows with `sequence` columns below the vocabulary size.
pub(crate) fn prompt(rows: usize, sequence: usize) -> Tokens {
    let ids = (0..rows * sequence)
        .map(|index| (index * 7 + index / sequence * 5 + 1) as i64 % 32)
        .collect::<Vec<_>>();
    Tensor::from_data(TensorData::new(ids, [rows, sequence]), &Default::default())
}

/// One tensor of a written checkpoint: name, shape and values.
pub(crate) type Stored = (String, Vec<usize>, Vec<f32>);

/// Returns the tensors that the family's checkpoint has, with reproducible values.
///
/// Normalization gains are near one, as in trained models; everything else is small.
pub(crate) fn checkpoint_tensors(family: &dyn Family) -> Vec<Stored> {
    let (expected, plan) = family.contract().expect("a family with a checkpoint");
    let shape_of = |target: &str| -> Vec<usize> {
        expected
            .iter()
            .find(|tensor| tensor.name == target)
            .unwrap_or_else(|| panic!("{}: no expected tensor {target}", family.name()))
            .shape
            .iter()
            .map(|&extent| extent as usize)
            .collect()
    };
    let mut tensors = Vec::new();
    for operation in plan.operations() {
        let (source, shape) = match operation {
            TensorOperation::Map {
                source,
                target,
                transform,
            } => {
                let mut shape = shape_of(target);
                if *transform == TensorTransform::Transpose2d {
                    shape.reverse();
                }
                (source, shape)
            }
            TensorOperation::Split {
                source,
                axis,
                targets,
            } => {
                let mut shape = shape_of(&targets[0].0);
                shape[*axis] = targets.iter().map(|(_, length)| *length as usize).sum();
                (source, shape)
            }
            TensorOperation::Alias { .. } => continue,
            other => panic!("{}: no test tensor for {other:?}", family.name()),
        };
        let count = shape.iter().product::<usize>();
        let salt = tensors.len() as f32;
        let center = if source.contains("norm") || source.contains("ln_") {
            1.0
        } else {
            0.0
        };
        let values = (0..count)
            .map(|index| center + 0.25 * (index as f32 * 0.731 + salt).sin())
            .collect();
        tensors.push((source.clone(), shape, values));
    }
    tensors
}

/// Writes `model.safetensors` with F32 tensors.
pub(crate) fn write_checkpoint(root: &Path, tensors: &[Stored]) {
    let raw: Vec<_> = tensors
        .iter()
        .map(|(name, shape, values)| {
            let bytes = values.iter().flat_map(|value| value.to_le_bytes());
            (name.clone(), "F32", shape.clone(), bytes.collect())
        })
        .collect();
    write_safetensors(&root.join("model.safetensors"), &raw);
}

/// One tensor of any dtype: name, dtype, shape and little-endian bytes.
pub(crate) type RawTensor = (String, &'static str, Vec<usize>, Vec<u8>);

/// Writes a SafeTensors file without checking that its tensors make sense.
pub(crate) fn write_safetensors(path: &Path, tensors: &[RawTensor]) {
    let mut header = Map::new();
    let mut payload: Vec<u8> = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend(bytes);
        header.insert(
            name.clone(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()]}),
        );
    }
    let mut header = serde_json::to_vec(&Value::Object(header)).expect("header");
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(payload);
    fs::write(path, bytes).expect("write tensors");
}

/// Draws reproducible factors for one module; `salt` tells modules and adapters apart.
pub(crate) fn factors<B: Backend>(
    target: &ModuleTarget,
    rank: usize,
    salt: f32,
) -> AdapterFactors<B> {
    let (input, output) = (target.input(), target.output());
    match target.stack() {
        None => AdapterFactors::Matrix {
            down: matrix(input, rank, salt),
            up: matrix(rank, output, salt + 0.4),
        },
        Some(stack) => {
            let (first, second) = match stack.axes {
                StackAxes::InputOutput => (input, output),
                StackAxes::OutputInput => (output, input),
            };
            let experts = stack.experts;
            AdapterFactors::Stacked {
                first: matrix(experts * first, rank, salt).reshape([experts, first, rank]),
                second: matrix(experts * rank, second, salt + 0.4).reshape([experts, rank, second]),
            }
        }
    }
}

/// Draws an adapter for every module of a layout.
pub(crate) fn full_set<B: Backend>(
    name: &str,
    layout: &AdapterLayout,
    rank: usize,
    scale: f64,
    salt: f32,
) -> AdapterSet<B> {
    let mut set = AdapterSet::new(name).expect("name");
    for (index, (module, target)) in layout.modules().enumerate() {
        set.insert(module, factors(target, rank, salt + index as f32), scale)
            .expect("fitting factors");
    }
    set
}

/// Finds one of [`families`] by name.
pub(crate) fn family(name: &str) -> Box<dyn Family> {
    families()
        .into_iter()
        .find(|family| family.name() == name)
        .unwrap_or_else(|| panic!("no tiny model {name}"))
}

/// Returns the values of every projection's weight by path.
pub(crate) fn weights(model: &dyn AdapterTargets<TestBackend>) -> Vec<(String, TensorData)> {
    let mut weights = Vec::new();
    model
        .visit_projections(&ModulePath::root(), &mut |path, projection| {
            weights.push((path.to_string(), projection.weight.val().into_data()));
            Ok(())
        })
        .expect("walk");
    weights
}

/// Largest absolute difference of two equally shaped tensors.
pub(crate) fn gap<const D: usize>(
    left: Tensor<TestBackend, D>,
    right: Tensor<TestBackend, D>,
) -> f32 {
    (left - right).abs().max().into_scalar()
}

/// Largest absolute value of a tensor.
pub(crate) fn magnitude<const D: usize>(tensor: Tensor<TestBackend, D>) -> f32 {
    tensor.abs().max().into_scalar()
}
