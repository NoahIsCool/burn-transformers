//! Consumer-level checks for stateless Qwen intervention and composition.

use burn::{
    backend::Flex,
    tensor::{Int, Tensor, backend::Backend},
};

use super::*;
#[cfg(feature = "autodiff")]
use crate::models::shared::recurrence_conformance::assert_recurrence_gradients_conform;
use crate::{
    AutoCausalLm, LogitsSelection,
    attention::AttentionPrecisionMode,
    models::shared::{
        mixer_host::HostDeltaNet,
        recurrence_conformance::{
            RecurrentLayer, assert_deep_recurrences_conform, assert_recurrences_conform, texts,
        },
        test_support::{checkpoint_in_f32, deterministic_parameters},
    },
};

/// CPU Flex backend with F32 activations and portable I32 indices.
type TestBackend = Flex<f32, i32>;

/// Trainable additions belong to the experiment's Module tree. A temporary
/// callback borrows that registered module only while running the backbone.
#[cfg(feature = "autodiff")]
#[derive(Module, Debug)]
struct AdaptedQwen<B: Backend> {
    /// Registered hybrid language model whose residual stream receives the intervention.
    backbone: Qwen3_5ForCausalLm<B>,
    /// Registered trainable map applied at the second block residual output.
    adapter: Projection<B>,
}

#[cfg(feature = "autodiff")]
impl<B: Backend> AdaptedQwen<B> {
    /// Registers a tiny hybrid backbone and bias-free 8-by-8 adapter in one Burn module tree.
    fn init(device: &B::Device) -> Self {
        Self {
            backbone: Qwen3_5ForCausalLm::init(tiny_config(), device).expect("hybrid backbone"),
            adapter: operations::init_linear(
                &LinearConfig::new(8, 8)
                    .with_bias(false)
                    .with_layout(LinearLayout::Col),
                device,
            ),
        }
    }

    /// Applies the registered adapter to the second block residual through a temporary hook.
    fn forward(&self, input: CausalLmInput<B>) -> Result<CausalLmOutput<B>> {
        let mut hooks = Hooks::new();
        hooks.try_edit(Layer::decoder(1).residual_post(), |hidden| {
            operations::linear(hidden, &self.adapter)
        });
        self.backbone
            .forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)
    }
}

/// Builds a two-block DeltaNet/full-attention hybrid with no auxiliary MTP graph.
fn tiny_config() -> Qwen3_5TextConfig {
    Qwen3_5TextConfig {
        vocab_size: 16,
        hidden_size: 8,
        intermediate_size: 12,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 4,
        max_position_embeddings: 32,
        layer_types: vec![
            Qwen3_5LayerType::LinearAttention,
            Qwen3_5LayerType::FullAttention,
        ],
        linear_key_head_dim: 4,
        linear_value_head_dim: 4,
        linear_num_key_heads: 1,
        linear_num_value_heads: 2,
        linear_conv_kernel_dim: 3,
        partial_rotary_factor: Some(1.0),
        rope_theta: Some(10_000.0),
        mtp_num_hidden_layers: 0,
        ..Default::default()
    }
}

/// Builds one unmasked three-token prefix with implicitly derived positions.
fn input<B: Backend>(device: &B::Device) -> CausalLmInput<B> {
    CausalLmInput {
        token_ids: Tensor::<B, 2, Int>::from_ints([[1, 2, 3]], device),
        token_mask: None,
        position_ids: None,
    }
}

/// Materializes an F32 tensor for exact output and gradient comparisons.
fn values<const D: usize>(tensor: Tensor<TestBackend, D>) -> Vec<f32> {
    tensor.into_data().to_vec::<f32>().expect("F32 tensor")
}

/// Embedding, public block calls, and final normalization exactly reproduce the headless backbone.
#[test]
fn public_blocks_reproduce_the_backbone_without_a_vocabulary_head() {
    let device = Default::default();
    TestBackend::seed(&device, 42);
    let model = Qwen3_5TextModel::<TestBackend>::init(tiny_config(), &device)
        .expect("tiny hybrid backbone");
    let input = input(&device);
    let (expected, _) = model.forward(&input, false).expect("backbone");
    let positions = Tensor::<TestBackend, 2, Int>::from_ints([[0, 1, 2]], &device);
    let mut hidden = model.embed_tokens.forward(input.token_ids);
    for block in &model.layers {
        hidden = block
            .forward(hidden, positions.clone(), None, model.rope, 3)
            .expect("public block");
    }
    let actual = model.norm.forward(hidden);
    assert_eq!(values(actual), values(expected));
}

/// An empty hook set leaves every selected logit and retained hidden-state value unchanged.
#[test]
fn no_hooks_preserve_hybrid_logits_and_retained_hidden_states() {
    let device = Default::default();
    TestBackend::seed(&device, 43);
    let model = Qwen3_5ForCausalLm::<TestBackend>::init(tiny_config(), &device)
        .expect("tiny hybrid language model");
    let options = ForwardOptions {
        logits: LogitsSelection::All,
        hidden_states: true,
        ..Default::default()
    };
    let expected = model.forward(input(&device), &options).expect("ordinary");
    let actual = model
        .forward_with_hooks(input(&device), &options, &mut Hooks::new())
        .expect("hooked");
    assert_eq!(values(actual.logits), values(expected.logits));
    assert_eq!(actual.hidden_states.len(), expected.hidden_states.len());
    for (actual, expected) in actual.hidden_states.into_iter().zip(expected.hidden_states) {
        assert_eq!(values(actual), values(expected));
    }
}

/// A selected MLP slice changes logits when ablated and restores them when clean values are patched.
#[test]
fn selected_mlp_ablation_changes_logits_and_clean_patching_restores_them() {
    let device = Default::default();
    TestBackend::seed(&device, 45);
    let model =
        Qwen3_5ForCausalLm::<TestBackend>::init(tiny_config(), &device).expect("tiny hybrid model");
    let options = ForwardOptions {
        logits: LogitsSelection::All,
        ..Default::default()
    };
    let selection = Layer::decoder(0).mlp_activation().token(1).channels(0..3);
    let mut clean_hooks = Hooks::new();
    let saved = clean_hooks.capture(selection.clone());
    let clean = model
        .forward_with_hooks(input(&device), &options, &mut clean_hooks)
        .expect("capture clean activation");
    let activation = clean_hooks.get(&saved).expect("saved activation");
    assert_eq!(activation.dims(), [1, 1, 3]);

    let mut ablation = Hooks::new();
    ablation.edit(selection.clone(), |tensor| tensor * 0.0);
    let ablated = model
        .forward_with_hooks(input(&device), &options, &mut ablation)
        .expect("ablate selected neurons");
    assert_ne!(values(clean.logits.clone()), values(ablated.logits));

    // Edits are ordered: restore this same slice after the ablation.
    ablation.replace(selection, activation);
    let restored = model
        .forward_with_hooks(input(&device), &options, &mut ablation)
        .expect("patch clean neurons");
    assert_eq!(values(clean.logits), values(restored.logits));
}

/// Zeroing the gated activation removes the MLP contribution while preserving the residual path.
#[test]
fn gated_mlp_activation_is_before_content_multiplication_and_residual_addition() {
    let device = Default::default();
    let model =
        Qwen3_5ForCausalLm::<TestBackend>::init(tiny_config(), &device).expect("tiny hybrid model");
    let layer = Layer::decoder(0);
    let mut hooks = Hooks::new();
    let residual = hooks.capture(layer.residual_pre());
    let attention = hooks.capture(layer.attention_output());
    hooks.edit(layer.mlp_activation(), |tensor| tensor * 0.0);
    let mlp = hooks.capture(layer.mlp_output());
    let output = hooks.capture(layer.residual_post());
    model
        .forward_with_hooks(input(&device), &ForwardOptions::default(), &mut hooks)
        .expect("gated intervention");
    assert!(
        values(hooks.get(&mlp).expect("MLP"))
            .into_iter()
            .all(|x| x == 0.0)
    );
    assert_eq!(
        values(hooks.get(&output).expect("block output")),
        values(hooks.get(&residual).expect("residual") + hooks.get(&attention).expect("attention"))
    );
}

/// Initializes DeltaNet, attention, and DeltaNet blocks with weights that depend on `seed`.
fn recurrent_model<B: Backend>(seed: u64) -> Qwen3_5ForCausalLm<B> {
    let config = Qwen3_5TextConfig {
        num_hidden_layers: 3,
        layer_types: vec![
            Qwen3_5LayerType::LinearAttention,
            Qwen3_5LayerType::FullAttention,
            Qwen3_5LayerType::LinearAttention,
        ],
        ..tiny_config()
    };
    let model = Qwen3_5ForCausalLm::init(config, &Default::default()).unwrap();
    deterministic_parameters(model, seed)
}

/// Describes a block to the host oracle if it is recurrent.
fn recurrent_layer<B: Backend>(
    model: &Qwen3_5ForCausalLm<B>,
    index: usize,
) -> Option<RecurrentLayer> {
    let mixer = model.model.layers[index].linear_attn.as_ref()?;
    Some(RecurrentLayer {
        layer: Layer::decoder(index),
        mixer: Box::new(HostDeltaNet::read(mixer)),
    })
}

/// Describes all recurrent blocks.
fn recurrent_layers<B: Backend>(model: &Qwen3_5ForCausalLm<B>) -> Vec<RecurrentLayer> {
    let blocks = 0..model.model.layers.len();
    blocks
        .filter_map(|index| recurrent_layer(model, index))
        .collect()
}

/// Every point of the recurrence follows its equation, in padded batches and in staged runs.
///
/// The short batch runs token by token and the long one in chunks.
#[test]
fn recurrence_points_conform() {
    let model = recurrent_model(23);
    let layers = recurrent_layers(&model);
    assert_eq!(layers.len(), 2);
    for (first, second) in [(5, 3), (21, 17)] {
        assert_recurrences_conform(&model, &layers, &texts(first, second, 16), 1e-5);
    }
    let describe = |index: usize| recurrent_layer(&model, index);
    let checked = assert_deep_recurrences_conform(&model, &describe, &texts(4, 6, 16), 1e-5);
    assert_eq!(checked, 2);
}

/// Every DeltaNet layer of a published checkpoint follows the equations at every point too.
///
/// Trained weights reach decays, sizes, and depths that tiny random models lack. The test holds
/// 3 GB of F32 weights and takes minutes, most of them in the F64 evaluation:
///
/// ```text
/// TRANSFORMERS_QWEN35_DIR=/path/to/Qwen3.5-0.8B \
/// cargo test --release --lib recurrence_points_of_a_checkpoint -- --ignored --nocapture
/// ```
#[test]
#[ignore = "requires TRANSFORMERS_QWEN35_DIR with the pinned Qwen3.5-0.8B checkpoint"]
fn recurrence_points_of_a_checkpoint_conform() {
    let AutoCausalLm::Qwen3_5(model) = checkpoint_in_f32("TRANSFORMERS_QWEN35_DIR") else {
        panic!("the checkpoint belongs to another family");
    };
    let describe = |index: usize| recurrent_layer(&model, index);
    // Heads of this width run in chunks of 64 tokens, so these texts take two.
    let rows = texts(70, 45, model.config().vocab_size);
    let checked = assert_deep_recurrences_conform(&model, &describe, &rows, 1e-5);
    assert_eq!(checked, 18);
}

/// Gradients at every point of the recurrence are the slopes of its equations.
#[cfg(feature = "autodiff")]
#[test]
fn recurrence_gradients_conform() {
    let model = recurrent_model(24);
    for layer in recurrent_layers(&model) {
        assert_recurrence_gradients_conform(&model, &layer, &texts(6, 18, 16), 4, 1e-4);
    }
}

/// Attention captures preserve logits and expose native GQA head counts before repetition.
#[test]
fn full_attention_capture_preserves_logits_and_native_key_value_heads() {
    let device = Default::default();
    let model =
        Qwen3_5ForCausalLm::<TestBackend>::init(tiny_config(), &device).expect("tiny hybrid model");
    let options = ForwardOptions::default();
    let expected = model.forward(input(&device), &options).expect("ordinary");
    let points = Layer::decoder(1).self_attention();
    let mut hooks = Hooks::new();
    let query = hooks.capture(points.query());
    let key = hooks.capture(points.key());
    let value = hooks.capture(points.value());
    let context = hooks.capture(points.head_context().head(1));
    let actual = model
        .forward_with_hooks(input(&device), &options, &mut hooks)
        .expect("native attention captures");
    assert_eq!(values(actual.logits), values(expected.logits));
    assert_eq!(hooks.get(&query).expect("query").dims(), [1, 2, 3, 4]);
    assert_eq!(hooks.get(&key).expect("key").dims(), [1, 1, 3, 4]);
    assert_eq!(hooks.get(&value).expect("value").dims(), [1, 1, 3, 4]);
    assert_eq!(
        hooks.get(&context).expect("head context").dims(),
        [1, 1, 3, 4]
    );
}

/// Requesting an unavailable hybrid activation point fails before any edit callback executes.
#[test]
fn unavailable_hybrid_points_fail_before_callbacks_run() {
    use std::cell::Cell;

    let device = Default::default();
    let model =
        Qwen3_5ForCausalLm::<TestBackend>::init(tiny_config(), &device).expect("tiny hybrid model");
    // DeltaNet has no attention heads, full attention no recurrence, and block 5 does not exist.
    for unsupported in [
        Layer::decoder(0).self_attention().head_context().info(),
        Layer::decoder(0).self_attention().pattern().info(),
        Layer::decoder(1).recurrence().decay().info(),
        Layer::decoder(5).self_attention().query().info(),
    ] {
        let visits = Cell::new(0);
        let mut hooks = Hooks::new();
        hooks.edit(Stack::Decoder.embedding(), |tensor| {
            visits.set(visits.get() + 1);
            tensor
        });
        hooks.capture_dynamic(unsupported.clone());
        let error = model
            .forward_with_hooks(input(&device), &ForwardOptions::default(), &mut hooks)
            .expect_err("unsupported point");
        assert!(error.to_string().contains(&unsupported.name));
        assert_eq!(visits.get(), 0);
    }
}

/// A pattern can be captured whatever kernel is configured, gives no weight to later tokens,
/// and leaves the logits as they are.
#[test]
fn a_captured_pattern_is_causal_and_preserves_the_logits() {
    let device = Default::default();
    let mut model =
        Qwen3_5ForCausalLm::<TestBackend>::init(tiny_config(), &device).expect("tiny hybrid model");
    let options = ForwardOptions::default();
    let mut patterns = Vec::new();
    for mode in [
        AttentionPrecisionMode::BackendDefault,
        AttentionPrecisionMode::EagerFp32Softmax,
    ] {
        let attention = model.model.layers[1].self_attn.as_mut();
        attention.expect("full attention").precision_mode = mode;
        let expected = values(model.forward(input(&device), &options).unwrap().logits);
        let mut hooks = Hooks::new();
        let pattern = hooks.capture(Layer::decoder(1).self_attention().pattern());
        let actual = model
            .forward_with_hooks(input(&device), &options, &mut hooks)
            .expect("attention capture");
        let actual = values(actual.logits);
        if mode == AttentionPrecisionMode::EagerFp32Softmax {
            assert_eq!(actual, expected, "the capture runs the configured kernel");
        }
        for (actual, expected) in actual.iter().zip(&expected) {
            assert!((actual - expected).abs() < 1e-5, "{mode:?}");
        }
        let pattern = hooks.get(&pattern).expect("causal patterns");
        assert_eq!(pattern.dims(), [1, 2, 3, 3]);
        let pattern = values(pattern);
        for head in pattern.chunks(9) {
            assert_eq!([head[1], head[2], head[5]], [0.0; 3]);
        }
        patterns.push(pattern);
    }
    assert_eq!(patterns[0], patterns[1]);
}

/// An out-of-range vocabulary-position request clears partial captures from the failed run.
#[test]
fn failed_vocabulary_selection_discards_partial_captures() {
    let device = Default::default();
    let model =
        Qwen3_5ForCausalLm::<TestBackend>::init(tiny_config(), &device).expect("tiny hybrid model");
    let mut hooks = Hooks::new();
    let capture = hooks.capture(Stack::Decoder.embedding());
    let options = ForwardOptions {
        logits: LogitsSelection::Positions(vec![9]),
        ..Default::default()
    };
    assert!(
        model
            .forward_with_hooks(input(&device), &options, &mut hooks)
            .is_err()
    );
    assert!(hooks.get(&capture).is_err());
}

/// Public blocks report contextual errors for a wrong residual width or position sequence length.
#[test]
fn public_block_rejects_incompatible_hidden_and_position_shapes() {
    let device = Default::default();
    let model = Qwen3_5TextModel::<TestBackend>::init(tiny_config(), &device)
        .expect("tiny hybrid backbone");
    let block = &model.layers[0];
    let positions = Tensor::<TestBackend, 2, Int>::from_ints([[0, 1, 2]], &device);
    let error = block
        .forward(
            Tensor::zeros([1, 3, 7], &device),
            positions,
            None,
            model.rope,
            3,
        )
        .expect_err("incorrect width is recoverable");
    assert!(error.to_string().contains("qwen.block.hidden"));
    let error = block
        .forward(
            Tensor::zeros([1, 3, 8], &device),
            Tensor::<TestBackend, 2, Int>::from_ints([[0, 1]], &device),
            None,
            model.rope,
            3,
        )
        .expect_err("incorrect positions are recoverable");
    assert!(error.to_string().contains("qwen.block.positions"));
}

/// Empty hooks preserve exact embedding and MLP gate gradients through the hybrid graph.
#[cfg(feature = "autodiff")]
#[test]
fn no_hooks_preserve_hybrid_parameter_gradients() {
    use burn::backend::Autodiff;

    /// Autodiff wrapper for comparing gradients of registered model parameters.
    type AdBackend = Autodiff<TestBackend>;
    let device = Default::default();
    AdBackend::seed(&device, 44);
    let model = Qwen3_5ForCausalLm::<AdBackend>::init(tiny_config(), &device)
        .expect("differentiable hybrid model");
    let options = ForwardOptions {
        logits: LogitsSelection::All,
        ..Default::default()
    };
    let ordinary = model
        .forward(input(&device), &options)
        .expect("ordinary")
        .logits
        .square()
        .mean()
        .backward();
    let hooked = model
        .forward_with_hooks(input(&device), &options, &mut Hooks::new())
        .expect("hooked")
        .logits
        .square()
        .mean()
        .backward();
    assert_eq!(
        values(
            model
                .model
                .embed_tokens
                .weight
                .grad(&ordinary)
                .expect("ordinary embedding")
        ),
        values(
            model
                .model
                .embed_tokens
                .weight
                .grad(&hooked)
                .expect("hooked embedding")
        )
    );
    for block in &model.model.layers {
        assert_eq!(
            values(
                block
                    .mlp
                    .gate_proj
                    .weight
                    .grad(&ordinary)
                    .expect("ordinary gate")
            ),
            values(
                block
                    .mlp
                    .gate_proj
                    .weight
                    .grad(&hooked)
                    .expect("hooked gate")
            )
        );
    }
}

/// A registered adapter has finite nonzero gradients and round-trips with the backbone record.
#[cfg(feature = "autodiff")]
#[test]
fn registered_adapter_participates_in_gradients_and_record_roundtrip() {
    use burn::{
        backend::Autodiff,
        optim::GradientsParams,
        record::{BinBytesRecorder, FullPrecisionSettings, Recorder},
    };

    /// Autodiff wrapper for comparing gradients of registered model parameters.
    type AdBackend = Autodiff<TestBackend>;
    let device = Default::default();
    AdBackend::seed(&device, 46);
    let experiment = AdaptedQwen::<AdBackend>::init(&device);
    let output = experiment
        .forward(input(&device))
        .expect("insert registered adapter");
    let gradients = GradientsParams::from_grads(
        output.logits.clone().square().mean().backward(),
        &experiment,
    );
    for (name, id) in [
        ("adapter", experiment.adapter.weight.id),
        (
            "embedding",
            experiment.backbone.model.embed_tokens.weight.id,
        ),
    ] {
        let gradient = values(
            gradients
                .get::<TestBackend, 2>(id)
                .unwrap_or_else(|| panic!("{name} absent from Module gradients")),
        );
        assert!(gradient.iter().all(|value| value.is_finite()));
        assert!(gradient.iter().any(|value| *value != 0.0));
    }

    // Serialization crosses the tensor-data boundary; records should not carry
    // a live autodiff graph into newly initialized parameters.
    let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
    let bytes = recorder
        .record(experiment.clone().into_record(), ())
        .expect("serialize complete experiment");
    let restored = AdaptedQwen::<AdBackend>::init(&device).load_record(
        recorder
            .load(bytes, &device)
            .expect("deserialize complete experiment"),
    );
    assert_eq!(
        values(output.logits.inner()),
        values(
            restored
                .forward(input(&device))
                .expect("restored experiment")
                .logits
                .inner()
        )
    );
    assert_eq!(
        experiment.num_params(),
        experiment.backbone.num_params() + 64
    );
}
