//! Nemotron-H activation catalogs, hooked execution, and staged execution.

use burn::{
    backend::Flex,
    module::Param,
    tensor::{Bool, Tensor, Tolerance},
};

#[cfg(feature = "autodiff")]
use crate::models::shared::{
    expert_conformance::assert_expert_gradients_conform,
    recurrence_conformance::assert_recurrence_gradients_conform,
};
use crate::{
    architecture::TokenMask,
    attention::AttentionPrecisionMode,
    experiment::AttentionPolicy,
    mamba2::Mamba2Mode,
    models::{
        nemotron_h::{NemotronHBlockType, NemotronHConfig, model::tests::tiny_config},
        shared::{
            expert_conformance::{assert_experts_conform, padded},
            mixer_host::HostMamba2,
            recurrence_conformance::{RecurrentLayer, assert_recurrences_conform, texts},
            test_support::{
                assert_edit_failures_propagate, assert_policies_follow_their_block,
                assert_staged_edit_failures_propagate, deterministic_parameters,
            },
        },
    },
    moe::host::{HostExpert, HostGroups, HostLinear, HostRouter, HostScoring, SparseLayer},
};

use super::*;

/// CPU Flex backend with F32 activations and I32 indices.
type TestBackend = Flex<f32, i32>;

/// A padded two-row batch over the tiny four-block schedule.
fn padded_input() -> CausalLmInput<TestBackend> {
    let device = Default::default();
    CausalLmInput {
        token_ids: Tensor::from_ints([[0, 3, 4, 5], [6, 7, 8, 9]], &device),
        token_mask: Some(TokenMask::new(Tensor::<TestBackend, 2, Bool>::from_bool(
            [[false, true, true, true], [true, true, true, true]].into(),
            &device,
        ))),
        position_ids: None,
    }
}

/// Options retaining the final hidden state and every block output.
fn hidden_options() -> ForwardOptions {
    ForwardOptions {
        hidden_states: true,
        logits: crate::LogitsSelection::All,
        ..Default::default()
    }
}

/// Every block kind advertises exactly its own points, in emission order.
#[test]
fn activation_points_follow_block_kinds() {
    let device = Default::default();
    let model = NemotronHForCausalLm::<TestBackend>::init(tiny_config(false), &device).unwrap();
    let names = model
        .activation_points()
        .into_iter()
        .map(|point| point.name)
        .collect::<Vec<_>>();
    let expected = [
        "decoder.embedding",
        "decoder.layers.0.residual.pre",
        "decoder.layers.0.attention_norm.scale",
        "decoder.layers.0.attention.input",
        "decoder.layers.0.attention.recurrence.value",
        "decoder.layers.0.attention.recurrence.write",
        "decoder.layers.0.attention.recurrence.read",
        "decoder.layers.0.attention.recurrence.time_step",
        "decoder.layers.0.attention.recurrence.decay",
        "decoder.layers.0.attention.recurrence.head_output",
        "decoder.layers.0.attention.recurrence.output_gate",
        "decoder.layers.0.attention.output",
        "decoder.layers.0.residual.post",
        "decoder.layers.1.residual.pre",
        "decoder.layers.1.attention_norm.scale",
        "decoder.layers.1.attention.input",
        "decoder.layers.1.attention.query_input",
        "decoder.layers.1.attention.key_input",
        "decoder.layers.1.attention.value_input",
        "decoder.layers.1.attention.query",
        "decoder.layers.1.attention.key",
        "decoder.layers.1.attention.value",
        "decoder.layers.1.attention.scores",
        "decoder.layers.1.attention.pattern",
        "decoder.layers.1.attention.head_context",
        "decoder.layers.1.attention.head_output",
        "decoder.layers.1.attention.output",
        "decoder.layers.1.residual.post",
        "decoder.layers.2.residual.pre",
        "decoder.layers.2.mlp_norm.scale",
        "decoder.layers.2.mlp.input",
        "decoder.layers.2.mlp.pre_activation",
        "decoder.layers.2.mlp.activation",
        "decoder.layers.2.mlp.neurons",
        "decoder.layers.2.mlp.output",
        "decoder.layers.2.residual.post",
        "decoder.layers.3.residual.pre",
        "decoder.layers.3.mlp_norm.scale",
        "decoder.layers.3.mlp.input",
        "decoder.layers.3.mlp.router_logits",
        "decoder.layers.3.mlp.expert_ids",
        "decoder.layers.3.mlp.router_weights",
        "decoder.layers.3.mlp.expert_neurons",
        "decoder.layers.3.mlp.expert_outputs",
        "decoder.layers.3.mlp.routed_output",
        "decoder.layers.3.mlp.shared_output",
        "decoder.layers.3.mlp.output",
        "decoder.layers.3.residual.post",
        "decoder.final_norm_scale",
        "decoder.final_norm",
    ];
    assert_eq!(names, expected);
    assert_eq!(
        HookedModel::<TestBackend>::activation_points(&model).unwrap(),
        model.activation_points()
    );
}

/// A block and its one branch can be replaced; the branch is named after its kind.
#[test]
fn components_follow_block_kinds() {
    let device = Default::default();
    let model = NemotronHForCausalLm::<TestBackend>::init(tiny_config(false), &device).unwrap();
    let [mamba, attention, dense, sparse] = [0, 1, 2, 3].map(Layer::decoder);
    let expected = [
        [mamba.block(), mamba.attention()],
        [attention.block(), attention.attention()],
        [dense.block(), dense.mlp()],
        [sparse.block(), sparse.mlp()],
    ];
    assert_eq!(
        HookedModel::components(&model).unwrap(),
        expected.as_flattened()
    );
    assert_eq!(model.model.components(), expected.as_flattened());
}

/// A failing edit at any point of the catalog aborts complete and staged passes at that point.
#[test]
fn a_failing_edit_aborts_the_pass_at_its_point() {
    let model = sparse_model::<TestBackend>(Some(5));
    let points = model.activation_points();
    assert_edit_failures_propagate(&points, |hooks| {
        model.forward_with_hooks(padded_input(), &ForwardOptions::default(), hooks)
    });
    assert_staged_edit_failures_propagate(&model, &padded_input(), &points);
}

/// Describes the sparse layer of [`tiny_config`] to the host oracle.
fn sparse_layer<B: Backend>(model: &NemotronHForCausalLm<B>) -> SparseLayer {
    let moe = model.model.layers[3].moe.as_ref().unwrap();
    let router = HostRouter {
        scoring: HostScoring::Sigmoid,
        // The better of two pairs of experts.
        groups: Some(HostGroups {
            groups: 2,
            kept: 1,
            best: 2,
        }),
        scale: moe.routed_scale,
        ..HostRouter::softmax(2, moe.renormalize_selected)
    };
    let projections = [&moe.fc1_latent_proj, &moe.fc2_latent_proj];
    let latent = projections.map(|projection| projection.as_ref().map(HostLinear::read));
    SparseLayer {
        layer: Layer::decoder(3),
        router: router.with_bias(moe.correction_bias.val()),
        experts: moe.routed.iter().map(HostExpert::dense).collect(),
        latent: match latent {
            [Some(narrow), Some(widen)] => Some([narrow, widen]),
            _ => None,
        },
        shared: true,
    }
}

/// Builds the tiny model with fixed weights and a correction bias that matters.
fn sparse_model<B: Backend>(latent: Option<usize>) -> NemotronHForCausalLm<B> {
    let config = NemotronHConfig {
        moe_latent_size: latent,
        ..tiny_config(false)
    };
    let model = NemotronHForCausalLm::<B>::init(config, &Default::default()).unwrap();
    let mut model = deterministic_parameters(model, 61);
    let moe = model.model.layers[3].moe.as_mut().unwrap();
    let bias = Tensor::from_floats([0.1, -0.2, 0.05, 0.02], &Default::default());
    moe.correction_bias = Param::from_tensor(bias).set_require_grad(false);
    model
}

/// Every expert point follows its equation, in the residual and in a narrower latent space.
#[test]
fn expert_points_conform() {
    let rows = padded(&[3, 17, 8, 25], &[5, 30, 9]);
    for latent in [None, Some(5)] {
        let model = sparse_model(latent);
        let layer = sparse_layer(&model);
        assert_eq!(layer.latent.is_some(), latent.is_some());
        assert_experts_conform(&model, &[layer], &rows, 1e-5);
    }
}

/// Gradients at the neurons and outputs of experts are the effect of edits.
#[cfg(feature = "autodiff")]
#[test]
fn expert_gradients_conform() {
    let model = sparse_model::<burn::backend::Autodiff<TestBackend>>(Some(5));
    let rows = padded(&[3, 17, 8, 25], &[5, 30, 9]);
    assert_expert_gradients_conform(&model, Layer::decoder(3), &rows);
}

/// Initializes Mamba-2, attention, and Mamba-2 blocks with weights that depend on `seed`.
fn recurrent_model<B: Backend>(seed: u64) -> NemotronHForCausalLm<B> {
    let config = NemotronHConfig {
        layers_block_type: vec![
            NemotronHBlockType::LinearAttention,
            NemotronHBlockType::FullAttention,
            NemotronHBlockType::LinearAttention,
        ],
        num_hidden_layers: Some(3),
        ..tiny_config(false)
    };
    let model = NemotronHForCausalLm::init(config, &Default::default()).unwrap();
    deterministic_parameters(model, seed)
}

/// Describes the recurrent blocks of a stateless pass to the host oracle.
fn recurrent_layers<B: Backend>(model: &NemotronHForCausalLm<B>) -> Vec<RecurrentLayer> {
    let blocks = model.model.layers.iter().enumerate();
    let mixers = blocks.filter_map(|(index, block)| Some((index, block.mamba.as_ref()?)));
    let layer = |(index, mamba)| RecurrentLayer {
        layer: Layer::decoder(index),
        mixer: Box::new(HostMamba2::read(mamba, Mamba2Mode::ChunkedPrefill)),
    };
    mixers.map(layer).collect()
}

/// Every point of the recurrence follows its equation, in padded batches and in staged runs.
#[test]
fn recurrence_points_conform() {
    let model = recurrent_model(21);
    let layers = recurrent_layers(&model);
    assert_eq!(layers.len(), 2);
    assert_recurrences_conform(&model, &layers, &texts(9, 6, 32), 1e-5);
}

/// Gradients at every point of the recurrence are the slopes of its equations.
#[cfg(feature = "autodiff")]
#[test]
fn recurrence_gradients_conform() {
    let model = recurrent_model(22);
    for layer in recurrent_layers(&model) {
        assert_recurrence_gradients_conform(&model, &layer, &texts(6, 7, 32), 4, 1e-4);
    }
}

/// Empty hooks leave every output bit-identical to the plain forward pass.
#[test]
fn empty_hooks_match_forward_bit_for_bit() {
    let device = Default::default();
    let model = NemotronHForCausalLm::<TestBackend>::init(tiny_config(false), &device).unwrap();
    let plain = model.forward(padded_input(), &hidden_options()).unwrap();
    let hooked = model
        .forward_with_hooks(padded_input(), &hidden_options(), &mut Hooks::new())
        .unwrap();
    assert_eq!(plain.logits.into_data(), hooked.logits.into_data());
    for (plain, hooked) in plain.hidden_states.iter().zip(&hooked.hidden_states) {
        assert_eq!(plain.to_data(), hooked.to_data());
    }
}

/// Every advertised point is visited, captures match the returned states, and edits propagate.
#[test]
fn captures_cover_every_point_and_edits_propagate() {
    let device = Default::default();
    let model = NemotronHForCausalLm::<TestBackend>::init(tiny_config(false), &device).unwrap();
    let mut hooks = Hooks::new();
    let handles = model
        .activation_points()
        .into_iter()
        .map(|point| hooks.capture_dynamic(point))
        .collect::<Vec<_>>();
    let output = model
        .forward_with_hooks(padded_input(), &hidden_options(), &mut hooks)
        .unwrap();
    for handle in &handles {
        assert!(hooks.get_dynamic(handle).is_ok(), "{}", handle.point().name);
    }
    // The block-two residual capture equals the returned block-two hidden state.
    let mut hooks = Hooks::new();
    let residual = hooks.capture(Layer::decoder(2).residual_post());
    model
        .forward_with_hooks(padded_input(), &hidden_options(), &mut hooks)
        .unwrap();
    assert_eq!(
        hooks.get(&residual).unwrap().into_data(),
        output.hidden_states[3].clone().into_data()
    );

    // Zeroing the attention block's output leaves its input, and changes every later activation.
    let plain = model.forward(padded_input(), &hidden_options()).unwrap();
    let mut hooks = Hooks::new();
    hooks.edit(
        Layer::decoder(1).mixer_output(),
        |tensor: Tensor<TestBackend, 3>| tensor.zeros_like(),
    );
    let ablated = model
        .forward_with_hooks(padded_input(), &hidden_options(), &mut hooks)
        .unwrap();
    assert_eq!(
        ablated.hidden_states[2].clone().into_data(),
        plain.hidden_states[1].clone().into_data()
    );
    let last = |logits: Tensor<TestBackend, 3>| logits.narrow(1, 3, 1).into_data();
    assert_ne!(last(ablated.logits), last(plain.logits));

    // A point that does not exist on this schedule is rejected before execution.
    let mut hooks = Hooks::new();
    let _ = hooks.capture(Layer::decoder(0).mlp_input());
    assert!(
        model
            .forward_with_hooks(padded_input(), &hidden_options(), &mut hooks)
            .is_err()
    );
}

/// Embedding, two block ranges, and final normalization reproduce the forward pass.
#[test]
fn staged_execution_matches_forward() {
    let device = Default::default();
    let model = NemotronHForCausalLm::<TestBackend>::init(tiny_config(false), &device).unwrap();
    let expected = model
        .forward(padded_input(), &hidden_options())
        .unwrap()
        .final_hidden_state
        .unwrap();
    let state = model.model.embed(&padded_input()).unwrap();
    let state = model.model.run_layers(state, 0..2).unwrap();
    assert_eq!(state.next_layer, 2);
    assert!(model.model.run_layers(state.clone(), 0..2).is_err());
    let state = model.model.run_layers(state, 2..4).unwrap();
    let state = model.model.normalize(state).unwrap();
    assert!(model.model.normalize(state.clone()).is_err());
    state
        .hidden
        .into_data()
        .assert_approx_eq::<f32>(&expected.clone().into_data(), Tolerance::absolute(1e-6));

    // The generic trait surface runs the same stack.
    let generic = StagedModel::run_stack(&model, padded_input()).unwrap();
    generic
        .hidden
        .into_data()
        .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::absolute(1e-6));
}

/// Attention honors staged policies; recurrent blocks reject them; overrides must exist.
#[test]
fn staged_policies_apply_only_where_they_are_defined() {
    let device = Default::default();
    let model = NemotronHForCausalLm::<TestBackend>::init(tiny_config(false), &device).unwrap();
    let state = model.model.embed(&padded_input()).unwrap();
    let causal = model.model.run_layers(state.clone(), 0..4).unwrap();

    let mut bidirectional = state.clone();
    bidirectional.context = bidirectional
        .context
        .with_layer_attention(Layer::decoder(1), AttentionPolicy::bidirectional());
    let bidirectional = model.model.run_layers(bidirectional, 0..4).unwrap();
    assert_ne!(
        bidirectional.hidden.into_data(),
        causal.hidden.clone().into_data()
    );

    let mut recurrent = state.clone();
    recurrent.context = recurrent
        .context
        .with_layer_attention(Layer::decoder(0), AttentionPolicy::bidirectional());
    assert!(matches!(
        model.model.run_layers(recurrent, 0..4),
        Err(Error::BackendCapability(_))
    ));

    let mut missing = state;
    missing.context = missing
        .context
        .with_layer_attention(Layer::decoder(7), AttentionPolicy::causal());
    assert!(model.model.run_layers(missing, 0..4).is_err());
}

/// A staged run that starts behind some blocks still gives each block its own policy.
#[test]
fn staged_policies_follow_their_block() {
    let config = NemotronHConfig {
        num_hidden_layers: Some(3),
        layers_block_type: vec![NemotronHBlockType::FullAttention; 3],
        ..tiny_config(false)
    };
    let model = NemotronHForCausalLm::<TestBackend>::init(config, &Default::default()).unwrap();
    assert_policies_follow_their_block(&model, &padded_input());
}

/// Staged hooks accept only the points of the executed range.
#[test]
fn staged_hooks_are_scoped_to_their_range() {
    let device = Default::default();
    let model = NemotronHForCausalLm::<TestBackend>::init(tiny_config(false), &device).unwrap();
    let state = model.model.embed(&padded_input()).unwrap();
    let mut hooks = Hooks::new();
    let inside = hooks.capture(Layer::decoder(1).residual_post());
    let state = model
        .model
        .run_layers_with_hooks(state, 0..2, &mut hooks)
        .unwrap();
    assert_eq!(
        hooks.get(&inside).unwrap().into_data(),
        state.hidden.clone().into_data()
    );
    let mut outside = Hooks::new();
    let _ = outside.capture(Layer::decoder(0).residual_post());
    assert!(
        model
            .model
            .run_layers_with_hooks(state, 2..4, &mut outside)
            .is_err()
    );
}

/// Hooked edits stay differentiable: gradients reach the embedding through an edit.
#[cfg(feature = "autodiff")]
#[test]
fn hooked_edits_are_differentiable() {
    use burn::{backend::Autodiff, tensor::TensorData};

    /// Autodiff wrapper for gradient checks.
    type AdBackend = Autodiff<TestBackend>;
    let device = Default::default();
    let model = NemotronHForCausalLm::<AdBackend>::init(tiny_config(false), &device).unwrap();
    let mut hooks = Hooks::new();
    hooks.edit(
        Layer::decoder(2).mlp_output(),
        |tensor: Tensor<AdBackend, 3>| tensor * 0.5,
    );
    let output = model
        .forward_with_hooks(
            CausalLmInput {
                token_ids: Tensor::from_data(TensorData::new(vec![1_i64, 2, 3], [1, 3]), &device),
                token_mask: None,
                position_ids: None,
            },
            &ForwardOptions::default(),
            &mut hooks,
        )
        .unwrap();
    let gradients = output.logits.sum().backward();
    assert!(model.model.embed_tokens.weight.grad(&gradients).is_some());
}

/// Scores and patterns can be read whatever kernel is configured, and are the same.
///
/// Every valid query row is a probability distribution, and the padded query of row zero
/// attends to nothing.
#[test]
fn patterns_need_no_particular_kernel() {
    let device = Default::default();
    let mut model = NemotronHForCausalLm::<TestBackend>::init(tiny_config(false), &device).unwrap();
    let catalog = model.activation_points();
    let read = |model: &NemotronHForCausalLm<TestBackend>| {
        let mut hooks = Hooks::new();
        let pattern = hooks.capture(Layer::decoder(1).self_attention().pattern());
        model
            .forward_with_hooks(padded_input(), &hidden_options(), &mut hooks)
            .unwrap();
        hooks.get(&pattern).unwrap()
    };
    let fused = read(&model);
    model.model.layers[1]
        .attention
        .as_mut()
        .unwrap()
        .precision_mode = AttentionPrecisionMode::EagerFp32Softmax;
    assert_eq!(model.activation_points(), catalog);
    let eager = read(&model);
    eager
        .clone()
        .into_data()
        .assert_approx_eq::<f32>(&fused.into_data(), Tolerance::absolute(1e-6));
    let rows = eager.sum_dim(3).into_data().to_vec::<f32>().unwrap();
    // `[batch, head, query]` row sums; batch zero's query zero is padding.
    for (index, sum) in rows.iter().enumerate() {
        let padded = index / 8 == 0 && index % 4 == 0;
        let expected = if padded { 0.0 } else { 1.0 };
        assert!((sum - expected).abs() < 1e-5, "row {index}: {rows:?}");
    }
}

/// A block whose optional mixers disagree with its type lists only its residuals, and fails.
#[test]
fn broken_blocks_list_no_mixer_points() {
    let device = Default::default();
    let mut model = NemotronHForCausalLm::<TestBackend>::init(tiny_config(false), &device).unwrap();
    model.model.layers[1].block_type = NemotronHBlockType::Mlp;
    let points = model.activation_points().into_iter();
    let points = points.filter(|point| point.name.starts_with("decoder.layers.1."));
    let names = points.map(|point| point.name).collect::<Vec<_>>();
    assert_eq!(
        names,
        [
            "decoder.layers.1.residual.pre",
            "decoder.layers.1.residual.post",
        ]
    );
    let error = model
        .forward_with_hooks(padded_input(), &hidden_options(), &mut Hooks::new())
        .unwrap_err();
    assert!(
        matches!(&error, Error::Checkpoint(reason)
            if reason == "Nemotron-H block contains an invalid mixer topology"),
        "{error}"
    );
}

/// The attentions of a hybrid are the patterns of its attention blocks, in order.
///
/// A hooked pass refuses the option, whose captures would collide with the caller's, and a
/// model without an attention block says that it has none.
#[test]
fn attention_probabilities_are_those_of_the_attention_blocks() {
    let device = Default::default();
    let options = hidden_options();
    let asking = ForwardOptions {
        attentions: true,
        ..options.clone()
    };
    let config = |blocks: Vec<NemotronHBlockType>| NemotronHConfig {
        num_hidden_layers: Some(blocks.len()),
        layers_block_type: blocks,
        ..tiny_config(false)
    };
    let schedule = tiny_config(false).layers_block_type;
    let hybrid = config([schedule.clone(), schedule].concat());
    let model = NemotronHForCausalLm::<TestBackend>::init(hybrid, &device).unwrap();
    let plain = model.forward(padded_input(), &options).unwrap().logits;
    let output = model.forward(padded_input(), &asking).unwrap();
    output
        .logits
        .into_data()
        .assert_approx_eq::<f32>(&plain.into_data(), Tolerance::absolute(1e-5));
    let mut hooks = Hooks::new();
    let patterns = [1, 5].map(|index| Layer::decoder(index).self_attention().pattern());
    let patterns = patterns.map(|pattern| hooks.capture(pattern));
    model
        .forward_with_hooks(padded_input(), &options, &mut hooks)
        .unwrap();
    assert_eq!(output.attentions.len(), 2);
    for (attention, pattern) in output.attentions.into_iter().zip(&patterns) {
        assert_eq!(attention.dims(), [2, 2, 4, 4]);
        let pattern = hooks.get(pattern).unwrap();
        assert_eq!(attention.into_data(), pattern.into_data());
    }

    let refused = |model: &NemotronHForCausalLm<TestBackend>, hooked: bool| {
        let result = if hooked {
            model.forward_with_hooks(padded_input(), &asking, &mut Hooks::new())
        } else {
            model.forward(padded_input(), &asking)
        };
        let Err(Error::BackendCapability(reason)) = result else {
            panic!("expected a capability error");
        };
        reason
    };
    assert!(refused(&model, true).contains("attention.pattern"));
    let without = config(vec![
        NemotronHBlockType::LinearAttention,
        NemotronHBlockType::Mlp,
    ]);
    let without = NemotronHForCausalLm::<TestBackend>::init(without, &device).unwrap();
    assert!(refused(&without, false).contains("no attention layer"));
}

/// The traits run the inherent methods.
#[test]
fn hooked_and_staged_traits_delegate() {
    let device = Default::default();
    let model = NemotronHForCausalLm::<TestBackend>::init(tiny_config(false), &device).unwrap();
    let direct = model
        .forward_with_hooks(padded_input(), &hidden_options(), &mut Hooks::new())
        .unwrap();
    let generic = HookedModel::forward_with_hooks(
        &model,
        padded_input(),
        &hidden_options(),
        &mut Hooks::new(),
    )
    .unwrap();
    assert_eq!(direct.logits.into_data(), generic.logits.into_data());
    assert_eq!(StagedModel::<TestBackend>::stack(&model), Stack::Decoder);
    assert_eq!(StagedModel::<TestBackend>::num_layers(&model), 4);
}

/// Staged states with a foreign dtype, cross-attention, or an oversized context are rejected.
///
/// Normalization also refuses a cursor past the stack and an already
/// normalized state, and embedding refuses out-of-vocabulary token IDs, each
/// with its exact diagnostic.
#[test]
fn staged_state_validation_rejects_dtype_cross_attention_and_context() {
    let device = Default::default();
    let model = NemotronHForCausalLm::<TestBackend>::init(tiny_config(false), &device).unwrap();
    let state = model.model.embed(&padded_input()).unwrap();

    let mut half = state.clone();
    half.hidden = half.hidden.cast(burn::tensor::DType::F16);
    let error = model.model.run_layers(half, 0..1).unwrap_err();
    assert!(
        matches!(&error, Error::BackendCapability(reason)
            if reason == "Nemotron-H staged states must use the model dtype F32, found F16"),
        "{error}"
    );

    let mut cross = state.clone();
    cross.context = cross
        .context
        .with_cross_attention(AttentionPolicy::causal());
    let error = model.model.normalize(cross).unwrap_err();
    assert!(
        matches!(&error, Error::Configuration { field, reason }
            if field == "nemotron_h.execution.encoder"
            && reason == "Nemotron-H decoder blocks do not define cross-attention"),
        "{error}"
    );

    let mut long = state.clone();
    long.context.evaluated_context = 33;
    let error = model.model.run_layers(long, 0..1).unwrap_err();
    assert!(
        matches!(&error, Error::Configuration { field, reason }
            if field == "nemotron_h.execution.positions"
            && reason == "positions must lie below max_position_embeddings 32"),
        "{error}"
    );

    // A cursor past the four-block stack and a second normalization are both
    // refused before the final norm runs.
    let mut beyond = state.clone();
    beyond.next_layer = 5;
    let normalized = model
        .model
        .normalize(model.model.run_layers(state, 0..4).unwrap())
        .unwrap();
    for staged in [beyond, normalized] {
        let error = model.model.normalize(staged).unwrap_err();
        assert!(
            matches!(&error, Error::Configuration { field, reason }
                if field == "nemotron_h.execution.normalize"
                && reason == "expected an unnormalized state at a valid block boundary"),
            "{error}"
        );
    }

    let error = model
        .model
        .embed(&CausalLmInput {
            token_ids: Tensor::from_ints([[1, 32]], &device),
            token_mask: None,
            position_ids: None,
        })
        .unwrap_err();
    assert!(
        matches!(&error, Error::Shape { tensor, expected, actual }
            if tensor == "nemotron_h.input_ids"
            && expected == "token values in 0..32"
            && actual == "observed range 1..=32"),
        "{error}"
    );
}

/// Attention bias must use the activation dtype; Mamba-2 refuses a score bias.
#[test]
fn staged_attention_bias_requires_the_activation_dtype() {
    let device = Default::default();
    let model = NemotronHForCausalLm::<TestBackend>::init(tiny_config(false), &device).unwrap();
    let state = model.model.embed(&padded_input()).unwrap();

    let mut half_bias = state.clone();
    half_bias.context = half_bias.context.with_layer_attention(
        Layer::decoder(1),
        AttentionPolicy::causal().with_bias(Tensor::zeros(
            [1, 1, 4, 4],
            (&device, burn::tensor::DType::F16),
        )),
    );
    let error = model.model.run_layers(half_bias, 0..4).unwrap_err();
    assert!(
        matches!(&error, Error::BackendCapability(reason)
            if reason == "Nemotron-H attention bias must use the activation dtype"),
        "{error}"
    );

    let mut recurrent_bias = state.clone();
    recurrent_bias.context = recurrent_bias.context.with_layer_attention(
        Layer::decoder(0),
        AttentionPolicy::causal().with_bias(Tensor::zeros([1, 1, 4, 4], &device)),
    );
    let error = model.model.run_layers(recurrent_bias, 0..4).unwrap_err();
    assert!(
        matches!(&error, Error::BackendCapability(reason)
            if reason == "Nemotron-H Mamba-2 block 0 is a causal recurrence and supports \
                          no custom attention connectivity or score bias"),
        "{error}"
    );

    // A zero bias in the activation dtype leaves the causal result unchanged.
    let mut zero_bias = state.clone();
    zero_bias.context = zero_bias.context.with_layer_attention(
        Layer::decoder(1),
        AttentionPolicy::causal().with_bias(Tensor::zeros([1, 1, 4, 4], &device)),
    );
    let biased = model.model.run_layers(zero_bias, 0..4).unwrap();
    let causal = model.model.run_layers(state, 0..4).unwrap();
    biased
        .hidden
        .into_data()
        .assert_approx_eq::<f32>(&causal.hidden.into_data(), Tolerance::absolute(1e-6));
}
