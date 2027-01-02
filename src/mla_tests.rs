//! Multi-head latent attention tests for scalar parity, rotary positions, cache shapes, and gradients.

use burn::{
    backend::Flex,
    module::Param,
    tensor::{
        Bool, DType, Int, Tensor, TensorData, Tolerance,
        activation::softmax,
        backend::{Backend, BackendTypes},
    },
};

use super::*;
use crate::intervention::{Hooks, Layer};
use crate::position::{RopeScaling, YarnConfig};
use crate::projection::test_support::{adapter, pack_rows};

/// Deterministic F32 CPU backend for latent-attention projections and scalar references.
type TestBackend = Flex<f32, i32>;

/// What one kernel call returned, with the probabilities that it emitted.
#[derive(Debug)]
struct Mixed {
    /// Output of the layer, `[batch, query, hidden]`.
    hidden_state: Tensor<TestBackend, 3>,
    /// Attention probabilities, `[batch, head, query, key]`.
    probabilities: Tensor<TestBackend, 4>,
}

/// Runs `kernel` in a scope of its own and captures its pattern.
fn mixed(
    mla: &MultiLatentAttention<TestBackend>,
    kernel: impl FnOnce(AttentionPoints, &mut Hooks<'_, TestBackend>) -> Result<Tensor<TestBackend, 3>>,
) -> Result<Mixed> {
    let points = Layer::decoder(0).self_attention();
    let mut hooks = Hooks::new();
    let pattern = hooks.capture(points.pattern());
    let hidden_state = hooks.run(mla.attention_points(points), |hooks| kernel(points, hooks))?;
    Ok(Mixed {
        hidden_state,
        probabilities: hooks.get(&pattern)?,
    })
}

/// Evaluates the reference equations on one complete plane, over any compressed history.
///
/// This is the oracle of the bounded and of the absorbed kernel.
fn reference(
    mla: &MultiLatentAttention<TestBackend>,
    projection: &MlaProjection<TestBackend>,
    latents: Tensor<TestBackend, 3>,
    rotary: Tensor<TestBackend, 4>,
    mask: Option<Tensor<TestBackend, 4, Bool>>,
) -> Result<Mixed> {
    let projection = MlaProjection {
        normalized_latent: latents,
        rotated_key: rotary,
        ..projection.clone()
    };
    mixed(mla, |points, hooks| {
        mla.attend_with_hooks(projection, mask, None, false, points, hooks)
    })
}

/// Runs the bounded kernel over a compressed history without hooks.
fn bounded<B: Backend>(
    mla: &MultiLatentAttention<B>,
    projection: &MlaProjection<B>,
    latents: Tensor<B, 3>,
    rotary: Tensor<B, 4>,
    visibility: &PositionalVisibility<B>,
    policy: AttentionExecutionPolicy,
) -> Result<Tensor<B, 3>> {
    mla.mix_unabsorbed(
        projection,
        MlaHistory::Latents { latents, rotary },
        visibility,
        policy,
        Layer::decoder(0).self_attention(),
        &mut Hooks::new(),
    )
}

/// Runs the absorbed kernel over a compressed history.
fn absorbed(
    mla: &MultiLatentAttention<TestBackend>,
    projection: &MlaProjection<TestBackend>,
    latents: Tensor<TestBackend, 3>,
    rotary: Tensor<TestBackend, 4>,
    mask: Option<Tensor<TestBackend, 4, Bool>>,
) -> Result<Mixed> {
    mixed(mla, |points, hooks| {
        mla.mix_absorbed(projection, latents, rotary, mask, points, hooks)
    })
}

/// Creates deterministic non-zero MLA parameters for path-equivalence tests.
fn deterministic_mla(
    q_lora_rank: Option<usize>,
) -> (
    MultiLatentAttention<TestBackend>,
    <TestBackend as BackendTypes>::Device,
) {
    let device = Default::default();
    let mut config = MultiLatentAttentionConfig::new(8, 2, 3, 2, 4, 5, q_lora_rank);
    config.rms_norm_epsilon = 1e-6;
    let mut mla = config.init::<TestBackend>(&device).unwrap();
    let mut counter = 0usize;
    let mut fill = |linear: &mut Projection<TestBackend>| {
        let [input, output] = linear.weight.val().dims();
        let values = (0..input * output)
            .map(|index| ((index + counter * 3) % 19) as f32 * 0.01 - 0.09)
            .collect::<Vec<_>>();
        counter += 1;
        linear.weight = Param::from_tensor(Tensor::from_data(
            TensorData::new(values, [input, output]),
            &device,
        ));
        if let Some(bias) = &mut linear.bias {
            *bias = Param::from_tensor(Tensor::zeros([output], &device));
        }
    };
    if let Some(linear) = &mut mla.q_proj {
        fill(linear);
    }
    if let Some(linear) = &mut mla.q_a_proj {
        fill(linear);
    }
    if let Some(linear) = &mut mla.q_b_proj {
        fill(linear);
    }
    fill(&mut mla.kv_a_proj_with_mqa);
    fill(&mut mla.kv_b_proj);
    fill(&mut mla.o_proj);
    (mla, device)
}

/// Direct and low-rank query topologies allocate mutually exclusive fields.
#[test]
fn query_topology_matches_optional_lora_rank() {
    let (direct, _) = deterministic_mla(None);
    assert!(direct.q_proj.is_some());
    assert!(direct.q_a_proj.is_none());
    let (low_rank, _) = deterministic_mla(Some(4));
    assert!(low_rank.q_proj.is_none());
    assert!(low_rank.q_a_proj.is_some());
    assert!(low_rank.q_a_layernorm.is_some());
    assert!(low_rank.q_b_proj.is_some());
}

/// DeepSeek reorders projection-interleaved real/imaginary channels before RoPE.
#[test]
fn interleaved_rotary_channels_are_permuted_to_split_halves() {
    let device = Default::default();
    let input = Tensor::<TestBackend, 4>::from_floats(
        [[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]]],
        &device,
    );
    let actual = interleaved_to_split_half(input).unwrap().into_data();
    actual.assert_approx_eq::<f32>(
        &TensorData::from([[[[1.0, 3.0, 2.0, 4.0], [5.0, 7.0, 6.0, 8.0]]]]),
        Tolerance::absolute(0.0),
    );
}

/// Absorbing K/V expansion preserves reference attention numerically.
#[test]
fn absorbed_attention_matches_reference_unabsorbed_path() {
    let (mla, device) = deterministic_mla(None);
    let rope = RopeConfig::new(2, 2, 10_000.0, RopeScaling::None).unwrap();
    let projection = mla
        .project_rotary(
            Tensor::from_floats(
                [[
                    [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                    [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
                    [0.2, -0.1, 0.4, -0.3, 0.6, -0.5, 0.8, -0.7],
                ]],
                &device,
            ),
            Tensor::<TestBackend, 2, Int>::from_ints([[0, 1, 2]], &device),
            rope,
            3,
        )
        .unwrap();
    let reference = reference(
        &mla,
        &projection,
        projection.normalized_latent.clone(),
        projection.rotated_key.clone(),
        None,
    )
    .unwrap();
    let absorbed = absorbed(
        &mla,
        &projection,
        projection.normalized_latent.clone(),
        projection.rotated_key.clone(),
        None,
    )
    .unwrap();
    absorbed.hidden_state.into_data().assert_approx_eq::<f32>(
        &reference.hidden_state.into_data(),
        Tolerance::absolute(1e-5),
    );
    absorbed.probabilities.into_data().assert_approx_eq::<f32>(
        &reference.probabilities.into_data(),
        Tolerance::absolute(1e-5),
    );
}

/// Absorbed decode includes adapters of the K/V expansion, whose matrix it splits by head.
#[test]
fn absorbed_attention_includes_expansion_adapters() {
    let (mut mla, device) = deterministic_mla(None);
    let plain = mla.clone();
    let history = mla
        .project_self(Tensor::from_floats(
            [[
                [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
                [0.2, -0.1, 0.4, -0.3, 0.6, -0.5, 0.8, -0.7],
            ]],
            &device,
        ))
        .unwrap();
    // K/V expansion of rank-5 latents into 2 heads of 3 key and 4 value channels.
    mla.kv_b_proj.adapters = vec![
        adapter("style", [5, 2, 14], 0.1, 1.0),
        adapter("tone", [5, 1, 14], -0.2, 2.0),
    ];
    let run = |mla: &MultiLatentAttention<TestBackend>| {
        absorbed(
            mla,
            &history,
            history.normalized_latent.clone(),
            history.rotated_key.clone(),
            None,
        )
    };
    let expected = reference(
        &mla,
        &history,
        history.normalized_latent.clone(),
        history.rotated_key.clone(),
        None,
    )
    .unwrap();
    let actual = run(&mla).unwrap();
    let tolerance = Tolerance::<f32>::absolute(1e-5);
    actual
        .hidden_state
        .to_data()
        .assert_approx_eq(&expected.hidden_state.into_data(), tolerance);
    actual
        .probabilities
        .into_data()
        .assert_approx_eq(&expected.probabilities.into_data(), tolerance);
    // The adapters matter: without them the same call returns something else.
    let change = (actual.hidden_state - run(&plain).unwrap().hidden_state).abs();
    assert!(change.max().into_scalar() > 1e-2);

    // A scale beyond F32 would turn into infinity.
    mla.kv_b_proj.adapters[1].scale = 1e39;
    let error = run(&mla).unwrap_err().to_string();
    assert!(error.contains("adapter.tone.scale"), "{error}");
    mla.kv_b_proj.adapters[1].up = Param::from_tensor(Tensor::zeros([1, 13], &device));
    let error = run(&mla).unwrap_err();
    assert!(matches!(error, Error::Shape { tensor, .. } if tensor == "adapter.tone.up"));
}

/// Batch rows expand the shared latents with their own adapters on both paths.
#[test]
fn latent_attention_weighs_adapters_per_row() {
    let (mut mla, device) = deterministic_mla(Some(3));
    let input = Tensor::<TestBackend, 2>::from_floats(
        [
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
            [0.2, -0.1, 0.4, -0.3, 0.6, -0.5, 0.8, -0.7],
            [0.5, 0.5, -0.5, -0.5, 0.25, 0.25, -0.75, -0.75],
        ],
        &device,
    )
    .reshape([2, 2, 8]);
    let weights = [[1.0, 0.0], [-0.5, 2.0]];
    mla.kv_b_proj.adapters = vec![
        adapter("style", [5, 2, 14], 0.1, 1.0),
        adapter("tone", [5, 1, 14], -0.2, 2.0),
    ];
    mla.o_proj.adapters = vec![
        adapter("style", [8, 2, 8], 0.1, 3.0),
        adapter("tone", [8, 1, 8], 0.2, 4.0),
    ];
    let both = |mla: &MultiLatentAttention<TestBackend>, input| {
        let history = mla.project_self(input).unwrap();
        let (latent, key) = (
            history.normalized_latent.clone(),
            history.rotated_key.clone(),
        );
        [
            absorbed(mla, &history, latent.clone(), key.clone(), None),
            reference(mla, &history, latent, key, None),
        ]
        .map(|output| output.unwrap().hidden_state)
    };
    let alone: Vec<_> = (0..2)
        .map(|row| {
            let mut single = mla.clone();
            for projection in [&mut single.kv_b_proj, &mut single.o_proj] {
                for (adapter, weights) in projection.adapters.iter_mut().zip(weights) {
                    adapter.strength = weights[row];
                }
            }
            both(&single, input.clone().narrow(0, row, 1))
        })
        .collect();
    for projection in [&mut mla.kv_b_proj, &mut mla.o_proj] {
        for (adapter, weights) in projection.adapters.iter_mut().zip(weights) {
            adapter.set_row_weights(&weights).unwrap();
        }
    }
    for (path, output) in both(&mla, input).into_iter().enumerate() {
        for (row, expected) in alone.iter().enumerate() {
            output
                .clone()
                .narrow(0, row, 1)
                .into_data()
                .assert_approx_eq::<f32>(
                    &expected[path].clone().into_data(),
                    Tolerance::absolute(1e-6),
                );
        }
    }
    // The weights must describe this batch.
    let history = mla
        .project_self(Tensor::ones([3, 1, 8], &device))
        .expect("the adapted projections are not evaluated yet");
    let (latent, key) = (
        history.normalized_latent.clone(),
        history.rotated_key.clone(),
    );
    let error = absorbed(&mla, &history, latent, key, None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("adapter.style.rows"), "{error}");
}

/// YaRN tables remain compatible with DeepSeek's interleaved input channels.
#[test]
fn projection_accepts_yarn_and_preserves_cache_geometry() {
    let (mla, device) = deterministic_mla(Some(4));
    let yarn = YarnConfig::new(4.0, 8)
        .unwrap()
        .with_attention_factor(1.0)
        .unwrap();
    let rope = RopeConfig::new(2, 2, 10_000.0, yarn.into()).unwrap();
    let output = mla
        .project_rotary(
            Tensor::ones([2, 3, 8], &device),
            Tensor::<TestBackend, 2, Int>::from_ints([[0, 1, 2], [3, 4, 5]], &device),
            rope,
            6,
        )
        .unwrap();
    assert_eq!(output.normalized_latent.dims(), [2, 3, 5]);
    assert_eq!(output.rotated_key.dims(), [2, 1, 3, 2]);
}

/// Invalid ranks, rotary widths, scales, and runtime history shapes fail safely.
#[test]
fn invalid_config_and_history_shapes_return_contextual_errors() {
    let mut config = MultiLatentAttentionConfig::new(8, 2, 3, 3, 4, 5, None);
    assert!(config.validate().is_err());
    config.qk_rope_head_dim = 2;
    config.softmax_scale = f64::NAN;
    assert!(config.validate().is_err());

    let (mla, device) = deterministic_mla(None);
    let rope = RopeConfig::new(2, 2, 10_000.0, RopeScaling::None).unwrap();
    let projection = mla
        .project_rotary(
            Tensor::ones([1, 1, 8], &device),
            Tensor::<TestBackend, 2, Int>::from_ints([[0]], &device),
            rope,
            1,
        )
        .unwrap();
    assert!(
        reference(
            &mla,
            &projection,
            Tensor::zeros([1, 1, 4], &device),
            Tensor::zeros([1, 1, 1, 2], &device),
            None
        )
        .is_err()
    );
}

/// The public projection path reproduces legacy rotary tensors and attention with either query topology.
#[test]
fn public_projection_preserves_legacy_rotary_values() {
    for rank in [None, Some(4)] {
        let (mla, device) = deterministic_mla(rank);
        let hidden = Tensor::from_floats(
            [[
                [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                [0.8, -0.1, 0.6, -0.3, 0.4, -0.5, 0.2, -0.7],
            ]],
            &device,
        );
        let positions = Tensor::<TestBackend, 2, Int>::from_ints([[1, 4]], &device);
        let rope = RopeConfig::new(2, 2, 10_000.0, RopeScaling::None).unwrap();
        let legacy = mla
            .project_rotary(hidden.clone(), positions.clone(), rope, 5)
            .unwrap();
        let public = mla
            .project_self(hidden)
            .unwrap()
            .with_rotary(positions.clone(), positions, rope, 5)
            .unwrap();
        let legacy_output = reference(
            &mla,
            &legacy,
            legacy.normalized_latent.clone(),
            legacy.rotated_key.clone(),
            None,
        )
        .unwrap()
        .hidden_state;
        let public_output = mla.attend(public.clone(), None, None, false).unwrap();
        assert_eq!(public_output.into_data(), legacy_output.into_data());
        assert_eq!(
            public.query_content.into_data(),
            legacy.query_content.into_data()
        );
        assert_eq!(
            public.query_rotary.into_data(),
            legacy.query_rotary.into_data()
        );
        assert_eq!(
            public.normalized_latent.into_data(),
            legacy.normalized_latent.into_data()
        );
        assert_eq!(
            public.rotated_key.into_data(),
            legacy.rotated_key.into_data()
        );
    }
}

/// Cross-attention preserves distinct query/source lengths and rotary positions through latent captures.
#[test]
fn cross_attention_supports_unequal_lengths_and_independent_rotary_positions() {
    let (mla, device) = deterministic_mla(Some(4));
    let query = Tensor::ones([1, 2, 8], &device);
    let source = Tensor::ones([1, 3, 8], &device) * 0.3;
    let projection = mla.project(query.clone(), source.clone()).unwrap();
    let projection = projection
        .with_rotary(
            Tensor::<TestBackend, 2, Int>::from_ints([[0, 1]], &device),
            Tensor::<TestBackend, 2, Int>::from_ints([[1, 2, 3]], &device),
            RopeConfig::new(2, 2, 10_000.0, RopeScaling::None).unwrap(),
            4,
        )
        .unwrap();
    let ordinary = mla.attend(projection.clone(), None, None, false).unwrap();
    let points = Layer::decoder(0).cross_attention();
    let mut hooks = Hooks::new();
    let latent = hooks.capture(points.kv_latent());
    let key = hooks.capture(points.key());
    let pattern = hooks.capture(points.pattern());
    let output = hooks
        .run(mla.attention_points(points), |hooks| {
            mla.attend_with_hooks(projection, None, None, false, points, hooks)
        })
        .unwrap();
    assert_eq!(output.into_data(), ordinary.into_data());
    assert_eq!(hooks.get(&latent).unwrap().dims(), [1, 3, 5]);
    assert_eq!(hooks.get(&key).unwrap().dims(), [1, 2, 3, 5]);
    assert_eq!(hooks.get(&pattern).unwrap().dims(), [1, 2, 2, 3]);

    let mut hooks = Hooks::new();
    let query_latent = hooks.capture(points.query_latent());
    hooks
        .run(mla.activation_points(points), |hooks| {
            let projection = mla.project_with_hooks(query, source, points, hooks)?;
            mla.attend_with_hooks(projection, None, None, false, points, hooks)
        })
        .unwrap();
    assert_eq!(hooks.get(&query_latent).unwrap().dims(), [1, 2, 4]);
}

/// Zeroing the key/value latent removes head context, and restoring it recovers the original output.
#[test]
fn latent_ablation_changes_values_and_restoration_recovers_attention() {
    let (mla, device) = deterministic_mla(None);
    let projection = mla.project_self(Tensor::ones([1, 2, 8], &device)).unwrap();
    let expected = mla.attend(projection.clone(), None, None, false).unwrap();
    let points = Layer::encoder(0).self_attention();
    let mut hooks = Hooks::new();
    hooks.edit(points.kv_latent(), |latent| latent.zeros_like());
    let context = hooks.capture(points.head_context());
    hooks
        .run(mla.attention_points(points), |hooks| {
            mla.attend_with_hooks(projection.clone(), None, None, false, points, hooks)
        })
        .unwrap();
    assert!(
        hooks
            .get(&context)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .all(|value| value == 0.0)
    );
    hooks.replace(points.kv_latent(), projection.normalized_latent.clone());
    let restored = hooks
        .run(mla.attention_points(points), |hooks| {
            mla.attend_with_hooks(projection, None, None, false, points, hooks)
        })
        .unwrap();
    assert_eq!(restored.into_data(), expected.into_data());
}

/// Latent-attention pattern edits preserve future-key exclusion and zero fully padded query rows.
#[test]
fn mla_pattern_edits_reapply_causal_and_padding_masks() {
    let (mla, device) = deterministic_mla(None);
    let projection = mla
        .project(
            Tensor::ones([1, 2, 8], &device),
            Tensor::ones([1, 3, 8], &device),
        )
        .unwrap();
    let mask = Tensor::<TestBackend, 4, Bool>::from_bool(
        [[
            [[false, true, false], [true, true, true]],
            [[false, true, false], [true, true, true]],
        ]]
        .into(),
        &device,
    );
    let bias = Tensor::full([1, 1, 1, 3], 0.7, &device);
    let points = Layer::decoder(0).self_attention();
    let mut hooks = Hooks::new();
    hooks.edit(points.pattern().head(1), |pattern| pattern * 0.0 + 1.0);
    let pattern = hooks.capture(points.pattern());
    let context = hooks.capture(points.head_context());
    hooks
        .run(mla.attention_points(points), |hooks| {
            mla.attend_with_hooks(projection, Some(mask), Some(bias), true, points, hooks)
        })
        .unwrap();
    assert_eq!(
        hooks
            .get(&pattern)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap(),
        vec![1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0.]
    );
    assert!(
        hooks
            .get(&context)
            .unwrap()
            .narrow(2, 1, 1)
            .into_data()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .all(|value| value == 0.0)
    );
}

/// Malformed source, projected head geometry, masks, and bias return validation errors before attention.
#[test]
fn mla_rejects_bad_source_projection_and_masks_before_backend_kernels() {
    let (mla, device) = deterministic_mla(None);
    assert!(
        mla.project(
            Tensor::ones([1, 2, 8], &device),
            Tensor::ones([2, 3, 8], &device)
        )
        .is_err()
    );
    let projection = mla.project_self(Tensor::ones([1, 2, 8], &device)).unwrap();
    let mut malformed = projection.clone();
    malformed.query_rotary = Tensor::zeros([1, 1, 2, 2], &device);
    assert!(
        mla.attend(malformed, None, None, false)
            .unwrap_err()
            .to_string()
            .contains("mla.projection")
    );
    let mask = Tensor::<TestBackend, 4, Bool>::zeros([1, 1, 2, 2], &device);
    assert!(
        mla.attend(projection.clone(), Some(mask), None, false)
            .is_err()
    );
    assert!(
        mla.attend(
            projection,
            None,
            Some(Tensor::zeros([1, 2, 2, 3], &device)),
            false
        )
        .is_err()
    );
    let points = Layer::encoder(0).self_attention();
    assert!(
        !mla.projection_points(points)
            .contains(&points.query_latent().info())
    );
}

#[cfg(feature = "autodiff")]
/// A latent adapter remains differentiable together with query inputs, source states, and KV expansion.
#[test]
fn mla_latent_adapter_receives_gradients_along_with_encoder_states() {
    use burn::backend::Autodiff;
    /// Differentiable CPU backend for latent-adapter and source-state gradient checks.
    type Ad = Autodiff<TestBackend>;
    let device = Default::default();
    let mla = MultiLatentAttentionConfig::new(8, 2, 3, 2, 4, 5, Some(4))
        .init::<Ad>(&device)
        .unwrap();
    let adapter = LinearConfig::new(5, 5).init::<Ad>(&device);
    let query = Tensor::<Ad, 3>::ones([1, 2, 8], &device).require_grad();
    let source = Tensor::<Ad, 3>::ones([1, 3, 8], &device).require_grad();
    let points = Layer::decoder(0).cross_attention();
    let mut hooks = Hooks::new();
    hooks.edit(points.kv_latent(), |latent| {
        latent.clone() + adapter.forward(latent) * 0.1
    });
    let output = hooks
        .run(mla.activation_points(points), |hooks| {
            let projection =
                mla.project_with_hooks(query.clone(), source.clone(), points, hooks)?;
            mla.attend_with_hooks(projection, None, None, false, points, hooks)
        })
        .unwrap();
    let gradients = output.sum().backward();
    assert!(adapter.weight.grad(&gradients).is_some());
    assert!(query.grad(&gradients).is_some());
    assert!(source.grad(&gradients).is_some());
    assert!(mla.kv_b_proj.weight.grad(&gradients).is_some());
}

/// Every required width must be positive, and epsilon and softmax scale must be finite and positive.
#[test]
fn configuration_rejects_each_zero_extent_and_nonfinite_numerical_constant() {
    for field in [
        "hidden_size",
        "num_heads",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
        "value_head_dim",
        "kv_lora_rank",
        "q_lora_rank",
    ] {
        let mut config = MultiLatentAttentionConfig::new(8, 2, 3, 2, 4, 5, None);
        match field {
            "hidden_size" => config.hidden_size = 0,
            "num_heads" => config.num_heads = 0,
            "qk_nope_head_dim" => config.qk_nope_head_dim = 0,
            "qk_rope_head_dim" => config.qk_rope_head_dim = 0,
            "value_head_dim" => config.value_head_dim = 0,
            "kv_lora_rank" => config.kv_lora_rank = 0,
            "q_lora_rank" => config.q_lora_rank = Some(0),
            _ => unreachable!(),
        }
        assert!(
            matches!(config.validate(), Err(Error::Configuration { field: actual, .. })
            if actual == format!("mla.{field}"))
        );
    }
    for field in ["rms_norm_epsilon", "softmax_scale"] {
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut config = MultiLatentAttentionConfig::new(8, 2, 3, 2, 4, 5, None);
            if field == "rms_norm_epsilon" {
                config.rms_norm_epsilon = value;
            } else {
                config.softmax_scale = value;
            }
            assert!(
                matches!(config.validate(), Err(Error::Configuration { field: actual, .. })
                if actual == format!("mla.{field}"))
            );
        }
    }
}

/// Initialization allocates every projection with exactly the validated widths.
#[test]
fn init_allocates_every_projection_from_the_validated_widths() {
    let device = Default::default();
    for q_lora_rank in [None, Some(6)] {
        let config = MultiLatentAttentionConfig::new(8, 2, 3, 2, 4, 5, q_lora_rank);
        let widths = config.validated_widths().unwrap();
        assert_eq!(widths.qk_head_dim, config.qk_head_dim().unwrap());
        assert_eq!(widths.query_width, 2 * (3 + 2));
        assert_eq!(widths.value_width, 2 * 4);
        assert_eq!(
            widths.compressed_width,
            config.compressed_projection_width().unwrap()
        );
        assert_eq!(widths.expanded_width, config.expanded_kv_width().unwrap());
        let mla = config.init::<TestBackend>(&device).unwrap();
        let dims = |linear: &Projection<TestBackend>| linear.weight.val().dims();
        match q_lora_rank {
            None => assert_eq!(dims(mla.q_proj.as_ref().unwrap()), [8, widths.query_width]),
            Some(rank) => {
                assert_eq!(dims(mla.q_a_proj.as_ref().unwrap()), [8, rank]);
                assert_eq!(
                    dims(mla.q_b_proj.as_ref().unwrap()),
                    [rank, widths.query_width]
                );
            }
        }
        assert_eq!(dims(&mla.kv_a_proj_with_mqa), [8, widths.compressed_width]);
        assert_eq!(dims(&mla.kv_b_proj), [5, widths.expanded_width]);
        assert_eq!(dims(&mla.o_proj), [widths.value_width, 8]);
    }
}

/// Overflowing head sums and projection widths fail configuration before allocating parameter tensors.
#[test]
fn projection_extent_overflow_is_rejected_before_parameter_allocation() {
    let base = MultiLatentAttentionConfig::new(8, 2, 3, 2, 4, 5, None);
    let mut config = base.clone();
    config.qk_nope_head_dim = usize::MAX;
    assert!(
        config
            .qk_head_dim()
            .unwrap_err()
            .to_string()
            .contains("mla.qk_head_dim")
    );
    config = base.clone();
    config.kv_lora_rank = usize::MAX;
    assert!(
        config
            .compressed_projection_width()
            .unwrap_err()
            .to_string()
            .contains("mla.compressed_projection_width")
    );
    config = base.clone();
    config.value_head_dim = usize::MAX;
    assert!(
        config
            .expanded_kv_width()
            .unwrap_err()
            .to_string()
            .contains("per-head sum")
    );
    config = base;
    config.num_heads = usize::MAX;
    assert!(
        config
            .expanded_kv_width()
            .unwrap_err()
            .to_string()
            .contains("head product")
    );

    // KV expansion fits, while the wider rotary query projection cannot fit.
    let config = MultiLatentAttentionConfig::new(1, usize::MAX / 2, 1, 4, 1, 1, None);
    assert!(
        matches!(config.validate(), Err(Error::Configuration { field, .. }) if field == "mla.query_width")
    );
    let error = config.init::<TestBackend>(&Default::default()).unwrap_err();
    assert!(matches!(error, Error::Configuration { field, .. } if field == "mla.query_width"));
}

/// Projection preflight identifies invalid query/source axes and mismatched floating dtypes.
#[test]
fn projection_checks_query_source_dtype_and_all_input_axes() {
    let (mla, device) = deterministic_mla(None);
    for (query, source, expected) in [
        ([0, 2, 8], [0, 2, 8], "mla.query_input"),
        ([1, 0, 8], [1, 2, 8], "mla.query_input"),
        ([1, 2, 7], [1, 2, 8], "mla.query_input"),
        ([1, 2, 8], [2, 2, 8], "mla.key_value_input"),
        ([1, 2, 8], [1, 0, 8], "mla.key_value_input"),
        ([1, 2, 8], [1, 2, 7], "mla.key_value_input"),
    ] {
        let error = mla
            .project(
                Tensor::zeros(query, &device),
                Tensor::zeros(source, &device),
            )
            .unwrap_err();
        assert!(matches!(error, Error::Shape { tensor, .. } if tensor == expected));
    }
    let error = mla
        .project(
            Tensor::ones([1, 2, 8], &device),
            Tensor::<TestBackend, 3>::ones([1, 3, 8], &device).cast(DType::F64),
        )
        .unwrap_err();
    assert!(matches!(error, Error::Configuration { field, .. } if field == "mla.inputs"));
}

/// Missing direct or low-rank query modules fail both ordinary and rotary projection APIs.
#[test]
fn malformed_query_module_topology_fails_both_projection_entry_points() {
    for rank in [None, Some(4)] {
        let (mut mla, device) = deterministic_mla(rank);
        if rank.is_none() {
            mla.q_proj = None;
        } else {
            mla.q_b_proj = None;
        }
        let input = Tensor::ones([1, 2, 8], &device);
        let error = mla.project_self(input.clone()).unwrap_err();
        assert!(
            matches!(error, Error::Checkpoint(reason) if reason.contains("query projection topology"))
        );
        let error = mla
            .project_rotary(
                input,
                Tensor::from_ints([[0, 1]], &device),
                RopeConfig::new(2, 2, 10_000.0, RopeScaling::None).unwrap(),
                2,
            )
            .unwrap_err();
        assert!(
            matches!(error, Error::Checkpoint(reason) if reason.contains("query projection topology"))
        );
    }
}

/// Rotary projection rejects invalid hidden-state extents and incompatible position tensors.
#[test]
fn rotary_projection_rejects_input_and_position_geometry_before_rotation() {
    let (mla, device) = deterministic_mla(None);
    let rope = RopeConfig::new(2, 2, 10_000.0, RopeScaling::None).unwrap();
    for shape in [[0, 2, 8], [1, 0, 8], [1, 2, 7]] {
        let error = mla
            .project_rotary(
                Tensor::zeros(shape, &device),
                Tensor::zeros([shape[0], shape[1]], &device),
                rope,
                2,
            )
            .unwrap_err();
        assert!(matches!(error, Error::Shape { tensor, .. } if tensor == "mla.input"));
    }
    for shape in [[2, 2], [1, 1]] {
        let error = mla
            .project_rotary(
                Tensor::ones([1, 2, 8], &device),
                Tensor::zeros(shape, &device),
                rope,
                2,
            )
            .unwrap_err();
        assert!(matches!(error, Error::Shape { tensor, .. } if tensor == "mla.position_ids"));
    }
}

/// Each projected tensor and additive bias must match the attention computation's floating dtype.
#[test]
fn attention_rejects_each_mixed_projection_dtype_and_bias_dtype() {
    let (mla, device) = deterministic_mla(None);
    let projection = mla.project_self(Tensor::ones([1, 2, 8], &device)).unwrap();
    for component in ["query_rotary", "normalized_latent", "rotated_key"] {
        let mut changed = projection.clone();
        match component {
            "query_rotary" => changed.query_rotary = changed.query_rotary.cast(DType::F64),
            "normalized_latent" => {
                changed.normalized_latent = changed.normalized_latent.cast(DType::F64)
            }
            "rotated_key" => changed.rotated_key = changed.rotated_key.cast(DType::F64),
            _ => unreachable!(),
        }
        let error = mla.attend(changed, None, None, false).unwrap_err();
        assert!(matches!(error, Error::Configuration { field, .. } if field == "mla.projection"));
    }
    let error = mla
        .attend(
            projection,
            None,
            Some(Tensor::<TestBackend, 4>::zeros([1, 1, 1, 2], &device).cast(DType::F64)),
            false,
        )
        .unwrap_err();
    assert!(matches!(error, Error::Configuration { field, .. } if field == "mla.attention_bias"));
}

/// Absorbed attention validates latent history, rotary history, query geometry, and expansion weights.
#[test]
fn absorbed_decode_rejects_history_and_expansion_weight_mismatches() {
    let (mut mla, device) = deterministic_mla(None);
    let projection = mla.project_self(Tensor::ones([1, 1, 8], &device)).unwrap();
    for (latent, rotary) in [
        ([2, 3, 5], [1, 1, 3, 2]),
        ([1, 3, 4], [1, 1, 3, 2]),
        ([1, 3, 5], [1, 2, 3, 2]),
        ([1, 3, 5], [1, 1, 2, 2]),
        ([1, 3, 5], [1, 1, 3, 4]),
    ] {
        let error = absorbed(
            &mla,
            &projection,
            Tensor::zeros(latent, &device),
            Tensor::zeros(rotary, &device),
            None,
        )
        .unwrap_err();
        assert!(matches!(error, Error::Shape { tensor, .. } if tensor == "mla.absorbed_history"));
    }
    for query_shape in [[1, 1, 1, 3], [1, 2, 1, 4]] {
        let mut changed = projection.clone();
        changed.query_content = Tensor::ones(query_shape, &device);
        let error = absorbed(
            &mla,
            &changed,
            Tensor::ones([1, 3, 5], &device),
            Tensor::ones([1, 1, 3, 2], &device),
            None,
        )
        .unwrap_err();
        assert!(matches!(error, Error::Shape { tensor, .. } if tensor == "mla.absorbed_history"));
    }
    mla.kv_b_proj.weight = Param::from_tensor(Tensor::zeros([5, 13], &device));
    let error = absorbed(
        &mla,
        &projection,
        Tensor::ones([1, 3, 5], &device),
        Tensor::ones([1, 1, 3, 2], &device),
        None,
    )
    .unwrap_err();
    assert!(matches!(error, Error::Shape { tensor, .. } if tensor == "mla.kv_b_proj.weight"));
}

/// Latent expansion and rotary conversion reject incompatible channels, and masks require exact geometry.
#[test]
fn latent_and_rotary_helpers_reject_invalid_channel_widths() {
    let (mla, device) = deterministic_mla(None);
    let error = mla
        .expand_latents(Tensor::zeros([1, 2, 4], &device))
        .unwrap_err();
    assert!(matches!(error, Error::Shape { tensor, .. } if tensor == "mla.latents"));
    for width in [0, 1, 3] {
        let error =
            interleaved_to_split_half(Tensor::<TestBackend, 4>::zeros([1, 1, 2, width], &device))
                .unwrap_err();
        assert!(matches!(error, Error::Shape { tensor, .. } if tensor == "rope.interleaved_input"));
    }
    let projection = mla.project_self(Tensor::ones([1, 1, 8], &device)).unwrap();
    let error = absorbed(
        &mla,
        &projection,
        projection.normalized_latent.clone(),
        projection.rotated_key.clone(),
        Some(Tensor::zeros([1, 1, 1, 1], &device)),
    )
    .unwrap_err();
    assert!(matches!(error, Error::Shape { tensor, .. } if tensor == "mla.attention_mask"));
}

/// Latent attention matches a scalar dot-product oracle while explicit pattern edits may alter normalization.
#[test]
fn public_attention_matches_scalar_oracle_and_allows_unmasked_pattern_interventions() {
    let device = Default::default();
    let mut config = MultiLatentAttentionConfig::new(1, 1, 1, 2, 1, 2, None);
    config.softmax_scale = 1.0;
    let mut mla = config.init::<TestBackend>(&device).unwrap();
    // c_0=[1,0], c_1=[0,1] expand to content keys [1,3] and values [2,4].
    mla.kv_b_proj.weight =
        Param::from_tensor(Tensor::from_floats([[1.0, 2.0], [3.0, 4.0]], &device));
    mla.o_proj.weight = Param::from_tensor(Tensor::from_floats([[1.0]], &device));
    let projection = MlaProjection {
        query_content: Tensor::from_floats([[[[2.0]]]], &device),
        query_rotary: Tensor::from_floats([[[[1.0, -1.0]]]], &device),
        normalized_latent: Tensor::from_floats([[[1.0, 0.0], [0.0, 1.0]]], &device),
        rotated_key: Tensor::from_floats([[[[0.0, 1.0], [2.0, 0.0]]]], &device),
        head_changes: MlaHeadChanges::default(),
    };
    // Content plus rotary scores are [2*1-1, 2*3+2] = [1,8].
    let first_probability = 1.0 / (1.0 + 7.0_f64.exp());
    let expected = 2.0 * first_probability + 4.0 * (1.0 - first_probability);
    for causal in [false, true] {
        // A suffix query aligns with the last key, so both keys are causal.
        let result = mla.attend(projection.clone(), None, None, causal).unwrap();
        assert!((f64::from(result.into_scalar()) - expected).abs() < 1e-6);
    }
    for (mask, expected) in [([[[[true, false]]]], 4.0), ([[[[true, true]]]], 0.0)] {
        let result = mla
            .attend(
                projection.clone(),
                Some(Tensor::from_bool(mask.into(), &device)),
                None,
                false,
            )
            .unwrap();
        assert_eq!(result.into_scalar(), expected);
    }
    let points = Layer::encoder(0).self_attention();
    let mut hooks = Hooks::new();
    hooks.edit(points.pattern(), |pattern| pattern * 0.0 + 2.0);
    let output = hooks
        .run(mla.attention_points(points), |hooks| {
            mla.attend_with_hooks(projection, None, None, false, points, hooks)
        })
        .unwrap();
    // Explicit interventions need not preserve probability normalization.
    assert_eq!(output.into_scalar(), 2.0 * (2.0 + 4.0));
}

proptest::proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(24))]

    /// Random batched histories preserve absorbed/expanded parity, exclusion zeros, and row normalization.
    #[test]
    fn absorbed_and_expanded_attention_agree_for_batched_masked_histories(
        batch in 1usize..=2,
        queries in 1usize..=3,
        keys in 1usize..=4,
        mask_phase in 0usize..3,
        low_rank_query in proptest::bool::ANY,
    ) {
        let (mla, device) = deterministic_mla(low_rank_query.then_some(4));
        let query_values = (0..batch * queries * 8).map(|i| ((i % 13) as f32 - 6.0) * 0.13).collect::<Vec<_>>();
        let source_values = (0..batch * keys * 8).map(|i| ((i % 17) as f32 - 8.0) * 0.07).collect::<Vec<_>>();
        let projection = mla.project(
            Tensor::from_data(TensorData::new(query_values, [batch, queries, 8]), &device),
            Tensor::from_data(TensorData::new(source_values, [batch, keys, 8]), &device),
        ).unwrap();
        let exclusions = (0..batch * 2 * queries * keys).map(|i| i32::from((i + mask_phase).is_multiple_of(3))).collect::<Vec<_>>();
        let mask = Tensor::<TestBackend, 4, Int>::from_data(TensorData::new(exclusions, [batch, 2, queries, keys]), &device).bool();
        let expected = reference(&mla, &projection, projection.normalized_latent.clone(), projection.rotated_key.clone(), Some(mask.clone())).unwrap();
        let folded = absorbed(&mla, &projection, projection.normalized_latent.clone(), projection.rotated_key.clone(), Some(mask)).unwrap();
        folded.hidden_state.into_data().assert_approx_eq::<f32>(&expected.hidden_state.into_data(), Tolerance::absolute(1e-5));
        folded.probabilities.into_data().assert_approx_eq::<f32>(&expected.probabilities.to_data(), Tolerance::absolute(1e-5));
        let probabilities = expected.probabilities.into_data().to_vec::<f32>().unwrap();
        for (row, values) in probabilities.chunks_exact(keys).enumerate() {
            let valid_count = (0..keys).filter(|&key| !(row * keys + key + mask_phase).is_multiple_of(3)).count();
            let total = values.iter().sum::<f32>();
            let expected_total = if valid_count > 0 { 1.0 } else { 0.0 };
            proptest::prop_assert!((total - expected_total).abs() < 1e-6);
            for (key, &value) in values.iter().enumerate() {
                if (row * keys + key + mask_phase).is_multiple_of(3) {
                    proptest::prop_assert_eq!(value, 0.0);
                }
            }
        }
    }
}

/// Each registered projection rejects overflowing element counts without treating arithmetic checks as memory admission.
#[test]
fn configuration_rejects_impossible_elements_in_every_registered_projection() {
    let cases = [
        (
            "q_proj",
            MultiLatentAttentionConfig::new(usize::MAX, 1, 1, 2, 1, 1, None),
        ),
        (
            "q_a_proj",
            MultiLatentAttentionConfig::new(usize::MAX, 1, 1, 2, 1, 1, Some(2)),
        ),
        (
            "q_b_proj",
            MultiLatentAttentionConfig::new(1, 1, 1, 2, 1, 1, Some(usize::MAX / 2 + 1)),
        ),
        (
            "kv_a_proj_with_mqa",
            MultiLatentAttentionConfig::new(usize::MAX / 3, 1, 1, 2, 1, 4, None),
        ),
        (
            "kv_b_proj",
            MultiLatentAttentionConfig::new(1, 2, 1, 2, 1, usize::MAX / 4 + 1, None),
        ),
        (
            "o_proj",
            MultiLatentAttentionConfig::new(2, 1, 1, 2, usize::MAX / 2 + 1, 1, None),
        ),
    ];
    let device = Default::default();
    for (projection, config) in cases {
        for error in [
            config.validate().unwrap_err(),
            config.init::<TestBackend>(&device).unwrap_err(),
        ] {
            assert!(matches!(error, Error::Configuration { field, reason }
                if field == "mla.projection_shape" && reason.starts_with(projection) && reason.contains("element count overflows")));
        }
    }
    // Arithmetic validation accepts large representable matrices; it is not
    // device-memory admission control and these configurations are never allocated.
    for config in [
        MultiLatentAttentionConfig::new(1, 1, 1, 2, 1, usize::MAX / 2, None),
        MultiLatentAttentionConfig::new(1, 1, 1, 2, 1, 1, Some(usize::MAX / 3)),
    ] {
        config.validate().unwrap();
    }
}

/// Builds a deterministic multi-head MLA module with the given head count and latent rank.
fn deterministic_wide_mla(
    heads: usize,
    rank: usize,
) -> (
    MultiLatentAttention<TestBackend>,
    <TestBackend as BackendTypes>::Device,
) {
    let device = Default::default();
    let mut mla = MultiLatentAttentionConfig::new(8, heads, 3, 2, 4, rank, None)
        .init::<TestBackend>(&device)
        .unwrap();
    for (offset, linear) in [
        mla.q_proj.as_mut().unwrap(),
        &mut mla.kv_a_proj_with_mqa,
        &mut mla.kv_b_proj,
        &mut mla.o_proj,
    ]
    .into_iter()
    .enumerate()
    {
        let [input, output] = linear.weight.val().dims();
        let values = (0..input * output)
            .map(|index| ((index * 7 + offset * 5) % 17) as f32 * 0.02 - 0.16)
            .collect::<Vec<_>>();
        linear.weight = Param::from_tensor(Tensor::from_data(
            TensorData::new(values, [input, output]),
            &device,
        ));
    }
    (mla, device)
}

/// The previous absorbed algorithm: latents expanded per head and one GEMV per head.
///
/// Retained in tests as the parity and timing reference for the folded path.
fn per_head_absorbed_reference(
    mla: &MultiLatentAttention<TestBackend>,
    projection: &MlaProjection<TestBackend>,
    latents: Tensor<TestBackend, 3>,
    rotary_keys: Tensor<TestBackend, 4>,
    mask: Option<Tensor<TestBackend, 4, Bool>>,
) -> Tensor<TestBackend, 3> {
    let config = &mla.config;
    let [batch, heads, queries, _] = projection.query_content.dims();
    let keys = latents.dims()[1];
    let per_head = config.qk_nope_head_dim + config.value_head_dim;
    let per_head_weight = mla
        .kv_b_proj
        .weight
        .val()
        .reshape([config.kv_lora_rank, heads, per_head])
        .swap_dims(0, 1);
    let key_weight = per_head_weight
        .clone()
        .narrow(2, 0, config.qk_nope_head_dim)
        .swap_dims(1, 2)
        .unsqueeze_dim::<4>(0)
        .expand([batch, heads, config.qk_nope_head_dim, config.kv_lora_rank]);
    let value_weight = per_head_weight
        .narrow(2, config.qk_nope_head_dim, config.value_head_dim)
        .unsqueeze_dim::<4>(0)
        .expand([batch, heads, config.kv_lora_rank, config.value_head_dim]);
    let latent_heads =
        latents
            .unsqueeze_dim::<4>(1)
            .expand([batch, heads, keys, config.kv_lora_rank]);
    let content = projection
        .query_content
        .clone()
        .matmul(key_weight)
        .matmul(latent_heads.clone().swap_dims(2, 3));
    let rotary = projection.query_rotary.clone().matmul(
        rotary_keys
            .expand([batch, heads, keys, config.qk_rope_head_dim])
            .swap_dims(2, 3),
    );
    let scores = (content + rotary) * config.softmax_scale;
    let probabilities = eager_probabilities(scores, mask.as_ref(), None, None);
    let mixed = probabilities
        .matmul(latent_heads)
        .matmul(value_weight)
        .swap_dims(1, 2)
        .reshape([batch, queries, heads * config.value_head_dim]);
    operations::linear(mixed, &mla.o_proj).unwrap()
}

/// Folded multi-head decode matches the per-head reference and the expanded path,
/// including a fully padded history row.
#[test]
fn folded_absorbed_decode_matches_per_head_and_expanded_paths() {
    let (mla, device) = deterministic_wide_mla(4, 5);
    let hidden = Tensor::<TestBackend, 3>::from_data(
        TensorData::new(
            (0..2 * 6 * 8)
                .map(|index| ((index % 11) as f32 - 5.0) * 0.09)
                .collect::<Vec<_>>(),
            [2, 6, 8],
        ),
        &device,
    );
    let history = mla.project_self(hidden.clone()).unwrap();
    let query = mla.project(hidden.clone().narrow(1, 5, 1), hidden).unwrap();
    // Batch 1's single query sees no key: every history link is padding.
    let mut exclusions = vec![false; 2 * 4 * 6];
    for (index, excluded) in exclusions.iter_mut().enumerate() {
        *excluded = index >= 4 * 6 || index % 6 == 0;
    }
    let mask = Tensor::<TestBackend, 4, Bool>::from_data(
        TensorData::new(exclusions, [2, 4, 1, 6]),
        &device,
    );
    let absorbed = absorbed(
        &mla,
        &query,
        history.normalized_latent.clone(),
        history.rotated_key.clone(),
        Some(mask.clone()),
    )
    .unwrap();
    let expanded = reference(
        &mla,
        &query,
        history.normalized_latent.clone(),
        history.rotated_key.clone(),
        Some(mask.clone()),
    )
    .unwrap();
    let reference = per_head_absorbed_reference(
        &mla,
        &query,
        history.normalized_latent,
        history.rotated_key,
        Some(mask),
    );
    absorbed
        .hidden_state
        .clone()
        .into_data()
        .assert_approx_eq::<f32>(&reference.into_data(), Tolerance::absolute(1e-6));
    absorbed.hidden_state.into_data().assert_approx_eq::<f32>(
        &expanded.hidden_state.into_data(),
        Tolerance::absolute(1e-5),
    );
    let probabilities = absorbed
        .probabilities
        .narrow(0, 1, 1)
        .into_data()
        .to_vec::<f32>()
        .unwrap();
    assert!(probabilities.iter().all(|value| *value == 0.0));
}

/// The absorbed path computes with the numbers that a packed expansion matrix stands for.
#[test]
fn absorbed_decode_unpacks_a_packed_expansion() {
    let (mut mla, device) = deterministic_wide_mla(4, 5);
    let packed = mla.kv_b_proj.weight.clone().map(pack_rows);
    assert!(matches!(packed.val().dtype(), DType::QFloat(_)));
    let numbers = operations::unpack(packed.val(), DType::F32).unwrap();
    let hidden = Tensor::<TestBackend, 3>::ones([2, 6, 8], &device) * 0.3;
    let history = mla.project_self(hidden.clone()).unwrap();
    let query = mla.project(hidden.clone().narrow(1, 5, 1), hidden).unwrap();
    let [actual, expected] = [packed, Param::from_tensor(numbers)].map(|weight| {
        mla.kv_b_proj.weight = weight;
        let (latent, key) = (&history.normalized_latent, &history.rotated_key);
        absorbed(&mla, &query, latent.clone(), key.clone(), None)
            .unwrap()
            .hidden_state
            .into_data()
    });
    assert_eq!(actual, expected);
}

/// Single-tensor rotation equals the former self-paired rotation exactly.
#[test]
fn with_rotary_rotates_each_tensor_once_with_identical_values() {
    let (mla, device) = deterministic_mla(Some(4));
    let projection = mla
        .project(
            Tensor::ones([1, 2, 8], &device) * 0.4,
            Tensor::ones([1, 3, 8], &device) * -0.2,
        )
        .unwrap();
    let rope = RopeConfig::new(2, 2, 10_000.0, RopeScaling::None).unwrap();
    let query_positions = Tensor::<TestBackend, 2, Int>::from_ints([[3, 4]], &device);
    let key_positions = Tensor::<TestBackend, 2, Int>::from_ints([[0, 1, 2]], &device);
    let rotated = projection
        .clone()
        .with_rotary(query_positions.clone(), key_positions.clone(), rope, 5)
        .unwrap();
    let query_angles = rotary_angles(rope, query_positions, 5).unwrap();
    let key_angles = rotary_angles(rope, key_positions, 5).unwrap();
    let expected_query = apply_rotary(
        projection.query_rotary.clone(),
        projection.query_rotary,
        &query_angles,
    )
    .unwrap()
    .0;
    let expected_key = apply_rotary(
        projection.rotated_key.clone(),
        projection.rotated_key,
        &key_angles,
    )
    .unwrap()
    .0;
    assert_eq!(rotated.query_rotary.into_data(), expected_query.into_data());
    assert_eq!(rotated.rotated_key.into_data(), expected_key.into_data());
}

/// Measures one-token absorbed decode: folded heads versus per-head GEMVs.
///
/// Run with `cargo test --release --lib absorbed_decode_benchmark -- --ignored --nocapture`.
#[test]
#[ignore = "timing benchmark; run explicitly in release mode"]
fn absorbed_decode_benchmark() {
    use std::time::Instant;
    let device = Default::default();
    let (heads, rank, rotary, keys) = (16, 512, 64, 4096);
    let mut config = MultiLatentAttentionConfig::new(512, heads, 128, rotary, 128, rank, None);
    config.softmax_scale = 0.07;
    let mla = config.init::<TestBackend>(&device).unwrap();
    let projection = mla
        .project_self(Tensor::random(
            [1, 1, 512],
            burn::tensor::Distribution::Default,
            &device,
        ))
        .unwrap();
    let latents = Tensor::<TestBackend, 3>::random(
        [1, keys, rank],
        burn::tensor::Distribution::Default,
        &device,
    );
    let rotary_keys = Tensor::<TestBackend, 4>::random(
        [1, 1, keys, rotary],
        burn::tensor::Distribution::Default,
        &device,
    );
    let iterations = 10;
    let time = |folded: bool| {
        let started = Instant::now();
        for _ in 0..iterations {
            let output = if folded {
                mla.mix_absorbed(
                    &projection,
                    latents.clone(),
                    rotary_keys.clone(),
                    None,
                    Layer::decoder(0).self_attention(),
                    &mut Hooks::new(),
                )
                .unwrap()
            } else {
                per_head_absorbed_reference(
                    &mla,
                    &projection,
                    latents.clone(),
                    rotary_keys.clone(),
                    None,
                )
            };
            let _ = output.into_data();
        }
        started.elapsed().as_secs_f64() * 1e3 / f64::from(iterations)
    };
    let _ = (time(true), time(false));
    let (folded, per_head) = (time(true), time(false));
    println!(
        "absorbed MLA decode h={heads} r={rank} dr={rotary} k={keys}: folded {folded:.3} ms, per-head {per_head:.3} ms, speedup {:.2}x",
        per_head / folded
    );
}

/// Builds a `[batch, tokens]` validity mask from row-major flags.
pub(super) fn validity(values: &[bool], shape: [usize; 2]) -> Tensor<TestBackend, 2, Bool> {
    Tensor::from_data(TensorData::new(values.to_vec(), shape), &Default::default())
}

/// Projects a deterministic `[batch, sequence, 8]` input with rotary positions `0..sequence`.
fn rotated_projection(
    mla: &MultiLatentAttention<TestBackend>,
    batch: usize,
    sequence: usize,
) -> MlaProjection<TestBackend> {
    let device = Default::default();
    let hidden = Tensor::<TestBackend, 3>::from_data(
        TensorData::new(
            (0..batch * sequence * 8)
                .map(|index| ((index * 13 % 29) as f32 - 14.0) * 0.07)
                .collect(),
            [batch, sequence, 8],
        ),
        &device,
    );
    let positions = Tensor::<TestBackend, 1, Int>::arange(0..sequence as i64, &device)
        .reshape([1, sequence])
        .expand([batch, sequence]);
    let rope = RopeConfig::new(2, 2, 10_000.0, RopeScaling::None).unwrap();
    mla.project_rotary(hidden, positions, rope, sequence)
        .unwrap()
}

/// Every chunk schedule reproduces the full-plane reference, including padding holes.
///
/// One-row chunks exercise the per-chunk key prefix; the masks cover left
/// padding, an interior hole, and a fully masked row (zero context).
#[test]
fn bounded_reference_attention_matches_the_full_plane() {
    let (mla, device) = deterministic_mla(None);
    let (batch, sequence) = (3, 5);
    let projection = rotated_projection(&mla, batch, sequence);
    let masks = [
        None,
        Some(validity(
            &[
                [true; 5],
                [false, false, true, true, true],
                [true, false, true, false, true],
            ]
            .concat(),
            [batch, sequence],
        )),
        Some(validity(
            &[[true; 5], [false; 5], [true; 5]].concat(),
            [batch, sequence],
        )),
    ];
    for mask in masks {
        let visibility = PositionalVisibility::causal_columns(sequence, mask, &device).unwrap();
        let reference = reference(
            &mla,
            &projection,
            projection.normalized_latent.clone(),
            projection.rotated_key.clone(),
            Some(visibility.exclusion(batch, 2, 0..sequence, 0..sequence)),
        )
        .unwrap()
        .hidden_state;
        for policy in [
            AttentionExecutionPolicy::Unbounded,
            AttentionExecutionPolicy::query_chunked(1, 1 << 20),
            AttentionExecutionPolicy::query_chunked(2, 1 << 20),
            // A score budget of 2 heads * 3 rows * 5 keys forces 3-row chunks.
            AttentionExecutionPolicy::query_chunked(64, 30),
        ] {
            let bounded = bounded(
                &mla,
                &projection,
                projection.normalized_latent.clone(),
                projection.rotated_key.clone(),
                &visibility,
                policy,
            )
            .unwrap();
            bounded
                .into_data()
                .assert_approx_eq::<f32>(&reference.clone().into_data(), Tolerance::absolute(1e-6));
        }
    }
}

/// Every attention path forms scores and probabilities in F32 and rounds its contexts once.
///
/// PyTorch's `scaled_dot_product_attention`, which Transformers calls by default, does the
/// same. Queries, keys, values, and output weights are multiples of powers of two that half
/// precision holds exactly, and F32 holds the scores exactly.
///
/// Keys come in pairs with nearly equal scores and opposite values. The last
/// token sees all pairs, so its result is a small difference of probabilities.
/// Rounding the probabilities to the dtype would change it by many times the
/// accepted rounding of the result.
///
/// In a second case another key channel adds 90,000 to every product `q . k`, which changes
/// no probability. F16 ends at 65,504.
#[test]
fn half_precision_attention_is_evaluated_in_f32() {
    /// Number of tokens, which are both queries and keys.
    const TOKENS: usize = 8;
    let device = Default::default();
    // Every head reads latents 0 and 3 as its content key and latents 1 and 2 as values.
    let mut expansion = vec![0.0_f32; 5 * 14];
    for head in [0, 7] {
        expansion[head] = 1.0;
        expansion[3 * 14 + head + 1] = 1.0;
        expansion[14 + head + 3] = 1.0;
        expansion[2 * 14 + head + 4] = 1.0;
    }
    let half = [DType::F16, DType::BF16];
    for (dtype, common) in half
        .into_iter()
        .flat_map(|dtype| [(dtype, 0.0), (dtype, 300.0)])
    {
        let context = format!("{dtype:?}, common part {common}²");
        let mut latents = Vec::new();
        for token in 0..TOKENS {
            let score = [-46.0, -45.0, 58.0, 59.0, 80.0, 81.0, 58.0, 59.0][token] / 256.0;
            let sign = if token % 2 == 0 { 1.0 } else { -1.0 };
            let second = if token < 4 { sign } else { -sign };
            latents.extend([score, sign, second, common, 0.0]);
        }
        let query = (0..2 * TOKENS)
            .flat_map(|row| [if row < TOKENS { 2.0_f32 } else { 4.0 }, common, 0.0])
            .collect::<Vec<_>>();
        let matrix = |values: &[f32], shape: [usize; 2]| {
            let data = TensorData::new(values.to_vec(), shape);
            Param::from_tensor(Tensor::<TestBackend, 2>::from_data(data, &device).cast(dtype))
        };
        let mut config = MultiLatentAttentionConfig::new(8, 2, 3, 2, 4, 5, None);
        config.softmax_scale = 0.5;
        let mut mla = config.init::<TestBackend>(&device).unwrap();
        mla.kv_b_proj.weight = matrix(&expansion, [5, 14]);
        let identity = (0..64).map(|index| f32::from(index % 9 == 0));
        mla.o_proj.weight = matrix(&identity.collect::<Vec<_>>(), [8, 8]);
        let zeros = |heads| Tensor::zeros([1, heads, TOKENS, 2], (&device, dtype));
        let projection = MlaProjection {
            query_content: Tensor::<TestBackend, 1>::from_floats(query.as_slice(), &device)
                .cast(dtype)
                .reshape([1, 2, TOKENS, 3]),
            query_rotary: zeros(2),
            normalized_latent: Tensor::<TestBackend, 1>::from_floats(latents.as_slice(), &device)
                .cast(dtype)
                .reshape([1, TOKENS, 5]),
            rotated_key: zeros(1),
            head_changes: MlaHeadChanges::default(),
        };
        let visibility = PositionalVisibility::causal_columns(TOKENS, None, &device).unwrap();
        let mask = visibility.exclusion(1, 2, 0..TOKENS, 0..TOKENS);

        let (keys, values) = mla
            .expand_latents(projection.normalized_latent.clone())
            .unwrap();
        let wide = |tensor: Tensor<TestBackend, 4>| tensor.cast(DType::F32);
        let scores = wide(projection.query_content.clone())
            .matmul(wide(keys).swap_dims(2, 3))
            .mul_scalar(0.5)
            .mask_fill(mask.clone(), f32::NEG_INFINITY);
        let mixed = |probabilities: Tensor<TestBackend, 4>| {
            probabilities
                .matmul(wide(values.clone()))
                .swap_dims(1, 2)
                .reshape([1, TOKENS, 8])
        };
        let probabilities = softmax(scores, 3);
        let expected = mixed(probabilities.clone());
        // Whether an output is the F32 result, rounded once.
        let half_unit = dtype.finfo().unwrap().epsilon as f32 / 2.0;
        let is_rounded_once = |output: Tensor<TestBackend, 3>| {
            let bound = expected.clone().abs() * (half_unit * 1.01) + 1e-6;
            let excess = (output.cast(DType::F32) - expected.clone()).abs() - bound;
            excess.max().into_scalar() <= 0.0
        };
        let rounded = wide(probabilities.clone().cast(dtype));
        assert!(!is_rounded_once(mixed(rounded)), "{context}");

        let history = || {
            (
                &projection,
                projection.normalized_latent.clone(),
                projection.rotated_key.clone(),
            )
        };
        let (all, latents, rotary) = history();
        let explicit = reference(&mla, all, latents, rotary, Some(mask.clone())).unwrap();
        let (all, latents, rotary) = history();
        let absorbed = absorbed(&mla, all, latents, rotary, Some(mask)).unwrap();
        for (path, output) in [("explicit", explicit), ("absorbed", absorbed)] {
            assert_eq!(
                output.probabilities.dtype(),
                DType::F32,
                "{path}, {context}"
            );
            output
                .probabilities
                .into_data()
                .assert_approx_eq::<f32>(&probabilities.to_data(), Tolerance::rel_abs(1e-6, 1e-7));
            assert_eq!(output.hidden_state.dtype(), dtype, "{path}, {context}");
            assert!(is_rounded_once(output.hidden_state), "{path}, {context}");
        }
        let (all, latents, rotary) = history();
        let policy = AttentionExecutionPolicy::query_chunked(3, 1 << 20);
        let bounded = bounded(&mla, all, latents, rotary, &visibility, policy).unwrap();
        let hooked = mla.attend(projection.clone(), None, None, true).unwrap();
        for (path, output) in [("bounded", bounded), ("hooked", hooked)] {
            assert_eq!(output.dtype(), dtype, "{path}, {context}");
            assert!(is_rounded_once(output), "{path}, {context}");
        }
    }
}

/// Cached visibility over slot positions equals the bottom-right cached mask.
#[test]
fn cached_visibility_matches_a_bottom_right_causal_suffix() {
    let (mla, device) = deterministic_mla(None);
    let projection = rotated_projection(&mla, 1, 6);
    // Queries are the last three tokens at slots 3..6 over a six-slot history.
    let query = MlaProjection {
        query_content: projection.query_content.clone().narrow(2, 3, 3),
        query_rotary: projection.query_rotary.clone().narrow(2, 3, 3),
        normalized_latent: projection.normalized_latent.clone(),
        rotated_key: projection.rotated_key.clone(),
        head_changes: MlaHeadChanges::default(),
    };
    let visibility = PositionalVisibility::cached(
        Tensor::<TestBackend, 1, Int>::arange(3..6, &device).reshape([1, 3]),
        None,
        Tensor::<TestBackend, 1, Int>::arange(0..6, &device).reshape([1, 6]),
        None,
        vec![4, 5, 6],
    );
    let expected = reference(
        &mla,
        &query,
        projection.normalized_latent.clone(),
        projection.rotated_key.clone(),
        Some(bottom_right_causal_mask(1, 2, 3, 6, &device).unwrap()),
    )
    .unwrap()
    .hidden_state;
    for policy in [
        AttentionExecutionPolicy::Unbounded,
        AttentionExecutionPolicy::query_chunked(1, 1 << 20),
    ] {
        bounded(
            &mla,
            &query,
            projection.normalized_latent.clone(),
            projection.rotated_key.clone(),
            &visibility,
            policy,
        )
        .unwrap()
        .into_data()
        .assert_approx_eq::<f32>(&expected.clone().into_data(), Tolerance::absolute(1e-6));
    }
}

/// Inconsistent visibility metadata is a shape error, never an out-of-range slice.
#[test]
fn visibility_metadata_is_validated_before_attention() {
    let device = Default::default();
    let positions = |len: i64| {
        Tensor::<TestBackend, 1, Int>::arange(0..len, &device).reshape([1, len as usize])
    };
    let valid = PositionalVisibility::cached(positions(2), None, positions(3), None, vec![2, 3]);
    assert!(
        valid.validate(4, 2, 3).is_ok(),
        "rows of extent one broadcast"
    );
    for visibility in [
        // Too few limits, a decreasing limit, a zero limit, and a limit past the keys.
        PositionalVisibility::cached(positions(2), None, positions(3), None, vec![3]),
        PositionalVisibility::cached(positions(2), None, positions(3), None, vec![3, 2]),
        PositionalVisibility::cached(positions(2), None, positions(3), None, vec![0, 3]),
        PositionalVisibility::cached(positions(2), None, positions(3), None, vec![2, 4]),
        // Position extents that disagree with the query and key axes.
        PositionalVisibility::cached(positions(3), None, positions(3), None, vec![2, 3]),
        PositionalVisibility::cached(positions(2), None, positions(4), None, vec![2, 3]),
        // Validity tensors whose batch or token extent is wrong.
        PositionalVisibility::cached(
            positions(2),
            Some(validity(&[true; 2], [1, 2])),
            positions(3),
            None,
            vec![2, 3],
        ),
        PositionalVisibility::cached(
            positions(2),
            None,
            positions(3),
            Some(validity(&[true; 8], [4, 2])),
            vec![2, 3],
        ),
    ] {
        let error = visibility.validate(4, 2, 3).unwrap_err();
        assert!(matches!(error, Error::Shape { tensor, .. } if tensor == "mla.visibility"));
    }
    let (mla, _) = deterministic_mla(None);
    let projection = rotated_projection(&mla, 1, 3);
    let error = bounded(
        &mla,
        &projection,
        projection.normalized_latent.clone(),
        projection.rotated_key.clone(),
        &PositionalVisibility::cached(positions(3), None, positions(3), None, vec![1, 2]),
        AttentionExecutionPolicy::default(),
    )
    .unwrap_err();
    assert!(matches!(error, Error::Shape { tensor, .. } if tensor == "mla.visibility"));
}

/// Autodiff evaluates one call instead of rejecting a multi-chunk policy.
#[cfg(feature = "autodiff")]
#[test]
fn bounded_reference_attention_is_differentiable_under_any_policy() {
    use burn::backend::Autodiff;

    /// Reverse-mode backend over the deterministic CPU backend.
    type AdBackend = Autodiff<TestBackend>;
    let device = Default::default();
    let mla = MultiLatentAttentionConfig::new(8, 2, 3, 2, 4, 5, None)
        .init::<AdBackend>(&device)
        .unwrap();
    let hidden = Tensor::<AdBackend, 3>::ones([1, 4, 8], &device).require_grad();
    let rope = RopeConfig::new(2, 2, 10_000.0, RopeScaling::None).unwrap();
    let projection = mla
        .project_rotary(
            hidden.clone(),
            Tensor::<AdBackend, 1, Int>::arange(0..4, &device).reshape([1, 4]),
            rope,
            4,
        )
        .unwrap();
    let visibility = PositionalVisibility::causal_columns(4, None, &device).unwrap();
    let output = bounded(
        &mla,
        &projection,
        projection.normalized_latent.clone(),
        projection.rotated_key.clone(),
        &visibility,
        AttentionExecutionPolicy::query_chunked(1, 1 << 20),
    )
    .unwrap();
    let gradients = output.sum().backward();
    assert!(hidden.grad(&gradients).is_some());

    // The autodiff substitution never hides an invalid policy.
    let error = bounded(
        &mla,
        &projection,
        projection.normalized_latent.clone(),
        projection.rotated_key.clone(),
        &visibility,
        AttentionExecutionPolicy::query_chunked(0, 1 << 20),
    )
    .unwrap_err();
    assert!(
        matches!(&error, Error::Configuration { field, .. }
            if field == "attention.execution.max_query_tokens"),
        "{error}"
    );
}

/// Windowed suffix visibility equals the shared scalar connectivity rule.
///
/// Every `(queries, keys, window)` geometry up to six keys is checked against
/// [`crate::attention::AttentionConnectivity::excludes`] with bottom-right
/// aligned query positions, including windows wider than the keys.
#[test]
fn windowed_suffix_visibility_matches_the_scalar_rule() {
    use crate::attention::AttentionConnectivity;

    let device = Default::default();
    for keys in 1..=6_usize {
        for queries in 1..=keys {
            for window in 1..=keys + 1 {
                let excluded = PositionalVisibility::<TestBackend>::suffix(queries, keys, &device)
                    .unwrap()
                    .with_window(Some(window))
                    .exclusion(1, 1, 0..queries, 0..keys)
                    .into_data()
                    .to_vec::<bool>()
                    .unwrap();
                let rule = AttentionConnectivity::SlidingWindow { window };
                for query in 0..queries {
                    for key in 0..keys {
                        assert_eq!(
                            excluded[query * keys + key],
                            rule.excludes(true, keys - queries + query, key),
                            "Q={queries} K={keys} W={window} q={query} k={key}"
                        );
                    }
                }
            }
        }
    }
    let error = PositionalVisibility::<TestBackend>::suffix(1, 2, &device)
        .unwrap()
        .with_window(Some(0))
        .validate(1, 1, 2)
        .unwrap_err();
    assert!(matches!(error, Error::Configuration { .. }));
    assert!(PositionalVisibility::<TestBackend>::suffix(3, 2, &device).is_err());
}

/// Histories whose extents disagree with the layer or the queries are rejected.
///
/// The bounded kernel checks a compressed history, latents `[batch, key, kv_lora_rank]` and
/// rotated keys `[batch, 1, key, qk_rope_head_dim]`, and an expanded one, keys and values
/// `[batch, head, key, width]`, before it expands or multiplies anything. A complete plane
/// for hooks goes through the same check.
#[test]
fn unabsorbed_history_extents_are_validated_on_both_reference_paths() {
    let (mla, device) = deterministic_mla(None);
    let projection = rotated_projection(&mla, 1, 3);
    let latents = |shape: [usize; 3], rotary: [usize; 4]| MlaHistory::Latents {
        latents: Tensor::zeros(shape, &device),
        rotary: Tensor::zeros(rotary, &device),
    };
    let expanded = |keys: [usize; 4], values: [usize; 4]| {
        MlaHistory::Expanded(ExpandedKeys {
            keys: Tensor::zeros(keys, &device),
            values: Tensor::zeros(values, &device),
        })
    };
    let visibility = PositionalVisibility::causal_columns(3, None, &device).unwrap();
    let policy = AttentionExecutionPolicy::default();
    let chunked = |history: MlaHistory<TestBackend>| {
        let points = Layer::decoder(0).self_attention();
        let hooks = &mut Hooks::new();
        mla.mix_unabsorbed(&projection, history, &visibility, policy, points, hooks)
    };
    let complete = |history: MlaHistory<TestBackend>| {
        mixed(&mla, |points, hooks| {
            mla.mix_unabsorbed(&projection, history, &visibility, policy, points, hooks)
        })
    };
    // Two heads of 3 + 2 key and 4 value channels, rank five.
    for history in [
        latents([1, 3, 5], [1, 1, 3, 2]),
        expanded([1, 2, 3, 5], [1, 2, 3, 4]),
    ] {
        chunked(history.clone()).unwrap();
        complete(history).unwrap();
    }
    for (case, history) in [
        ("latent batch", latents([2, 3, 5], [1, 1, 3, 2])),
        ("latent rank", latents([1, 3, 4], [1, 1, 3, 2])),
        ("rotary heads", latents([1, 3, 5], [1, 2, 3, 2])),
        ("rotary keys", latents([1, 3, 5], [1, 1, 2, 2])),
        ("rotary width", latents([1, 3, 5], [1, 1, 3, 4])),
        ("key batch", expanded([2, 2, 3, 5], [1, 2, 3, 4])),
        ("key heads", expanded([1, 1, 3, 5], [1, 2, 3, 4])),
        ("key width", expanded([1, 2, 3, 3], [1, 2, 3, 4])),
        ("value heads", expanded([1, 2, 3, 5], [1, 1, 3, 4])),
        ("value keys", expanded([1, 2, 3, 5], [1, 2, 2, 4])),
        ("value width", expanded([1, 2, 3, 5], [1, 2, 3, 5])),
    ] {
        for error in [
            chunked(history.clone()).unwrap_err(),
            complete(history).unwrap_err(),
        ] {
            assert!(
                matches!(&error, Error::Shape { tensor, .. } if tensor == "mla.unabsorbed_history"),
                "{case}: {error:?}"
            );
        }
    }
}

/// Ordinal visibility places queries and keys at valid-token ordinals, not columns.
///
/// Padding holes consume no position: for the row `[pad, a, pad, b]` the
/// ordinals are `[0, 0, 0, 1]`. Without a mask the positions are the columns
/// themselves. Either way the causal key prefix of query `i` is `i + 1`
/// columns, because a later valid column always has a larger ordinal.
#[test]
fn causal_ordinal_visibility_skips_padding_holes() {
    let device = Default::default();
    let mask = crate::architecture::TokenMask::new(validity(&[false, true, false, true], [1, 4]));
    let ordinal =
        PositionalVisibility::<TestBackend>::causal_ordinals(4, Some(&mask), &device).unwrap();
    let read = |positions: &Tensor<TestBackend, 2, Int>| {
        positions.clone().into_data().to_vec::<i32>().unwrap()
    };
    assert_eq!(read(&ordinal.query_positions), [0, 0, 0, 1]);
    assert_eq!(read(&ordinal.key_positions), [0, 0, 0, 1]);
    assert_eq!(ordinal.key_limits(), [1, 2, 3, 4]);
    ordinal.validate(1, 4, 4).unwrap();

    let columns = PositionalVisibility::<TestBackend>::causal_ordinals(4, None, &device).unwrap();
    assert_eq!(read(&columns.query_positions), [0, 1, 2, 3]);
    assert_eq!(read(&columns.key_positions), [0, 1, 2, 3]);
    assert!(columns.query_valid.is_none() && columns.key_valid.is_none());
    assert_eq!(columns.key_limits(), [1, 2, 3, 4]);
}

/// A failing edit at the expanded query or key point aborts MLA attention with that point.
#[test]
fn mla_query_and_key_edit_failures_are_reported_at_their_points() {
    let (mla, _) = deterministic_mla(Some(4));
    let points = Layer::decoder(0).self_attention();
    for failing in [points.query(), points.key()] {
        let mut hooks = Hooks::new();
        hooks.try_edit(failing.clone(), |_| {
            Err(Error::configuration("test.edit", "refused"))
        });
        let projection = rotated_projection(&mla, 1, 2);
        let error = hooks
            .run(mla.attention_points(points), |hooks| {
                mla.attend_with_hooks(projection, None, None, true, points, hooks)
            })
            .unwrap_err();
        assert!(
            matches!(&error, Error::Intervention { point, reason, .. }
                if *point == failing.info().name && reason.contains("refused")),
            "{error:?}"
        );
    }
}
