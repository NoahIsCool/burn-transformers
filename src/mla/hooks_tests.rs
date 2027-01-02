//! Activation points of the two attention kernels, compared with each other and with the catalog.

use super::{
    expansion::tests::{angles, assert_near, layer, points, states},
    tests::validity,
    *,
};
use crate::{
    attention::point_checks::{assert_catalog_describes, assert_omitted_points_keep_their_shape},
    checkpoint::quantization::SymmetricQuantization,
    intervention::Point,
    projection::test_support::{Cast, packed},
};
use burn::{backend::Flex, module::Param};

/// Deterministic F32 CPU backend of these tests.
type Cpu = Flex<f32, i32>;

/// A way to evaluate one self-attention call.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kernel {
    /// The reference equations with a caller's masks, [`MultiLatentAttention::attend_with_hooks`].
    Attend,
    /// The reference equations over a history, in query chunks of one row where nothing forbids it.
    Bounded,
    /// The equations on compressed keys.
    Absorbed,
}

/// Every way to evaluate one call.
const KERNELS: [Kernel; 3] = [Kernel::Attend, Kernel::Bounded, Kernel::Absorbed];

/// Causal visibility of the three test tokens; the first one of the second row is padding.
fn visibility() -> PositionalVisibility<Cpu> {
    let mask = validity(&[true, true, true, false, true, true], [2, 3]);
    PositionalVisibility::causal_columns(3, Some(mask), &Default::default()).unwrap()
}

/// Projects the test states, in the layer's dtype, and attends with one kernel; the caller owns
/// the scope.
///
/// The absorbed kernel cannot use changed keys and values, so a call that changes them
/// falls back to the bounded kernel, as a model does.
fn attend(
    layer: &MultiLatentAttention<Cpu>,
    kernel: Kernel,
    hooks: &mut Hooks<'_, Cpu>,
) -> Result<Tensor<Cpu, 3>> {
    let points = points();
    let dtype = layer.kv_a_layernorm.weight.val().dtype();
    let (states, angles) = (states().cast(dtype), angles().to_dtype(dtype));
    let projection = layer.project_with_angles_and_hooks(states, &angles, points, hooks)?;
    let visibility = visibility();
    let exclusion = visibility.exclusion(2, layer.config.num_heads, 0..3, 0..3);
    if kernel == Kernel::Attend {
        return layer.attend_with_hooks(projection, Some(exclusion), None, false, points, hooks);
    }
    let emitted = layer.emit_projection(projection, points, hooks)?;
    if kernel == Kernel::Absorbed && !emitted.is_changed {
        let (latents, rotary) = (
            emitted.projection.normalized_latent.clone(),
            emitted.projection.rotated_key.clone(),
        );
        return layer.mix_absorbed(
            &emitted.projection,
            latents,
            rotary,
            Some(exclusion),
            points,
            hooks,
        );
    }
    let policy = AttentionExecutionPolicy::query_chunked(1, 1 << 20);
    let history = emitted.own_history();
    layer.mix_unabsorbed(
        &emitted.projection,
        history,
        &visibility,
        policy,
        points,
        hooks,
    )
}

/// Runs one kernel in one scope of the layer's own catalog.
fn run(
    layer: &MultiLatentAttention<Cpu>,
    kernel: Kernel,
    hooks: &mut Hooks<'_, Cpu>,
) -> Result<Tensor<Cpu, 3>> {
    hooks.run(layer.activation_points(points()), |hooks| {
        attend(layer, kernel, hooks)
    })
}

/// The catalog names every emission of every kernel once, in order, with all sizes.
#[test]
fn the_catalog_describes_every_emission_in_order() {
    for query_rank in [None, Some(4)] {
        let layer = layer(query_rank);
        let catalog = layer.activation_points(points());
        assert_eq!(catalog.len(), 11 + usize::from(query_rank.is_some()));
        for kernel in KERNELS {
            assert_catalog_describes(&catalog, |hooks| attend(&layer, kernel, hooks));
        }
    }
}

/// Captures of everything leave every kernel's output alone, and the kernels agree at each point.
#[test]
fn kernels_agree_at_every_point_and_captures_change_nothing() {
    let layer = layer(Some(4));
    let mut reference: Option<Vec<Tensor<Cpu, 4>>> = None;
    for kernel in KERNELS {
        let plain = run(&layer, kernel, &mut Hooks::new()).unwrap();
        let mut hooks = Hooks::new();
        let attention = points();
        let captures = [
            attention.query_input(),
            attention.key_input(),
            attention.value_input(),
            attention.query(),
            attention.key(),
            attention.value(),
            attention.scores(),
            attention.pattern(),
            attention.head_context(),
            attention.head_output(),
        ]
        .map(|point| hooks.capture(point));
        let output = run(&layer, kernel, &mut hooks).unwrap();
        // The chunks of the bounded kernel see fewer keys at once than a complete plane.
        let tolerance = if kernel == Kernel::Bounded {
            1.0e-6
        } else {
            0.0
        };
        assert_near(output.clone(), plain, tolerance);
        let captured: Vec<_> = captures
            .iter()
            .map(|capture| hooks.get(capture).unwrap())
            .chain([output.unsqueeze()])
            .collect();
        match &reference {
            None => reference = Some(captured),
            Some(reference) => {
                for (actual, expected) in captured.into_iter().zip(reference) {
                    assert_near(actual, expected.clone(), 1.0e-5);
                }
            }
        }
    }
}

/// In half precision every kernel shows F32 matrices, which differ by their rounding only.
///
/// All other points keep the dtype of the layer. The reference computes `q (W cᵀ)` and the absorbed kernel `(q W) cᵀ`. Such a chain of sums
/// with `n` terms in all is off by at most `γ = n u / (1 − n u)` times the chain of the absolute
/// values, `u` being half the relative distance between neighboring numbers. Here `n` counts
/// the rank, the channels of a key, and one addition and two roundings for the scale.
#[test]
fn half_precision_scores_differ_by_rounding_only() {
    for dtype in [DType::F16, DType::BF16] {
        let layer = layer(Some(4)).map(&mut Cast(dtype));
        let scores = KERNELS.map(|kernel| {
            let mut hooks = Hooks::new();
            let scores = hooks.capture(points().scores());
            let captures: Vec<_> = layer
                .activation_points(points())
                .into_iter()
                .map(|point| hooks.capture_dynamic(point))
                .collect();
            run(&layer, kernel, &mut hooks).unwrap();
            for capture in &captures {
                let point = capture.point();
                let is_matrix = point.axes.contains(&Axis::Key);
                let expected = if is_matrix { DType::F32 } else { dtype };
                let values = hooks.get_dynamic(capture).unwrap().values;
                assert_eq!(values.dtype(), expected, "{kernel:?} {}", point.name);
            }
            hooks.get(&scores).unwrap()
        });

        let absolute = |tensor: Tensor<Cpu, 4>| tensor.abs().cast(DType::F32);
        let parts = layer
            .project_with_angles(states().cast(dtype), &angles().to_dtype(dtype))
            .unwrap();
        let mut expansion = layer.clone().map(&mut Cast(DType::F32));
        expansion.kv_b_proj.weight = Param::from_tensor(expansion.kv_b_proj.weight.val().abs());
        let latents = parts.normalized_latent.abs().cast(DType::F32);
        let (keys, _) = expansion.expand_latents(latents).unwrap();
        let content = absolute(parts.query_content).matmul(keys.swap_dims(2, 3));
        let rotary =
            absolute(parts.query_rotary).matmul(absolute(parts.rotated_key).swap_dims(2, 3));
        let chain = (content + rotary) * layer.config.softmax_scale;

        let config = &layer.config;
        let terms = config.kv_lora_rank + config.qk_nope_head_dim + config.qk_rope_head_dim + 3;
        let rounding = terms as f64 * dtype.finfo().unwrap().epsilon / 2.0;
        let bound = chain * (2.0 * rounding / (1.0 - rounding));
        let [reference, others @ ..] = scores;
        for (scores, kernel) in others.into_iter().zip([Kernel::Bounded, Kernel::Absorbed]) {
            let excess = (scores - reference.clone()).abs() - bound.clone();
            assert!(excess.max().into_scalar() <= 0.0, "{dtype:?} {kernel:?}");
        }
    }
}

/// Registers an edit of `point` that depends on the numbers, so a wrong place shows.
fn bend(hooks: &mut Hooks<'_, Cpu>, point: PointInfo) {
    match point.rank() {
        3 => hooks.edit(Point::<3>::try_from(point).unwrap(), |tensor| {
            tensor.clone() * 0.7 + tensor.powi_scalar(2) * 0.2
        }),
        _ => hooks.edit(Point::<4>::try_from(point).unwrap(), |tensor| {
            tensor.clone() * 0.7 + tensor.powi_scalar(2) * 0.2
        }),
    };
}

/// An edit of any point gives the same output in every kernel, and another one than no edit.
#[test]
fn kernels_agree_after_an_edit_of_every_point() {
    let layer = layer(Some(4));
    let plain = run(&layer, Kernel::Attend, &mut Hooks::new()).unwrap();
    for point in layer.activation_points(points()) {
        let edited = KERNELS.map(|kernel| {
            let mut hooks = Hooks::new();
            bend(&mut hooks, point.clone());
            run(&layer, kernel, &mut hooks).unwrap()
        });
        let [reference, bounded, absorbed] = edited;
        assert_near(bounded, reference.clone(), 1.0e-5);
        assert_near(absorbed, reference.clone(), 1.0e-5);
        let change = (reference - plain.clone()).abs().max().into_scalar();
        assert!(change > 1.0e-3, "{}: {change}", point.name);
    }
}

/// Query chunks stay as long as nobody needs a plane, with the bits of a run without hooks.
#[test]
fn chunks_are_replaced_only_by_a_requested_plane() {
    let layer = layer::<Cpu>(None);
    let plain = run(&layer, Kernel::Bounded, &mut Hooks::new()).unwrap();
    let mut hooks = Hooks::new();
    let context = hooks.capture(points().head_context());
    let output = hooks.capture(points().head_output());
    let key = hooks.capture(points().key());
    let hooked = run(&layer, Kernel::Bounded, &mut hooks).unwrap();
    assert_eq!(hooked.into_data(), plain.to_data());
    assert_eq!(hooks.get(&context).unwrap().dims(), [2, 3, 3, 5]);
    assert_eq!(hooks.get(&output).unwrap().dims(), [2, 3, 3, 8]);
    assert_eq!(hooks.get(&key).unwrap().dims(), [2, 3, 3, 6]);
    for point in [points().scores(), points().pattern()] {
        let mut hooks = Hooks::new();
        let plane = hooks.capture(point);
        let hooked = run(&layer, Kernel::Bounded, &mut hooks).unwrap();
        assert_near(hooked, plain.clone(), 1.0e-6);
        assert_eq!(hooks.get(&plane).unwrap().dims(), [2, 3, 3, 3]);
    }
}

/// Edited probabilities keep the excluded links at zero in every kernel.
#[test]
fn excluded_links_stay_closed_after_an_edit() {
    let layer = layer::<Cpu>(None);
    let closed = visibility().exclusion(2, 3, 0..3, 0..3);
    for kernel in KERNELS {
        let mut hooks = Hooks::new();
        hooks.edit(points().pattern(), |pattern| pattern.ones_like());
        let pattern = hooks.capture(points().pattern());
        run(&layer, kernel, &mut hooks).unwrap();
        let expected = closed.clone().bool_not().float();
        assert_near(hooks.get(&pattern).unwrap(), expected, 0.0);
    }
}

/// Every kernel tells the shape and dtype of what it leaves out, whatever else it computes.
#[test]
fn points_that_a_pass_leaves_out_keep_their_shape() {
    for dtype in [DType::F32, DType::F16] {
        let layer = layer(Some(4)).map(&mut Cast(dtype));
        let catalog = layer.activation_points(points());
        for kernel in KERNELS {
            assert_omitted_points_keep_their_shape(&catalog, [2, 3], |hooks| {
                attend(&layer, kernel, hooks)
            });
        }
    }
}

/// A packed expansion is unpacked for the absorbed product, with the numbers of the reference.
#[test]
fn absorbed_attention_unpacks_a_packed_expansion() {
    let config = MultiLatentAttentionConfig::new(32, 2, 14, 2, 16, 32, None);
    let mut layer = config.init::<Cpu>(&Default::default()).unwrap();
    layer.kv_b_proj = packed([32, 60], SymmetricQuantization::Q8, 4.0);
    let states = crate::projection::test_support::matrix::<Cpu>(6, 32, 0.7).reshape([2, 3, 32]);
    let projection = layer.project_with_angles(states, &angles()).unwrap();
    let absorbed = layer
        .mix_absorbed(
            &projection,
            projection.normalized_latent.clone(),
            projection.rotated_key.clone(),
            None,
            points(),
            &mut Hooks::new(),
        )
        .unwrap();
    let reference = layer.attend(projection, None, None, false).unwrap();
    assert_near(absorbed, reference, 1.0e-4);
}
