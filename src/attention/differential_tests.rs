//! Differential attention against pinned DiffLlama references, oracles, and invalid inputs.

use burn::{
    backend::Flex,
    tensor::{Tensor, TensorData},
};

use super::*;

/// Deterministic F32 CPU backend.
type TestBackend = Flex<f32, i32>;

/// Reference fixture values, evaluated in F64 exactly as `scripts/generate_diffllama_reference.py` does.
fn values(count: usize, seed: usize, scale: f64) -> Vec<f32> {
    (0..count)
        .map(|index| {
            let base = ((index * 37 + seed * 11) % 23) as f64 * 0.1 - 1.1;
            (base * scale / 0.1) as f32
        })
        .collect()
}

/// `DiffLlamaAttention(layer_idx=1)` outputs pinned with transformers 5.2.0 / torch 2.10.0 (F32).
///
/// Regenerate and check with
/// `python3 -I scripts/generate_diffllama_reference.py --check src/attention/differential_tests.rs`.
///
/// Config: hidden 8, 4 heads, head_dim 2, `rms_norm_eps = 1e-5`, no bias. The
/// q/k/v/o weights are `values(out * in, seed 1..=4, 0.05)` in `[out, in]`
/// order, lambdas are `q1 = [0.3, -0.2]`, `k1 = [0.5, 0.4]`, `q2 = [-0.1, 0.6]`,
/// `k2 = [0.2, -0.3]`, hidden states are `values(24, 9, 0.1)` as `[1, 3, 8]`,
/// RoPE is the identity, and the additive mask is causal.
const DIFF_LLAMA_REFERENCES: [(usize, [f64; 24]); 3] = [
    (
        2,
        [
            0.226_941_466,
            -0.294_352_323,
            0.367_269_009,
            -0.422_728_658,
            -0.944_022_417,
            0.563_861_966,
            0.280_386_746,
            -0.240_907_028,
            0.190_628_827,
            -0.351_260_453,
            0.395_694_137,
            -0.385_857_761,
            -0.927_747_011,
            0.556_552_231,
            0.303_859_115,
            -0.238_030_151,
            -0.324_741_095,
            -0.810_522_02,
            0.851_326_466,
            -0.197_055_638,
            -0.682_836_533,
            0.403_409_541,
            0.271_890_283,
            -0.213_890_642,
        ],
    ),
    (
        1,
        [
            0.475_599_08,
            0.076_368_078_6,
            0.442_329_764,
            -0.209_067_002,
            -0.608_298_004,
            -0.242_336_228,
            0.375_791_311,
            -0.023_439_675_6,
            0.477_986_336,
            0.068_473_070_9,
            0.443_264_425,
            -0.201_738_223,
            -0.611_251_473,
            -0.235_268_503,
            0.376_203_775,
            -0.033_309_474_6,
            0.363_595_188,
            0.384_741_247,
            0.335_952_371,
            -0.682_816_386,
            -0.661_670_327,
            -0.651_649_237,
            0.398_286_581,
            0.419_432_7,
        ],
    ),
    (
        4,
        [
            -0.076_086_476_4,
            -0.154_322_743,
            -0.924_852_61,
            0.278_203_249,
            0.199_967_027,
            0.727_919_161,
            0.037_821_382_3,
            -0.040_414_855_1,
            -0.004_637_897_01,
            -0.071_753_323_1,
            -0.946_728_528,
            0.245_573_267,
            0.178_457_767,
            0.687_556_386,
            0.039_458_453_7,
            -0.027_657_009_7,
            0.160_981_774,
            0.109_093_577,
            -0.868_222_296,
            0.169_390_649,
            0.117_502_391,
            0.576_503_932,
            -0.055_221_438_4,
            -0.107_109_644,
        ],
    ),
];

/// Builds the reference layer with DiffLlama's deterministic weights and lambdas.
fn reference_layer(
    key_value_heads: usize,
    precision: AttentionPrecisionMode,
) -> DifferentialAttention<TestBackend> {
    let device = Default::default();
    let mut config = DifferentialAttentionConfig::new(8, 4, key_value_heads, 2, 1);
    // DiffLlama's default `rms_norm_eps` is the constructor default.
    assert!((config.norm_epsilon - 1e-5).abs() < f64::EPSILON);
    config.precision_mode = precision;
    let mut layer = config.init::<TestBackend>(&device).unwrap();
    for (seed, linear) in [
        &mut layer.q_proj,
        &mut layer.k_proj,
        &mut layer.v_proj,
        &mut layer.o_proj,
    ]
    .into_iter()
    .enumerate()
    {
        // Runtime weights are [in, out]; the reference values are [out, in].
        let [input, output] = linear.weight.val().dims();
        let reference = Tensor::<TestBackend, 2>::from_data(
            TensorData::new(values(output * input, seed + 1, 0.05), [output, input]),
            &device,
        );
        linear.weight = Param::from_tensor(reference.transpose());
    }
    let vector = |values: [f32; 2]| Param::from_tensor(Tensor::from_floats(values, &device));
    layer.lambda_q1 = vector([0.3, -0.2]);
    layer.lambda_k1 = vector([0.5, 0.4]);
    layer.lambda_q2 = vector([-0.1, 0.6]);
    layer.lambda_k2 = vector([0.2, -0.3]);
    layer
}

/// Both graphs reproduce DiffLlama for grouped, multi-query, and multi-head layouts.
#[test]
fn differential_attention_matches_pinned_diffllama_reference() {
    let device = Default::default();
    let hidden = Tensor::<TestBackend, 3>::from_data(
        TensorData::new(values(24, 9, 0.1), [1, 3, 8]),
        &device,
    );
    for (key_value_heads, reference) in DIFF_LLAMA_REFERENCES {
        for precision in [
            AttentionPrecisionMode::BackendDefault,
            AttentionPrecisionMode::EagerFp32Softmax,
        ] {
            let layer = reference_layer(key_value_heads, precision);
            let output = layer
                .attend(layer.project_self(hidden.clone()).unwrap(), None, true)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            for (actual, expected) in output.into_iter().zip(reference) {
                let actual = f64::from(actual);
                assert!(
                    (actual - expected).abs() <= 2e-5 + 2e-5 * expected.abs(),
                    "kv={key_value_heads} {precision:?}: {actual} vs {expected}"
                );
            }
        }
    }
}

/// An odd KV head count above one pairs per query head and matches the repeated layout.
#[test]
fn odd_key_value_head_counts_pair_per_query_head() {
    let device = Default::default();
    let mut config = DifferentialAttentionConfig::new(6, 6, 3, 2, 2);
    config.precision_mode = AttentionPrecisionMode::EagerFp32Softmax;
    let grouped = config.init::<TestBackend>(&device).unwrap();
    let hidden = Tensor::<TestBackend, 3>::from_data(
        TensorData::new(values(18, 4, 0.1), [1, 3, 6]),
        &device,
    );
    let projection = grouped.project_self(hidden).unwrap();
    // The same projection with K/V explicitly repeated to six heads.
    let mut repeated_config = config.clone();
    repeated_config.key_value_heads = 6;
    let mut repeated = repeated_config.init::<TestBackend>(&device).unwrap();
    // Lazily initialized parameters must be materialized explicitly to be shared.
    let output_weight = Tensor::<TestBackend, 2>::from_data(
        TensorData::new(values(12 * 6, 5, 0.1), [12, 6]),
        &device,
    );
    let mut grouped = grouped;
    grouped.o_proj.weight = Param::from_tensor(output_weight.clone());
    repeated.o_proj.weight = Param::from_tensor(output_weight);
    let repeated_projection = AttentionProjection {
        query: projection.query.clone(),
        key: repeat_key_value(projection.key.clone(), 6).unwrap(),
        value: repeat_key_value(projection.value.clone(), 6).unwrap(),
        gate: None,
    };
    grouped
        .attend(projection, None, true)
        .unwrap()
        .into_data()
        .assert_approx_eq::<f32>(
            &repeated
                .attend(repeated_projection, None, true)
                .unwrap()
                .into_data(),
            burn::tensor::Tolerance::absolute(1e-6),
        );
}

/// The lambda reparameterization and depth schedule follow their closed forms.
#[test]
fn lambda_follows_reparameterization_and_depth_schedule() {
    assert!((depth_lambda_init(0) - 0.2).abs() < 1e-12);
    assert!((depth_lambda_init(1) - (0.8 - 0.6 * (-0.3_f64).exp())).abs() < 1e-12);
    assert!(depth_lambda_init(40) < 0.8 && depth_lambda_init(40) > 0.79);
    let layer = reference_layer(2, AttentionPrecisionMode::BackendDefault);
    let lambda = layer
        .lambda(DType::F32)
        .into_data()
        .to_vec::<f32>()
        .unwrap()[0];
    let expected = (0.3_f64 * 0.5 - 0.2 * 0.4).exp() - (-0.1_f64 * 0.2 - 0.6 * 0.3).exp()
        + depth_lambda_init(1);
    assert!((f64::from(lambda) - expected).abs() < 1e-6);
}

/// Initialization allocates every projection with exactly the validated widths.
#[test]
fn init_allocates_every_projection_from_the_validated_widths() {
    let device = Default::default();
    for (query_heads, key_value_heads) in [(4, 2), (6, 3), (4, 1), (4, 4)] {
        let config = DifferentialAttentionConfig::new(8, query_heads, key_value_heads, 2, 1);
        let widths = config.validated_widths().unwrap();
        assert_eq!(widths.query_width, query_heads * 2);
        assert_eq!(widths.key_value_width, key_value_heads * 2);
        let layer = config.init::<TestBackend>(&device).unwrap();
        let dims = |linear: &Projection<TestBackend>| linear.weight.val().dims();
        assert_eq!(dims(&layer.q_proj), [8, widths.query_width]);
        assert_eq!(dims(&layer.k_proj), [8, widths.key_value_width]);
        assert_eq!(dims(&layer.v_proj), [8, widths.key_value_width]);
        assert_eq!(dims(&layer.o_proj), [widths.query_width, 8]);
    }
}

/// Invalid configurations and projections fail with context.
#[test]
fn invalid_differential_layers_fail_with_context() {
    let base = DifferentialAttentionConfig::new(8, 4, 2, 2, 0);
    let cases = [
        (
            DifferentialAttentionConfig::new(8, 3, 1, 2, 0),
            "query_heads",
        ),
        (
            DifferentialAttentionConfig::new(8, 4, 3, 2, 0),
            "differential_attention",
        ),
        (
            DifferentialAttentionConfig::new(0, 4, 2, 2, 0),
            "differential_attention",
        ),
        (
            DifferentialAttentionConfig {
                lambda_init: f64::NAN,
                ..base.clone()
            },
            "lambda_init",
        ),
        (
            DifferentialAttentionConfig {
                norm_epsilon: 0.0,
                ..base.clone()
            },
            "norm_epsilon",
        ),
    ];
    for (config, field) in cases {
        let error = config.validate().unwrap_err().to_string();
        assert!(error.contains(field), "{error}");
    }
    let device = Default::default();
    let layer = base.init::<TestBackend>(&device).unwrap();
    let error = layer
        .project_self(Tensor::zeros([1, 2, 7], &device))
        .unwrap_err();
    assert!(error.to_string().contains("differential_attention.input"));
    let mut projection = layer
        .project_self(Tensor::zeros([1, 2, 8], &device))
        .unwrap();
    let valid = projection.clone();
    projection.key = projection.key.narrow(1, 0, 1);
    let error = layer.attend(projection, None, true).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("differential_attention.projection")
    );
    // Values must be `head_dim` wide; a wider value used to panic in the final reshape.
    let mut wide = valid.clone();
    wide.value = Tensor::cat(vec![wide.value.clone(), wide.value], 3);
    let error = layer.attend(wide, None, true).unwrap_err().to_string();
    assert!(
        error.contains("differential_attention.projection"),
        "{error}"
    );
    assert!(error.contains("[batch, 2, key, 2]"), "{error}");
    // An output gate would be silently dropped, so it is rejected.
    let mut gated = valid;
    gated.gate = Some(Tensor::zeros([1, 2, 8], &device));
    let error = layer.attend(gated, None, true).unwrap_err().to_string();
    assert!(
        error.contains("differential_attention.projection.gate"),
        "{error}"
    );
}

/// Each operand mismatch is reported by its own check, including a mask the kernel rejects.
///
/// The configuration rejects every non-finite or non-positive normalization
/// epsilon; projection rejects a key source of the wrong width or batch; and
/// `attend` names the projection when the query heads, query `head_dim`, or
/// value heads disagree with the layer, then forwards the attention kernel's
/// own mask error unchanged.
#[test]
fn differential_operand_mismatches_fail_with_context() {
    let base = DifferentialAttentionConfig::new(8, 4, 2, 2, 0);
    for norm_epsilon in [f64::NAN, f64::INFINITY, -1.0e-6] {
        let error = DifferentialAttentionConfig {
            norm_epsilon,
            ..base.clone()
        }
        .validate()
        .unwrap_err()
        .to_string();
        assert!(error.contains("norm_epsilon"), "{norm_epsilon}: {error}");
    }
    let device = Default::default();
    let layer = base.init::<TestBackend>(&device).unwrap();
    for source in [[1, 3, 7], [2, 3, 8]] {
        let error = layer
            .project(
                Tensor::zeros([1, 2, 8], &device),
                Tensor::zeros(source, &device),
            )
            .unwrap_err();
        assert!(
            matches!(&error, crate::Error::Shape { tensor, actual, .. }
                if tensor == "differential_attention.input"
                    && actual == &format!("query=[1, 2, 8], source={source:?}")),
            "{error:?}"
        );
    }
    let valid = layer
        .project_self(Tensor::zeros([1, 2, 8], &device))
        .unwrap();
    let mut fewer_query_heads = valid.clone();
    fewer_query_heads.query = fewer_query_heads.query.narrow(1, 0, 2);
    let mut wider_queries = valid.clone();
    wider_queries.query = Tensor::cat(vec![valid.query.clone(), valid.query.clone()], 3);
    let mut fewer_value_heads = valid.clone();
    fewer_value_heads.value = fewer_value_heads.value.narrow(1, 0, 1);
    for (case, projection) in [
        ("query heads", fewer_query_heads),
        ("query head_dim", wider_queries),
        ("value heads", fewer_value_heads),
    ] {
        let error = layer.attend(projection, None, true).unwrap_err();
        assert!(
            matches!(&error, crate::Error::Shape { tensor, .. }
                if tensor == "differential_attention.projection"),
            "{case}: {error:?}"
        );
    }
    // A mask for three keys cannot address two; the kernel's error is forwarded.
    let mask = Tensor::<TestBackend, 4, Bool>::from_bool(
        TensorData::new(vec![true; 6], [1, 1, 2, 3]),
        &device,
    );
    let error = layer.attend(valid, Some(mask), false).unwrap_err();
    assert!(
        matches!(&error, crate::Error::Shape { tensor, .. } if tensor == "attention.mask"),
        "{error:?}"
    );
}

/// Reduced-precision lambdas stay in the requested dtype, within one BF16 step of DiffLlama's order.
#[test]
fn reduced_precision_lambda_follows_the_reference_order() {
    use burn::tensor::bf16;

    let mut layer = reference_layer(2, AttentionPrecisionMode::BackendDefault);
    let to_bf16 = |parameter: &Param<Tensor<TestBackend, 1>>| {
        Param::from_tensor(parameter.val().cast(DType::BF16))
    };
    layer.lambda_q1 = to_bf16(&layer.lambda_q1);
    layer.lambda_k1 = to_bf16(&layer.lambda_k1);
    layer.lambda_q2 = to_bf16(&layer.lambda_q2);
    layer.lambda_k2 = to_bf16(&layer.lambda_k2);
    let lambda = layer.lambda(DType::BF16);
    assert_eq!(lambda.dtype(), DType::BF16);
    let actual = lambda.cast(DType::F32).into_data().to_vec::<f32>().unwrap()[0];
    // Host reference: round inputs and products to BF16, then sum and exponentiate in F32.
    let round = |value: f32| bf16::from_f32(value).to_f32();
    let term = |query: [f32; 2], key: [f32; 2]| {
        let sum: f32 = (0..2)
            .map(|index| round(round(query[index]) * round(key[index])))
            .sum();
        round(sum.exp())
    };
    let expected = round(
        term([0.3, -0.2], [0.5, 0.4]) - term([-0.1, 0.6], [0.2, -0.3])
            + round(depth_lambda_init(1) as f32),
    );
    assert!((actual - expected).abs() <= 8e-3, "{actual} vs {expected}");
}

/// Differential attention runs in F16 and BF16 within documented tolerances of F32.
///
/// Tolerances are two units in the last place of each dtype at unit scale
/// (`2^-9` for F16, `2^-6` for BF16); the output is O(0.1), so these bound the
/// accumulated rounding of projections, both maps, and the pair norm.
#[test]
fn differential_attention_tracks_f32_in_reduced_precision() {
    let device = Default::default();
    let hidden = Tensor::<TestBackend, 3>::from_data(
        TensorData::new(values(24, 9, 0.1), [1, 3, 8]),
        &device,
    );
    for precision in [
        AttentionPrecisionMode::BackendDefault,
        AttentionPrecisionMode::EagerFp32Softmax,
    ] {
        let layer = reference_layer(2, precision);
        let expected = layer
            .attend(layer.project_self(hidden.clone()).unwrap(), None, true)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        for (dtype, tolerance) in [
            (DType::F16, 2.0_f32.powi(-9)),
            (DType::BF16, 2.0_f32.powi(-6)),
        ] {
            let reduced = cast_layer(reference_layer(2, precision), dtype);
            let output = reduced
                .attend(
                    reduced.project_self(hidden.clone().cast(dtype)).unwrap(),
                    None,
                    true,
                )
                .unwrap();
            assert_eq!(output.dtype(), dtype);
            let output = output.cast(DType::F32).into_data().to_vec::<f32>().unwrap();
            for (actual, expected) in output.iter().zip(&expected) {
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "{precision:?} {dtype:?}: {actual} vs {expected}"
                );
            }
        }
    }
}

/// Casts every floating parameter of a differential layer to `dtype`.
fn cast_layer(
    mut layer: DifferentialAttention<TestBackend>,
    dtype: DType,
) -> DifferentialAttention<TestBackend> {
    for linear in [
        &mut layer.q_proj,
        &mut layer.k_proj,
        &mut layer.v_proj,
        &mut layer.o_proj,
    ] {
        linear.weight = Param::from_tensor(linear.weight.val().cast(dtype));
    }
    for lambda in [
        &mut layer.lambda_q1,
        &mut layer.lambda_k1,
        &mut layer.lambda_q2,
        &mut layer.lambda_k2,
    ] {
        *lambda = Param::from_tensor(lambda.val().cast(dtype));
    }
    layer
}

/// All four lambda vectors and the projections receive gradients.
#[cfg(feature = "autodiff")]
#[test]
fn differential_attention_is_trainable() {
    use burn::backend::Autodiff;
    /// Differentiable CPU backend for the differential-attention gradient smoke test.
    type Ad = Autodiff<TestBackend>;
    let device = Default::default();
    let layer = DifferentialAttentionConfig::new(8, 4, 2, 2, 1)
        .init::<Ad>(&device)
        .unwrap();
    let hidden =
        Tensor::<Ad, 3>::from_data(TensorData::new(values(24, 9, 0.1), [1, 3, 8]), &device);
    let output = layer
        .attend(layer.project_self(hidden).unwrap(), None, true)
        .unwrap();
    let gradients = (output.clone() * output).sum().backward();
    for parameter in [
        &layer.lambda_q1,
        &layer.lambda_k1,
        &layer.lambda_q2,
        &layer.lambda_k2,
    ] {
        assert!(parameter.grad(&gradients).is_some());
    }
    assert!(layer.q_proj.weight.grad(&gradients).is_some());
}

/// The matrices of all heads give the layer's output, although pairs lie side by side in it.
///
/// With a single token every attention map is one, so a pair's context is `(1 - lambda)`
/// times its two values, which leaves nothing but the matrices to compare.
#[test]
fn weights_reproduce_the_layer_head_by_head() {
    for (key_value_heads, bias) in [(4, false), (2, true), (1, false)] {
        let mut config = DifferentialAttentionConfig::new(8, 4, key_value_heads, 3, 1);
        (config.lambda_init, config.bias) = (0.4, bias);
        let attention = config.init::<TestBackend>(&Default::default()).unwrap();
        let attention = crate::models::shared::weight_conformance::varied_parameters(attention, 3);
        let weights = attention.weights().unwrap();
        assert_eq!(weights.heads(), 4);
        assert_eq!(weights.output.dims(), [4, 3, 8]);
        assert_eq!(weights.output_bias.is_some(), bias);

        let input = crate::projection::test_support::matrix::<TestBackend>(1, 8, 0.4);
        let row = |matrices: &Tensor<TestBackend, 3>, head: usize| {
            matrices.clone().narrow(0, head, 1).squeeze_dim::<2>(0)
        };
        let value = |head: usize| {
            let shared = weights.key_value_head(head).unwrap();
            let value = input.clone().matmul(row(&weights.value, shared));
            match &weights.value_bias {
                Some(bias) => value + bias.clone().narrow(0, shared, 1),
                None => value,
            }
        };
        let factor = (1.0 - attention.lambda(DType::F32).into_scalar()) as f64;
        let mut expected = match &weights.output_bias {
            Some(bias) => bias.clone().unsqueeze::<2>(),
            None => Tensor::zeros([1, 8], &input.device()),
        };
        for head in 0..2 {
            let pair = [head, head + 2];
            let contexts = pair.map(|head| value(head) * factor);
            let both = Tensor::cat(contexts.to_vec(), 1);
            let divisor = (both.clone() * both).mean_dim(1) + attention.norm_epsilon;
            for (head, context) in pair.into_iter().zip(contexts) {
                let context = context / divisor.clone().sqrt() * (1.0 - attention.lambda_init);
                expected = expected + context.matmul(row(&weights.output, head));
            }
        }
        let projection = attention.project_self(input.unsqueeze_dim(1)).unwrap();
        let output = attention.attend(projection, None, true).unwrap();
        let gap = (output.squeeze_dim::<2>(1) - expected).abs().max();
        assert!(
            gap.into_scalar() < 1e-5,
            "{key_value_heads} key/value heads"
        );
    }
}
