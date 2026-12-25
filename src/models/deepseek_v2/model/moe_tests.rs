//! Routing-policy mapping, NaN safety, and auxiliary-loss oracles for DeepSeek MoE.
//!
//! Model-level routing parity with Hugging Face lives in `reference_tests.rs`;
//! these tests pin the configuration-to-policy map, the official auxiliary
//! loss values (`goldens.rs`), padding and inactive-row semantics, and a
//! property test against an F64 host transcription of the loss equations.

use burn::{
    backend::Flex,
    module::ModuleMapper,
    tensor::{Bool, Tensor, TensorData, Tolerance},
};
use proptest::prelude::*;
use serde_json::json;

use super::super::{goldens, tests_support};
use super::*;
use crate::models::{
    config::{ConfigLoadError, ModelConfig, Validate},
    deepseek_v2::{DeepseekScoringFunction, DeepseekTopKMethod},
    shared::test_support::deterministic_parameters,
};

/// Deterministic F32 CPU backend with I32 indices.
type TestBackend = Flex<f32, i32>;

/// Relative tolerance of F32 loss reductions against the F64/PyTorch oracles.
const LOSS_TOLERANCE: f32 = 2e-6;

/// Builds `[batch, sequence, experts]` logits from row-major values.
fn logits(values: &[f32], shape: [usize; 3]) -> Tensor<TestBackend, 3> {
    Tensor::from_data(TensorData::new(values.to_vec(), shape), &Default::default())
}

/// Builds `[batch, sequence, K]` expert IDs from row-major values.
fn selections(values: &[i64], shape: [usize; 3]) -> Tensor<TestBackend, 3, Int> {
    Tensor::from_data(TensorData::new(values.to_vec(), shape), &Default::default())
}

/// Builds a `true == valid` token mask.
fn token_mask(values: Vec<bool>, shape: [usize; 2]) -> TokenMask<TestBackend> {
    TokenMask::new(Tensor::<TestBackend, 2, Bool>::from_data(
        TensorData::new(values, shape),
        &Default::default(),
    ))
}

/// Reads a one-element loss.
fn scalar(loss: Tensor<TestBackend, 1>) -> f32 {
    loss.into_data().to_vec::<f32>().unwrap()[0]
}

/// Asserts `actual` is within the relative loss tolerance of `expected`.
fn assert_loss(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() <= LOSS_TOLERANCE * expected.abs().max(1.0),
        "loss {actual} differs from {expected}"
    );
}

/// The three referenced scoring/selection pairs map onto exact shared policies.
#[test]
fn routing_policies_follow_the_pinned_references() {
    let mut config = tests_support::tiny_config();
    let lite = router_config(&config).unwrap();
    assert_eq!(lite.policy.scoring, RouterScoring::Softmax);
    assert_eq!(lite.policy.selection, ExpertSelection::Greedy);
    assert!(!lite.policy.correction_bias);
    assert_eq!(lite.policy.projection, RouterProjectionPrecision::Fp32);
    assert!(!lite.renormalize_selected);
    assert_eq!(lite.routed_scale, config.routed_scaling_factor);

    // V2 renormalizes a multi-expert mixture and then drops the routed scale.
    config.norm_topk_prob = true;
    config.routed_scaling_factor = 3.0;
    let normalized = router_config(&config).unwrap();
    assert!(normalized.renormalize_selected);
    assert_eq!(normalized.routed_scale, 1.0);
    assert_eq!(
        normalized.policy.denominator,
        RenormalizationDenominator::PlusEpsilon(1e-20)
    );

    let grouped = router_config(&tests_support::reference_v2_config()).unwrap();
    assert_eq!(
        grouped.policy.selection,
        ExpertSelection::GroupLimited(GroupLimitedSelection {
            groups: 4,
            top_groups: 2,
            group_score: GroupScore::Max,
            pruned_score: PrunedExpertScore::Zero,
        })
    );
    assert_eq!(grouped.routed_scale, 1.5);

    // V3 always applies the routed scale, also after renormalization.
    let v3 = router_config(&tests_support::reference_v3_config()).unwrap();
    assert_eq!(v3.policy.scoring, RouterScoring::Sigmoid);
    assert!(v3.policy.correction_bias);
    assert!(v3.renormalize_selected);
    assert_eq!(v3.routed_scale, 2.5);
    assert!(matches!(
        v3.policy.selection,
        ExpertSelection::GroupLimited(GroupLimitedSelection {
            group_score: GroupScore::TopTwoSum,
            pruned_score: PrunedExpertScore::NegativeInfinity,
            ..
        })
    ));
}

/// Three `noaux_tc` decisions agree with values computed from DeepSeek-V3's equations.
///
/// The expected experts and weights come from a separate NumPy program in F64.
/// Each case has twelve experts in three groups:
///
/// 1. Two good experts beat one very good expert, so a group counts by its two
///    best scores and not by the best one.
/// 2. Every corrected score is negative. Regression: experts of the rejected
///    groups scored 0 as in Transformers 5.2.0, and experts 4, 5, and 6 won
///    against the eligible experts 0, 1, and 2.
/// 3. The correction bias decides who is selected, but the weights come from
///    the scores without it.
#[test]
fn noaux_decisions_match_independent_values() {
    /// Logits, bias, eligible groups, and the expected experts with their weights.
    type Case = ([f32; 12], [f32; 12], usize, &'static [i64], &'static [f32]);
    let cases: [Case; 3] = [
        (
            [
                1.386_294_4,
                1.265_666_4,
                -3.891_820_3,
                -3.476_098_7,
                0.0,
                0.080_042_71,
                0.040_005_335,
                -0.040_005_335,
                2.944_439,
                -2.197_224_6,
                -3.178_053_8,
                -2.944_439,
            ],
            [0.0; 12],
            1,
            &[0, 1],
            &[1.265_822_8, 1.234_177_2],
        ),
        (
            [
                0.0,
                -0.080_042_71,
                -0.847_297_87,
                -1.098_612_3,
                -1.386_294_4,
                -1.450_010_2,
                -1.516_347_5,
                -1.585_627_3,
                -0.405_465_1,
                -0.447_312_2,
                -0.489_548_23,
                -0.532_216_8,
            ],
            [-0.6; 12],
            1,
            &[0, 1, 2],
            &[0.976_562_5, 0.937_5, 0.585_937_5],
        ),
        (
            [
                0.0,
                -0.847_297_87,
                2.197_224_6,
                -2.197_224_6,
                -0.847_297_87,
                0.200_670_7,
                -2.197_224_6,
                -2.197_224_6,
                -0.847_297_87,
                -1.734_601_1,
                -0.200_670_7,
                -1.386_294_4,
            ],
            [
                0.4, -0.1, -0.2, 0.0, 0.3, 0.1, -0.05, 0.05, 0.0, 0.1, -0.1, 0.2,
            ],
            2,
            &[0, 2, 5],
            &[0.641_025_6, 1.153_846_1, 0.705_128_2],
        ),
    ];
    let device = Default::default();
    for (index, (logits, bias, top_groups, experts, weights)) in cases.into_iter().enumerate() {
        let router = router_config(&DeepseekV2Config {
            n_routed_experts: 12,
            n_group: Some(3),
            topk_group: Some(top_groups),
            num_experts_per_tok: experts.len(),
            ..tests_support::reference_v3_config()
        })
        .unwrap();
        let decision = router
            .route(
                Tensor::<TestBackend, 2>::from_data([logits], &device),
                Some(Tensor::from_data(bias, &device)),
            )
            .unwrap();
        let chosen = decision.experts.into_data().convert::<i64>();
        let chosen = chosen.to_vec::<i64>().unwrap();
        let given = decision.weights.into_data().to_vec::<f32>().unwrap();
        let mut pairs: Vec<_> = chosen.into_iter().zip(given).collect();
        pairs.sort_by_key(|&(expert, _)| expert);
        for ((expert, weight), (&wanted, &value)) in pairs.iter().zip(experts.iter().zip(weights)) {
            assert_eq!(*expert, wanted, "case {index}: {pairs:?}");
            assert!((weight - value).abs() <= 1e-6, "case {index}: {pairs:?}");
        }
    }
}

/// Rounds every parameter of a module to one dtype.
struct RoundedTo(
    /// The dtype.
    DType,
);

impl ModuleMapper<TestBackend> for RoundedTo {
    /// Rounds one parameter.
    fn map_float<const D: usize>(
        &mut self,
        param: Param<Tensor<TestBackend, D>>,
    ) -> Param<Tensor<TestBackend, D>> {
        param.map(|tensor| tensor.cast(self.0))
    }
}

/// Builds a V3 block in `dtype` that gives one token four chosen logits, and that token.
///
/// The token is the first unit vector, so its logits are the first row of the
/// router matrix. The four experts form one group. The other parameters are
/// fixed random numbers. The correction bias stays in F32, as in a loaded model.
fn block_with_logits(
    logits: [f32; 4],
    bias: [f32; 4],
    dtype: DType,
    choice: DeepseekV2Config,
) -> (DeepseekV2Moe<TestBackend>, Tensor<TestBackend, 3>) {
    let device = Default::default();
    let config = DeepseekV2Config {
        n_routed_experts: 4,
        n_group: Some(1),
        topk_group: Some(1),
        ..choice
    };
    config.validate().unwrap();
    let width = config.hidden_size;
    let mut router = vec![0.0; width * 4];
    router[..4].copy_from_slice(&logits);
    let mut block = DeepseekV2Moe::<TestBackend>::init(&config, &device).unwrap();
    block = deterministic_parameters(block, 211);
    block.routed.router.weight = Param::from_tensor(Tensor::from_data(
        TensorData::new(router, [width, 4]),
        &device,
    ));
    let mut block = block.map(&mut RoundedTo(dtype));
    block.routed.correction_bias = Some(Param::from_tensor(Tensor::from_floats(bias, &device)));
    let mut token = vec![0.0; width];
    token[0] = 1.0;
    let token = Tensor::<TestBackend, 1>::from_floats(token.as_slice(), &device)
        .cast(dtype)
        .reshape([1, 1, width]);
    (block, token)
}

/// The logistic function in F64.
fn sigmoid(logit: f32) -> f64 {
    1.0 / (1.0 + (-f64::from(logit)).exp())
}

/// A single V3 expert is weighted by its own score times the routed scale.
///
/// Both V3 references compute this if `norm_topk_prob` is false. The correction
/// bias chooses expert 0, which scores 0.5, before expert 1, which scores 0.9.
/// The weight is therefore `0.5 * 2.5`. It would be 2.5 if a single expert were
/// renormalized, and 2.25 if the corrected score were its weight.
#[test]
fn a_single_v3_expert_is_weighted_by_its_own_score() {
    let (block, token) = block_with_logits(
        [0.0, 2.197_224_6, -0.847_297_87, -1.386_294_4],
        [0.4, -0.2, 0.0, 0.1],
        DType::F32,
        DeepseekV2Config {
            num_experts_per_tok: 1,
            norm_topk_prob: false,
            ..tests_support::reference_v3_config()
        },
    );
    let output = block.forward(token.clone()).unwrap();
    assert_eq!(output.routed.expert_token_counts, [1, 0, 0, 0]);
    let weights = output.routed.selected_weights.into_data();
    let weight = weights.to_vec::<f32>().unwrap()[0];
    assert!((weight - 1.25).abs() < 1e-6, "{weight}");

    let row = token.clone().reshape([1, 8]);
    let routed = block.routed.routed[0].forward(row).unwrap() * 1.25;
    let shared = block.shared_experts.forward(token).unwrap();
    output.hidden_state.into_data().assert_approx_eq::<f32>(
        &(routed.reshape([1, 1, 8]) + shared).into_data(),
        Tolerance::absolute(1e-6),
    );
}

/// In half precision only the finished mixture is rounded, once.
///
/// DeepSeek's `moe_infer` converts each expert's output to the F32 of the
/// routing weights, sums the weighted outputs, and rounds the sum. The
/// correction bias stays in F32 too. The expected values repeat these steps one
/// by one, and the inputs make two mistakes visible:
///
/// * Experts 2 and 3 have equal scores, and their biases differ by less than
///   half precision can tell. A rounded bias would choose expert 2 instead of 3.
/// * Expert 3 returns the negated output of expert 1, and their weights differ
///   by 0.0005. The sum is small, and adding rounded products would miss it.
#[test]
fn half_precision_mixtures_are_summed_in_f32_and_rounded_once() {
    let logits = [0.0, 0.0008, 0.0, 0.0];
    let bias = [-0.3, 0.3, 0.1234, 0.123_42];
    for dtype in [DType::F16, DType::BF16] {
        let (mut block, token) = block_with_logits(
            logits,
            bias,
            dtype,
            DeepseekV2Config {
                num_experts_per_tok: 2,
                norm_topk_prob: false,
                ..tests_support::reference_v3_config()
            },
        );
        let mut negated = block.routed.routed[1].clone();
        negated.down_proj.weight = Param::from_tensor(negated.down_proj.weight.val().neg());
        block.routed.routed[3] = negated;

        let output = block.forward(token.clone()).unwrap();
        assert_eq!(output.routed.expert_token_counts, [0, 1, 0, 1], "{dtype:?}");
        let weights = output.routed.selected_weights.clone();
        assert_eq!(weights.dtype(), DType::F32);
        let weights = weights.into_data().to_vec::<f32>().unwrap();
        for (weight, logit) in weights.iter().zip([logits[1], logits[3]]) {
            let expected = 2.5 * sigmoid(logit);
            assert!((f64::from(*weight) - expected).abs() < 1e-5, "{weights:?}");
        }

        let row = token.clone().reshape([1, 8]);
        let outputs = [1, 3].map(|expert: usize| {
            let output = block.routed.routed[expert].forward(row.clone()).unwrap();
            assert_eq!(output.dtype(), dtype);
            output
        });
        let sum = outputs[0].clone().cast(DType::F32) * weights[0]
            + outputs[1].clone().cast(DType::F32) * weights[1];
        let routed = sum.cast(dtype).reshape([1, 1, 8]);
        assert_eq!(
            output.routed.hidden_state.to_data(),
            routed.to_data(),
            "{dtype:?}"
        );
        let shared = block.shared_experts.forward(token).unwrap();
        assert_eq!(
            output.hidden_state.into_data(),
            (routed.clone() + shared).into_data(),
            "{dtype:?}"
        );

        // The two mistakes are far larger than the rounding of the result.
        let biases = Tensor::<TestBackend, 1>::from_floats(bias, &Default::default())
            .cast(dtype)
            .into_data()
            .iter::<f32>()
            .collect::<Vec<_>>();
        assert_eq!(biases[2], biases[3], "{dtype:?} must not tell them apart");
        let rounded_products = outputs[0].clone() * weights[0] + outputs[1].clone() * weights[1];
        let error = largest(rounded_products.reshape([1, 1, 8]) - routed.clone());
        let size = largest(routed);
        assert!(error > 0.05 * size, "{dtype:?}: {error} of {size}");
    }
}

/// Returns the largest absolute value of a tensor.
fn largest(tensor: Tensor<TestBackend, 3>) -> f32 {
    tensor
        .cast(DType::F32)
        .abs()
        .max()
        .into_data()
        .to_vec()
        .unwrap()[0]
}

/// Reads the tiny grouped topology of the V2 golden with other routing keys.
///
/// Both group keys are removed before `routing` is added, so a key missing from
/// `routing` is missing from the file.
fn read_with_routing(
    routing: serde_json::Value,
) -> std::result::Result<DeepseekV2Config, ConfigLoadError> {
    let mut document = serde_json::to_value(tests_support::reference_v2_config()).unwrap();
    let keys = document.as_object_mut().unwrap();
    keys.remove("n_group").unwrap();
    keys.remove("topk_group").unwrap();
    keys.extend(routing.as_object().unwrap().clone());
    DeepseekV2Config::from_json_str(&document.to_string())
}

/// Greedy routing reads no groups, so a file may write `null` for them or leave them out.
///
/// Transformers 5.2.0 defaults both keys to `None`, saves that as `null`, and
/// reads them only in the `group_limited_greedy` branch of
/// `DeepseekV2Moe.route_tokens_to_experts`. Its greedy logits are bit-identical
/// for `None`, for one group, for four groups, and for a `topk_group` without
/// an `n_group`. Regressions: `null` was a parse error, so a model saved from
/// that class could not be loaded, and a `topk_group` stated alone was refused
/// for exceeding an `n_group` that the file does not state.
#[test]
fn greedy_routing_accepts_files_without_groups() {
    let one_group = read_with_routing(json!({
        "topk_method": "greedy", "n_group": 1, "topk_group": 1,
    }))
    .unwrap();
    let expected = router_config(&one_group).unwrap();
    assert_eq!(expected.policy.selection, ExpertSelection::Greedy);
    for routing in [
        json!({"topk_method": "greedy", "n_group": null, "topk_group": null}),
        json!({"topk_method": "greedy"}),
        json!({"topk_method": "greedy", "n_group": 4, "topk_group": null}),
        json!({"topk_method": "greedy", "topk_group": 2}),
        json!({"topk_method": "greedy", "n_group": null, "topk_group": 9}),
    ] {
        let config =
            read_with_routing(routing.clone()).unwrap_or_else(|error| panic!("{routing}: {error}"));
        assert_eq!(router_config(&config).unwrap(), expected, "{routing}");
        let saved = serde_json::to_string(&config).unwrap();
        assert_eq!(
            DeepseekV2Config::from_json_str(&saved).unwrap(),
            config,
            "{routing}"
        );
    }
}

/// Groups that a greedy file does state must still make sense.
///
/// Greedy selection would run either way. But selecting zero groups, or more
/// groups than the file says there are, is a mistake, and the same numbers
/// would fail as soon as the file switched to a group-limited method.
#[test]
fn greedy_routing_still_checks_the_groups_it_is_given() {
    for (routing, reason) in [
        (
            json!({"n_group": 2, "topk_group": 4}),
            "cannot exceed n_group",
        ),
        (json!({"n_group": 2, "topk_group": 0}), "must be nonzero"),
        (json!({"n_group": null, "topk_group": 0}), "must be nonzero"),
        (json!({"topk_group": 0}), "must be nonzero"),
    ] {
        let mut keys = routing.clone();
        keys["topk_method"] = json!("greedy");
        let error = read_with_routing(keys).expect_err("the stated groups are invalid");
        let ConfigLoadError::Validation(error) = error else {
            panic!("{routing}: the file parses, so this must be a validation error: {error}");
        };
        assert_eq!(
            (error.field, error.reason.as_str()),
            ("topk_group", reason),
            "{routing}"
        );
    }
}

/// Group-limited routing without its groups is refused, naming the missing key.
///
/// The reference raises a `TypeError` for `None` here, so there is no result
/// to reproduce. Regression: an absent key took the single group of the
/// V2-Lite preset, which silently turned group-limited routing into plain
/// greedy routing over all experts.
#[test]
fn group_limited_routing_requires_its_groups() {
    for (routing, field) in [
        (json!({}), "n_group"),
        (json!({"n_group": null, "topk_group": null}), "n_group"),
        (json!({"topk_group": 2}), "n_group"),
        (json!({"n_group": 4}), "topk_group"),
        (json!({"n_group": 4, "topk_group": null}), "topk_group"),
    ] {
        for (method, scoring) in [("group_limited_greedy", "softmax"), ("noaux_tc", "sigmoid")] {
            let mut keys = routing.clone();
            keys["topk_method"] = json!(method);
            keys["scoring_func"] = json!(scoring);
            let error = read_with_routing(keys.clone())
                .expect_err("group-limited routing cannot select without groups");
            let ConfigLoadError::Validation(error) = error else {
                panic!("{keys}: the file parses, so this must be a validation error: {error}");
            };
            assert_eq!(error.field, field, "{keys}");
            assert_eq!(
                error.reason, "is required by group-limited expert selection",
                "{keys}"
            );
        }
    }
}

/// Scoring/selection pairs without a reference implementation fail at initialization.
#[test]
fn unreferenced_routing_combinations_are_rejected() {
    for (scoring, method) in [
        (
            DeepseekScoringFunction::Softmax,
            DeepseekTopKMethod::NoAuxTc,
        ),
        (DeepseekScoringFunction::Sigmoid, DeepseekTopKMethod::Greedy),
        (
            DeepseekScoringFunction::Sigmoid,
            DeepseekTopKMethod::GroupLimitedGreedy,
        ),
    ] {
        let mut config = tests_support::tiny_config();
        config.scoring_func = scoring;
        config.topk_method = method;
        let error = DeepseekV2Moe::<TestBackend>::init(&config, &Default::default()).unwrap_err();
        assert!(
            matches!(&error, Error::BackendCapability(message) if message.contains("no reference implementation")),
            "{scoring:?}/{method:?}: {error}"
        );
    }
}

/// `noaux_tc` allocates the frozen F32 selection bias; other policies have none.
#[test]
fn noaux_routing_allocates_a_frozen_f32_correction_bias() {
    let device = Default::default();
    let v3 =
        DeepseekV2Moe::<TestBackend>::init(&tests_support::reference_v3_config(), &device).unwrap();
    let bias = v3.routed.correction_bias.as_ref().expect("noaux_tc bias");
    assert_eq!(bias.val().dims(), [8]);
    assert_eq!(bias.val().dtype(), DType::F32);
    assert!(!bias.is_require_grad());
    let lite = DeepseekV2Moe::<TestBackend>::init(&tests_support::tiny_config(), &device).unwrap();
    assert!(lite.routed.correction_bias.is_none());
}

/// Equal scores pick the lowest-indexed groups and experts on every backend.
#[test]
fn group_limited_ties_resolve_to_the_smallest_ids() {
    let router = router_config(&tests_support::reference_v2_config()).unwrap();
    let decision = router
        .route(
            Tensor::<TestBackend, 2>::zeros([1, 8], &Default::default()),
            None,
        )
        .unwrap();
    let ids = decision
        .experts
        .into_data()
        .convert::<i64>()
        .to_vec::<i64>()
        .unwrap();
    assert_eq!(ids, [0, 1, 2]);
}

/// NaN router scores are contextual errors, never out-of-range expert indices (DSV-4).
#[test]
fn nan_router_scores_are_contextual_errors() {
    let device = Default::default();
    for config in [
        tests_support::tiny_config(),
        tests_support::reference_v2_config(),
        tests_support::reference_v3_config(),
    ] {
        let moe = DeepseekV2Moe::<TestBackend>::init(&config, &device).unwrap();
        let mut values = vec![0.25_f32; 2 * 8];
        values[8] = f32::NAN;
        let input =
            Tensor::<TestBackend, 3>::from_data(TensorData::new(values, [1, 2, 8]), &device);
        let error = moe.forward(input).unwrap_err();
        assert!(
            matches!(&error, Error::Shape { tensor, .. } if tensor == "moe.router_scores"),
            "{error}"
        );
        assert!(error.to_string().contains("flattened token 1"), "{error}");
    }
}

/// Both loss forms reproduce the official `MoEGate` values on the HF golden routes.
#[test]
fn auxiliary_losses_match_the_pinned_reference() {
    let router = logits(&goldens::V2_ROUTER_LOGITS, [2, 6, 8]);
    let ids = selections(&goldens::V2_IDS_SORTED, [2, 6, 3]);
    for sequence_wise in [true, false] {
        let row = scalar(
            auxiliary_loss(
                router.clone().narrow(0, 0, 1),
                ids.clone().narrow(0, 0, 1),
                None,
                RouterScoring::Softmax,
                sequence_wise,
            )
            .unwrap(),
        );
        assert_loss(row, goldens::AUX_ROW0);
    }
    let mask = token_mask(
        [[true; 6], [false, false, true, true, true, true]].concat(),
        [2, 6],
    );
    let padded = |sequence_wise| {
        scalar(
            auxiliary_loss(
                router.clone(),
                ids.clone(),
                Some(&mask),
                RouterScoring::Softmax,
                sequence_wise,
            )
            .unwrap(),
        )
    };
    assert_loss(padded(true), goldens::AUX_PADDED_SEQUENCE);
    assert_loss(padded(false), goldens::AUX_PADDED_GLOBAL);
}

/// The global loss is the reference value, not `K` times it (DSV-2 regression).
///
/// The shared Qwen/Mixtral loss sums assignment means over the `K` slots,
/// which is exactly `K` times DeepSeek's `one_hot(topk_idx).mean(0)` form.
#[test]
fn global_auxiliary_loss_is_not_scaled_by_top_k() {
    let router = logits(&goldens::V2_ROUTER_LOGITS, [2, 6, 8]);
    let ids = selections(&goldens::V2_IDS_SORTED, [2, 6, 3]);
    let deepseek = scalar(
        auxiliary_loss(
            router.clone(),
            ids.clone(),
            None,
            RouterScoring::Softmax,
            false,
        )
        .unwrap(),
    );
    let shared = scalar(crate::moe::load_balancing_loss(router, ids, None).unwrap());
    assert_loss(shared, 3.0 * deepseek);
    assert!(
        (shared - deepseek).abs() > 1.0,
        "the regression must be observable"
    );
}

/// Describes the choice of `experts` by the scores `logits`.
fn routes(
    logits: &Tensor<TestBackend, 3>,
    experts: &Tensor<TestBackend, 3, Int>,
) -> Routes<TestBackend> {
    Routes {
        logits: logits.clone(),
        experts: experts.clone(),
    }
}

/// Diagnostics scale the loss by `aux_loss_alpha` and keep logits unchanged.
#[test]
fn router_diagnostics_apply_alpha_and_requested_outputs() {
    let config = tests_support::reference_v2_config();
    let router = logits(&goldens::V2_ROUTER_LOGITS, [2, 6, 8]).narrow(0, 0, 1);
    let ids = selections(&goldens::V2_IDS_SORTED, [2, 6, 3]).narrow(0, 0, 1);
    let options = ForwardOptions {
        router_logits: true,
        auxiliary_losses: true,
        ..ForwardOptions::default()
    };
    let diagnostics = router_diagnostics(routes(&router, &ids), None, &options, &config).unwrap();
    assert_loss(
        scalar(diagnostics.load_balancing_loss.unwrap()),
        goldens::AUX_ROW0 * config.aux_loss_alpha as f32,
    );
    assert_eq!(diagnostics.logits.unwrap().dims(), [1, 6, 8]);
    let quiet = router_diagnostics(
        routes(&router, &ids),
        None,
        &ForwardOptions::default(),
        &config,
    )
    .unwrap();
    assert!(quiet.logits.is_none() && quiet.load_balancing_loss.is_none());
}

/// Fully masked (finished) rows neither contribute nor dilute the per-row mean.
#[test]
fn inactive_rows_do_not_dilute_the_sequence_loss() {
    let router = logits(&goldens::V2_ROUTER_LOGITS, [2, 6, 8]);
    let ids = selections(&goldens::V2_IDS_SORTED, [2, 6, 3]);
    let mask = token_mask([[true; 6], [false; 6]].concat(), [2, 6]);
    let loss =
        scalar(auxiliary_loss(router, ids, Some(&mask), RouterScoring::Softmax, true).unwrap());
    assert_loss(loss, goldens::AUX_ROW0);
}

/// Non-finite scores at padded tokens cannot poison the loss.
#[test]
fn padded_non_finite_scores_are_ignored() {
    let mut values = goldens::V2_ROUTER_LOGITS.to_vec();
    values[6 * 8] = f32::NAN;
    values[7 * 8 + 3] = f32::INFINITY;
    let mask = token_mask(
        [[true; 6], [false, false, true, true, true, true]].concat(),
        [2, 6],
    );
    let loss = scalar(
        auxiliary_loss(
            logits(&values, [2, 6, 8]),
            selections(&goldens::V2_IDS_SORTED, [2, 6, 3]),
            Some(&mask),
            RouterScoring::Softmax,
            true,
        )
        .unwrap(),
    );
    assert_loss(loss, goldens::AUX_PADDED_SEQUENCE);
}

/// Mismatched or empty inputs are shape errors.
#[test]
fn auxiliary_loss_rejects_inconsistent_shapes() {
    let router = logits(&[0.0; 8], [1, 2, 4]);
    let error = auxiliary_loss(
        router.clone(),
        selections(&[0, 1, 2], [1, 3, 1]),
        None,
        RouterScoring::Softmax,
        true,
    )
    .unwrap_err();
    assert!(matches!(error, Error::Shape { tensor, .. } if tensor == "deepseek_v2.router_aux"));
    let error = auxiliary_loss(
        router,
        selections(&[0, 1], [1, 2, 1]),
        Some(&token_mask(vec![true; 3], [1, 3])),
        RouterScoring::Softmax,
        true,
    )
    .unwrap_err();
    assert!(
        matches!(error, Error::Shape { tensor, .. } if tensor == "deepseek_v2.router_aux.mask")
    );
}

/// F64 host transcription of the module equations.
fn host_loss(
    router: &[f32],
    ids: &[i64],
    valid: &[bool],
    [batch, sequence, experts, top_k]: [usize; 4],
    scoring: RouterScoring,
    sequence_wise: bool,
) -> f64 {
    let probability = |token: usize| -> Vec<f64> {
        let row = &router[token * experts..(token + 1) * experts];
        match scoring {
            RouterScoring::Softmax => {
                let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let exps = row
                    .iter()
                    .map(|&z| (z as f64 - peak).exp())
                    .collect::<Vec<_>>();
                let sum: f64 = exps.iter().sum();
                exps.iter().map(|e| e / sum).collect()
            }
            RouterScoring::Sigmoid => {
                let scores = row
                    .iter()
                    .map(|&z| 1.0 / (1.0 + (-(z as f64)).exp()))
                    .collect::<Vec<_>>();
                let sum: f64 = scores.iter().sum();
                scores.iter().map(|s| s / sum).collect()
            }
        }
    };
    let mut counts = vec![vec![0.0_f64; experts]; batch];
    let mut mass = vec![vec![0.0_f64; experts]; batch];
    let mut tokens = vec![0.0_f64; batch];
    for b in 0..batch {
        for t in 0..sequence {
            let token = b * sequence + t;
            if !valid[token] {
                continue;
            }
            tokens[b] += 1.0;
            for slot in 0..top_k {
                counts[b][ids[token * top_k + slot] as usize] += 1.0;
            }
            for (e, p) in probability(token).into_iter().enumerate() {
                mass[b][e] += p;
            }
        }
    }
    let (e, k) = (experts as f64, top_k as f64);
    if sequence_wise {
        let active: Vec<usize> = (0..batch).filter(|&b| tokens[b] > 0.0).collect();
        let total: f64 = active
            .iter()
            .map(|&b| {
                (0..experts)
                    .map(|x| counts[b][x] * e / (tokens[b] * k) * mass[b][x] / tokens[b])
                    .sum::<f64>()
            })
            .sum();
        total / active.len().max(1) as f64
    } else {
        let all: f64 = tokens.iter().sum::<f64>().max(1.0);
        (0..experts)
            .map(|x| {
                let count: f64 = (0..batch).map(|b| counts[b][x]).sum();
                let p: f64 = (0..batch).map(|b| mass[b][x]).sum();
                count * e / (all * k) * p / all
            })
            .sum()
    }
}

/// Strategy for a loss case: geometry, logits, distinct routes, and validity.
fn loss_case() -> impl Strategy<Value = ([usize; 4], Vec<f32>, Vec<i64>, Vec<bool>)> {
    (1usize..=3, 1usize..=4, 2usize..=6)
        .prop_flat_map(|(batch, sequence, experts)| {
            (1usize..=experts).prop_flat_map(move |top_k| {
                let tokens = batch * sequence;
                (
                    Just([batch, sequence, experts, top_k]),
                    proptest::collection::vec(-4.0_f32..4.0, tokens * experts),
                    proptest::collection::vec(
                        Just((0..experts as i64).collect::<Vec<_>>()).prop_shuffle(),
                        tokens,
                    ),
                    proptest::collection::vec(any::<bool>(), tokens),
                )
            })
        })
        .prop_map(|(shape, router, permutations, valid)| {
            let ids = permutations
                .into_iter()
                .flat_map(|permutation| permutation.into_iter().take(shape[3]))
                .collect();
            (shape, router, ids, valid)
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Device losses equal the F64 equations for both forms, scorings, and masks.
    #[test]
    fn auxiliary_loss_matches_the_host_equations(
        (shape, router, ids, valid) in loss_case(),
        sequence_wise in any::<bool>(),
        sigmoid in any::<bool>(),
    ) {
        let [batch, sequence, experts, top_k] = shape;
        let scoring = if sigmoid { RouterScoring::Sigmoid } else { RouterScoring::Softmax };
        let mask = token_mask(valid.clone(), [batch, sequence]);
        let actual = scalar(auxiliary_loss(
            logits(&router, [batch, sequence, experts]),
            selections(&ids, [batch, sequence, top_k]),
            Some(&mask),
            scoring,
            sequence_wise,
        ).unwrap());
        let expected = host_loss(&router, &ids, &valid, shape, scoring, sequence_wise);
        prop_assert!(
            (f64::from(actual) - expected).abs() <= 1e-5 * expected.abs().max(1.0),
            "device {actual} vs host {expected}"
        );
    }
}

/// The balance loss back-propagates into the router projection (training path).
///
/// Training adds `alpha * aux` to the language-model loss and runs one
/// backward pass, so the test differentiates `sum(hidden) + 100 aux` and
/// checks that the router gradient differs from that of `sum(hidden)` alone.
/// A backward pass over the auxiliary loss alone also reaches the router; see
/// [`auxiliary_loss_alone_reaches_the_router_on_every_pass`].
#[cfg(feature = "autodiff")]
#[test]
fn auxiliary_loss_gradient_reaches_the_router() {
    use burn::backend::Autodiff;

    /// Reverse-mode backend over the deterministic CPU backend.
    type AdBackend = Autodiff<TestBackend>;
    let device = Default::default();
    // Installed (not lazily initialized) parameters, as after checkpoint loading.
    let model =
        tests_support::reference_model::<AdBackend>(tests_support::reference_v2_config(), &device);
    let moe = model.model.layers[1].sparse_mlp.as_ref().unwrap();
    let input = || {
        Tensor::<AdBackend, 3>::from_data(
            TensorData::new(
                (0..2 * 3 * 8)
                    .map(|value| (value as f32 * 0.37).sin())
                    .collect(),
                [2, 3, 8],
            ),
            &device,
        )
    };
    let router_gradient = |auxiliary_weight: Option<(f32, bool)>| {
        let output = moe.forward(input()).unwrap();
        let mut loss = output.hidden_state.sum();
        if let Some((weight, sequence_wise)) = auxiliary_weight {
            loss = loss
                + auxiliary_loss(
                    output.routed.router_logits,
                    output.routed.selected_experts,
                    None,
                    RouterScoring::Softmax,
                    sequence_wise,
                )
                .unwrap()
                .sum()
                    * weight;
        }
        let gradients = loss.backward();
        moe.routed
            .router
            .weight
            .grad(&gradients)
            .expect("router gradient")
            .into_data()
            .to_vec::<f32>()
            .unwrap()
    };
    let base = router_gradient(None);
    for sequence_wise in [true, false] {
        let with_auxiliary = router_gradient(Some((100.0, sequence_wise)));
        assert!(with_auxiliary.iter().all(|value| value.is_finite()));
        let change: f32 = base
            .iter()
            .zip(&with_auxiliary)
            .map(|(left, right)| (left - right).abs())
            .sum();
        assert!(
            change > 1e-3,
            "auxiliary loss changed the router gradient by {change}"
        );
    }
}

/// A shared-expert width `moe_intermediate_size * n_shared_experts` beyond `usize` is rejected.
#[test]
fn overflowing_shared_expert_width_is_a_configuration_error() {
    let config = DeepseekV2Config {
        n_shared_experts: usize::MAX,
        ..tests_support::tiny_config()
    };
    let error = DeepseekV2Moe::<TestBackend>::init(&config, &Default::default())
        .expect_err("the widened shared network cannot be allocated");
    assert!(
        matches!(&error, Error::Configuration { field, .. } if field == "deepseek_v2.shared_experts"),
        "{error}"
    );
}

/// Empty or mis-sized activations are rejected before routing.
#[test]
fn malformed_block_inputs_are_shape_errors() {
    let device = Default::default();
    let moe = DeepseekV2Moe::<TestBackend>::init(&tests_support::tiny_config(), &device).unwrap();
    for shape in [[0, 2, 8], [1, 0, 8], [1, 2, 7]] {
        let error = moe
            .forward(Tensor::zeros(shape, &device))
            .expect_err("malformed block input");
        assert!(
            matches!(&error, Error::Shape { tensor, .. } if tensor == "deepseek_v2.moe.input"),
            "{error}"
        );
    }
}

/// Sigmoid-scored diagnostics scale the sigmoid-normalized balance loss by `alpha`.
///
/// The configuration selects the scoring function, so DeepSeek-V3-style
/// sigmoid routers normalize their scores per token (`s / sum(s)`) before the
/// balance product, exactly as [`auxiliary_loss`] does with
/// [`RouterScoring::Sigmoid`]; logits are omitted when not requested.
#[test]
fn sigmoid_router_diagnostics_use_the_sigmoid_balance_loss() {
    let config = DeepseekV2Config {
        scoring_func: DeepseekScoringFunction::Sigmoid,
        seq_aux: false,
        aux_loss_alpha: 0.25,
        ..tests_support::tiny_config()
    };
    let router = logits(&goldens::V2_ROUTER_LOGITS, [2, 6, 8]);
    let ids = selections(&goldens::V2_IDS_SORTED, [2, 6, 3]);
    let options = ForwardOptions {
        auxiliary_losses: true,
        ..ForwardOptions::default()
    };
    let diagnostics = router_diagnostics(routes(&router, &ids), None, &options, &config).unwrap();
    assert!(diagnostics.logits.is_none());
    let unscaled = scalar(
        auxiliary_loss(
            router.clone(),
            ids.clone(),
            None,
            RouterScoring::Sigmoid,
            false,
        )
        .unwrap(),
    );
    let host = host_loss(
        &goldens::V2_ROUTER_LOGITS,
        &goldens::V2_IDS_SORTED,
        &[true; 12],
        [2, 6, 8, 3],
        RouterScoring::Sigmoid,
        false,
    );
    assert_loss(unscaled, host as f32);
    assert_loss(
        scalar(diagnostics.load_balancing_loss.unwrap()),
        unscaled * 0.25,
    );
}

/// With one routed expert every assignment and probability is one, so both loss forms equal one.
///
/// Burn's one-hot encoding needs two classes; the single-expert path builds
/// the assignment tensor directly. Padding still leaves the value at one.
#[test]
fn single_expert_balance_loss_is_exactly_one() {
    let router = logits(&[0.3, -1.2, 4.0, 0.0, 2.5, -0.7], [2, 3, 1]);
    let ids = selections(&[0; 6], [2, 3, 1]);
    let mask = token_mask(vec![true, true, false, false, true, true], [2, 3]);
    for sequence_wise in [false, true] {
        for scoring in [RouterScoring::Softmax, RouterScoring::Sigmoid] {
            for padding in [None, Some(&mask)] {
                let loss = scalar(
                    auxiliary_loss(router.clone(), ids.clone(), padding, scoring, sequence_wise)
                        .unwrap(),
                );
                assert_loss(loss, 1.0);
            }
        }
    }
}

/// Empty logits or an empty top-k selection have no balance objective.
#[test]
fn empty_router_tensors_are_shape_errors() {
    for (router, ids) in [
        (logits(&[], [0, 2, 4]), selections(&[], [0, 2, 1])),
        (logits(&[], [1, 0, 4]), selections(&[], [1, 0, 1])),
        (logits(&[], [1, 2, 0]), selections(&[0, 0], [1, 2, 1])),
        (logits(&[0.0; 8], [1, 2, 4]), selections(&[], [1, 2, 0])),
    ] {
        let error = auxiliary_loss(router, ids, None, RouterScoring::Softmax, true)
            .expect_err("an empty routing tensor");
        assert!(
            matches!(&error, Error::Shape { tensor, .. } if tensor == "deepseek_v2.router_aux"),
            "{error}"
        );
    }
}

/// A backward pass over the balance loss alone gives the router a gradient every time.
///
/// DeepSeek-V2 routes through the shared FP32 router projection
/// (`RouterProjectionPrecision::Fp32`). While that projection used
/// `burn::tensor::module::linear`, Burn 0.21's `Autodiff<Flex>` gave the
/// router weight a gradient on the first backward pass of a loss that reached
/// it only through the router logits, and nondeterministically none on most
/// later passes, so an auxiliary-only training phase silently skipped the
/// router. The projection is now the plain flattened product, and every pass
/// must produce a finite, nonzero router gradient: twelve consecutive passes
/// on one installed model, alternating the sequence-wise and batch-wise loss
/// forms and changing the input each time.
#[cfg(feature = "autodiff")]
#[test]
fn auxiliary_loss_alone_reaches_the_router_on_every_pass() {
    use burn::backend::Autodiff;

    /// Reverse-mode backend over the deterministic CPU backend.
    type AdBackend = Autodiff<TestBackend>;
    let device = Default::default();
    let model =
        tests_support::reference_model::<AdBackend>(tests_support::reference_v2_config(), &device);
    let moe = model.model.layers[1].sparse_mlp.as_ref().unwrap();
    for pass in 0..12 {
        let input = Tensor::<AdBackend, 3>::from_data(
            TensorData::new(
                (0..2 * 3 * 8)
                    .map(|value| ((value + pass) as f32 * 0.37).sin())
                    .collect(),
                [2, 3, 8],
            ),
            &device,
        );
        let output = moe.forward(input).unwrap();
        let loss = auxiliary_loss(
            output.routed.router_logits,
            output.routed.selected_experts,
            None,
            RouterScoring::Softmax,
            pass % 2 == 0,
        )
        .unwrap()
        .sum();
        let gradients = loss.backward();
        let gradient = moe
            .routed
            .router
            .weight
            .grad(&gradients)
            .unwrap_or_else(|| panic!("pass {pass}: the router received no gradient"))
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        assert!(
            gradient.iter().all(|value| value.is_finite()),
            "pass {pass}: non-finite router gradient"
        );
        assert!(
            gradient.iter().any(|&value| value != 0.0),
            "pass {pass}: zero router gradient"
        );
    }
}
