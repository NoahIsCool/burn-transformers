//! Readouts against directly written formulas, their parts, and refused inputs.

use burn::{backend::Flex, module::Param, nn::EmbeddingConfig};
use proptest::prelude::*;

use super::*;
#[cfg(feature = "autodiff")]
use crate::projection::test_support::packed_on_autodiff;
use crate::{
    checkpoint::quantization::SymmetricQuantization,
    models::shared::test_support::max_gap,
    normalization::{LayerNorm, LayerNormConfig, RmsNorm, RmsNormConfig},
    projection::test_support::{adapter, matrix, packed, plain},
};

/// Deterministic CPU backend.
type Cpu = Flex<f32, i32>;

/// Width of the hidden states.
const CHANNELS: usize = 6;
/// Number of tokens the heads score.
const VOCABULARY: usize = 9;

/// RMSNorm with a distinct scale per channel.
fn rms<B: Backend>() -> RmsNorm<B> {
    let mut norm = RmsNormConfig::new(CHANNELS)
        .init(&Default::default())
        .unwrap();
    norm.weight = Param::from_tensor(matrix(1, CHANNELS, 0.2).reshape([CHANNELS]) + 1.5);
    norm
}

/// LayerNorm with a distinct scale and bias per channel.
fn layer_norm<B: Backend>() -> LayerNorm<B> {
    let mut norm = LayerNormConfig::new(CHANNELS)
        .with_epsilon(1e-3)
        .init(&Default::default())
        .unwrap();
    norm.gamma = Param::from_tensor(matrix(1, CHANNELS, 0.2).reshape([CHANNELS]) + 1.5);
    norm.beta = Some(Param::from_tensor(
        matrix(1, CHANNELS, 0.9).reshape([CHANNELS]),
    ));
    norm
}

/// Embedding table with reproducible entries.
fn embedding<B: Backend>() -> Embedding<B> {
    let mut embedding = EmbeddingConfig::new(VOCABULARY, CHANNELS).init(&Default::default());
    embedding.weight = Param::from_tensor(matrix(VOCABULARY, CHANNELS, 0.4));
    embedding
}

/// Two rows of three hidden states.
fn states<B: Backend>(salt: f32) -> Tensor<B, 3> {
    matrix::<B>(6, CHANNELS, salt).reshape([2, 3, CHANNELS])
}

/// Reads a tensor's numbers.
fn values<B: Backend, const D: usize>(tensor: Tensor<B, D>) -> Vec<f32> {
    tensor.into_data().convert::<f32>().to_vec().unwrap()
}

/// Requires equal shapes, and numbers that differ by at most `tolerance`.
#[track_caller]
fn assert_near<B: Backend, const D: usize>(
    left: Tensor<B, D>,
    right: Tensor<B, D>,
    tolerance: f32,
) {
    assert_eq!(left.dims(), right.dims());
    let gap = max_gap(&values(left), &values(right));
    assert!(gap <= tolerance, "off by {gap}, allowed is {tolerance}");
}

/// Every combination of a norm, a head, factors, and a cap evaluates the documented formula.
#[test]
fn logits_follow_the_documented_formula() {
    let (rms, layer_norm, embedding) = (rms::<Cpu>(), layer_norm(), embedding());
    let head = plain::<Cpu>([CHANNELS, VOCABULARY], true);
    let residual = states::<Cpu>(0.7);
    let mean = residual.clone().mean_dim(2);
    let variance = |centered: Tensor<Cpu, 3>| (centered.clone() * centered).mean_dim(2);
    let normalized = [
        residual.clone(),
        residual.clone() / (variance(residual.clone()) + rms.epsilon).sqrt()
            * rms.weight.val().unsqueeze(),
        (residual.clone() - mean.clone()) / (variance(residual.clone() - mean) + 1e-3).sqrt()
            * layer_norm.gamma.val().unsqueeze()
            + layer_norm.beta.as_ref().unwrap().val().unsqueeze(),
    ];
    let norms = [
        None,
        Some(NormRef::Rms(&rms)),
        Some(NormRef::Layer(&layer_norm)),
    ];
    for (norm, normalized) in norms.into_iter().zip(normalized) {
        for tied in [false, true] {
            for (input, output, cap) in [
                (None, None, None),
                (Some(0.5), None, Some(2.0)),
                (None, Some(3.0), None),
                (Some(0.5), Some(3.0), Some(2.0)),
            ] {
                let head = VocabularyHead::new((!tied).then_some(&head), &embedding);
                let mut readout = Readout::new(norm, head).with_soft_cap(cap);
                let mut state = normalized.clone();
                if let Some(scale) = input {
                    readout = readout.with_input_scale(scale);
                    state = state * scale;
                }
                if let Some(scale) = output {
                    readout = readout.with_output_scale(scale);
                }
                let mut logits = match head {
                    VocabularyHead::Separate(projection) => {
                        state.matmul(projection.weight.val().unsqueeze())
                            + projection.bias().unwrap().unsqueeze()
                    }
                    VocabularyHead::Tied(embedding) => {
                        state.matmul(embedding.weight.val().transpose().unsqueeze())
                    }
                };
                logits = logits * output.unwrap_or(1.0);
                if let Some(cap) = cap {
                    logits = (logits / cap).tanh() * cap;
                }
                assert_eq!(readout.vocabulary(), VOCABULARY);
                assert_eq!(readout.soft_cap(), cap);
                assert_near(readout.logit_lens(residual.clone()).unwrap(), logits, 2e-5);
            }
        }
    }
}

/// A tied head gives what Burn's reshaping `linear(h, Eᵀ)` gives, up to the order of sums.
///
/// It multiplies by the transposed table without reshaping it, so that no call copies
/// the table.
#[test]
fn tied_heads_match_burns_linear() {
    let embedding = embedding::<Cpu>();
    let readout = Readout::new(None, VocabularyHead::Tied(&embedding));
    let hidden = states::<Cpu>(0.7);
    let table = embedding.weight.val().transpose();
    let oracle = burn::tensor::module::linear(hidden.clone(), table, None);
    assert_near(readout.unembed(hidden).unwrap(), oracle, 1e-5);
}

/// The parts of a state add up to its logits, for any number of axes.
#[test]
fn shares_of_the_parts_add_up() {
    let (norm, embedding) = (layer_norm::<Cpu>(), embedding());
    let head = plain::<Cpu>([CHANNELS, VOCABULARY], true);
    for tied in [false, true] {
        let head = VocabularyHead::new((!tied).then_some(&head), &embedding);
        let readout = Readout::new(Some(NormRef::Layer(&norm)), head)
            .with_input_scale(0.5)
            .with_output_scale(3.0);
        let parts = [states::<Cpu>(0.1), states(0.6), states(1.3)];
        let whole = parts
            .iter()
            .cloned()
            .reduce(|sum, part| sum + part)
            .unwrap();
        let divisor = readout.divisor(whole.clone()).unwrap();
        assert_eq!(divisor.dims(), [2, 3, 1]);
        let constant = readout.constant_logits().unwrap().expect("two biases");
        assert_eq!(constant.dims(), [VOCABULARY]);
        let expected = readout.logit_lens(whole).unwrap();

        // One call per part.
        let shares = parts.iter().map(|part| {
            readout
                .component_logits(part.clone(), divisor.clone())
                .unwrap()
        });
        let sum = shares.reduce(|sum, share| sum + share).unwrap();
        let sum = sum + constant.clone().unsqueeze();
        assert_near(sum, expected.clone(), 2e-5);

        // All parts at once, along an axis of their own that the divisor broadcasts to.
        let stacked = Tensor::stack::<4>(parts.to_vec(), 2);
        let shares = readout
            .component_logits(stacked.clone(), divisor.clone().unsqueeze_dim(2))
            .unwrap();
        assert_eq!(shares.dims(), [2, 3, 3, VOCABULARY]);
        let sum = shares.clone().sum_dim(2).squeeze_dim::<3>(2) + constant.unsqueeze();
        assert_near(sum, expected, 2e-5);

        // The same for some tokens of the vocabulary, in the order asked for.
        let few = readout
            .token_logits(stacked, divisor.unsqueeze_dim(2), &[7, 0, 7])
            .unwrap();
        let ids = Tensor::<Cpu, 1, Int>::from_ints([7, 0, 7], &Default::default());
        assert_near(few, shares.select(3, ids), 1e-5);
    }
}

/// A row vector is a state too.
#[test]
fn a_single_state_can_be_read() {
    let (norm, embedding) = (rms::<Cpu>(), embedding());
    let readout = Readout::new(Some(NormRef::Rms(&norm)), VocabularyHead::Tied(&embedding));
    let state = matrix::<Cpu>(1, CHANNELS, 0.3);
    let expected = readout.logit_lens(state.clone()).unwrap();
    let single = readout.logit_lens(state.reshape([CHANNELS])).unwrap();
    assert_near(single, expected.reshape([VOCABULARY]), 1e-6);
}

/// Only biases are constant, and a model without any has no such part.
#[test]
fn the_constant_part_consists_of_the_biases() {
    let (rms, layer_norm, embedding) = (rms::<Cpu>(), layer_norm(), embedding());
    let [plain_head, biased] = [false, true].map(|bias| plain([CHANNELS, VOCABULARY], bias));
    let norm = NormRef::Rms(&rms);
    let tied = Readout::new(Some(norm), VocabularyHead::Tied(&embedding));
    assert!(tied.constant_logits().unwrap().is_none());
    let separate = VocabularyHead::Separate((&plain_head).into());
    let without = Readout::new(Some(norm), separate).constant_logits();
    assert!(without.unwrap().is_none());

    let head = VocabularyHead::Separate((&biased).into());
    let scaled = Readout::new(None, head).with_output_scale(2.0);
    let constant = scaled.constant_logits().unwrap().unwrap();
    assert_near(constant, biased.bias.as_ref().unwrap().val() * 2.0, 0.0);

    let norm = Some(NormRef::Layer(&layer_norm));
    let constant = Readout::new(norm, separate).constant_logits().unwrap();
    let beta = layer_norm.beta.as_ref().unwrap().val().unsqueeze::<2>();
    let expected = beta.matmul(plain_head.weight.val()).squeeze_dim(0);
    assert_near(constant.unwrap(), expected, 1e-6);
}

/// The matrix includes factors and adapters, and its columns are the directions of tokens.
#[test]
fn the_matrix_includes_factors_and_adapters() {
    let embedding = embedding::<Cpu>();
    let mut head = plain::<Cpu>([CHANNELS, VOCABULARY], false);
    head.adapters
        .push(adapter("lora", [CHANNELS, 2, VOCABULARY], 0.5, 0.8));
    let with_adapter = head.effective_weight().unwrap();
    assert!(max_gap(&values(with_adapter.clone()), &values(head.weight.val())) > 0.1);
    for (head, matrix) in [
        (VocabularyHead::Separate((&head).into()), with_adapter),
        (
            VocabularyHead::Tied(&embedding),
            embedding.weight.val().transpose(),
        ),
    ] {
        let readout = Readout::new(None, head)
            .with_input_scale(0.5)
            .with_output_scale(3.0)
            .with_soft_cap(Some(1.0));
        let read = readout.unembedding_matrix().unwrap();
        assert_near(read.clone(), matrix * 1.5, 1e-6);
        let state = states::<Cpu>(0.7);
        let one = readout.divisor(state.clone()).unwrap();
        assert_near(one.clone(), Tensor::ones([2, 3, 1], &one.device()), 0.0);
        let logits = readout.component_logits(state.clone(), one).unwrap();
        assert_near(logits, state.matmul(read.clone().unsqueeze()), 1e-5);
        let ids = Tensor::<Cpu, 1, Int>::from_ints([4, 1], &Default::default());
        let columns = readout.directions(&[4, 1]).unwrap();
        assert_near(columns, read.select(1, ids).transpose(), 0.0);
    }
}

/// A packed head gives dense directions, and the same logits as before.
#[test]
fn packed_heads_are_unpacked_for_single_tokens() {
    let embedding = EmbeddingConfig::new(16, 32).init::<Cpu>(&Default::default());
    for scheme in [SymmetricQuantization::Q4, SymmetricQuantization::Q8] {
        let head = packed::<Cpu>([32, 16], scheme, 0.3);
        let readout = Readout::new(None, VocabularyHead::new(Some(&head), &embedding));
        assert_eq!(readout.vocabulary(), 16);
        let matrix = readout.unembedding_matrix().unwrap();
        assert_eq!(matrix.dtype(), DType::F32);
        assert_near(matrix.clone(), head.weight.val().dequantize(), 0.0);
        let state = crate::projection::test_support::matrix::<Cpu>(3, 32, 0.9);
        let one = readout.divisor(state.clone()).unwrap();
        let all = readout
            .component_logits(state.clone(), one.clone())
            .unwrap();
        assert_near(all.clone(), state.clone().matmul(matrix), 1e-5);
        let few = readout.token_logits(state, one, &[15, 2]).unwrap();
        let ids = Tensor::<Cpu, 1, Int>::from_ints([15, 2], &Default::default());
        assert_near(few, all.select(1, ids), 1e-5);
    }
}

/// Half-precision heads keep their dtype, unless the model converts its logits.
#[test]
fn half_precision_heads_keep_their_dtype() {
    let (norm, embedding) = (rms::<Cpu>(), embedding::<Cpu>());
    let mut embedding = embedding;
    embedding.weight = embedding.weight.map(|table| table.cast(DType::F16));
    let readout = Readout::new(Some(NormRef::Rms(&norm)), VocabularyHead::Tied(&embedding));
    let residual = states::<Cpu>(0.7).cast(DType::F16);
    let logits = readout.logit_lens(residual.clone()).unwrap();
    assert_eq!(logits.dtype(), DType::F16);
    let converted = readout
        .with_f32_logits()
        .logit_lens(residual.clone())
        .unwrap();
    assert_eq!(converted.dtype(), DType::F32);
    assert_near(converted, logits.clone().cast(DType::F32), 0.0);
    assert_eq!(readout.unembedding_matrix().unwrap().dtype(), DType::F16);
    // Divisors and a few tokens are always F32.
    let divisor = readout.divisor(residual.clone()).unwrap();
    assert_eq!(divisor.dtype(), DType::F32);
    let few = readout.token_logits(residual, divisor, &[8]).unwrap();
    assert_eq!(few.dtype(), DType::F32);
    assert_near(few, logits.cast(DType::F32).narrow(2, 8, 1), 5e-3);
}

/// Both kinds of final norm take states of another dtype than their own.
///
/// A dictionary's reconstruction, for example, is F32 although the model is F16.
#[test]
fn final_norms_take_states_of_any_dtype() {
    let (rms, layer_norm, embedding) = (rms::<Cpu>(), layer_norm(), embedding());
    let state = states::<Cpu>(0.7);
    for norm in [NormRef::Rms(&rms), NormRef::Layer(&layer_norm)] {
        let readout = Readout::new(Some(norm), VocabularyHead::Tied(&embedding));
        let expected = readout.normalize(state.clone()).unwrap();
        let half = readout.normalize(state.clone().cast(DType::F16)).unwrap();
        assert_eq!(half.dtype(), DType::F16);
        assert_near(half.cast(DType::F32), expected, 4e-3);
        // The head's product still needs states of the head's dtype.
        let result = readout.logit_lens(state.clone().cast(DType::F16));
        assert!(matches!(result, Err(Error::BackendCapability(_))));
    }
}

/// Inputs that do not fit are errors with both shapes, never panics.
#[test]
fn inputs_that_do_not_fit_are_refused() {
    let (rms, layer_norm, embedding) = (rms::<Cpu>(), layer_norm(), embedding());
    let head = VocabularyHead::Tied(&embedding);
    let device = Default::default();
    for norm in [NormRef::Rms(&rms), NormRef::Layer(&layer_norm)] {
        let readout = Readout::new(Some(norm), head);
        let state = states::<Cpu>(0.7);
        let narrow = Tensor::<Cpu, 3>::zeros([2, 3, CHANNELS - 1], &device);
        let divisor = readout.divisor(state.clone()).unwrap();
        for result in [
            readout.normalize(narrow.clone()),
            readout.logit_lens(narrow.clone()),
            readout.unembed(narrow.clone()),
            readout.divisor(narrow.clone()),
            readout.component_logits(narrow.clone(), divisor.clone()),
            readout.token_logits(narrow, divisor.clone(), &[1]),
            readout.component_logits(state.clone(), state.clone()),
            readout.component_logits(state.clone(), Tensor::ones([2, 2, 1], &device)),
        ] {
            assert!(matches!(result, Err(Error::Shape { .. })), "{result:?}");
        }
        for tokens in [&[][..], &[0, VOCABULARY]] {
            let result = readout.directions(tokens);
            assert!(matches!(result, Err(Error::Shape { .. })), "{result:?}");
            let result = readout.token_logits(state.clone(), divisor.clone(), tokens);
            assert!(matches!(result, Err(Error::Shape { .. })), "{result:?}");
        }
    }
}

/// Gradients of a logit reach the state, the norm, and the head; packed heads are refused.
#[cfg(feature = "autodiff")]
#[test]
fn gradients_pass_through_the_readout() {
    /// Autodiff over the CPU backend.
    type Ad = burn::backend::Autodiff<Cpu>;

    let (norm, embedding) = (rms::<Ad>(), embedding::<Ad>());
    let readout = Readout::new(Some(NormRef::Rms(&norm)), VocabularyHead::Tied(&embedding));
    let state = states::<Ad>(0.7).require_grad();
    let divisor = readout.divisor(state.clone()).unwrap();
    let logit = readout.logit_lens(state.clone()).unwrap().narrow(2, 4, 1);
    let direct = logit.sum().backward();
    let direct = state.grad(&direct).expect("a gradient at the state");
    // The same logit through its share: with a live divisor both are one function.
    let share = readout.token_logits(state.clone(), divisor, &[4]).unwrap();
    let gradients = share.sum().backward();
    assert_near(state.grad(&gradients).unwrap(), direct, 1e-5);
    assert!(norm.weight.val().grad(&gradients).is_some());
    assert!(embedding.weight.val().grad(&gradients).is_some());

    let table = EmbeddingConfig::new(16, 32).init::<Ad>(&Default::default());
    let head = packed_on_autodiff([32, 16]);
    let readout = Readout::new(None, VocabularyHead::new(Some(&head), &table));
    for result in [readout.unembedding_matrix(), readout.directions(&[1])] {
        assert!(matches!(result, Err(Error::BackendCapability(_))));
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// Any split of a state into parts gives the same sum.
    #[test]
    fn any_split_adds_up(count in 1_usize..6, seed in 0_u64..1000, layered in any::<bool>()) {
        let device = Default::default();
        let (rms, layer_norm, embedding) = (rms::<Cpu>(), layer_norm(), embedding());
        let norm = if layered { NormRef::Layer(&layer_norm) } else { NormRef::Rms(&rms) };
        let readout = Readout::new(Some(norm), VocabularyHead::Tied(&embedding));
        let parts: Vec<Tensor<Cpu, 2>> = (0..count)
            .map(|part| matrix(4, CHANNELS, seed as f32 + part as f32 * 0.77))
            .collect();
        let whole = parts.iter().cloned().reduce(|sum, part| sum + part).unwrap();
        let divisor = readout.divisor(whole.clone()).unwrap();
        let mut sum = Tensor::<Cpu, 2>::zeros([4, VOCABULARY], &device);
        for part in parts {
            sum = sum + readout.component_logits(part, divisor.clone()).unwrap();
        }
        if let Some(constant) = readout.constant_logits().unwrap() {
            sum = sum + constant.unsqueeze();
        }
        let gap = max_gap(&values(sum), &values(readout.logit_lens(whole).unwrap()));
        prop_assert!(gap <= 1e-3, "off by {gap}");
    }
}
