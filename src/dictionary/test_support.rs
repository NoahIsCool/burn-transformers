//! Deterministic inputs and scalar oracles for the dictionary unit tests.
//!
//! The oracles evaluate the documented equations with nested loops over F64
//! values. They share no code with the tensor implementation: no Burn
//! operation, no chunking, and a full sort where the implementation keeps a
//! bounded heap.

use burn::{
    backend::Flex,
    module::{Module, ModuleMapper, Param},
    tensor::{DType, Tensor, TensorData, backend::Backend},
};

use crate::{
    CausalLmInput, SplitMix64, TokenMask,
    architecture::{
        Activation, AttentionSpec, DecoderLayerSpec, DecoderSpec, DenseFeedForwardSpec,
        FeedForwardSpec, MixerSpec, NormPlacement, NormalizationSpec, PositionEncodingSpec,
        ResidualTopology,
    },
    models::custom::ModularCausalLm,
};

use super::{
    FeatureActivation, FeatureDecoder, InputNormalization, InputPolicy, LAYER_NORM_EPSILON,
    SparseAutoencoder, SparseAutoencoderConfig, Transcoder, TranscoderConfig,
};

/// Deterministic F32 CPU backend.
pub(super) type Cpu = Flex<f32, i32>;

/// Largest absolute difference accepted between F32 results and F64 oracles.
///
/// The test values have magnitude about one and sums of at most twelve terms;
/// the F32 rounding error of such a sum is below `1e-6`.
pub(super) const F32_TOLERANCE: f64 = 5e-6;

/// Row-major matrix of F64 values.
pub(super) type Matrix = Vec<Vec<f64>>;

/// Uniform values in `-1..1` from a seeded generator, rounded to F32.
pub(super) fn uniform(seed: u64, count: usize) -> Vec<f64> {
    let mut generator = SplitMix64::new(seed);
    (0..count)
        .map(|_| {
            // The upper 32 bits give a uniform value with F32 resolution.
            let unit = f64::from((generator.next_u64() >> 32) as u32) / f64::from(u32::MAX);
            f64::from((2.0 * unit - 1.0) as f32)
        })
        .collect()
}

/// A seeded `rows × columns` matrix.
pub(super) fn matrix(seed: u64, rows: usize, columns: usize) -> Matrix {
    uniform(seed, rows * columns)
        .chunks(columns)
        .map(<[f64]>::to_vec)
        .collect()
}

/// Uploads row-major values with an explicit dtype.
pub(super) fn tensor<B: Backend, const D: usize>(
    values: &[f64],
    shape: [usize; D],
    dtype: DType,
) -> Tensor<B, D> {
    Tensor::from_data(
        TensorData::new(values.to_vec(), shape),
        (&B::Device::default(), dtype),
    )
}

/// Uploads a matrix with an explicit dtype.
pub(super) fn upload<B: Backend>(values: &Matrix, dtype: DType) -> Tensor<B, 2> {
    tensor(&values.concat(), [values.len(), values[0].len()], dtype)
}

/// Reads any tensor as F64 values.
pub(super) fn values<B: Backend, const D: usize>(tensor: Tensor<B, D>) -> Vec<f64> {
    tensor.into_data().iter::<f64>().collect()
}

/// Asserts elementwise agreement within an absolute tolerance.
#[track_caller]
pub(super) fn assert_close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len(), "different element counts");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance,
            "element {index}: {actual} is not within {tolerance} of {expected}"
        );
    }
}

/// Host copy of every parameter and rule of an autoencoder or transcoder.
#[derive(Clone, Debug)]
pub(super) struct Reference {
    /// `W_enc`, `[d_in][F]`.
    pub(super) encoder: Matrix,
    /// `b_enc` or `b_gate`.
    pub(super) encoder_bias: Vec<f64>,
    /// `W_dec`, `[F][d_out]`.
    pub(super) decoder: Matrix,
    /// `b_dec`.
    pub(super) decoder_bias: Vec<f64>,
    /// Per-feature thresholds, or one shared threshold.
    pub(super) threshold: Vec<f64>,
    /// `r_mag`.
    pub(super) magnitude_scale: Vec<f64>,
    /// `b_mag`.
    pub(super) magnitude_bias: Vec<f64>,
    /// `W_skip`, `[d_in][d_out]`.
    pub(super) skip: Option<Matrix>,
    /// Activation rule.
    pub(super) activation: FeatureActivation,
    /// Input processing.
    pub(super) policy: InputPolicy,
}

/// Every result the oracle computes for one token.
#[derive(Clone, Debug)]
pub(super) struct TokenReference {
    /// Pre-activations.
    pub(super) pre_activations: Vec<f64>,
    /// Features.
    pub(super) features: Vec<f64>,
    /// Reconstruction in activation space, without a skip term.
    pub(super) reconstruction: Vec<f64>,
    /// Token multiplier `s`.
    pub(super) scale: f64,
    /// Token offset `o`.
    pub(super) offset: f64,
}

impl Reference {
    /// Seeded parameters for the given widths and rules.
    pub(super) fn new(
        seed: u64,
        [input, features, output]: [usize; 3],
        activation: FeatureActivation,
        policy: InputPolicy,
    ) -> Self {
        let thresholds = match activation {
            FeatureActivation::BatchTopK { .. } => 1,
            FeatureActivation::JumpRelu { .. } => features,
            _ => 0,
        };
        let gated = if matches!(activation, FeatureActivation::Gated) {
            features
        } else {
            0
        };
        Self {
            encoder: matrix(seed, input, features),
            encoder_bias: uniform(seed + 1, features),
            decoder: matrix(seed + 2, features, output),
            decoder_bias: uniform(seed + 3, output),
            threshold: uniform(seed + 4, thresholds)
                .into_iter()
                .map(|value| f64::from((value.abs() * 0.5) as f32))
                .collect(),
            magnitude_scale: uniform(seed + 5, gated),
            magnitude_bias: uniform(seed + 6, gated),
            skip: None,
            activation,
            policy,
        }
    }

    /// Adds a seeded skip matrix.
    pub(super) fn with_skip(mut self, seed: u64) -> Self {
        self.skip = Some(matrix(seed, self.encoder.len(), self.decoder_bias.len()));
        self
    }

    /// `[input, features, output]` widths.
    fn widths(&self) -> [usize; 3] {
        [
            self.encoder.len(),
            self.encoder_bias.len(),
            self.decoder_bias.len(),
        ]
    }

    /// Uploads the parameters into an autoencoder.
    pub(super) fn autoencoder<B: Backend>(&self, dtype: DType) -> SparseAutoencoder<B> {
        let [width, features, _] = self.widths();
        let config =
            SparseAutoencoderConfig::new(width, features, self.activation).with_input(self.policy);
        let mut module = config.init::<B>(&B::Device::default()).unwrap();
        self.install_encoder(&mut module.encoder, dtype);
        self.install_decoder(&mut module.decoder, dtype);
        module
    }

    /// Uploads the parameters into a transcoder.
    pub(super) fn transcoder<B: Backend>(&self, dtype: DType) -> Transcoder<B> {
        let [input, features, output] = self.widths();
        let config = TranscoderConfig::new(input, features, self.activation)
            .with_output_width(output)
            .with_input(self.policy)
            .with_skip(self.skip.is_some());
        let mut module = config.init::<B>(&B::Device::default()).unwrap();
        self.install_encoder(&mut module.encoder, dtype);
        self.install_decoder(&mut module.decoder, dtype);
        module.skip = self
            .skip
            .as_ref()
            .map(|skip| Param::from_tensor(upload(skip, dtype)));
        module
    }

    /// Replaces encoder parameters.
    fn install_encoder<B: Backend>(&self, encoder: &mut super::FeatureEncoder<B>, dtype: DType) {
        let vector =
            |values: &Vec<f64>| Param::from_tensor(tensor::<B, 1>(values, [values.len()], dtype));
        encoder.weight = Param::from_tensor(upload(&self.encoder, dtype));
        encoder.bias = vector(&self.encoder_bias);
        encoder.threshold = (!self.threshold.is_empty()).then(|| vector(&self.threshold));
        if !self.magnitude_scale.is_empty() {
            encoder.magnitude_scale = Some(vector(&self.magnitude_scale));
            encoder.magnitude_bias = Some(vector(&self.magnitude_bias));
        }
    }

    /// Replaces decoder parameters.
    fn install_decoder<B: Backend>(&self, decoder: &mut FeatureDecoder<B>, dtype: DType) {
        decoder.weight = Param::from_tensor(upload(&self.decoder, dtype));
        decoder.bias =
            Param::from_tensor(tensor(&self.decoder_bias, [self.decoder_bias.len()], dtype));
    }

    /// Normalizes one token and returns `(x̃, s, o)`.
    fn normalize(&self, token: &[f64]) -> (Vec<f64>, f64, f64) {
        let channels = token.len() as f64;
        let mean = token.iter().sum::<f64>() / channels;
        let layer_norm = self.policy.normalization == InputNormalization::LayerNorm;
        let offset = if layer_norm || self.policy.center_channels {
            mean
        } else {
            0.0
        };
        let centered = token.iter().map(|x| x - offset).collect::<Vec<_>>();
        let sum = centered.iter().map(|x| x * x).sum::<f64>();
        let (divisor, scale) = match self.policy.normalization {
            InputNormalization::None => (1.0, 1.0),
            InputNormalization::ConstantNorm if sum == 0.0 => (1.0, 1.0),
            InputNormalization::ConstantNorm => {
                let scale = (sum / channels).sqrt();
                (scale, scale)
            }
            InputNormalization::LayerNorm => {
                let deviation = (sum / (channels - 1.0)).sqrt();
                (deviation + LAYER_NORM_EPSILON, deviation)
            }
        };
        (
            centered.into_iter().map(|x| x / divisor).collect(),
            scale,
            offset,
        )
    }

    /// Evaluates the documented equations for one token.
    pub(super) fn token(&self, token: &[f64]) -> TokenReference {
        let [_, features, output] = self.widths();
        let (mut input, scale, offset) = self.normalize(token);
        if self.policy.subtract_decoder_bias {
            for (x, bias) in input.iter_mut().zip(&self.decoder_bias) {
                *x -= bias;
            }
        }
        let projected = (0..features)
            .map(|feature| {
                input
                    .iter()
                    .zip(&self.encoder)
                    .map(|(x, row)| x * row[feature])
                    .sum::<f64>()
            })
            .collect::<Vec<_>>();
        let pre_activations = projected
            .iter()
            .zip(&self.encoder_bias)
            .map(|(p, bias)| p + bias)
            .collect::<Vec<_>>();
        let values = self.activate(&projected, &pre_activations);
        let reconstruction = (0..output)
            .map(|channel| {
                let sum = values
                    .iter()
                    .zip(&self.decoder)
                    .map(|(value, row)| value * row[channel])
                    .sum::<f64>();
                (sum + self.decoder_bias[channel]) * scale + offset
            })
            .collect();
        TokenReference {
            pre_activations,
            features: values,
            reconstruction,
            scale,
            offset,
        }
    }

    /// Applies the activation rule to one token.
    fn activate(&self, projected: &[f64], pre_activations: &[f64]) -> Vec<f64> {
        let count = pre_activations.len();
        let keep = |kept: Vec<usize>| {
            (0..count)
                .map(|feature| {
                    if kept.contains(&feature) {
                        pre_activations[feature].max(0.0)
                    } else {
                        0.0
                    }
                })
                .collect::<Vec<_>>()
        };
        match self.activation {
            FeatureActivation::Relu => pre_activations.iter().map(|h| h.max(0.0)).collect(),
            FeatureActivation::TopK { k } => keep(sorted(pre_activations, 0..count, k)),
            FeatureActivation::GroupMax { groups } => {
                let size = count / groups;
                keep(
                    (0..groups)
                        .flat_map(|group| {
                            sorted(pre_activations, group * size..(group + 1) * size, 1)
                        })
                        .collect(),
                )
            }
            FeatureActivation::BatchTopK { .. } | FeatureActivation::JumpRelu { .. } => {
                pre_activations
                    .iter()
                    .enumerate()
                    .map(|(feature, h)| {
                        let threshold = self.threshold[feature % self.threshold.len()];
                        if *h > threshold { h.max(0.0) } else { 0.0 }
                    })
                    .collect()
            }
            FeatureActivation::Gated => projected
                .iter()
                .zip(pre_activations)
                .enumerate()
                .map(|(feature, (p, gate))| {
                    if *gate > 0.0 {
                        (p * self.magnitude_scale[feature].exp() + self.magnitude_bias[feature])
                            .max(0.0)
                    } else {
                        0.0
                    }
                })
                .collect(),
        }
    }

    /// Skip term `x W_skip` of one raw token, or zeros.
    pub(super) fn skip_term(&self, token: &[f64]) -> Vec<f64> {
        let output = self.decoder_bias.len();
        match &self.skip {
            None => vec![0.0; output],
            Some(skip) => (0..output)
                .map(|channel| {
                    token
                        .iter()
                        .zip(skip)
                        .map(|(x, row)| x * row[channel])
                        .sum()
                })
                .collect(),
        }
    }
}

/// The `k` positions of `range` with the largest values, by a complete stable sort.
pub(super) fn sorted(values: &[f64], range: core::ops::Range<usize>, k: usize) -> Vec<usize> {
    let mut order = range.collect::<Vec<_>>();
    // A stable sort by decreasing value keeps equal values in index order.
    order.sort_by(|left, right| values[*right].total_cmp(&values[*left]));
    order.truncate(k);
    order
}

/// Every activation rule on a dictionary of eight features.
pub(super) fn every_rule() -> [FeatureActivation; 6] {
    [
        FeatureActivation::Relu,
        FeatureActivation::TopK { k: 3 },
        FeatureActivation::GroupMax { groups: 4 },
        FeatureActivation::BatchTopK { k: 3 },
        FeatureActivation::jump_relu(),
        FeatureActivation::Gated,
    ]
}

/// Every input policy that an autoencoder accepts.
pub(super) fn every_policy() -> Vec<InputPolicy> {
    let mut policies = Vec::new();
    for center_channels in [false, true] {
        for normalization in [
            InputNormalization::None,
            InputNormalization::ConstantNorm,
            InputNormalization::LayerNorm,
        ] {
            for subtract_decoder_bias in [false, true] {
                policies.push(InputPolicy {
                    center_channels,
                    normalization,
                    subtract_decoder_bias,
                });
            }
        }
    }
    policies
}

// A small model in which dictionaries are spliced.

/// Residual width of [`tiny_model`].
pub(super) const MODEL_WIDTH: usize = 8;

/// Gives every parameter of a module seeded values, whatever its initializer drew.
struct Seeded {
    /// Seed of the next parameter.
    seed: u64,
}

impl<B: Backend> ModuleMapper<B> for Seeded {
    /// Replaces matrices by uniform values in `-0.5..0.5` and vectors by ones.
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        self.seed += 1;
        let seed = self.seed;
        param.map(|value| {
            if D == 1 {
                return value.ones_like();
            }
            let values = uniform(seed, value.dims().iter().product())
                .into_iter()
                .map(|value| value * 0.5)
                .collect::<Vec<_>>();
            tensor(&values, value.dims(), value.dtype())
        })
    }
}

/// Specification of a pre-normalized decoder with two heads and a gated MLP.
pub(super) fn tiny_spec(layers: usize) -> DecoderSpec {
    let norm = NormalizationSpec::Rms {
        epsilon: 1e-6,
        zero_centered: false,
    };
    let block = DecoderLayerSpec {
        mixer: MixerSpec::Attention(AttentionSpec {
            query_heads: 2,
            key_value_heads: 1,
            head_dim: 4,
            query_key_norm: false,
            output_gate: false,
            position: PositionEncodingSpec::None,
        }),
        feed_forward: FeedForwardSpec::Dense(DenseFeedForwardSpec {
            intermediate_size: 12,
            activation: Activation::Silu,
            bias: false,
        }),
        mixer_norm: norm,
        feed_forward_norm: norm,
        norm_placement: NormPlacement::Pre,
        residual: ResidualTopology::Add,
    };
    DecoderSpec {
        vocabulary_size: 16,
        hidden_size: MODEL_WIDTH,
        layers: vec![block; layers],
        final_norm: norm,
        tie_word_embeddings: false,
        max_position_embeddings: 16,
        embedding_scale: None,
        final_logit_softcap: None,
    }
}

/// A seeded model of [`tiny_spec`], identical in every test run.
pub(super) fn tiny_model<B: Backend>(layers: usize) -> ModularCausalLm<B> {
    ModularCausalLm::init(tiny_spec(layers), &B::Device::default())
        .unwrap()
        .map(&mut Seeded { seed: 100 })
}

/// Two sequences of four tokens; the first two of the second one are padding.
pub(super) fn padded_input<B: Backend>() -> CausalLmInput<B> {
    let device = B::Device::default();
    CausalLmInput {
        token_ids: Tensor::from_data([[3, 1, 4, 1], [0, 0, 5, 9]], &device),
        token_mask: Some(padding_mask()),
        position_ids: None,
    }
}

/// Mask of [`padded_input`]: `true` for real tokens.
pub(super) fn padding_mask<B: Backend>() -> TokenMask<B> {
    TokenMask::new(Tensor::from_data(
        [[true, true, true, true], [false, false, true, true]],
        &B::Device::default(),
    ))
}
