//! Widths, activation rules, and input processing of a dictionary, as plain data.
//!
//! A configuration holds everything that is not a learned tensor. Burn records
//! store tensors only, so a module is rebuilt by initializing its
//! configuration and then loading the record. Every `validate` runs before
//! any tensor is allocated.

use burn::tensor::backend::Backend;

use crate::{Error, Result};

use super::{
    CrossLayerTranscoder, SparseAutoencoder, Transcoder,
    cross_layer::supports_activation,
    decoder::FeatureDecoder,
    encoder::FeatureEncoder,
    initialization::{InitialDirections, zeros},
};

/// Stabilizer `ε` added to a token's standard deviation by [`InputNormalization::LayerNorm`].
///
/// Both SAELens (`run_time_activation_ln_in`) and the OpenAI autoencoders it
/// re-publishes use this constant; no published configuration changes it.
pub const LAYER_NORM_EPSILON: f64 = 1e-5;

// Activation rules.

/// Rule that turns encoder pre-activations `h` into sparse, nonnegative features `f`.
///
/// `h` has shape `[batch, token, feature]`; every rule acts on each token
/// independently except the training form of [`Self::BatchTopK`].
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FeatureActivation {
    /// Standard sparse autoencoder: `f = max(h, 0)`.
    Relu,
    /// Keeps the `k` largest pre-activations of each token, then applies ReLU.
    ///
    /// Ties are ordered by the smallest feature index, on every backend. A
    /// kept pre-activation that is negative becomes zero, so a token can have
    /// fewer than `k` active features.
    TopK {
        /// Features kept per token, `1..=features`.
        k: usize,
    },
    /// Splits the features into `groups` equal consecutive groups and keeps
    /// the largest rectified pre-activation of each group.
    ///
    /// This is the `groupmax` activation of EleutherAI `sparsify`. The group
    /// count must divide the feature count.
    GroupMax {
        /// Number of groups, and the largest possible number of active features.
        groups: usize,
    },
    /// Keeps, on average, `k` features per token by one threshold for all features.
    ///
    /// Training selects the `k × tokens` largest rectified pre-activations of
    /// the whole batch ([`SparseAutoencoder::encode_batch`]). Inference must
    /// not depend on the other tokens of a batch, so [`SparseAutoencoder::encode`]
    /// applies the learned scalar threshold instead: `f = max(h, 0) · [h > θ]`.
    BatchTopK {
        /// Average number of active features per token during training.
        k: usize,
    },
    /// Per-feature threshold: `f_j = max(h_j, 0) · [h_j > θ_j]`, strictly greater.
    ///
    /// The indicator has zero gradient almost everywhere. For training, the
    /// threshold receives the straight-through estimate
    /// `∂f/∂θ ≈ −(θ/ε)·[|h − θ| < ε/2]` of Rajamanoharan et al.
    /// (arXiv:2407.14435), with the kernel width `ε = bandwidth`.
    JumpRelu {
        /// Width `ε` of the kernel that estimates the threshold gradient. It
        /// has no effect on the forward pass.
        bandwidth: f64,
    },
    /// Separate gate and magnitude paths that share the encoder directions.
    ///
    /// With `p = x̃ W_enc`: `f = [p + b_gate > 0] · max(exp(r_mag) ⊙ p + b_mag, 0)`.
    Gated,
}

impl FeatureActivation {
    /// JumpReLU with the kernel width `0.05` that SAELens uses by default.
    #[must_use]
    pub const fn jump_relu() -> Self {
        Self::JumpRelu { bandwidth: 0.05 }
    }

    /// Checks counts and the kernel width against the number of features.
    pub(super) fn validate(&self, features: usize) -> Result<()> {
        let field = "dictionary.activation";
        match *self {
            Self::Relu | Self::Gated => Ok(()),
            Self::TopK { k } | Self::BatchTopK { k } if k == 0 || k > features => Err(
                Error::configuration(field, format!("k must be in 1..={features}, found {k}")),
            ),
            Self::TopK { .. } | Self::BatchTopK { .. } => Ok(()),
            Self::GroupMax { groups } if groups == 0 || !features.is_multiple_of(groups) => {
                Err(Error::configuration(
                    field,
                    format!("{features} features cannot be split into {groups} equal groups"),
                ))
            }
            Self::GroupMax { .. } => Ok(()),
            Self::JumpRelu { bandwidth } if !bandwidth.is_finite() || bandwidth <= 0.0 => {
                Err(Error::configuration(
                    field,
                    format!(
                        "the JumpReLU bandwidth must be finite and positive, found {bandwidth}"
                    ),
                ))
            }
            Self::JumpRelu { .. } => Ok(()),
        }
    }

    /// Whether one feature's activation needs every other pre-activation of its token.
    ///
    /// Ranking rules do; for all others a single feature can be read from one
    /// encoder column.
    #[must_use]
    pub const fn ranks_features(&self) -> bool {
        matches!(self, Self::TopK { .. } | Self::GroupMax { .. })
    }
}

// Input processing.

/// Per-token normalization of an activation before it reaches the encoder.
///
/// The statistics come from the token itself, `d` channels `x_1..x_d`. They
/// are computed in F32 for F16 and BF16 dictionaries, because the sum of
/// squares of ordinary residual activations overflows F16.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputNormalization {
    /// Uses the activation as it is.
    #[default]
    None,
    /// `x̃ = c x` with `c = √d / ‖x‖₂` (one for a zero token); reconstructions are divided by `c`.
    ConstantNorm,
    /// `x̃ = (x − μ) / (σ + ε)` with the token's mean `μ`, its unbiased
    /// standard deviation `σ` (divisor `d − 1`), and `ε = `[`LAYER_NORM_EPSILON`];
    /// reconstructions become `σ x̂ + μ`, without `ε`, as in the reference.
    LayerNorm,
}

/// Everything done to an activation before the encoder matrix.
///
/// The steps run in the order of the fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct InputPolicy {
    /// Subtract each token's mean over channels, and add it back to reconstructions.
    ///
    /// TransformerLens' `center_writing_weights` removes the channel mean from
    /// every matrix that writes into the residual stream. Dictionaries trained
    /// on such a model (for example the published GPT-2 small residual
    /// autoencoders) therefore expect centered activations, although their
    /// files do not say so. The mean is linear in the activation, so centering
    /// an unprocessed model's residual reproduces the processed one exactly.
    ///
    /// The prediction of a [`Transcoder`](super::Transcoder) trained on such a
    /// model lacks the channel mean of its target. That changes its measured
    /// error, but not the output of a model that reads its residual stream only
    /// through LayerNorm, which subtracts the mean.
    pub center_channels: bool,
    /// Per-token rescaling.
    pub normalization: InputNormalization,
    /// Subtract the decoder bias `b_dec` last, `x̃ − b_dec`. Requires equal
    /// input and output widths.
    pub subtract_decoder_bias: bool,
}

impl InputPolicy {
    /// Uses activations unchanged, except for subtracting the decoder bias.
    #[must_use]
    pub const fn subtracting_decoder_bias() -> Self {
        Self {
            center_channels: false,
            normalization: InputNormalization::None,
            subtract_decoder_bias: true,
        }
    }

    /// Whether reconstructions depend on per-token statistics of the input.
    #[must_use]
    pub const fn uses_token_statistics(&self) -> bool {
        self.center_channels || !matches!(self.normalization, InputNormalization::None)
    }

    /// Checks the policy against the widths of its dictionary.
    fn validate(&self, input: usize, output: usize) -> Result<()> {
        let field = "dictionary.input";
        if self.subtract_decoder_bias && input != output {
            return Err(Error::configuration(
                field,
                format!(
                    "the decoder bias has {output} channels and cannot be subtracted from {input} input channels"
                ),
            ));
        }
        if self.normalization == InputNormalization::LayerNorm && input < 2 {
            return Err(Error::configuration(
                field,
                "layer normalization needs at least two channels for an unbiased deviation",
            ));
        }
        Ok(())
    }
}

/// Rejects empty tensors by name.
fn require_nonzero(field: &str, value: usize) -> Result<()> {
    if value == 0 {
        return Err(Error::configuration(field, "must be non-zero"));
    }
    Ok(())
}

// Module configurations.

/// Widths and rules of a [`SparseAutoencoder`].
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SparseAutoencoderConfig {
    /// Channels `d` of the activation that is encoded and reconstructed.
    pub width: usize,
    /// Dictionary size `F`.
    pub features: usize,
    /// Rule that produces the sparse features.
    pub activation: FeatureActivation,
    /// Processing of the activation before the encoder.
    pub input: InputPolicy,
}

impl SparseAutoencoderConfig {
    /// A dictionary that subtracts the decoder bias from its input and does not normalize it.
    #[must_use]
    pub const fn new(width: usize, features: usize, activation: FeatureActivation) -> Self {
        Self {
            width,
            features,
            activation,
            input: InputPolicy::subtracting_decoder_bias(),
        }
    }

    /// Replaces the input processing.
    #[must_use]
    pub const fn with_input(mut self, input: InputPolicy) -> Self {
        self.input = input;
        self
    }

    /// Checks widths, the activation rule, and the input processing.
    pub fn validate(&self) -> Result<()> {
        require_nonzero("dictionary.width", self.width)?;
        require_nonzero("dictionary.features", self.features)?;
        self.activation.validate(self.features)?;
        self.input.validate(self.width, self.width)
    }

    /// Builds a trainable autoencoder.
    ///
    /// Decoder rows are random unit vectors, the encoder starts as their
    /// transpose, and all biases start at zero, so that at initialization
    /// `h_j = ⟨x̃, d_j⟩` is the projection onto the direction that feature `j`
    /// writes (Gao et al. 2024, arXiv:2406.04093, section 2.1). JumpReLU
    /// thresholds start at `0.001`; a BatchTopK inference threshold starts at
    /// zero until training updates it; the gated scale `r_mag` starts at zero.
    ///
    /// Parameters are created on first use, so a loader can replace them
    /// without allocating the random values.
    ///
    /// # Errors
    ///
    /// Returns the configuration errors of [`Self::validate`].
    pub fn init<B: Backend>(&self, device: &B::Device) -> Result<SparseAutoencoder<B>> {
        self.validate()?;
        let directions = InitialDirections::<B>::new(self.features, self.width);
        Ok(SparseAutoencoder {
            encoder: FeatureEncoder::from_directions(
                &directions,
                self.features,
                self.activation,
                device,
            ),
            decoder: FeatureDecoder {
                weight: directions.rows(device),
                bias: zeros([self.width], device),
            },
            input: self.input,
        })
    }
}

/// Widths and rules of a [`Transcoder`].
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TranscoderConfig {
    /// Channels of the activation that is encoded.
    pub input_width: usize,
    /// Channels of the activation that is predicted.
    pub output_width: usize,
    /// Dictionary size `F`.
    pub features: usize,
    /// Rule that produces the sparse features.
    pub activation: FeatureActivation,
    /// Processing of the input before the encoder. Predictions are never
    /// rescaled: they live at another point of the model.
    pub input: InputPolicy,
    /// Whether a linear map of the raw input is added to the prediction.
    pub skip: bool,
}

impl TranscoderConfig {
    /// A transcoder between two points of equal width, without a skip connection.
    #[must_use]
    pub const fn new(width: usize, features: usize, activation: FeatureActivation) -> Self {
        Self {
            input_width: width,
            output_width: width,
            features,
            activation,
            input: InputPolicy {
                center_channels: false,
                normalization: InputNormalization::None,
                subtract_decoder_bias: false,
            },
            skip: false,
        }
    }

    /// Selects a different width for the predicted activation.
    #[must_use]
    pub const fn with_output_width(mut self, output_width: usize) -> Self {
        self.output_width = output_width;
        self
    }

    /// Adds or removes the linear skip connection.
    #[must_use]
    pub const fn with_skip(mut self, skip: bool) -> Self {
        self.skip = skip;
        self
    }

    /// Replaces the input processing.
    #[must_use]
    pub const fn with_input(mut self, input: InputPolicy) -> Self {
        self.input = input;
        self
    }

    /// Checks widths, the activation rule, and the input processing.
    pub fn validate(&self) -> Result<()> {
        require_nonzero("dictionary.input_width", self.input_width)?;
        require_nonzero("dictionary.output_width", self.output_width)?;
        require_nonzero("dictionary.features", self.features)?;
        self.activation.validate(self.features)?;
        self.input.validate(self.input_width, self.output_width)
    }

    /// Builds a trainable transcoder that initially predicts zero.
    ///
    /// Encoder columns are random unit vectors. The decoder, its bias, and the
    /// optional skip matrix start at zero, because the input direction that
    /// activates a feature says nothing about what that feature should write
    /// at another point (Dunefsky et al. 2024, arXiv:2406.11944).
    ///
    /// # Errors
    ///
    /// Returns the configuration errors of [`Self::validate`].
    pub fn init<B: Backend>(&self, device: &B::Device) -> Result<Transcoder<B>> {
        self.validate()?;
        Ok(Transcoder {
            encoder: FeatureEncoder::from_directions(
                &InitialDirections::new(self.features, self.input_width),
                self.features,
                self.activation,
                device,
            ),
            decoder: FeatureDecoder {
                weight: zeros([self.features, self.output_width], device),
                bias: zeros([self.output_width], device),
            },
            skip: self
                .skip
                .then(|| zeros([self.input_width, self.output_width], device)),
            input: self.input,
        })
    }
}

/// Widths and rules of a [`CrossLayerTranscoder`].
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CrossLayerTranscoderConfig {
    /// Channels of every input and output activation.
    pub width: usize,
    /// Number of model layers `L`; each has one input, one output, and its own features.
    pub layers: usize,
    /// Features `F` read at each layer.
    pub features_per_layer: usize,
    /// Rule that produces the sparse features. Ranking rules apply to each
    /// layer separately.
    pub activation: FeatureActivation,
    /// Whether each layer adds a linear map of its own raw input to its prediction.
    pub skip: bool,
}

impl CrossLayerTranscoderConfig {
    /// Checks the widths and the activation rule.
    ///
    /// Gated and BatchTopK encoders are refused: no published cross-layer
    /// format defines them.
    pub fn validate(&self) -> Result<()> {
        require_nonzero("dictionary.width", self.width)?;
        require_nonzero("dictionary.layers", self.layers)?;
        require_nonzero("dictionary.features_per_layer", self.features_per_layer)?;
        if !supports_activation(self.activation) {
            return Err(Error::configuration(
                "dictionary.activation",
                "cross-layer transcoders support ReLU, TopK, GroupMax, and JumpReLU encoders",
            ));
        }
        self.activation.validate(self.features_per_layer)
    }

    /// Builds a trainable cross-layer transcoder that initially predicts zero.
    ///
    /// Encoder columns are random unit vectors; decoders, biases, and skip
    /// matrices start at zero, as in [`TranscoderConfig::init`].
    ///
    /// # Errors
    ///
    /// Returns the configuration errors of [`Self::validate`].
    pub fn init<B: Backend>(&self, device: &B::Device) -> Result<CrossLayerTranscoder<B>> {
        self.validate()?;
        Ok(CrossLayerTranscoder::from_config(self, device))
    }
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
