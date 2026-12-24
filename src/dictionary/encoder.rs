//! Encoder half of a dictionary: one linear map followed by an activation rule.
//!
//! For rows `x̃: [n, d_in]` (already normalized and centered by the caller),
//!
//! ```text
//! p = x̃ W_enc                                   [n, F]
//! h = p + b_enc                                  pre-activations
//! f = rule(h)                                    see FeatureActivation
//! gated:  f = [p + b_gate > 0] · max(exp(r_mag) ⊙ p + b_mag, 0)
//! ```
//!
//! The gated magnitude path of the paper uses the matrix
//! `W_mag = W_enc · diag(exp(r_mag))`. Scaling the product `p` instead of the
//! matrix gives the same values with one product and no second copy of the
//! `d_in × F` matrix.
//!
//! Single features are read from single encoder columns when the rule allows
//! it, which costs `O(n·d_in)` whatever the dictionary size.

use burn::{
    module::{Module, Param},
    tensor::{DType, Tensor, backend::Backend},
};

use crate::{Error, Result};

use super::{
    activation::{self, Ranking, Selection},
    autoencoder::replace_value,
    config::FeatureActivation,
    initialization::{InitialDirections, constant, zeros},
};

/// Threshold at which freshly initialized JumpReLU features fire (SAELens' default).
const INITIAL_JUMP_RELU_THRESHOLD: f64 = 0.001;

/// Encoder directions, biases, and the parameters of the activation rule.
///
/// Optional fields are present exactly for the rules that use them:
///
/// | rule | `bias` | `threshold` | `magnitude_scale`, `magnitude_bias` |
/// | --- | --- | --- | --- |
/// | ReLU, TopK, GroupMax | `b_enc` | absent | absent |
/// | BatchTopK | `b_enc` | one value for all features | absent |
/// | JumpReLU | `b_enc` | one value per feature | absent |
/// | gated | `b_gate` | absent | `r_mag`, `b_mag` |
#[derive(Module, Debug)]
pub struct FeatureEncoder<B: Backend> {
    /// `W_enc`, `[input, features]`; column `j` is the direction feature `j` reads.
    pub weight: Param<Tensor<B, 2>>,
    /// `b_enc`, or the gate bias `b_gate`, `[features]`.
    pub bias: Param<Tensor<B, 1>>,
    /// Activation threshold `θ`, `[features]` or `[1]`.
    pub threshold: Option<Param<Tensor<B, 1>>>,
    /// Logarithmic magnitude scale `r_mag`, `[features]`.
    pub magnitude_scale: Option<Param<Tensor<B, 1>>>,
    /// Magnitude bias `b_mag`, `[features]`.
    pub magnitude_bias: Option<Param<Tensor<B, 1>>>,
    /// Activation rule, excluded from records.
    #[module(skip)]
    pub(super) activation: FeatureActivation,
}

/// Features of a set of rows in the cheapest faithful form.
#[derive(Clone, Debug)]
pub(super) enum RowFeatures<B: Backend> {
    /// Every feature of every row.
    Dense(
        /// Activations, `[n, F]`.
        Tensor<B, 2>,
    ),
    /// The features a ranking rule kept.
    Selected(
        /// Their positions and activations.
        Selection<B>,
    ),
}

impl<B: Backend> RowFeatures<B> {
    /// The dense `[n, features]` form.
    pub(super) fn into_dense(self, features: usize) -> Tensor<B, 2> {
        match self {
            Self::Dense(values) => values,
            Self::Selected(selection) => selection.to_dense(features),
        }
    }

    /// The values of the features `wanted`, `[n, wanted]`, without building the dense form.
    ///
    /// A kept position of a selection contributes its value to the column of
    /// its feature; positions are distinct, so each sum has at most one term.
    pub(super) fn columns(&self, wanted: &[usize]) -> Result<Tensor<B, 2>> {
        match self {
            Self::Dense(values) => {
                let device = values.device();
                let indices = activation::indices_tensor(wanted.to_vec(), [wanted.len()], &device)?;
                Ok(values.clone().select(1, indices))
            }
            Self::Selected(selection) => Ok(Tensor::cat(
                wanted
                    .iter()
                    .map(|feature| {
                        let other = selection.indices.clone().not_equal_elem(*feature as i64);
                        selection.values.clone().mask_fill(other, 0.0).sum_dim(1)
                    })
                    .collect(),
                1,
            )),
        }
    }
}

impl<B: Backend> FeatureEncoder<B> {
    /// Creates an encoder whose columns are the given unit directions.
    pub(super) fn from_directions(
        directions: &InitialDirections<B>,
        features: usize,
        activation: FeatureActivation,
        device: &B::Device,
    ) -> Self {
        let gated = matches!(activation, FeatureActivation::Gated);
        let threshold = match activation {
            FeatureActivation::JumpRelu { .. } => {
                Some(constant([features], INITIAL_JUMP_RELU_THRESHOLD, device))
            }
            // The inference threshold is a statistic of training batches, not
            // a parameter that gradients update.
            FeatureActivation::BatchTopK { .. } => Some(zeros([1], device).set_require_grad(false)),
            _ => None,
        };
        Self {
            weight: directions.columns(device),
            bias: zeros([features], device),
            threshold,
            magnitude_scale: gated.then(|| zeros([features], device)),
            magnitude_bias: gated.then(|| zeros([features], device)),
            activation,
        }
    }

    /// Activation rule of this encoder.
    #[must_use]
    pub const fn activation(&self) -> FeatureActivation {
        self.activation
    }

    /// `[input, features]` extents, without initializing a lazy parameter.
    pub(super) fn widths(&self) -> [usize; 2] {
        self.weight.lazy_shape().dims()
    }

    /// Floating dtype of every encoder parameter, in which rows are processed.
    ///
    /// # Errors
    ///
    /// Returns a capability error for packed matrices: Burn's packed kernels
    /// only take vectors and matrices of their own layout, and dictionaries
    /// have no accepted quantized format. Returns the error of
    /// [`require_dtype`] for a bias or threshold of another dtype.
    pub(super) fn dtype(&self) -> Result<DType> {
        let dtype = self.weight.val().dtype();
        if !dtype.is_float() {
            return Err(Error::BackendCapability(format!(
                "dictionary matrices must be stored in a floating dtype, found {dtype:?}"
            )));
        }
        require_dtype("encoder.bias", &self.bias, dtype)?;
        for (name, parameter) in [
            ("encoder.threshold", &self.threshold),
            ("encoder.magnitude_scale", &self.magnitude_scale),
            ("encoder.magnitude_bias", &self.magnitude_bias),
        ] {
            if let Some(parameter) = parameter {
                require_dtype(name, parameter, dtype)?;
            }
        }
        Ok(dtype)
    }

    /// `p = x̃ W_enc` for rows `[n, input]`.
    fn project(&self, rows: Tensor<B, 2>) -> Tensor<B, 2> {
        rows.matmul(self.weight.val())
    }

    /// Pre-activations `h = x̃ W_enc + b_enc`, `[n, F]`; the gate path of a gated encoder.
    pub(super) fn pre_activations(&self, rows: Tensor<B, 2>) -> Tensor<B, 2> {
        self.project(rows) + self.bias.val().unsqueeze::<2>()
    }

    /// Features of rows `[n, input]` under the inference rule.
    ///
    /// `first_token` is the position of the first row among all tokens of the
    /// activation, with which a NaN is reported.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when a ranking rule meets a NaN, and a
    /// capability error when its device read fails.
    pub(super) fn encode(&self, rows: Tensor<B, 2>, first_token: usize) -> Result<RowFeatures<B>> {
        let rank = |rows, ranking| {
            activation::rank_features(self.pre_activations(rows), ranking, first_token)
                .map(RowFeatures::Selected)
        };
        Ok(match self.activation {
            FeatureActivation::Relu => {
                RowFeatures::Dense(activation::rectify(self.pre_activations(rows)))
            }
            FeatureActivation::TopK { k } => rank(rows, Ranking::Largest(k))?,
            FeatureActivation::GroupMax { groups } => rank(rows, Ranking::PerGroup(groups))?,
            FeatureActivation::BatchTopK { .. } => RowFeatures::Dense(activation::jump_relu(
                self.pre_activations(rows),
                self.require_threshold()?,
                None,
            )),
            FeatureActivation::JumpRelu { bandwidth } => RowFeatures::Dense(activation::jump_relu(
                self.pre_activations(rows),
                self.require_threshold()?,
                Some(bandwidth),
            )),
            FeatureActivation::Gated => {
                let (scale, bias) = self.require_magnitude()?;
                RowFeatures::Dense(gated(self.project(rows), self.bias.val(), scale, bias))
            }
        })
    }

    /// Features `wanted` of rows `[n, input]`, in the given order, `[n, wanted]`.
    ///
    /// Evaluates only the wanted encoder columns, except for ranking rules,
    /// which need every pre-activation. The caller checks the indices;
    /// `first_token` is as in [`Self::encode`].
    pub(super) fn encode_columns(
        &self,
        rows: Tensor<B, 2>,
        wanted: &[usize],
        first_token: usize,
    ) -> Result<Tensor<B, 2>> {
        if self.activation.ranks_features() {
            return self.encode(rows, first_token)?.columns(wanted);
        }
        let device = rows.device();
        let indices = activation::indices_tensor(wanted.to_vec(), [wanted.len()], &device)?;
        let pick = |values: Tensor<B, 1>| values.select(0, indices.clone());
        let projected = rows.matmul(self.weight.val().select(1, indices.clone()));
        let bias = pick(self.bias.val());
        if let FeatureActivation::Gated = self.activation {
            let (scale, magnitude) = self.require_magnitude()?;
            return Ok(gated(projected, bias, pick(scale), pick(magnitude)));
        }
        let pre_activations = projected + bias.unsqueeze::<2>();
        let Some(threshold) = &self.threshold else {
            return Ok(activation::rectify(pre_activations));
        };
        let threshold = threshold.val();
        let shared = threshold.dims()[0] == 1;
        let threshold = if shared { threshold } else { pick(threshold) };
        // Reading single features is an inspection; the threshold receives no
        // straight-through gradient here.
        Ok(activation::jump_relu(
            pre_activations,
            threshold.detach(),
            None,
        ))
    }

    /// The threshold parameter, which the constructors create for the rules that use it.
    pub(super) fn require_threshold(&self) -> Result<Tensor<B, 1>> {
        self.threshold.as_ref().map(Param::val).ok_or_else(|| {
            Error::configuration(
                "dictionary.encoder.threshold",
                "this activation rule needs a threshold parameter",
            )
        })
    }

    /// `(r_mag, b_mag)` of a gated encoder.
    fn require_magnitude(&self) -> Result<(Tensor<B, 1>, Tensor<B, 1>)> {
        match (&self.magnitude_scale, &self.magnitude_bias) {
            (Some(scale), Some(bias)) => Ok((scale.val(), bias.val())),
            _ => Err(Error::configuration(
                "dictionary.encoder.magnitude",
                "a gated encoder needs its magnitude scale and bias",
            )),
        }
    }

    /// Columns of selected features as rows, `[selected, input]`.
    pub(super) fn directions(&self, wanted: &[usize]) -> Result<Tensor<B, 2>> {
        let weight = self.weight.val();
        let indices =
            activation::indices_tensor(wanted.to_vec(), [wanted.len()], &weight.device())?;
        Ok(weight.select(1, indices).transpose())
    }

    /// Multiplies feature `j`'s activation by `norms_j` by rescaling what the encoder reads.
    ///
    /// Every rule except the ranking ones is positively homogeneous in its
    /// biases and thresholds: scaling column `j` of `W_enc`, its biases, and
    /// its threshold by `n_j > 0` scales `f_j` by `n_j`. The gated scale
    /// `r_mag` multiplies the already scaled column and therefore stays.
    /// For ranking rules the features' order changes with their scale, which
    /// is what a dictionary that ranks rescaled activations asks for.
    pub(super) fn scale_features(mut self, norms: &Tensor<B, 1>) -> Self {
        let columns = norms.clone().unsqueeze::<2>();
        self.weight = replace_value(self.weight, |weight| weight * columns);
        self.bias = scale_entries(self.bias, norms);
        self.threshold = self
            .threshold
            .map(|threshold| scale_entries(threshold, norms));
        self.magnitude_bias = self.magnitude_bias.map(|bias| scale_entries(bias, norms));
        self
    }
}

/// Checks that the parameter `name` has the dtype of the encoder's matrix.
///
/// Burn has no operations between two dtypes; without this check, a parameter
/// that was replaced or loaded in another one would panic within a forward pass.
///
/// # Errors
///
/// Returns a configuration error that names the parameter and both dtypes.
pub(super) fn require_dtype<B: Backend, const D: usize>(
    name: &str,
    parameter: &Param<Tensor<B, D>>,
    expected: DType,
) -> Result<()> {
    let found = parameter.val().dtype();
    if found == expected {
        return Ok(());
    }
    Err(Error::configuration(
        format!("dictionary.{name}"),
        format!(
            "has dtype {found:?}, but `encoder.weight` has {expected:?}; all parameters of a dictionary need the same dtype"
        ),
    ))
}

/// Multiplies entry `j` of a vector parameter by `factors[j]`.
fn scale_entries<B: Backend>(
    parameter: Param<Tensor<B, 1>>,
    factors: &Tensor<B, 1>,
) -> Param<Tensor<B, 1>> {
    replace_value(parameter, |values| values * factors.clone())
}

/// Gated features from the projection `p: [n, m]` and the `m` features' parameters.
fn gated<B: Backend>(
    projected: Tensor<B, 2>,
    gate_bias: Tensor<B, 1>,
    magnitude_scale: Tensor<B, 1>,
    magnitude_bias: Tensor<B, 1>,
) -> Tensor<B, 2> {
    let closed = (projected.clone() + gate_bias.unsqueeze::<2>()).lower_equal_elem(0.0);
    let magnitude =
        projected * magnitude_scale.exp().unsqueeze::<2>() + magnitude_bias.unsqueeze::<2>();
    activation::rectify(magnitude).mask_fill(closed, 0.0)
}

#[cfg(test)]
#[path = "encoder_tests.rs"]
mod tests;
