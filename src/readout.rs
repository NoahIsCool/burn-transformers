//! From hidden states to the vocabulary, for whole states and for their parts.
//!
//! A decoder turns its last residual state `x ∈ R^d` into one logit per token:
//!
//! ```text
//! u = N(x) = (x − μ) γ / σ(x) + β        z = cap(s (a u W + b))
//! ```
//!
//! `N` is the final norm ([`NormRef`]; `μ` and `β` are zero for RMS), and `W ∈ R^{d × V}`
//! the unembedding matrix: a matrix of its own, or the transposed embedding table if a
//! model ties the two. The factors `a` and `s` and the soft cap `cap(z) = c tanh(z / c)`
//! belong to a few families and are absent otherwise. A [`Readout`] borrows all of this
//! from a model and evaluates it exactly as the model does.
//!
//! # Logit lens
//!
//! The same map can read any state of the residual stream: [`Readout::logit_lens`]
//! answers which tokens the model would predict if it stopped there. A tuned lens
//! applies a learned map to the state first.
//!
//! # Which part of the residual a logit comes from
//!
//! The last residual is a sum, `x = Σ_c x_c`, over the embedding and everything that the
//! blocks add. All steps but the divisor `σ` and the cap are affine. With the divisor of
//! the complete state, a logit is therefore a sum over the same parts:
//!
//! ```text
//! s (a N(x) W + b) = Σ_c s a [(x_c − μ_c) γ / σ(x)] W  +  s (a β W + b)
//!                        └── component_logits ──┘        └ constant_logits ┘
//! ```
//!
//! [`Readout::component_logits`] evaluates one term for all tokens of the vocabulary and
//! [`Readout::token_logits`] for a few of them, which is much cheaper. A part can be a
//! block's output, a single head's (`head_output`), or a neuron's times its output
//! vector. Capture the divisor at
//! [`Stack::final_norm_scale`](crate::intervention::Stack::final_norm_scale) in the same
//! run. The terms add up to the logits before the soft cap, which is not a sum and has no
//! such parts.

use burn::{
    nn::Embedding,
    tensor::{DType, Int, Tensor, TensorData, backend::Backend},
};

use crate::{
    Error, Result,
    models::shared::{checks::ensure_same_device, scaling::soft_cap},
    normalization::NormRef,
    operations,
    projection::{Projection, ProjectionRef},
};

/// The matrix that turns normalized states into logits, borrowed from its model.
#[derive(Debug)]
pub enum VocabularyHead<'a, B: Backend> {
    /// A projection `[channel, vocabulary]` of its own.
    Separate(
        /// The model's projection, with its bias and adapters.
        ProjectionRef<'a, B>,
    ),
    /// The embedding table `[vocabulary, channel]`, transposed.
    Tied(
        /// The model's embedding.
        &'a Embedding<B>,
    ),
}

impl<B: Backend> Clone for VocabularyHead<'_, B> {
    /// Borrows the same matrix again.
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for VocabularyHead<'_, B> {}

impl<'a, B: Backend> VocabularyHead<'a, B> {
    /// Borrows the projection of a model that has one, and its embedding otherwise.
    #[must_use]
    pub fn new(separate: Option<&'a Projection<B>>, embedding: &'a Embedding<B>) -> Self {
        match separate {
            Some(projection) => Self::Separate(projection.into()),
            None => Self::Tied(embedding),
        }
    }

    /// Returns the device that holds the matrix.
    fn device(&self) -> B::Device {
        match self {
            Self::Separate(projection) => projection.weight.lazy_device(),
            Self::Tied(embedding) => embedding.weight.lazy_device(),
        }
    }

    /// Returns the number of channels and of tokens.
    fn widths(&self) -> [usize; 2] {
        match self {
            Self::Separate(projection) => projection.widths(),
            Self::Tied(embedding) => {
                let [vocabulary, channels] = embedding.weight.shape().dims();
                [channels, vocabulary]
            }
        }
    }
}

/// The final norm and the vocabulary head of a model, borrowed from it.
///
/// Get one from [`ModelWeights::readout`](crate::architecture::ModelWeights::readout).
///
/// ```
/// use burn::{backend::Flex, nn::EmbeddingConfig, tensor::Tensor};
/// use transformers::{
///     normalization::{NormRef, RmsNormConfig},
///     readout::{Readout, VocabularyHead},
/// };
///
/// # fn main() -> transformers::Result<()> {
/// let device = Default::default();
/// let embedding = EmbeddingConfig::new(32, 8).init::<Flex>(&device);
/// let norm = RmsNormConfig::new(8).init(&device)?;
/// let readout = Readout::new(Some(NormRef::Rms(&norm)), VocabularyHead::Tied(&embedding));
///
/// // Any state of the residual stream, `[batch, token, channel]`.
/// let residual = Tensor::<Flex, 3>::ones([1, 4, 8], &device);
/// assert_eq!(readout.logit_lens(residual.clone())?.dims(), [1, 4, 32]);
/// // How much one summand of that state adds to the logits of tokens 3 and 17.
/// let divisor = readout.divisor(residual.clone())?;
/// let summand = residual * 0.25;
/// assert_eq!(readout.token_logits(summand, divisor, &[3, 17])?.dims(), [1, 4, 2]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Readout<'a, B: Backend> {
    /// Final norm, if the model has one.
    norm: Option<NormRef<'a, B>>,
    /// Unembedding matrix.
    head: VocabularyHead<'a, B>,
    /// Factor `a` of the normalized state.
    input_scale: Option<f64>,
    /// Factor `s` of the logits.
    output_scale: Option<f64>,
    /// Limit `c` of the soft cap.
    soft_cap: Option<f64>,
    /// Whether logits are converted to F32 right after the matrix product.
    f32_logits: bool,
}

impl<B: Backend> Clone for Readout<'_, B> {
    /// Borrows the same modules again.
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for Readout<'_, B> {}

impl<'a, B: Backend> Readout<'a, B> {
    /// Combines a final norm and a vocabulary head, without factors or a soft cap.
    ///
    /// `None` is for models that project their last residual state as it is.
    #[must_use]
    pub const fn new(norm: Option<NormRef<'a, B>>, head: VocabularyHead<'a, B>) -> Self {
        Self {
            norm,
            head,
            input_scale: None,
            output_scale: None,
            soft_cap: None,
            f32_logits: false,
        }
    }

    /// Multiplies normalized states by `scale` before the matrix product.
    #[must_use]
    pub const fn with_input_scale(mut self, scale: f64) -> Self {
        self.input_scale = Some(scale);
        self
    }

    /// Multiplies the logits by `scale`.
    #[must_use]
    pub const fn with_output_scale(mut self, scale: f64) -> Self {
        self.output_scale = Some(scale);
        self
    }

    /// Maps every logit `z` to `c tanh(z / c)` in the last step, unless `cap` is `None`.
    #[must_use]
    pub const fn with_soft_cap(mut self, cap: Option<f64>) -> Self {
        self.soft_cap = cap;
        self
    }

    /// Converts the logits to F32 right after the matrix product.
    #[must_use]
    pub const fn with_f32_logits(mut self) -> Self {
        self.f32_logits = true;
        self
    }

    /// Returns the final norm, if the model has one.
    #[must_use]
    pub const fn norm(&self) -> Option<NormRef<'a, B>> {
        self.norm
    }

    /// Returns the matrix behind the logits, without the model's factors.
    #[must_use]
    pub const fn head(&self) -> VocabularyHead<'a, B> {
        self.head
    }

    /// Returns the limit of the logits' soft cap, if the model has one.
    #[must_use]
    pub const fn soft_cap(&self) -> Option<f64> {
        self.soft_cap
    }

    /// Returns the number of tokens that get a logit.
    #[must_use]
    pub fn vocabulary(&self) -> usize {
        self.head.widths()[1]
    }

    /// Applies the final norm to residual states, `[.., channel]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] for states of another width, and
    /// [`Error::BackendCapability`] for states on another device or, if the norm is a
    /// LayerNorm, of another dtype.
    pub fn normalize<const D: usize>(&self, residual: Tensor<B, D>) -> Result<Tensor<B, D>> {
        self.ensure_states("readout.residual", &residual)?;
        Ok(match self.norm {
            Some(norm) => norm.forward(residual),
            None => residual,
        })
    }

    /// Turns normalized states `[.., channel]` into logits `[.., vocabulary]`.
    ///
    /// Give it what the model emits at
    /// [`Stack::final_norm`](crate::intervention::Stack::final_norm) to get the model's
    /// logits, bit for bit.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BackendCapability`] for states on another device, and the errors
    /// of [`operations::linear`] or [`operations::matmul_transposed`], for example when
    /// the states have another width or dtype than the matrix.
    pub fn unembed<const D: usize>(&self, normalized: Tensor<B, D>) -> Result<Tensor<B, D>> {
        Ok(soft_cap(
            self.project(self.head, normalized)?,
            self.soft_cap,
        ))
    }

    /// Reads any state of the residual stream as if it were the last one.
    ///
    /// Applies the final norm and [`Self::unembed`]. For the output of the last block
    /// this gives the model's logits.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::normalize`] and [`Self::unembed`].
    pub fn logit_lens<const D: usize>(&self, residual: Tensor<B, D>) -> Result<Tensor<B, D>> {
        self.unembed(self.normalize(residual)?)
    }

    /// Returns the divisor of the final norm for residual states, `[.., 1]` in F32.
    ///
    /// It is one everywhere if the model has no final norm.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::normalize`].
    pub fn divisor<const D: usize>(&self, residual: Tensor<B, D>) -> Result<Tensor<B, D>> {
        self.ensure_states("readout.residual", &residual)?;
        Ok(match self.norm {
            Some(norm) => norm.divisor(residual),
            None => {
                let mut shape = residual.dims();
                shape[D - 1] = 1;
                Tensor::ones(shape, (&residual.device(), DType::F32))
            }
        })
    }

    /// Returns what one summand of a residual state adds to every logit.
    ///
    /// `component` is `[.., channel]` in the model's dtype, and `divisor` is `[.., 1]` or
    /// broadcasts to it: the divisor of the complete state, from [`Self::divisor`] or a
    /// capture. The result is `[.., vocabulary]`. The terms of all summands and
    /// [`Self::constant_logits`] add up to the logits before a soft cap; see the
    /// [module documentation](self). Use [`Self::token_logits`] if a few tokens matter.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if the divisor does not fit, and the errors of
    /// [`Self::normalize`] and [`Self::unembed`].
    pub fn component_logits<const D: usize>(
        &self,
        component: Tensor<B, D>,
        divisor: Tensor<B, D>,
    ) -> Result<Tensor<B, D>> {
        let head = match self.head {
            VocabularyHead::Separate(projection) => {
                VocabularyHead::Separate(projection.without_bias())
            }
            tied @ VocabularyHead::Tied(_) => tied,
        };
        self.project(head, self.share(component, divisor)?)
    }

    /// Returns what one summand of a residual state adds to the logits of a few tokens.
    ///
    /// [`Self::component_logits`] for the tokens `tokens`, in their order and in F32:
    /// `[.., tokens.len()]`. The difference between two of them is how much the summand
    /// speaks for the one token against the other.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if the component or the divisor does not fit,
    /// [`Error::BackendCapability`] for a component on another device, and the errors of
    /// [`Self::directions`].
    pub fn token_logits<const D: usize>(
        &self,
        component: Tensor<B, D>,
        divisor: Tensor<B, D>,
        tokens: &[usize],
    ) -> Result<Tensor<B, D>> {
        let directions = self.directions(tokens)?;
        let share = self.share(component.cast(DType::F32), divisor)?;
        operations::matmul_transposed(share, directions)
    }

    /// Returns the logits that no summand accounts for, `[vocabulary]`.
    ///
    /// They come from the bias of a LayerNorm and that of the vocabulary head, and are
    /// the same for every state. `None` if the model has neither.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::unembed`].
    pub fn constant_logits(&self) -> Result<Option<Tensor<B, 1>>> {
        let shift = self.norm.and_then(|norm| norm.bias());
        let bias = match self.head {
            VocabularyHead::Separate(projection) => projection.bias(),
            VocabularyHead::Tied(_) => None,
        };
        let state = match (shift, bias) {
            (Some(shift), _) => shift,
            (None, Some(bias)) => {
                Tensor::zeros([self.head.widths()[0]], (&bias.device(), bias.dtype()))
            }
            (None, None) => return Ok(None),
        };
        self.project(self.head, state).map(Some)
    }

    /// Returns the matrix from normalized states to logits, `[channel, vocabulary]`.
    ///
    /// Includes the model's factors and attached adapters, but no bias and no soft cap.
    /// It shares the memory of a dense model without factors and adapters; the matrix of
    /// a packed one is unpacked.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BackendCapability`] for packed weights on an autodiff backend,
    /// which cannot unpack them, and the errors of attached adapters that do not fit.
    pub fn unembedding_matrix(&self) -> Result<Tensor<B, 2>> {
        let matrix = match self.head {
            VocabularyHead::Separate(projection) => {
                projection.dense_weight(self.dtype(&projection))?
            }
            VocabularyHead::Tied(embedding) => embedding.weight.val().transpose(),
        };
        Ok(match self.factor() {
            Some(factor) => matrix.mul_scalar(factor),
            None => matrix,
        })
    }

    /// Returns the direction of normalized states that raises each token's logit.
    ///
    /// Row `i` of the result, `[tokens.len(), channel]` in F32, is column `tokens[i]` of
    /// [`Self::unembedding_matrix`]. Subtract two rows for the direction that separates
    /// two tokens.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] for an empty list and for a token that is not in the
    /// vocabulary, and the errors of [`Self::unembedding_matrix`].
    pub fn directions(&self, tokens: &[usize]) -> Result<Tensor<B, 2>> {
        let vocabulary = self.vocabulary();
        if tokens.is_empty() || tokens.iter().any(|token| *token >= vocabulary) {
            return Err(Error::shape(
                "readout.tokens",
                format!("at least one token ID below {vocabulary}"),
                format!("{tokens:?}"),
            ));
        }
        let ids = tokens.iter().map(|token| *token as i64).collect::<Vec<_>>();
        let ids = |device| {
            Tensor::<B, 1, Int>::from_data(TensorData::new(ids.clone(), [ids.len()]), device)
        };
        let directions = match self.head {
            VocabularyHead::Separate(projection) => {
                let matrix = projection.dense_weight(self.dtype(&projection))?;
                let ids = ids(&matrix.device());
                matrix.select(1, ids).transpose()
            }
            VocabularyHead::Tied(embedding) => {
                let table = embedding.weight.val();
                let ids = ids(&table.device());
                table.select(0, ids)
            }
        }
        .cast(DType::F32);
        Ok(match self.factor() {
            Some(factor) => directions.mul_scalar(factor),
            None => directions,
        })
    }

    /// Evaluates everything between the final norm and the soft cap with `head`.
    fn project<const D: usize>(
        &self,
        head: VocabularyHead<'_, B>,
        normalized: Tensor<B, D>,
    ) -> Result<Tensor<B, D>> {
        ensure_same_device(
            "readout.normalized",
            &normalized.device(),
            &head.device(),
            "the vocabulary head",
        )?;
        let states = match self.input_scale {
            Some(scale) => normalized.mul_scalar(scale),
            None => normalized,
        };
        let logits = match head {
            VocabularyHead::Separate(projection) => operations::linear(states, projection)?,
            VocabularyHead::Tied(embedding) => {
                operations::matmul_transposed(states, embedding.weight.val())?
            }
        };
        let logits = if self.f32_logits {
            logits.cast(DType::F32)
        } else {
            logits
        };
        Ok(match self.output_scale {
            Some(scale) => logits.mul_scalar(scale),
            None => logits,
        })
    }

    /// Returns the share of the normalized state that `component` has, without the norm's bias.
    fn share<const D: usize>(
        &self,
        component: Tensor<B, D>,
        divisor: Tensor<B, D>,
    ) -> Result<Tensor<B, D>> {
        self.ensure_width("readout.component", &component)?;
        let mut expected = component.dims();
        expected[D - 1] = 1;
        let given = divisor.dims();
        let mut axes = given.iter().zip(&expected);
        if !axes.all(|(given, expected)| *given == 1 || given == expected) {
            return Err(Error::shape(
                "readout.divisor",
                format!("{expected:?}, or 1 in place of any axis"),
                format!("{given:?}"),
            ));
        }
        for (name, device) in [
            ("readout.component", component.device()),
            ("readout.divisor", divisor.device()),
        ] {
            ensure_same_device(name, &device, &self.head.device(), "the vocabulary head")?;
        }
        Ok(match self.norm {
            Some(norm) => norm.share(component, divisor),
            None => component,
        })
    }

    /// Checks what the final norm would otherwise panic about.
    fn ensure_states<const D: usize>(&self, name: &str, states: &Tensor<B, D>) -> Result<()> {
        self.ensure_width(name, states)?;
        let Some(norm) = self.norm else {
            return Ok(());
        };
        ensure_same_device(name, &states.device(), &norm.device(), "the final norm")?;
        // An RMSNorm converts whatever it gets; the backends' LayerNorm does not.
        let (given, expected) = (states.dtype(), norm.dtype());
        if matches!(norm, NormRef::Layer(_)) && given != expected {
            return Err(Error::BackendCapability(format!(
                "{name} has dtype {given:?}, but the final LayerNorm computes in {expected:?}"
            )));
        }
        Ok(())
    }

    /// Checks the last axis of hidden states.
    fn ensure_width<const D: usize>(&self, name: &str, states: &Tensor<B, D>) -> Result<()> {
        let [channels, _] = self.head.widths();
        let shape = states.dims();
        if shape[D - 1] != channels {
            return Err(Error::shape(
                name,
                format!("[.., {channels}]"),
                format!("{shape:?}"),
            ));
        }
        Ok(())
    }

    /// Returns the product `a s` of the model's factors, if it has any.
    fn factor(&self) -> Option<f64> {
        match (self.input_scale, self.output_scale) {
            (Some(input), Some(output)) => Some(input * output),
            (input, output) => input.or(output),
        }
    }

    /// Returns the dtype of the states that `projection` takes.
    ///
    /// The final norm has it too, which matters if the projection is packed.
    fn dtype(&self, projection: &ProjectionRef<'_, B>) -> DType {
        projection
            .activation_dtype()
            .or_else(|| self.norm.map(|norm| norm.dtype()))
            .unwrap_or(DType::F32)
    }
}

#[cfg(test)]
#[path = "readout_tests.rs"]
mod tests;
