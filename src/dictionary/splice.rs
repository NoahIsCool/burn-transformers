//! Dictionaries inside a running model.
//!
//! An [`AttachedDictionary`] connects a dictionary to a model: it reads the
//! activation `x` at a source site and concerns the activation `y` at a target
//! site. For an autoencoder both are the same activation; for a transcoder
//! they are, for example, the input and the output of an MLP. Its methods
//! register actions on a [`Hooks`] collection, which take effect when any
//! model runs with it:
//!
//! | method | `y` becomes | purpose |
//! | --- | --- | --- |
//! | `capture` | `y` | read the active features after the run |
//! | `replace` | `decode(f')` | run the model on what the dictionary explains |
//! | `edit`, `steer`, `ablate` | `decode(f') + e` | change features, keep the error term `e` |
//! | `zero` | `0` | baseline for the loss recovered |
//!
//! `f = encode(x)` are the features of the running pass, so they include the
//! effect of earlier edits, `f'` are the edited features, and `e = y −
//! decode(f)`. With the error term kept, a pass without edits is the original
//! pass, exactly.
//!
//! [`AttachedCrossLayerTranscoder`] offers the same for a dictionary that
//! spans all layers.
//!
//! # Token scope
//!
//! A [`TokenMask`] limits a dictionary to some tokens of the batch. Excluded
//! tokens keep their activation exactly (zeros stay zero), have no features,
//! and influence nothing, even if they contain NaN. Use it for padding, which
//! would otherwise be encoded, counted, and rewritten, and for tokens on which
//! a dictionary was not trained, often the first one.
//!
//! # Generation
//!
//! The same actions work in
//! [`generate_causal_with_hooks`](crate::generation::generate_causal_with_hooks),
//! where every model call holds only a part of the text: features depend on
//! one token alone, so the result is that of one pass over the complete text.
//! Limit such an attachment with `with_prompt_mask`: a mask made for one model
//! call does not fit the others.
//!
//! Rows end at different lengths. From there on a row reads zero, which a
//! dictionary would encode like any activation; exclude those columns with
//! `with_mask` on the capture.
//!
//! # Several dictionaries
//!
//! Dictionaries at different activations can share one collection, registered
//! in any order: the model computes one activation after the other, and each
//! dictionary reads what the earlier ones left. A transcoder thus reads what
//! the MLP in its place would read, even if an action registered later edits
//! that input. At one activation, actions run in the order of their
//! registration, so a capture registered after an edit sees the edited values.

use std::{cell::RefCell, ops::Range, rc::Rc};

use burn::tensor::{Int, Tensor, backend::Backend};

use crate::{Error, Result, TokenMask, intervention::Hooks};

use super::{
    autoencoder::SparseAutoencoder,
    cross_layer::{CrossLayerPass, CrossLayerTranscoder, LayerFeatureEdit},
    features::{FeatureEdit, ResolvedEdits, SparseFeatures},
    input::{keep_excluded_tokens, zero_excluded_tokens},
    objective::{ReconstructionStatistics, SplicedLoss},
    site::{ActivationSite, Change, SiteCapture},
    transcoder::Transcoder,
};

// Dictionaries.

/// A dictionary that reads one activation and reconstructs or predicts one activation.
///
/// Implement it to use your own architecture with [`AttachedDictionary`]. All
/// activations are `[batch, token, channel]`, and tokens must not influence
/// each other. Results may have any floating dtype.
///
/// ```
/// use burn::{
///     nn::Linear,
///     tensor::{Tensor, backend::Backend},
/// };
/// use transformers::{
///     Result, TokenMask,
///     dictionary::{ActivationDictionary, FeatureEdit, SparseFeatures},
/// };
///
/// /// An autoencoder with a rule of your own: `f = max(x W_enc + b_enc, 0)²`.
/// struct Squared<B: Backend> {
///     encoder: Linear<B>,
///     decoder: Linear<B>,
/// }
///
/// impl<B: Backend> Squared<B> {
///     fn encode(&self, input: Tensor<B, 3>) -> Tensor<B, 3> {
///         self.encoder.forward(input).clamp_min(0.0).square()
///     }
/// }
///
/// impl<B: Backend> ActivationDictionary<B> for Squared<B> {
///     fn features(&self) -> usize {
///         self.encoder.weight.dims()[1]
///     }
///
///     fn encode_sparse(
///         &self,
///         input: Tensor<B, 3>,
///         mask: Option<&TokenMask<B>>,
///     ) -> Result<SparseFeatures> {
///         SparseFeatures::from_dense(self.encode(input), mask)
///     }
///
///     fn predict_edited(&self, input: Tensor<B, 3>, edits: &[FeatureEdit]) -> Result<Tensor<B, 3>> {
///         let features = FeatureEdit::apply_all(edits, self.encode(input))?;
///         Ok(self.decoder.forward(features))
///     }
///
///     fn edit_effect(&self, input: Tensor<B, 3>, edits: &[FeatureEdit]) -> Result<Tensor<B, 3>> {
///         let unedited = self.predict_edited(input.clone(), &[])?;
///         Ok(self.predict_edited(input, edits)? - unedited)
///     }
/// }
/// ```
pub trait ActivationDictionary<B: Backend> {
    /// Number of features `F`.
    fn features(&self) -> usize;

    /// Active features of `input`, without entries for tokens that `mask` excludes.
    ///
    /// # Errors
    ///
    /// Returns an error for an activation the dictionary cannot read.
    fn encode_sparse(
        &self,
        input: Tensor<B, 3>,
        mask: Option<&TokenMask<B>>,
    ) -> Result<SparseFeatures>;

    /// The complete output `decode(f')` for the edited features of `input`.
    ///
    /// # Errors
    ///
    /// Returns an error for an activation the dictionary cannot read or an
    /// invalid edit.
    fn predict_edited(&self, input: Tensor<B, 3>, edits: &[FeatureEdit]) -> Result<Tensor<B, 3>>;

    /// The change `decode(f') − decode(f)` that edits make to the output.
    ///
    /// # Errors
    ///
    /// As [`Self::predict_edited`].
    fn edit_effect(&self, input: Tensor<B, 3>, edits: &[FeatureEdit]) -> Result<Tensor<B, 3>>;
}

impl<B: Backend> ActivationDictionary<B> for SparseAutoencoder<B> {
    /// Dictionary size.
    fn features(&self) -> usize {
        Self::features(self)
    }

    /// Forwards to [`SparseAutoencoder::encode_sparse`].
    fn encode_sparse(
        &self,
        input: Tensor<B, 3>,
        mask: Option<&TokenMask<B>>,
    ) -> Result<SparseFeatures> {
        Self::encode_sparse(self, input, mask)
    }

    /// Forwards to [`SparseAutoencoder::reconstruct_edited`].
    fn predict_edited(&self, input: Tensor<B, 3>, edits: &[FeatureEdit]) -> Result<Tensor<B, 3>> {
        self.reconstruct_edited(input, edits)
    }

    /// Forwards to [`SparseAutoencoder::edit_effect`].
    fn edit_effect(&self, input: Tensor<B, 3>, edits: &[FeatureEdit]) -> Result<Tensor<B, 3>> {
        Self::edit_effect(self, input, edits)
    }
}

impl<B: Backend> ActivationDictionary<B> for Transcoder<B> {
    /// Dictionary size.
    fn features(&self) -> usize {
        Self::features(self)
    }

    /// Forwards to [`Transcoder::encode_sparse`].
    fn encode_sparse(
        &self,
        input: Tensor<B, 3>,
        mask: Option<&TokenMask<B>>,
    ) -> Result<SparseFeatures> {
        Self::encode_sparse(self, input, mask)
    }

    /// Forwards to [`Transcoder::predict_edited`].
    fn predict_edited(&self, input: Tensor<B, 3>, edits: &[FeatureEdit]) -> Result<Tensor<B, 3>> {
        Self::predict_edited(self, input, edits)
    }

    /// Forwards to [`Transcoder::edit_effect`].
    fn edit_effect(&self, input: Tensor<B, 3>, edits: &[FeatureEdit]) -> Result<Tensor<B, 3>> {
        Self::edit_effect(self, input, edits)
    }
}

// Tokens in scope.

/// Tokens that an attached dictionary reads and changes.
#[derive(Clone, Debug)]
enum TokenScope<B: Backend> {
    /// Every token.
    All,
    /// Those that a mask of the model call's own columns includes.
    Call(
        /// `[batch, token]`, `true` in scope.
        TokenMask<B>,
    ),
    /// Those that a mask of the text's first columns includes, and every later one.
    Prompt(
        /// `[batch, prompt column]`, `true` in scope.
        TokenMask<B>,
    ),
}

impl<B: Backend> TokenScope<B> {
    /// Mask of the tokens in `columns` of the text, or `None` if all are in scope.
    fn mask(&self, columns: &Range<usize>) -> Option<TokenMask<B>> {
        let mask = match self {
            Self::All => return None,
            Self::Call(mask) => return Some(mask.clone()),
            Self::Prompt(mask) => mask.as_tensor(),
        };
        let [batch, prompt] = mask.dims();
        let (held, later) = split_columns(columns, prompt);
        if held.is_empty() {
            return None;
        }
        let held = mask.clone().slice([0..batch, held]);
        if later == 0 {
            return Some(TokenMask::new(held));
        }
        let later = Tensor::<B, 2, Int>::zeros([batch, later], &mask.device()).equal_elem(0);
        Some(TokenMask::new(Tensor::cat(vec![held, later], 1)))
    }

    /// Retains `site` for [`Self::of_text`].
    fn capture(&self, site: &ActivationSite, hooks: &mut Hooks<'_, B>) -> SiteCapture {
        match self {
            // The mask counts from the first column of the text.
            Self::Prompt(_) => site.capture_from_start(hooks),
            Self::All | Self::Call(_) => site.capture(hooks),
        }
    }

    /// Mask of a complete captured text, `[batch, token, channel]`.
    ///
    /// # Errors
    ///
    /// Returns a shape error for a text that ends before the mask of its prompt.
    fn of_text(&self, activation: &Tensor<B, 3>) -> Result<Option<TokenMask<B>>> {
        let [batch, tokens, _] = activation.dims();
        if let Self::Prompt(mask) = self
            && mask.as_tensor().dims()[1] > tokens
        {
            return Err(Error::shape(
                "dictionary.token_mask",
                format!("[{batch}, at most {tokens}]"),
                format!("{:?}", mask.as_tensor().dims()),
            ));
        }
        Ok(self.mask(&(0..tokens)))
    }
}

/// Splits columns of a text into those of its prompt and the number of later ones.
fn split_columns(columns: &Range<usize>, prompt: usize) -> (Range<usize>, usize) {
    let held = columns.start.min(prompt)..columns.end.min(prompt);
    let later = columns.len() - held.len();
    (held, later)
}

// One dictionary in a model.

/// A dictionary together with the activations it reads and writes.
///
/// ```
/// use burn::{backend::Flex, tensor::{Distribution, Tensor}};
/// use transformers::{
///     dictionary::{AttachedDictionary, FeatureActivation, SparseAutoencoderConfig},
///     intervention::{Hooks, Layer},
/// };
///
/// # fn main() -> transformers::Result<()> {
/// let device = Default::default();
/// let dictionary = SparseAutoencoderConfig::new(8, 32, FeatureActivation::Relu)
///     .init::<Flex>(&device)?;
/// let point = Layer::decoder(3).residual_post();
/// let attached = AttachedDictionary::new(&dictionary, point.clone());
///
/// let mut hooks = Hooks::new();
/// let captured = attached.capture(&mut hooks);
/// attached.ablate(&mut hooks, 17)?;
///
/// // Models emit their points themselves; `forward_with_hooks(input, &options, &mut hooks)`.
/// let activation = Tensor::random([1, 4, 8], Distribution::Default, &device);
/// hooks.run(vec![point.info()], |hooks| hooks.apply(point, activation))?;
///
/// let features = captured.features(&hooks)?;
/// println!("{} active features per token", features.mean_active());
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct AttachedDictionary<'d, B: Backend, D: ?Sized> {
    /// Parameters, borrowed for as long as the hooks that use them.
    dictionary: &'d D,
    /// Activation that is encoded.
    source: ActivationSite,
    /// Activation that is reconstructed or predicted, if it is another one.
    target: Option<ActivationSite>,
    /// Tokens in scope.
    scope: TokenScope<B>,
}

impl<B: Backend, D: ?Sized> Clone for AttachedDictionary<'_, B, D> {
    /// Copies the description; the dictionary itself is shared.
    fn clone(&self) -> Self {
        Self {
            dictionary: self.dictionary,
            source: self.source.clone(),
            target: self.target.clone(),
            scope: self.scope.clone(),
        }
    }
}

impl<'d, B: Backend, D: ActivationDictionary<B> + ?Sized> AttachedDictionary<'d, B, D> {
    /// Attaches an autoencoder to one activation.
    pub fn new(dictionary: &'d D, site: impl Into<ActivationSite>) -> Self {
        Self {
            dictionary,
            source: site.into(),
            target: None,
            scope: TokenScope::All,
        }
    }

    /// Attaches a transcoder that reads `source` and predicts `target`, which the model computes later.
    ///
    /// It reads the source after all actions there, whenever they are
    /// registered, as the part of the model that computes the target does. If
    /// both are the same activation, only actions registered earlier count.
    pub fn between(
        dictionary: &'d D,
        source: impl Into<ActivationSite>,
        target: impl Into<ActivationSite>,
    ) -> Self {
        Self {
            target: Some(target.into()),
            ..Self::new(dictionary, source)
        }
    }

    /// Limits the dictionary to the tokens that `mask` includes, `[batch, token]`.
    ///
    /// A mask belongs to one batch; attach the dictionary again for the next.
    /// It covers the tokens of one model call. A generation makes many, with
    /// other tokens; use [`Self::with_prompt_mask`] there.
    #[must_use]
    pub fn with_mask(mut self, mask: TokenMask<B>) -> Self {
        self.scope = TokenScope::Call(mask);
        self
    }

    /// Limits the dictionary to the prompt tokens that `mask` includes, and all generated ones.
    ///
    /// `mask` is `[batch, prompt column]`, padding included, like the mask of
    /// the generation request. If it excludes the whole prompt, the dictionary
    /// acts on the generated tokens only.
    ///
    /// ```
    /// use burn::tensor::backend::Backend;
    /// use transformers::{
    ///     CausalGenerationOutput, CausalGenerationRequest, Result, TokenMask,
    ///     architecture::HookedCausalLanguageModel,
    ///     dictionary::{AttachedDictionary, SparseAutoencoder},
    ///     generation::generate_causal_with_hooks,
    ///     intervention::{Hooks, Layer},
    /// };
    ///
    /// /// Generates while one feature is steered in every token but the one that begins the text.
    /// fn steered<B: Backend, M: HookedCausalLanguageModel<B>>(
    ///     model: &M,
    ///     request: CausalGenerationRequest<B>,
    ///     beginning: i64,
    ///     dictionary: &SparseAutoencoder<B>,
    ///     feature: usize,
    /// ) -> Result<CausalGenerationOutput> {
    ///     let mask = request.prompt.token_ids.clone().not_equal_elem(beginning);
    ///     let attached = AttachedDictionary::new(dictionary, Layer::decoder(8).residual_post())
    ///         .with_prompt_mask(TokenMask::new(mask));
    ///     let mut hooks = Hooks::new();
    ///     attached.steer(&mut hooks, feature, 8.0)?;
    ///     generate_causal_with_hooks(model, request, &mut hooks)
    /// }
    /// ```
    #[must_use]
    pub fn with_prompt_mask(mut self, mask: TokenMask<B>) -> Self {
        self.scope = TokenScope::Prompt(mask);
        self
    }

    /// Activation that is encoded.
    #[must_use]
    pub const fn source(&self) -> &ActivationSite {
        &self.source
    }

    /// Activation that is reconstructed or predicted.
    #[must_use]
    pub const fn target(&self) -> &ActivationSite {
        match &self.target {
            Some(target) => target,
            None => &self.source,
        }
    }

    // Actions.

    /// Retains the source and target activations of the next run.
    ///
    /// An autoencoder's activation is that at this place in the order of
    /// actions. A transcoder's source is what it reads when it is spliced in,
    /// after all actions there; see [`Self::between`].
    pub fn capture(&self, hooks: &mut Hooks<'_, B>) -> DictionaryCapture<'d, B, D> {
        let source = match &self.target {
            Some(target) => &self.source.upstream_of(target),
            None => &self.source,
        };
        DictionaryCapture {
            source: self.scope.capture(source, hooks),
            target: self
                .target
                .as_ref()
                .map(|target| self.scope.capture(target, hooks)),
            attached: self.clone(),
        }
    }

    /// Replaces the target activation by the dictionary's output `decode(f')`, without the error term.
    ///
    /// Pass no edits to measure the dictionary itself. A transcoder's output
    /// takes the place of what the model computed there.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for a read-only target, an unknown
    /// feature, or a non-finite edit. Unsuitable activations are reported by
    /// the run.
    pub fn replace<'h>(&self, hooks: &mut Hooks<'h, B>, edits: &[FeatureEdit]) -> Result<()>
    where
        'd: 'h,
    {
        ResolvedEdits::new(edits, self.dictionary.features())?;
        let (dictionary, edits) = (self.dictionary, edits.to_vec());
        self.connect(hooks, move |input, target, mask| {
            let input = zero_excluded_tokens(input, mask)?;
            let output = dictionary
                .predict_edited(input, &edits)?
                .cast(target.dtype());
            keep_excluded_tokens(target, output, mask).map(Change::Replace)
        })
    }

    /// Changes features and keeps the error term: `y' = y + decode(f') − decode(f)`.
    ///
    /// # Errors
    ///
    /// As [`Self::replace`].
    pub fn edit<'h>(&self, hooks: &mut Hooks<'h, B>, edits: &[FeatureEdit]) -> Result<()>
    where
        'd: 'h,
    {
        ResolvedEdits::new(edits, self.dictionary.features())?;
        let (dictionary, edits) = (self.dictionary, edits.to_vec());
        self.connect(hooks, move |input, target, mask| {
            let input = zero_excluded_tokens(input, mask)?;
            let effect = dictionary.edit_effect(input, &edits)?.cast(target.dtype());
            zero_excluded_tokens(effect, mask).map(Change::Add)
        })
    }

    /// Adds `strength` units of a feature to every token in scope: `y' = y + strength · d_j`.
    ///
    /// An autoencoder that normalizes its input measures features in the
    /// normalized activation. There `d_j` is multiplied by each token's own
    /// scale, as in a reconstruction, so the same `strength` adds a longer
    /// vector to a token of larger norm; see
    /// [`InputNormalization`](super::InputNormalization).
    ///
    /// # Errors
    ///
    /// As [`Self::edit`].
    pub fn steer<'h>(&self, hooks: &mut Hooks<'h, B>, feature: usize, strength: f64) -> Result<()>
    where
        'd: 'h,
    {
        self.edit(hooks, &[FeatureEdit::add(feature, strength)])
    }

    /// Removes a feature's contribution from every token in scope: `y' = y − f_j · d_j`.
    ///
    /// For an autoencoder that normalizes its input, `d_j` is scaled as in
    /// [`Self::steer`], so that exactly the feature's part of the
    /// reconstruction is removed.
    ///
    /// # Errors
    ///
    /// As [`Self::edit`].
    pub fn ablate<'h>(&self, hooks: &mut Hooks<'h, B>, feature: usize) -> Result<()>
    where
        'd: 'h,
    {
        self.edit(hooks, &[FeatureEdit::ablate(feature)])
    }

    /// Sets the target activation to zero on the tokens in scope.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for a read-only target.
    pub fn zero(&self, hooks: &mut Hooks<'_, B>) -> Result<()> {
        zero_site(self.target(), self.scope.clone(), hooks)
    }

    /// Runs a model three times and returns its loss with the target activation
    /// intact, replaced by the dictionary's output, and set to zero.
    ///
    /// `run` evaluates the model with the given hooks and returns one number,
    /// such as the mean next-token loss of a fixed batch. Tokens out of scope
    /// keep their activation in all three runs.
    ///
    /// # Errors
    ///
    /// Returns the errors of `run` and those of [`Self::replace`].
    pub fn spliced_loss(
        &self,
        run: impl FnMut(&mut Hooks<'d, B>) -> Result<f64>,
    ) -> Result<SplicedLoss> {
        spliced_loss(
            run,
            |hooks| self.replace(hooks, &[]),
            |hooks| self.zero(hooks),
        )
    }

    /// Registers a change of the target that depends on the source.
    ///
    /// `change` receives both activations and the mask of their tokens.
    /// Nothing is registered on failure.
    fn connect<'h>(
        &self,
        hooks: &mut Hooks<'h, B>,
        mut change: impl FnMut(Tensor<B, 3>, Tensor<B, 3>, Option<&TokenMask<B>>) -> Result<Change<B>>
        + 'h,
    ) -> Result<()> {
        let scope = self.scope.clone();
        let Some(target) = &self.target else {
            return self.source.try_change(hooks, move |activation, site| {
                let mask = scope.mask(&site.columns);
                change(activation.clone(), activation, mask.as_ref())
            });
        };
        target.require_writable()?;
        // Overwritten by every run, so a failed run leaves nothing for the next.
        let held = Rc::new(RefCell::new(None));
        let sink = Rc::clone(&held);
        let source = self.source.upstream_of(target);
        source.try_read(hooks, move |input| {
            *sink.borrow_mut() = Some(input);
            Ok(())
        });
        target.try_change(hooks, move |activation, site| {
            let input = held.borrow_mut().take().ok_or_else(|| {
                Error::configuration(
                    "dictionary.site",
                    "the model computed the target activation before the source activation",
                )
            })?;
            change(input, activation, scope.mask(&site.columns).as_ref())
        })
    }
}

/// Sets an activation to zero on the tokens in scope.
fn zero_site<B: Backend>(
    site: &ActivationSite,
    scope: TokenScope<B>,
    hooks: &mut Hooks<'_, B>,
) -> Result<()> {
    site.try_edit_at(hooks, move |activation, site| {
        let zeros = activation.zeros_like();
        keep_excluded_tokens(activation, zeros, scope.mask(&site.columns).as_ref())
    })
}

/// Measures a loss without actions, with `replace` registered, and with `zero` registered.
fn spliced_loss<'h, B: Backend>(
    mut run: impl FnMut(&mut Hooks<'h, B>) -> Result<f64>,
    replace: impl FnOnce(&mut Hooks<'h, B>) -> Result<()>,
    zero: impl FnOnce(&mut Hooks<'h, B>) -> Result<()>,
) -> Result<SplicedLoss> {
    // Registration errors surface before the first forward pass.
    let (mut replaced, mut zeroed) = (Hooks::new(), Hooks::new());
    replace(&mut replaced)?;
    zero(&mut zeroed)?;
    Ok(SplicedLoss {
        clean: run(&mut Hooks::new())?,
        spliced: run(&mut replaced)?,
        ablated: run(&mut zeroed)?,
    })
}

/// Activations retained by [`AttachedDictionary::capture`].
#[derive(Debug)]
pub struct DictionaryCapture<'d, B: Backend, D: ?Sized> {
    /// Dictionary and token scope with which the activations are interpreted.
    attached: AttachedDictionary<'d, B, D>,
    /// Encoded activation.
    source: SiteCapture,
    /// Predicted activation, if it is another one.
    target: Option<SiteCapture>,
}

impl<B: Backend, D: ActivationDictionary<B> + ?Sized> DictionaryCapture<'_, B, D> {
    /// Reads the tokens that `mask` includes instead, `[batch, column]` of the captured text.
    ///
    /// Use it after a generation whose rows ended at different lengths. A row
    /// with `n` generated tokens holds `n − 1` columns after its prompt,
    /// because the model never reads the last one; the rest are zeros.
    #[must_use]
    pub fn with_mask(mut self, mask: TokenMask<B>) -> Self {
        self.attached.scope = TokenScope::Call(mask);
        self
    }

    /// The activation that is encoded, detached, `[batch, token, input channel]`.
    ///
    /// # Errors
    ///
    /// Returns a configuration error before a successful run or for another
    /// [`Hooks`] collection.
    pub fn input(&self, hooks: &Hooks<'_, B>) -> Result<Tensor<B, 3>> {
        self.source.get(hooks)
    }

    /// The model's activation at the target, detached, `[batch, token, output channel]`.
    ///
    /// # Errors
    ///
    /// As [`Self::input`].
    pub fn target(&self, hooks: &Hooks<'_, B>) -> Result<Tensor<B, 3>> {
        self.target.as_ref().unwrap_or(&self.source).get(hooks)
    }

    /// Active features of every token in scope.
    ///
    /// # Errors
    ///
    /// As [`Self::input`], and for an activation the dictionary cannot read.
    pub fn features(&self, hooks: &Hooks<'_, B>) -> Result<SparseFeatures> {
        let input = self.input(hooks)?;
        let mask = self.attached.scope.of_text(&input)?;
        self.attached.dictionary.encode_sparse(input, mask.as_ref())
    }

    /// Adds how well the dictionary reproduces the target to `statistics`.
    ///
    /// # Errors
    ///
    /// As [`Self::features`], and for statistics of another width.
    pub fn record(
        &self,
        hooks: &Hooks<'_, B>,
        statistics: &mut ReconstructionStatistics,
    ) -> Result<()> {
        let input = self.input(hooks)?;
        let mask = self.attached.scope.of_text(&input)?;
        let input = zero_excluded_tokens(input, mask.as_ref())?;
        let output = self.attached.dictionary.predict_edited(input, &[])?;
        record_output(self.target(hooks)?, output, mask.as_ref(), statistics)
    }
}

/// Records the error of an output, in the output's dtype.
fn record_output<B: Backend>(
    target: Tensor<B, 3>,
    output: Tensor<B, 3>,
    mask: Option<&TokenMask<B>>,
    statistics: &mut ReconstructionStatistics,
) -> Result<()> {
    if target.dims() != output.dims() {
        return Err(Error::shape(
            "dictionary.output",
            format!("{:?}", target.dims()),
            format!("{:?}", output.dims()),
        ));
    }
    let target = zero_excluded_tokens(target.cast(output.dtype()), mask)?;
    let error = target.clone() - output;
    statistics.record(target, error, mask)
}

// A dictionary across all layers.

/// A [`CrossLayerTranscoder`] together with the activations it reads and writes in every layer.
///
/// Layer `ℓ` of the transcoder reads its source site and writes the target
/// sites of layer `ℓ` and all later ones, so the model must compute the
/// activations in the order source 0, target 0, source 1, and so on. Each
/// source is read after all actions there, as in [`AttachedDictionary::between`].
#[derive(Clone, Debug)]
pub struct AttachedCrossLayerTranscoder<'d, B: Backend> {
    /// Parameters, borrowed for as long as the hooks that use them.
    transcoder: &'d CrossLayerTranscoder<B>,
    /// Source and target of every layer.
    sites: Vec<(ActivationSite, ActivationSite)>,
    /// Tokens in scope.
    scope: TokenScope<B>,
}

impl<'d, B: Backend> AttachedCrossLayerTranscoder<'d, B> {
    /// Attaches a transcoder to one (source, target) pair per layer, in layer order.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for another number of pairs.
    pub fn new(
        transcoder: &'d CrossLayerTranscoder<B>,
        sites: Vec<(ActivationSite, ActivationSite)>,
    ) -> Result<Self> {
        if sites.len() != transcoder.layers.len() || sites.is_empty() {
            return Err(Error::configuration(
                "dictionary.sites",
                format!(
                    "a transcoder of {} layers needs as many pairs of sites, found {}",
                    transcoder.layers.len(),
                    sites.len()
                ),
            ));
        }
        Ok(Self {
            transcoder,
            sites,
            scope: TokenScope::All,
        })
    }

    /// Limits the transcoder to the tokens that `mask` includes, `[batch, token]`.
    ///
    /// As [`AttachedDictionary::with_mask`], for one model call.
    #[must_use]
    pub fn with_mask(mut self, mask: TokenMask<B>) -> Self {
        self.scope = TokenScope::Call(mask);
        self
    }

    /// Limits the transcoder to the prompt tokens that `mask` includes, and all generated ones.
    ///
    /// As [`AttachedDictionary::with_prompt_mask`].
    #[must_use]
    pub fn with_prompt_mask(mut self, mask: TokenMask<B>) -> Self {
        self.scope = TokenScope::Prompt(mask);
        self
    }

    /// Source and target of every layer.
    #[must_use]
    pub fn sites(&self) -> &[(ActivationSite, ActivationSite)] {
        &self.sites
    }

    /// Retains all source and target activations of the next run.
    pub fn capture(&self, hooks: &mut Hooks<'_, B>) -> CrossLayerCapture<'d, B> {
        CrossLayerCapture {
            captures: self
                .sites
                .iter()
                .map(|(source, target)| {
                    let source = self.scope.capture(&source.upstream_of(target), hooks);
                    (source, self.scope.capture(target, hooks))
                })
                .collect(),
            attached: self.clone(),
        }
    }

    /// Replaces every target by its prediction from edited features, without error terms.
    ///
    /// Later layers read activations that already contain the earlier
    /// predictions, as in circuit-tracer's replacement model without errors.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for a read-only target, an unknown layer
    /// or feature, or a non-finite edit. Unsuitable activations are reported
    /// by the run.
    pub fn replace<'h>(&self, hooks: &mut Hooks<'h, B>, edits: &[LayerFeatureEdit]) -> Result<()>
    where
        'd: 'h,
    {
        self.connect(
            hooks,
            CrossLayerPass::new(self.transcoder, edits, None)?,
            |pass, layer, target, mask| {
                let output = pass.prediction(layer)?.cast(target.dtype());
                keep_excluded_tokens(target, output, mask).map(Change::Replace)
            },
        )
    }

    /// Changes features and keeps every error term.
    ///
    /// Each target changes by `Σ_{edited j} (f'_j − f_j) d_j` over the edited
    /// features of its own and earlier layers. The model computes everything
    /// else, including how later layers respond.
    ///
    /// # Errors
    ///
    /// As [`Self::replace`].
    pub fn edit<'h>(&self, hooks: &mut Hooks<'h, B>, edits: &[LayerFeatureEdit]) -> Result<()>
    where
        'd: 'h,
    {
        self.connect(
            hooks,
            CrossLayerPass::edit_effects(self.transcoder, edits, None)?,
            |pass, layer, target, _| {
                Ok(match pass.effect(layer)? {
                    Some(effect) => Change::Add(effect.cast(target.dtype())),
                    None => Change::Keep,
                })
            },
        )
    }

    /// Sets every target activation to zero on the tokens in scope.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for a read-only target.
    pub fn zero(&self, hooks: &mut Hooks<'_, B>) -> Result<()> {
        self.require_writable()?;
        self.sites
            .iter()
            .try_for_each(|(_, target)| zero_site(target, self.scope.clone(), hooks))
    }

    /// Loss with all targets intact, replaced by their predictions, and set to zero.
    ///
    /// See [`AttachedDictionary::spliced_loss`].
    ///
    /// # Errors
    ///
    /// Returns the errors of `run` and those of [`Self::replace`].
    pub fn spliced_loss(
        &self,
        run: impl FnMut(&mut Hooks<'d, B>) -> Result<f64>,
    ) -> Result<SplicedLoss> {
        spliced_loss(
            run,
            |hooks| self.replace(hooks, &[]),
            |hooks| self.zero(hooks),
        )
    }

    /// Refuses read-only targets before anything is registered.
    fn require_writable(&self) -> Result<()> {
        self.sites
            .iter()
            .try_for_each(|(_, target)| target.require_writable())
    }

    /// Feeds every source to `pass` and lets `change` decide about every target.
    ///
    /// `change` receives the pass, the layer, the target activation, and the
    /// mask of its tokens.
    fn connect<'h>(
        &self,
        hooks: &mut Hooks<'h, B>,
        pass: CrossLayerPass<'d, B>,
        change: impl Fn(
            &mut CrossLayerPass<'d, B>,
            usize,
            Tensor<B, 3>,
            Option<&TokenMask<B>>,
        ) -> Result<Change<B>>
        + 'h,
    ) -> Result<()>
    where
        'd: 'h,
    {
        self.require_writable()?;
        // Reading layer zero restarts the pass, so every run begins afresh.
        let (pass, change) = (Rc::new(RefCell::new(pass)), Rc::new(change));
        for (layer, (source, target)) in self.sites.iter().enumerate() {
            let (reader, scope) = (Rc::clone(&pass), self.scope.clone());
            let source = source.upstream_of(target);
            source.try_read_at(hooks, move |input, site| {
                let mut pass = reader.borrow_mut();
                if layer == 0 {
                    // Another model call may hold other tokens of the text.
                    pass.set_mask(scope.mask(&site.columns));
                }
                pass.read(layer, input)
            });
            let (writer, change) = (Rc::clone(&pass), Rc::clone(&change));
            let scope = self.scope.clone();
            target.try_change(hooks, move |activation, site| {
                let mask = scope.mask(&site.columns);
                change(&mut writer.borrow_mut(), layer, activation, mask.as_ref())
            })?;
        }
        Ok(())
    }
}

/// Activations retained by [`AttachedCrossLayerTranscoder::capture`].
#[derive(Clone, Debug)]
pub struct CrossLayerCapture<'d, B: Backend> {
    /// Transcoder and token scope with which the activations are interpreted.
    attached: AttachedCrossLayerTranscoder<'d, B>,
    /// Source and target of every layer.
    captures: Vec<(SiteCapture, SiteCapture)>,
}

impl<B: Backend> CrossLayerCapture<'_, B> {
    /// Reads the tokens that `mask` includes instead, `[batch, column]` of the captured text.
    ///
    /// As [`DictionaryCapture::with_mask`].
    #[must_use]
    pub fn with_mask(mut self, mask: TokenMask<B>) -> Self {
        self.attached.scope = TokenScope::Call(mask);
        self
    }

    /// Active features that each layer reads, in layer order.
    ///
    /// # Errors
    ///
    /// Returns a configuration error before a successful run or for another
    /// [`Hooks`] collection, and an error for an unsuitable activation.
    pub fn features(&self, hooks: &Hooks<'_, B>) -> Result<Vec<SparseFeatures>> {
        self.captures
            .iter()
            .enumerate()
            .map(|(layer, (source, _))| {
                let input = source.get(hooks)?;
                let mask = self.attached.scope.of_text(&input)?;
                self.attached
                    .transcoder
                    .encode_sparse(layer, input, mask.as_ref())
            })
            .collect()
    }

    /// How well each layer's output is predicted from the captured inputs, in layer order.
    ///
    /// The inputs are those of the captured run, not of a run with
    /// predictions spliced in.
    ///
    /// # Errors
    ///
    /// As [`Self::features`].
    pub fn statistics(&self, hooks: &Hooks<'_, B>) -> Result<Vec<ReconstructionStatistics>> {
        let mut pass = CrossLayerPass::new(self.attached.transcoder, &[], None)?;
        self.captures
            .iter()
            .enumerate()
            .map(|(layer, (source, target))| {
                let input = source.get(hooks)?;
                let mask = self.attached.scope.of_text(&input)?;
                if layer == 0 {
                    pass.set_mask(mask.clone());
                }
                pass.read(layer, input)?;
                let mut statistics = ReconstructionStatistics::new();
                record_output(
                    target.get(hooks)?,
                    pass.prediction(layer)?,
                    mask.as_ref(),
                    &mut statistics,
                )?;
                Ok(statistics)
            })
            .collect()
    }
}

#[cfg(test)]
#[path = "splice_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "splice_generation_tests.rs"]
mod generation_tests;
