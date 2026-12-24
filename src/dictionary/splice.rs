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
//! # Several dictionaries
//!
//! Actions run in registration order at each point. Dictionaries at different
//! layers can share one collection, and a capture registered after an edit of
//! the same activation sees the edited values.

use std::{cell::RefCell, rc::Rc};

use burn::tensor::{Tensor, backend::Backend};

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
    /// Tokens in scope; all without a mask.
    mask: Option<TokenMask<B>>,
}

impl<B: Backend, D: ?Sized> Clone for AttachedDictionary<'_, B, D> {
    /// Copies the description; the dictionary itself is shared.
    fn clone(&self) -> Self {
        Self {
            dictionary: self.dictionary,
            source: self.source.clone(),
            target: self.target.clone(),
            mask: self.mask.clone(),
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
            mask: None,
        }
    }

    /// Attaches a transcoder that reads `source` and predicts `target`, which the model computes later.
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
    #[must_use]
    pub fn with_mask(mut self, mask: TokenMask<B>) -> Self {
        self.mask = Some(mask);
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
    pub fn capture(&self, hooks: &mut Hooks<'_, B>) -> DictionaryCapture<'d, B, D> {
        DictionaryCapture {
            source: self.source.capture(hooks),
            target: self.target.as_ref().map(|target| target.capture(hooks)),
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
        let (dictionary, edits, mask) = (self.dictionary, edits.to_vec(), self.mask.clone());
        self.connect(hooks, move |input, target| {
            let input = zero_excluded_tokens(input, mask.as_ref())?;
            let output = dictionary
                .predict_edited(input, &edits)?
                .cast(target.dtype());
            keep_excluded_tokens(target, output, mask.as_ref()).map(Change::Replace)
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
        let (dictionary, edits, mask) = (self.dictionary, edits.to_vec(), self.mask.clone());
        self.connect(hooks, move |input, target| {
            let input = zero_excluded_tokens(input, mask.as_ref())?;
            let effect = dictionary.edit_effect(input, &edits)?.cast(target.dtype());
            zero_excluded_tokens(effect, mask.as_ref()).map(Change::Add)
        })
    }

    /// Adds `strength` units of a feature to every token in scope: `y' = y + strength · d_j`.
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
        zero_site(self.target(), self.mask.clone(), hooks)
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
    /// `change` receives both activations. Nothing is registered on failure.
    fn connect<'h>(
        &self,
        hooks: &mut Hooks<'h, B>,
        mut change: impl FnMut(Tensor<B, 3>, Tensor<B, 3>) -> Result<Change<B>> + 'h,
    ) -> Result<()> {
        let Some(target) = &self.target else {
            return self.source.try_change(hooks, move |activation| {
                change(activation.clone(), activation)
            });
        };
        target.require_writable()?;
        // Overwritten by every run, so a failed run leaves nothing for the next.
        let held = Rc::new(RefCell::new(None));
        let sink = Rc::clone(&held);
        self.source.try_read(hooks, move |input| {
            *sink.borrow_mut() = Some(input);
            Ok(())
        });
        target.try_change(hooks, move |activation| {
            let input = held.borrow_mut().take().ok_or_else(|| {
                Error::configuration(
                    "dictionary.site",
                    "the model computed the target activation before the source activation",
                )
            })?;
            change(input, activation)
        })
    }
}

/// Sets an activation to zero on the tokens in scope.
fn zero_site<B: Backend>(
    site: &ActivationSite,
    mask: Option<TokenMask<B>>,
    hooks: &mut Hooks<'_, B>,
) -> Result<()> {
    site.try_edit(hooks, move |activation| {
        let zeros = activation.zeros_like();
        keep_excluded_tokens(activation, zeros, mask.as_ref())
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
        self.attached
            .dictionary
            .encode_sparse(self.input(hooks)?, self.attached.mask.as_ref())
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
        let mask = self.attached.mask.as_ref();
        let input = zero_excluded_tokens(self.input(hooks)?, mask)?;
        let output = self.attached.dictionary.predict_edited(input, &[])?;
        record_output(self.target(hooks)?, output, mask, statistics)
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
/// activations in the order source 0, target 0, source 1, and so on.
#[derive(Clone, Debug)]
pub struct AttachedCrossLayerTranscoder<'d, B: Backend> {
    /// Parameters, borrowed for as long as the hooks that use them.
    transcoder: &'d CrossLayerTranscoder<B>,
    /// Source and target of every layer.
    sites: Vec<(ActivationSite, ActivationSite)>,
    /// Tokens in scope; all without a mask.
    mask: Option<TokenMask<B>>,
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
            mask: None,
        })
    }

    /// Limits the transcoder to the tokens that `mask` includes, `[batch, token]`.
    #[must_use]
    pub fn with_mask(mut self, mask: TokenMask<B>) -> Self {
        self.mask = Some(mask);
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
                .map(|(source, target)| (source.capture(hooks), target.capture(hooks)))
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
        let mask = self.mask.clone();
        self.connect(
            hooks,
            CrossLayerPass::new(self.transcoder, edits, self.mask.as_ref())?,
            move |pass, layer, target| {
                let output = pass.prediction(layer)?.cast(target.dtype());
                keep_excluded_tokens(target, output, mask.as_ref()).map(Change::Replace)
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
            CrossLayerPass::edit_effects(self.transcoder, edits, self.mask.as_ref())?,
            |pass, layer, target| {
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
            .try_for_each(|(_, target)| zero_site(target, self.mask.clone(), hooks))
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
    fn connect<'h>(
        &self,
        hooks: &mut Hooks<'h, B>,
        pass: CrossLayerPass<'d, B>,
        change: impl Fn(&mut CrossLayerPass<'d, B>, usize, Tensor<B, 3>) -> Result<Change<B>> + 'h,
    ) -> Result<()>
    where
        'd: 'h,
    {
        self.require_writable()?;
        // Reading layer zero restarts the pass, so every run begins afresh.
        let (pass, change) = (Rc::new(RefCell::new(pass)), Rc::new(change));
        for (layer, (source, target)) in self.sites.iter().enumerate() {
            let reader = Rc::clone(&pass);
            source.try_read(hooks, move |input| reader.borrow_mut().read(layer, input));
            let (writer, change) = (Rc::clone(&pass), Rc::clone(&change));
            target.try_change(hooks, move |activation| {
                change(&mut writer.borrow_mut(), layer, activation)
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
                self.attached.transcoder.encode_sparse(
                    layer,
                    source.get(hooks)?,
                    self.attached.mask.as_ref(),
                )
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
        let mask = self.attached.mask.as_ref();
        let mut pass = CrossLayerPass::new(self.attached.transcoder, &[], mask)?;
        self.captures
            .iter()
            .enumerate()
            .map(|(layer, (source, target))| {
                pass.read(layer, source.get(hooks)?)?;
                let mut statistics = ReconstructionStatistics::new();
                record_output(
                    target.get(hooks)?,
                    pass.prediction(layer)?,
                    mask,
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
