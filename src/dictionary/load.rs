//! Strict loaders for published dictionaries.
//!
//! | function | publisher | files |
//! | --- | --- | --- |
//! | [`saelens`] | SAELens, old and current layouts | `cfg.json`, `sae_weights.safetensors` |
//! | [`gemma_scope`] | Gemma Scope | `params.npz` |
//! | [`gemma_scope_2`], [`gemma_scope_2_cross_layer`] | Gemma Scope 2 | `config.json`, `params.safetensors` or `params_layer_L.safetensors` |
//! | [`sparsify`] | EleutherAI `sparsify` | `cfg.json`, `sae.safetensors` |
//! | [`llama_scope`] | Llama Scope | `hyperparams.json`, `checkpoints/final.safetensors` |
//! | [`circuit_tracer`], [`circuit_tracer_cross_layer`] | circuit-tracer | `config.yaml`, `layer_L.safetensors` or `W_enc_L.safetensors` and `W_dec_L.safetensors` |
//!
//! [`dictionary()`] recognizes the format of a single dictionary from its file
//! names. For other SafeTensors files, map the stored names onto the
//! parameters yourself, as [`SparseAutoencoderConfig::expected_tensors`]
//! shows.
//!
//! ```no_run
//! use burn::backend::Flex;
//! use transformers::{
//!     AutoCausalLm, AutoLoadOptions, CausalLmInput, ForwardOptions, Result,
//!     dictionary::load::{self, DictionaryLoadOptions},
//!     intervention::Hooks,
//! };
//!
//! # fn features(input: CausalLmInput<Flex>) -> Result<()> {
//! let device = Default::default();
//! let model = AutoCausalLm::<Flex>::load_local("Llama-3.1-8B", &AutoLoadOptions::default(), &device)?;
//! let options = DictionaryLoadOptions::default();
//! let published = load::dictionary::<Flex>("Llama3_1-8B-Base-L15R-8x", &options, &device)?;
//! println!("trained on {:?}, reads {}", published.model, published.source()?);
//!
//! // The published name decides where in the model the dictionary attaches.
//! let attached = published.attach(&model)?;
//! let mut hooks = Hooks::new();
//! let captured = attached.capture(&mut hooks);
//! model.model().forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;
//! println!("{:?}", captured.features(&hooks)?.top(0, 0, 10));
//! # Ok(())
//! # }
//! ```
//!
//! # Strictness
//!
//! A dictionary that is loaded slightly wrong still produces plausible
//! features. The loaders therefore check that every setting is understood,
//! that exactly the expected tensors exist with the expected shapes, and that
//! all parameters share one floating dtype, before they read any tensor.
//! Settings that only concern training are listed by name in each loader and
//! returned in [`PublishedDictionary::settings`]; anything else is an error
//! that names the setting. The one exception is `metadata` in SAELens files,
//! where publishers may write any note: its unknown keys are returned as well,
//! but not checked. Where a publisher's convention differs from this library's
//! equations, such as an input scale or a TopK ranked by decoder norms, the
//! loader folds it into the weights.
//!
//! Files are treated as untrusted: sizes are checked before memory is
//! allocated, and nothing in a file is executed. A compressed NumPy archive
//! may not expand beyond 16 times its size, or 64 MiB. SafeTensors files must lie
//! inside the folder even if they are links; for the links of a Hugging Face
//! cache, inside the repository's directory there. Python pickles (`.pt`,
//! `.pth`, `.bin`, `.pkl`) can run arbitrary code when they are loaded, so
//! they are refused with instructions for converting them.
//!
//! # What the files do not say
//!
//! Some dictionaries expect activations from a processed model, or a constant
//! input scale, without their files saying so. [`DictionaryLoadOptions`] has a
//! field for each such fact, and a loader that needs one returns an error that
//! explains the choice.
//!
//! [`SparseAutoencoderConfig::expected_tensors`]: super::SparseAutoencoderConfig::expected_tensors

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

use burn::tensor::{Tensor, backend::Backend};
use serde_json::{Map, Value};

use crate::{
    Error, Result, TokenMask,
    checkpoint::{ArtifactLimits, DTypePolicy, ExpectedTensor},
};

use super::{
    autoencoder::SparseAutoencoder,
    config::{CrossLayerTranscoderConfig, SparseAutoencoderConfig, TranscoderConfig},
    cross_layer::CrossLayerTranscoder,
    features::{FeatureEdit, SparseFeatures},
    published::{BlockLayouts, PublishedSite},
    splice::{ActivationDictionary, AttachedCrossLayerTranscoder, AttachedDictionary},
    transcoder::Transcoder,
};

mod archive;
mod circuit_tracer;
mod flat_yaml;
mod fold;
mod gemma_scope;
mod llama_scope;
mod npy;
mod npz;
mod parameters;
#[cfg(all(test, unix))]
mod published_tests;
mod saelens;
mod settings;
mod sparsify;
#[cfg(test)]
mod test_support;
mod weights;

use settings::artifact;
use weights::{Assignment, HostTensors, TensorFile, install};

pub use parameters::DictionaryParameterError;

// Options.

/// What a dictionary computes, for files that do not say it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DictionaryKind {
    /// Reconstructs the activation that it encodes.
    Autoencoder,
    /// Predicts another activation.
    Transcoder,
}

/// Choices and missing facts for loading a dictionary.
///
/// The default is right for files that describe themselves completely.
#[derive(Clone, Debug, Default)]
pub struct DictionaryLoadOptions {
    /// Dtype of the parameters.
    ///
    /// [`DTypePolicy::Auto`] uses the dtype that the configuration names,
    /// in which the publisher's code computes, or else the stored one. Use
    /// [`DTypePolicy::Cast`] to load a BF16 file on a backend without BF16, or
    /// to compute in F32 what is published in half precision.
    pub dtype: DTypePolicy,
    /// Constant `s` by which activations were multiplied during training.
    ///
    /// Needed for SAELens files with `normalize_activations:
    /// expected_average_only_in`, and refused for all others. It is
    /// `√d / mean(‖x‖₂)` over the training activations. The loader folds it
    /// into the weights, so that the dictionary reads raw activations.
    pub input_scale: Option<f64>,
    /// Whether to subtract each token's channel mean before encoding; see
    /// [`InputPolicy::center_channels`](super::InputPolicy::center_channels).
    ///
    /// SAELens before version 3.19.2 removed the channel mean from the
    /// residual stream of every model with LayerNorm. You must choose for its
    /// files if they request that, or if they do not mention it and an older or
    /// unknown version trained the dictionary, unless it makes no difference to
    /// the dictionary. Otherwise `None` means no.
    pub center_channels: Option<bool>,
    /// Kind of dictionary. Needed only for old `sparsify` files without their
    /// run's configuration; for all others a different kind is an error.
    pub kind: Option<DictionaryKind>,
    /// Size limits for untrusted files.
    pub limits: ArtifactLimits,
}

// Results.

/// A dictionary with one source and one target activation.
///
/// It can be attached to a model as it is ([`ActivationDictionary`]); use
/// [`Self::into_autoencoder`] or [`Self::into_transcoder`] for the complete
/// interface of the module.
#[derive(Clone, Debug)]
pub enum LoadedDictionary<B: Backend> {
    /// Reconstructs the activation that it encodes.
    Autoencoder(
        /// The module.
        SparseAutoencoder<B>,
    ),
    /// Predicts another activation.
    Transcoder(
        /// The module.
        Transcoder<B>,
    ),
}

impl<B: Backend> LoadedDictionary<B> {
    /// Which of the two it is.
    #[must_use]
    pub const fn kind(&self) -> DictionaryKind {
        match self {
            Self::Autoencoder(_) => DictionaryKind::Autoencoder,
            Self::Transcoder(_) => DictionaryKind::Transcoder,
        }
    }

    /// The sparse autoencoder.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for a transcoder.
    pub fn into_autoencoder(self) -> Result<SparseAutoencoder<B>> {
        match self {
            Self::Autoencoder(dictionary) => Ok(dictionary),
            Self::Transcoder(_) => Err(Error::configuration(
                "dictionary.kind",
                "this dictionary is a transcoder, not an autoencoder",
            )),
        }
    }

    /// The transcoder.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for an autoencoder.
    pub fn into_transcoder(self) -> Result<Transcoder<B>> {
        match self {
            Self::Transcoder(dictionary) => Ok(dictionary),
            Self::Autoencoder(_) => Err(Error::configuration(
                "dictionary.kind",
                "this dictionary is an autoencoder, not a transcoder",
            )),
        }
    }

    /// The module as a dictionary of either kind.
    fn as_dictionary(&self) -> &dyn ActivationDictionary<B> {
        match self {
            Self::Autoencoder(dictionary) => dictionary,
            Self::Transcoder(dictionary) => dictionary,
        }
    }

    /// Replaces encoder and decoder.
    fn fold(self, change: impl FnOnce(fold::Halves<B>) -> fold::Halves<B>) -> Self {
        match self {
            Self::Autoencoder(dictionary) => {
                let (encoder, decoder) = change((dictionary.encoder, dictionary.decoder));
                Self::Autoencoder(SparseAutoencoder {
                    encoder,
                    decoder,
                    input: dictionary.input,
                })
            }
            Self::Transcoder(dictionary) => {
                let (encoder, decoder) = change((dictionary.encoder, dictionary.decoder));
                Self::Transcoder(Transcoder {
                    encoder,
                    decoder,
                    skip: dictionary.skip,
                    input: dictionary.input,
                })
            }
        }
    }
}

impl<B: Backend> ActivationDictionary<B> for LoadedDictionary<B> {
    /// Dictionary size.
    fn features(&self) -> usize {
        self.as_dictionary().features()
    }

    /// Active features of the loaded module.
    fn encode_sparse(
        &self,
        input: Tensor<B, 3>,
        mask: Option<&TokenMask<B>>,
    ) -> Result<SparseFeatures> {
        self.as_dictionary().encode_sparse(input, mask)
    }

    /// Reconstruction or prediction of the loaded module after edits.
    fn predict_edited(&self, input: Tensor<B, 3>, edits: &[FeatureEdit]) -> Result<Tensor<B, 3>> {
        self.as_dictionary().predict_edited(input, edits)
    }

    /// Change of that output through the edits.
    fn edit_effect(&self, input: Tensor<B, 3>, edits: &[FeatureEdit]) -> Result<Tensor<B, 3>> {
        self.as_dictionary().edit_effect(input, edits)
    }
}

/// An activation named by a file, or the reason why it cannot be determined.
///
/// The weights are usable without it, so the reason becomes an error only
/// when somebody asks for the activation.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Site(
    /// The parsed name, or what is wrong with it.
    std::result::Result<PublishedSite, String>,
);

impl Site {
    /// Keeps the outcome of parsing a name.
    fn new(site: Result<PublishedSite>) -> Self {
        Self(site.map_err(|error| match error {
            Error::Configuration { reason, .. } => reason,
            other => other.to_string(),
        }))
    }

    /// No activation, for the given reason.
    fn unknown(reason: &str) -> Self {
        Self(Err(reason.to_owned()))
    }

    /// The activation.
    fn get(&self) -> Result<PublishedSite> {
        self.0
            .clone()
            .map_err(|reason| Error::configuration("dictionary.site", reason))
    }
}

/// A loaded dictionary with what its files say about it.
#[derive(Clone, Debug)]
pub struct PublishedDictionary<B: Backend> {
    /// The module, in the parameter dtype and with all conventions folded in.
    pub dictionary: LoadedDictionary<B>,
    /// Name of the model on which it was trained, in the publisher's spelling.
    pub model: Option<String>,
    /// Every setting of the configuration file, or an empty map without one.
    ///
    /// Look here for facts about the training data, such as whether prompts
    /// began with the beginning-of-sequence token (`prepend_bos`) and which
    /// positions were used (`seqpos_slice`).
    pub settings: Map<String, Value>,
    /// Encoded activation.
    source: Site,
    /// Predicted activation of a transcoder.
    target: Option<Site>,
}

impl<B: Backend> PublishedDictionary<B> {
    /// Activation that is encoded, as the publisher names it.
    ///
    /// # Errors
    ///
    /// Returns a configuration error if the files name none, or one that this
    /// library does not know. Attach the dictionary with
    /// [`AttachedDictionary::new`] to a point of your choice then.
    pub fn source(&self) -> Result<PublishedSite> {
        self.source.get()
    }

    /// Activation that is reconstructed or predicted.
    ///
    /// # Errors
    ///
    /// As [`Self::source`].
    pub fn target(&self) -> Result<PublishedSite> {
        self.target.as_ref().unwrap_or(&self.source).get()
    }

    /// Attaches the dictionary to the points of a model that equal its activations.
    ///
    /// `model` is a causal model of the library or the [`BlockLayout`] of
    /// your own; only its description is used. Whether the dictionary was
    /// trained on this very model is for you to check, see [`Self::model`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::source`] and [`Self::target`], and those
    /// of [`BlockLayouts::published_site`] if the model has no equal activation.
    ///
    /// [`BlockLayout`]: super::BlockLayout
    pub fn attach<M: BlockLayouts + ?Sized>(
        &self,
        model: &M,
    ) -> Result<AttachedDictionary<'_, B, LoadedDictionary<B>>> {
        let source = model.published_site(self.source()?)?;
        Ok(match &self.target {
            None => AttachedDictionary::new(&self.dictionary, source),
            Some(target) => {
                let target = model.published_site(target.get()?)?;
                AttachedDictionary::between(&self.dictionary, source, target)
            }
        })
    }
}

/// A loaded cross-layer transcoder with what its files say about it.
#[derive(Clone, Debug)]
pub struct PublishedCrossLayerTranscoder<B: Backend> {
    /// The module.
    pub transcoder: CrossLayerTranscoder<B>,
    /// Name of the model on which it was trained, in the publisher's spelling.
    pub model: Option<String>,
    /// Every setting of the configuration file.
    pub settings: Map<String, Value>,
    /// Encoded and predicted activation of every layer.
    sites: Vec<(Site, Site)>,
}

impl<B: Backend> PublishedCrossLayerTranscoder<B> {
    /// Encoded and predicted activation of every layer, as the publisher names them.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for names that this library does not know.
    pub fn sites(&self) -> Result<Vec<(PublishedSite, PublishedSite)>> {
        self.sites
            .iter()
            .map(|(source, target)| Ok((source.get()?, target.get()?)))
            .collect()
    }

    /// Attaches the transcoder to the points of a model that equal its activations.
    ///
    /// # Errors
    ///
    /// As [`PublishedDictionary::attach`].
    pub fn attach<M: BlockLayouts + ?Sized>(
        &self,
        model: &M,
    ) -> Result<AttachedCrossLayerTranscoder<'_, B>> {
        let sites = self
            .sites()?
            .into_iter()
            .map(|(source, target)| {
                Ok((model.published_site(source)?, model.published_site(target)?))
            })
            .collect::<Result<Vec<_>>>()?;
        AttachedCrossLayerTranscoder::new(&self.transcoder, sites)
    }
}

// Loaders.

/// Loads a dictionary whose format is recognized by its file names.
///
/// `path` is the folder of one dictionary, or a Gemma Scope archive below the
/// name of its repository, which says what the archive contains.
///
/// # Errors
///
/// Returns an error for an unknown format, a pickle, a folder with one
/// dictionary per layer (which has its own function), and everything that the
/// format's loader refuses.
pub fn dictionary<B: Backend>(
    path: impl AsRef<Path>,
    options: &DictionaryLoadOptions,
    device: &B::Device,
) -> Result<PublishedDictionary<B>> {
    let path = path.as_ref();
    let extension = path.extension().and_then(|extension| extension.to_str());
    if path.is_file() && extension != Some("npz") {
        return Err(if is_pickle(path) {
            pickle_error(path)
        } else {
            artifact(
                path,
                "pass the folder that contains the tensors together with their configuration",
            )
        });
    }
    let has = |name: &str| path.join(name).is_file();
    if has(llama_scope::CONFIG) {
        return llama_scope(path, options, device);
    }
    if has(saelens::WEIGHTS) {
        return saelens(path, options, device);
    }
    if has(sparsify::WEIGHTS) {
        return sparsify(path, options, device);
    }
    if has(gemma_scope::WEIGHTS) {
        return gemma_scope_2(path, options, device);
    }
    if path.is_file() || has(gemma_scope::ARCHIVE) {
        let absolute = std::path::absolute(path).map_err(|source| Error::io(path, source))?;
        let sites = gemma_scope::sites_from_path(&absolute).ok_or_else(|| {
            artifact(
                path,
                "the archive does not say which activation it belongs to, and its path contains no `gemma-scope-…/layer_L`; call `load::gemma_scope` with the activation",
            )
        })?;
        return gemma_scope(path, sites, options, device);
    }
    if has(circuit_tracer::CONFIG) {
        return Err(artifact(
            path,
            "this folder holds transcoders for all layers; use `load::circuit_tracer` for one of them, or `load::circuit_tracer_cross_layer`",
        ));
    }
    if has(&format!("{}0.safetensors", gemma_scope::LAYER_WEIGHTS)) {
        return Err(artifact(
            path,
            "this folder holds a cross-layer transcoder; use `load::gemma_scope_2_cross_layer`",
        ));
    }
    Err(missing(
        path,
        "contains no files of a supported dictionary format",
    ))
}

/// Loads a SAELens autoencoder or transcoder from its folder.
///
/// Supported are the architectures `standard`, `gated`, `topk`, `jumprelu`,
/// the training checkpoints `batchtopk` and `matryoshka_batchtopk`, and
/// transcoders with ReLU, TopK, or JumpReLU, with or without skip connection.
/// `prepend_bos`, `context_size`, and `seqpos_slice` describe the training
/// data and are returned in [`PublishedDictionary::settings`].
///
/// # Errors
///
/// Returns an error for malformed files, unknown settings or tensors, other
/// architectures and activation functions, and facts that
/// [`DictionaryLoadOptions`] must supply.
pub fn saelens<B: Backend>(
    folder: impl AsRef<Path>,
    options: &DictionaryLoadOptions,
    device: &B::Device,
) -> Result<PublishedDictionary<B>> {
    saelens::load(folder.as_ref(), options, device)
}

/// Loads a Gemma Scope archive `params.npz`, or the folder that contains it.
///
/// The archive does not say what it belongs to, so you pass the encoded and
/// the reconstructed activation; two different ones make it a transcoder.
/// [`PublishedSite::from_gemma_scope`] derives both from the names of the
/// repository and folder. With [`PublishedSite::TokenEmbedding`] the
/// dictionary is rescaled for embeddings multiplied by `√d`, as Gemma does.
///
/// # Errors
///
/// Returns an error for malformed archives, and for missing, unknown, or
/// inconsistent arrays.
pub fn gemma_scope<B: Backend>(
    path: impl AsRef<Path>,
    sites: (PublishedSite, PublishedSite),
    options: &DictionaryLoadOptions,
    device: &B::Device,
) -> Result<PublishedDictionary<B>> {
    gemma_scope::load_archive(path.as_ref(), sites, options, device)
}

/// Loads an autoencoder or transcoder of Gemma Scope 2 from its folder.
///
/// # Errors
///
/// Returns an error for malformed files, unknown settings or tensors,
/// crosscoders, and cross-layer transcoders, which
/// [`gemma_scope_2_cross_layer`] loads.
pub fn gemma_scope_2<B: Backend>(
    folder: impl AsRef<Path>,
    options: &DictionaryLoadOptions,
    device: &B::Device,
) -> Result<PublishedDictionary<B>> {
    gemma_scope::load(folder.as_ref(), options, device)
}

/// Loads a cross-layer transcoder of Gemma Scope 2 from its folder.
///
/// The files also store decoder vectors from each layer to earlier ones. They
/// cannot act in a forward pass, and the reference implementation drops them,
/// so they are not loaded.
///
/// # Errors
///
/// Returns an error for malformed files, unknown settings or tensors, and an
/// incomplete set of layers.
pub fn gemma_scope_2_cross_layer<B: Backend>(
    folder: impl AsRef<Path>,
    options: &DictionaryLoadOptions,
    device: &B::Device,
) -> Result<PublishedCrossLayerTranscoder<B>> {
    gemma_scope::load_cross_layer(folder.as_ref(), options, device)
}

/// Loads an EleutherAI `sparsify` autoencoder or transcoder from its folder.
///
/// The folder must keep its name, such as `layers.5.mlp`, which is the only
/// place that says to which module it belongs. Keep the run's `config.json`
/// in the folder above: it contains the model name and, for older files,
/// whether they are transcoders. Another program's file of that name does no
/// harm.
///
/// # Errors
///
/// Returns an error for malformed files, unknown settings or tensors, and
/// when the kind of dictionary cannot be determined.
pub fn sparsify<B: Backend>(
    folder: impl AsRef<Path>,
    options: &DictionaryLoadOptions,
    device: &B::Device,
) -> Result<PublishedDictionary<B>> {
    sparsify::load(folder.as_ref(), options, device)
}

/// Loads a Llama Scope autoencoder or transcoder from its folder.
///
/// Decoder vectors have unit length and features measure contributions, as in
/// the publisher's inference code.
///
/// # Errors
///
/// Returns an error for malformed files, and for settings that no published
/// dictionary of the collection uses.
pub fn llama_scope<B: Backend>(
    folder: impl AsRef<Path>,
    options: &DictionaryLoadOptions,
    device: &B::Device,
) -> Result<PublishedDictionary<B>> {
    llama_scope::load(folder.as_ref(), options, device)
}

/// Loads the transcoder of one layer from a circuit-tracer transcoder set.
///
/// # Errors
///
/// Returns an error for malformed files, unknown settings or tensors, TopK
/// sets, and sets that only point to other repositories.
pub fn circuit_tracer<B: Backend>(
    folder: impl AsRef<Path>,
    layer: usize,
    options: &DictionaryLoadOptions,
    device: &B::Device,
) -> Result<PublishedDictionary<B>> {
    circuit_tracer::load(folder.as_ref(), layer, options, device)
}

/// Loads a circuit-tracer cross-layer transcoder from its folder.
///
/// # Errors
///
/// Returns an error for malformed files, unknown settings or tensors, and an
/// incomplete set of layers.
pub fn circuit_tracer_cross_layer<B: Backend>(
    folder: impl AsRef<Path>,
    options: &DictionaryLoadOptions,
    device: &B::Device,
) -> Result<PublishedCrossLayerTranscoder<B>> {
    circuit_tracer::load_cross_layer(folder.as_ref(), options, device)
}

// Shared construction.

/// Configuration of the module that a loader fills.
enum Shape {
    /// One activation.
    Autoencoder(
        /// Extents, rule, and input processing.
        SparseAutoencoderConfig,
    ),
    /// Two activations.
    Transcoder(
        /// Extents, rule, input processing, and skip connection.
        TranscoderConfig,
    ),
}

/// Creates a module and installs the tensors of `files`.
///
/// `computed` names a parameter that the files do not contain. The caller sets
/// its value and its dtype afterwards, as [`fold::constant_threshold`] does.
fn build<B: Backend>(
    shape: Shape,
    files: Vec<(TensorFile, Assignment)>,
    computed: Option<&str>,
    dtype: DTypePolicy,
    options: &DictionaryLoadOptions,
    device: &B::Device,
) -> Result<(LoadedDictionary<B>, HostTensors)> {
    let stored = |mut tensors: Vec<ExpectedTensor>| {
        tensors.retain(|tensor| computed != Some(tensor.name.as_str()));
        tensors
    };
    let limits = &options.limits;
    let (dictionary, host) = match shape {
        Shape::Autoencoder(config) => {
            let mut module = config.init::<B>(device)?;
            let expected = stored(config.expected_tensors());
            let host = install(files, expected, dtype, limits, &mut module)?;
            (LoadedDictionary::Autoencoder(module), host)
        }
        Shape::Transcoder(config) => {
            if config.skip && config.input.center_channels {
                return Err(Error::configuration(
                    "dictionary.load.center_channels",
                    "the skip connection of a transcoder always reads the complete activation, so one that was trained without the channel mean is not supported",
                ));
            }
            let mut module = config.init::<B>(device)?;
            let expected = stored(config.expected_tensors());
            let host = install(files, expected, dtype, limits, &mut module)?;
            (LoadedDictionary::Transcoder(module), host)
        }
    };
    match options.kind {
        Some(kind) if kind != dictionary.kind() => Err(Error::configuration(
            "dictionary.load.kind",
            format!(
                "expected {kind:?}, but the files hold {:?}",
                dictionary.kind()
            ),
        )),
        _ => Ok((dictionary, host)),
    }
}

/// Creates a cross-layer transcoder and installs the tensors of `files`.
fn install_cross_layer<B: Backend>(
    config: &CrossLayerTranscoderConfig,
    files: Vec<(TensorFile, Assignment)>,
    options: &DictionaryLoadOptions,
    device: &B::Device,
) -> Result<CrossLayerTranscoder<B>> {
    if options.center_channels == Some(true) || options.kind.is_some() {
        return Err(Error::configuration(
            "dictionary.load",
            "`center_channels` and `kind` do not apply to cross-layer transcoders",
        ));
    }
    let mut module = config.init::<B>(device)?;
    install(
        files,
        config.expected_tensors(),
        options.dtype,
        &options.limits,
        &mut module,
    )?;
    Ok(module)
}

/// Refuses an input scale for formats that never need one.
fn refuse_input_scale(options: &DictionaryLoadOptions) -> Result<()> {
    match options.input_scale {
        None => Ok(()),
        Some(_) => Err(Error::configuration(
            "dictionary.load.input_scale",
            "only SAELens files with `expected_average_only_in` lack their input scale",
        )),
    }
}

// Folders.

/// Path of the file `name` in `folder`, which must exist.
fn folder_file(folder: &Path, name: &str) -> Result<PathBuf> {
    let path = folder.join(name);
    if path.is_file() {
        return Ok(path);
    }
    if folder.is_file() {
        return Err(artifact(
            folder,
            format!("expected the folder that contains `{name}`, found a file"),
        ));
    }
    Err(missing(folder, &format!("does not contain `{name}`")))
}

/// Error about a folder without a needed file, which explains pickles found there instead.
fn missing(folder: &Path, reason: &str) -> Error {
    let pickle = std::fs::read_dir(folder).ok().and_then(|entries| {
        let mut paths = entries.filter_map(|entry| Some(entry.ok()?.path()));
        paths.find(|path| path.is_file() && is_pickle(path))
    });
    match pickle {
        Some(path) => pickle_error(&path),
        None if folder.is_dir() => artifact(folder, format!("the folder {reason}")),
        None => artifact(folder, "the folder does not exist"),
    }
}

/// Whether a file name is one that PyTorch or Python give to pickles.
fn is_pickle(path: &Path) -> bool {
    let extension = path.extension().and_then(|extension| extension.to_str());
    extension.is_some_and(|extension| {
        ["pt", "pth", "bin", "pkl", "pickle", "ckpt"]
            .iter()
            .any(|known| extension.eq_ignore_ascii_case(known))
    })
}

/// Refusal of a pickle, with a way to convert it.
fn pickle_error(path: &Path) -> Error {
    artifact(
        path,
        "this is a Python pickle, which can run arbitrary code when it is loaded, so this library does not read it. Convert it once in Python: `tensors = torch.load(path, map_location=\"cpu\", weights_only=True)`, then `safetensors.torch.save_file({name: tensor.contiguous() for name, tensor in tensors.items()}, \"weights.safetensors\")`. DICTIONARIES.md shows how to load the result",
    )
}

/// Checks that `folder` holds `prefix0.safetensors` to `prefix{layers − 1}.safetensors` and no further ones.
fn require_layers(
    folder: &Path,
    prefix: &str,
    layers: usize,
    limits: &ArtifactLimits,
) -> Result<()> {
    if layers == 0 || layers > limits.max_shards {
        return Err(artifact(
            folder,
            format!(
                "the decoder has {layers} layers; between 1 and {} are supported",
                limits.max_shards
            ),
        ));
    }
    let io = |source| Error::io(folder, source);
    let mut found = BTreeSet::new();
    for entry in std::fs::read_dir(folder).map_err(io)? {
        let name = entry.map_err(io)?.file_name();
        let layer = name.to_str().and_then(|name| {
            let layer = name.strip_prefix(prefix)?.strip_suffix(".safetensors")?;
            layer.parse::<usize>().ok()
        });
        found.extend(layer);
    }
    let missing: Vec<_> = (0..layers).filter(|layer| !found.contains(layer)).collect();
    let extra: Vec<_> = found.range(layers..).collect();
    if missing.is_empty() && extra.is_empty() {
        return Ok(());
    }
    Err(artifact(
        folder,
        format!(
            "the decoder has {layers} layers, but among the files `{prefix}L.safetensors` L = {missing:?} are missing and {extra:?} are unexpected"
        ),
    ))
}

#[cfg(test)]
#[path = "load_tests.rs"]
mod tests;
