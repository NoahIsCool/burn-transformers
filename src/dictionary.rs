//! Sparse dictionaries of activations: autoencoders, transcoders, and cross-layer transcoders.
//!
//! A model stores more concepts than an activation has channels, as directions
//! that are not aligned with single neurons. A sparse dictionary learns `F`
//! such directions, usually many more than channels, and writes each
//! activation as a combination of a few of them. Its *features* are the
//! coefficients, and they are easier to interpret than neurons.
//!
//! | module | reads | writes |
//! | --- | --- | --- |
//! | [`SparseAutoencoder`] | an activation `x` | the same activation |
//! | [`Transcoder`] | the input of a computation, such as an MLP | its output |
//! | [`CrossLayerTranscoder`] | the MLP input of every layer | the MLP outputs of that and all later layers |
//!
//! All three are ordinary Burn modules: their parameters train, record, and
//! move between devices like those of any other module.
//!
//! ```
//! use burn::{backend::Flex, tensor::{Distribution, Tensor}};
//! use transformers::dictionary::{FeatureActivation, FeatureEdit, SparseAutoencoderConfig};
//!
//! # fn main() -> transformers::Result<()> {
//! let device = Default::default();
//! let config = SparseAutoencoderConfig::new(16, 128, FeatureActivation::TopK { k: 4 });
//! let dictionary = config.init::<Flex>(&device)?;
//!
//! // An activation of two sequences with five tokens and sixteen channels.
//! let activation = Tensor::random([2, 5, 16], Distribution::Default, &device);
//! let output = dictionary.forward(activation.clone())?;
//! assert_eq!(output.features.dims(), [2, 5, 128]);
//!
//! // The most active features of one token, and the activation without the first of them.
//! let sparse = dictionary.encode_sparse(activation.clone(), None)?;
//! let strongest = sparse.top(0, 3, 4);
//! let edits = [FeatureEdit::ablate(strongest[0].feature)];
//! let edited = dictionary.edit(activation, &edits)?;
//! assert_eq!(edited.dims(), [2, 5, 16]);
//! # Ok(())
//! # }
//! ```
//!
//! # Equations and axes
//!
//! Activations are `[batch, token, channel]` and features `[batch, token,
//! feature]`. Tokens never interact, so the equations are for one token, a row
//! vector `x` with `d_in` channels:
//!
//! ```text
//! x̃ = (x − o) / s − c·b_dec                    input policy; o = 0, s = 1 by default
//! h = x̃ W_enc + b_enc                           W_enc [d_in, F]
//! f = rule(h)                                    f_j ≥ 0
//! ŷ = f W_dec + b_dec                            W_dec [F, d_out]
//! autoencoder   x̂ = s·ŷ + o,             error e = x − x̂
//! transcoder    ŷ (+ x W_skip),           error e = y − ŷ
//! ```
//!
//! Row `j` of `W_dec` is the direction that feature `j` writes, and column `j`
//! of `W_enc` the direction it reads. Matrices act on rows from the right, so
//! files that store column-vector matrices are transposed once when loaded.
//!
//! [`FeatureActivation`] lists the rules, [`InputPolicy`] what may happen to
//! an activation before the encoder, and [`InputNormalization`] the formulas
//! for `s` and `o`.
//!
//! # Changing features
//!
//! [`FeatureEdit`] ablates, scales, sets, or adds to one feature. Decoding is
//! linear in `f`, so with edited features `f'`
//!
//! ```text
//! decode(f') + e = x + s·Σ_j (f'_j − f_j) d_j
//! ```
//!
//! The `edit`, `steer`, and `ablate` methods evaluate the right-hand side.
//! They touch only the edited features, keep what the dictionary fails to
//! explain, and return exactly the activation where no edit changes a feature.
//! `reconstruct_edited` and `predict_edited` return `decode(f')` without the
//! error.
//!
//! # Precision
//!
//! Activations are cast to the dtype of the parameters, which must be one
//! floating dtype for all of them; results stay in it. Methods that return a
//! changed activation use that activation's own dtype instead. Statistics and norms
//! are computed in F32 for F16 and BF16 parameters, because a sum of squares
//! overflows F16. Ranking rules compare exact values and resolve ties by the
//! smallest feature index, on every backend.
//!
//! An invalid activation is never turned into a plausible one. A token that
//! contains NaN has NaN features and a NaN reconstruction under the threshold
//! rules, and is an error under the ranking rules, which cannot order NaN.
//!
//! # Memory
//!
//! Published dictionaries have 16 thousand to a million features, so dense
//! features take 64 KB to 4 MB per token and usually exceed the activations by
//! far. Only methods that return dense features materialize them. All others
//! work through a few tokens at a time and return the same values:
//!
//! | need | method | cost |
//! | --- | --- | --- |
//! | which features are active | `encode_sparse` | host memory for active entries |
//! | a few known features | `read_features` | `O(d)` per token and feature, unless the rule ranks features |
//! | the reconstruction | `reconstruct`, `predict` | one bounded chunk of features |
//! | the effect of an edit | `edit`, `edit_effect` | as `read_features` |
//! | gradients through features | `forward`, `encode` | all features of the batch |
//!
//! # Inside a running model
//!
//! [`AttachedDictionary`] connects a dictionary to the hooks of any model. It
//! captures features, replaces an activation by its reconstruction, edits
//! features while keeping the error term, and measures the loss recovered.
//! [`AttachedCrossLayerTranscoder`] does the same for all layers at once.
//!
//! Published dictionaries name their activation in another library's terms.
//! [`PublishedSite`] parses those names. The equal [`ActivationSite`] of this
//! library depends on the structure of the model's blocks, which every causal
//! family describes ([`BlockLayouts`]); where none is equal, the error says why:
//!
//! ```
//! use transformers::{
//!     architecture::NormalizationSpec,
//!     dictionary::{BlockLayout, PublishedSite},
//! };
//!
//! # fn main() -> transformers::Result<()> {
//! // A Llama-type block: normalized inputs, sequential sublayers, a gated MLP.
//! let layout = BlockLayout::pre_norm(NormalizationSpec::Rms {
//!     epsilon: 1e-5,
//!     zero_centered: false,
//! });
//! let published: PublishedSite = "blocks.8.hook_resid_mid".parse()?;
//! let site = layout.site(published)?;
//! assert_eq!(site.points().len(), 2); // residual_pre + attention_output
//!
//! // The hidden values of a gated MLP are a product that this library never emits.
//! assert!(layout.site("blocks.8.mlp.hook_post".parse()?).is_err());
//! # Ok(())
//! # }
//! ```
//!
//! # Padding
//!
//! Methods with a [`TokenMask`](crate::TokenMask) treat excluded tokens as
//! absent: their contents (even NaN) have no influence, their results are
//! zero, and averages do not count them. Reconstructing a padded token without
//! a mask would instead give the decoder bias.
//!
//! # Training
//!
//! [`SparseAutoencoder::loss`] and [`Transcoder::loss`] return the usual
//! objective of each activation rule for any Burn optimizer.
//! [`ReconstructionStatistics`] measures how much variance a dictionary
//! explains, and [`SplicedLoss`] how much of the model's own loss it preserves.
//! Quantized parameters are refused, for training and for inference.

mod activation;
mod autoencoder;
mod config;
mod core;
mod cross_layer;
mod decoder;
mod encoder;
mod features;
mod initialization;
mod input;
pub mod load;
mod objective;
mod published;
mod select;
mod site;
mod splice;
#[cfg(test)]
mod test_support;
mod transcoder;

pub use autoencoder::{BatchFeatures, DictionaryOutput, SparseAutoencoder};
pub use config::{
    CrossLayerTranscoderConfig, FeatureActivation, InputNormalization, InputPolicy,
    LAYER_NORM_EPSILON, SparseAutoencoderConfig, TranscoderConfig,
};
pub use cross_layer::{
    CrossLayerOutput, CrossLayerPass, CrossLayerSource, CrossLayerTranscoder, LayerFeatureEdit,
};
pub use decoder::FeatureDecoder;
pub use encoder::FeatureEncoder;
pub use features::{ActiveFeature, FeatureEdit, FeatureOperation, SparseFeatures};
pub use input::TokenScale;
pub use objective::{DictionaryLoss, ReconstructionStatistics, SplicedLoss};
pub(crate) use published::block_at;
pub use published::{
    BlockLayout, BlockLayouts, EmbeddingForm, HeadForm, MlpForm, ModuleSide, OutputNorm,
    PublishedSite, ResidualOrder,
};
pub use site::{ActivationSite, SiteCapture};
pub use splice::{
    ActivationDictionary, AttachedCrossLayerTranscoder, AttachedDictionary, CrossLayerCapture,
    DictionaryCapture,
};
pub use transcoder::Transcoder;
