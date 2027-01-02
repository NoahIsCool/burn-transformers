//! Add layers of your own to a loaded model.
//!
//! [`ExtendedModel`] wraps a model with hooks and runs your Burn modules inside it:
//! a sparse autoencoder, a transcoder, a low-rank edit, a probe that writes back,
//! another attention layer. The layers belong to the model. They run in every
//! complete pass and, in most families, while the model generates text with its cache
//! ([more](#which-models-take-layers)). Their parameters train and save with Burn's own
//! tools, and their activations are hook points like the built-in ones.
//!
//! ```
//! use burn::{module::Module, nn::{Linear, LinearConfig}, tensor::{Tensor, backend::Backend}};
//! use transformers::{
//!     CausalLanguageModel, CausalLmInput, ForwardOptions, HookedModel, Result,
//!     extension::{ExtendedModel, TokenLayer},
//!     intervention::{Axis, Hooks, Layer, LayerStep, Point, PointInfo},
//! };
//!
//! /// Adds `W(R h)` to a hidden state `h` through a few latent channels.
//! #[derive(Module, Debug)]
//! struct LowRankEdit<B: Backend> {
//!     read: Linear<B>,
//!     write: Linear<B>,
//! }
//!
//! impl<B: Backend> LowRankEdit<B> {
//!     fn new(width: usize, rank: usize, device: &B::Device) -> Self {
//!         Self {
//!             read: LinearConfig::new(width, rank).init(device),
//!             write: LinearConfig::new(rank, width).init(device),
//!         }
//!     }
//!
//!     /// The latent channels, for hooks.
//!     fn latents(layer: Layer) -> Point<3> {
//!         layer.point("latents", [Axis::Batch, Axis::Token, Axis::Channel])
//!     }
//! }
//!
//! impl<B: Backend> TokenLayer for LowRankEdit<B> {
//!     type Backend = B;
//!
//!     fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
//!         vec![Self::latents(layer).info()]
//!     }
//!
//!     fn forward(
//!         &self,
//!         hidden: Tensor<B, 3>,
//!         step: &mut LayerStep<'_, '_, B>,
//!     ) -> Result<Tensor<B, 3>> {
//!         let latents = self.read.forward(hidden.clone());
//!         let latents = step.apply(Self::latents(step.layer()), latents)?;
//!         Ok(hidden + self.write.forward(latents))
//!     }
//! }
//!
//! /// Edits the residual stream after block 1 and reads the edit's latents.
//! fn extend<B: Backend, M>(model: M, width: usize, input: CausalLmInput<B>) -> Result<Tensor<B, 3>>
//! where
//!     M: transformers::HookedCausalLanguageModel<B> + burn::module::ModuleDisplay,
//! {
//!     let device = input.token_ids.device();
//!     let mut model = ExtendedModel::new(model);
//!     let place = Layer::decoder(1).residual_post();
//!     let edit = model.insert(place, LowRankEdit::new(width, 4, &device))?;
//!
//!     let mut hooks = Hooks::new();
//!     let latents = hooks.capture(LowRankEdit::<B>::latents(edit));
//!     model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;
//!     hooks.get(&latents)
//! }
//! # use transformers::models::llama::{LlamaFamilyConfig, LlamaForCausalLm, LlamaVariant};
//! # type B = burn::backend::Flex;
//! # let config = LlamaFamilyConfig {
//! #     vocab_size: 32, hidden_size: 16, intermediate_size: 24, num_hidden_layers: 2,
//! #     num_attention_heads: 4, num_key_value_heads: 2, head_dim: 4,
//! #     pad_token_id: None, bos_token_id: None, eos_token_id: None,
//! #     ..LlamaFamilyConfig::new(LlamaVariant::Llama)
//! # };
//! # let device = Default::default();
//! # let model = LlamaForCausalLm::<B>::init(config, &device)?;
//! # let tokens = Tensor::<B, 2, burn::tensor::Int>::from_data([[1, 2, 3]], &device);
//! # assert_eq!(extend(model, 16, CausalLmInput::new(tokens))?.dims(), [1, 3, 4]);
//! # Ok::<(), transformers::Error>(())
//! ```
//!
//! # Where a layer runs
//!
//! | Method | The layer runs | It returns |
//! |---|---|---|
//! | [`insert`](ExtendedModel::insert) | after an activation of the catalog | what the model reads next |
//! | [`replace`](ExtendedModel::replace) | instead of an attention, an MLP, or a block | that computation's output |
//! | [`wrap`](ExtendedModel::wrap) | around one of them, which it runs itself with [`LayerStep::original`] | that computation's output |
//!
//! Hooks at the place see the original activation, and hooks at the layer's
//! [`output`](Layer::output) see the layer's. An activation inside a replaced
//! computation no longer exists, so it also leaves the catalog.
//!
//! The [hidden states](crate::ForwardOptions::hidden_states) that a call returns are those
//! that the model goes on with. After a place with inserted layers, that is the output of the
//! last one.
//!
//! # Which models take layers
//!
//! Every model of this crate that implements [`HookedModel`] does. A model of your own
//! also needs an input that implements [`MaskedInput`](crate::architecture::MaskedInput),
//! which tells the layers where the tokens and the padding are. What the layers can do
//! depends on the family:
//!
//! | Model | Layers run in | You can |
//! |---|---|---|
//! | Llama family, Gemma, Qwen3-MoE, Qwen3.5, gpt-oss, DeepSeek, Nemotron-H | complete, staged, and cached passes | insert, replace, wrap |
//! | [`ModularCausalLm`](crate::models::custom::ModularCausalLm) | complete and staged passes | insert, replace, wrap |
//! | Muse Glimmer, GPT-2, GPT-NeoX | complete and staged passes | insert |
//! | [`ModularSeq2SeqLm`](crate::models::custom::ModularSeq2SeqLm) | complete passes, in both stacks | insert, replace, wrap |
//! | T5 | complete passes, in both stacks | insert |
//! | [`T5Encoder`](crate::models::t5::T5Encoder), an encoder alone | complete and staged passes | insert |
//!
//! Text is generated in cached passes. [`HookedModel::components`] lists what a model
//! lets you replace or wrap.
//!
//! The extended model takes the place of the original through these traits:
//!
//! * [`HookedModel`] always;
//! * [`StagedModel`](crate::StagedModel) if the original has it;
//! * [`CausalLanguageModel`](crate::CausalLanguageModel) and
//!   [`HookedCausalLanguageModel`](crate::HookedCausalLanguageModel), which generation
//!   needs, if the original has the second. Those are the families in the first row and
//!   [`AutoCausalLm`](crate::models::AutoCausalLm). An `AutoCausalLm` of Muse Glimmer
//!   generates as long as nothing is added to it; with a layer, it refuses to create a
//!   decode state.
//!
//! It does not implement [`Seq2SeqLanguageModel`](crate::Seq2SeqLanguageModel) yet, so
//! an extended encoder-decoder model runs complete passes only.
//!
//! # Which trait to implement
//!
//! * [`TokenLayer`] for a layer that treats every token on its own. It needs nothing
//!   for cached generation.
//! * [`SequenceLayer`] for a layer that looks at earlier tokens. It names the state
//!   that carries them from one cached pass to the next.
//!
//! [`AttentionLayer`] is a sequence layer that is ready to be added.
//!
//! One extended model holds layers of one type. To mix types, extend the extended
//! model again, or derive `Module` for an enum of them. Its state is an option when
//! only some of the variants have one:
//!
//! ```
//! use burn::{module::Module, nn::Linear, tensor::{Tensor, backend::Backend}};
//! use transformers::{
//!     Result,
//!     cache::CacheConfig,
//!     extension::{AttentionLayer, KeyValueState, LayerStep, SequenceLayer, TokenLayer},
//!     intervention::{Layer, PointInfo},
//! };
//!
//! /// Computes `h + W h`, for every token on its own.
//! #[derive(Module, Debug)]
//! struct Steering<B: Backend> {
//!     map: Linear<B>,
//! }
//!
//! impl<B: Backend> TokenLayer for Steering<B> {
//!     type Backend = B;
//!
//!     fn forward(
//!         &self,
//!         hidden: Tensor<B, 3>,
//!         _step: &mut LayerStep<'_, '_, B>,
//!     ) -> Result<Tensor<B, 3>> {
//!         Ok(hidden.clone() + self.map.forward(hidden))
//!     }
//! }
//!
//! /// The two kinds of layers of one experiment.
//! #[derive(Module, Debug)]
//! enum Addition<B: Backend> {
//!     Steering(Steering<B>),
//!     Attention(AttentionLayer<B>),
//! }
//!
//! impl<B: Backend> SequenceLayer for Addition<B> {
//!     type Backend = B;
//!     type State = Option<KeyValueState<B>>;
//!
//!     fn new_state(&self, cache: &CacheConfig, device: &B::Device) -> Result<Self::State> {
//!         match self {
//!             Self::Steering(_) => Ok(None),
//!             Self::Attention(layer) => layer.new_state(cache, device).map(Some),
//!         }
//!     }
//!
//!     fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
//!         match self {
//!             Self::Steering(kind) => TokenLayer::activation_points(kind, layer),
//!             Self::Attention(kind) => kind.activation_points(layer),
//!         }
//!     }
//!
//!     fn forward(
//!         &self,
//!         hidden: Tensor<B, 3>,
//!         state: Option<&mut Self::State>,
//!         step: &mut LayerStep<'_, '_, B>,
//!     ) -> Result<Tensor<B, 3>> {
//!         match self {
//!             Self::Steering(layer) => TokenLayer::forward(layer, hidden, step),
//!             Self::Attention(layer) => {
//!                 layer.forward(hidden, state.and_then(Option::as_mut), step)
//!             }
//!         }
//!     }
//! }
//! ```
//!
//! # Connecting two layers
//!
//! A layer receives the activation at its own place. Two hooks bring it anything else
//! of the same pass, for example the features that a cross-layer transcoder reads after
//! one block and writes after a later one. The later layer emits a point, continues with
//! the tensor that [`LayerStep::apply`] returns, and the hooks put the earlier layer's
//! tensor there:
//!
//! ```
//! use std::cell::RefCell;
//! use burn::tensor::backend::Backend;
//! use transformers::{
//!     ForwardOptions, HookedModel, Result,
//!     intervention::{Hooks, Point},
//! };
//!
//! /// Runs `model` with the activation of the point `from` also at the later point `to`.
//! fn connected<B: Backend, M: HookedModel<B>>(
//!     model: &M,
//!     input: M::Input,
//!     from: Point<3>,
//!     to: Point<3>,
//! ) -> Result<M::Output> {
//!     let carried = RefCell::new(None);
//!     let mut hooks = Hooks::new();
//!     hooks.edit(from, |tensor| {
//!         carried.replace(Some(tensor.clone()));
//!         tensor
//!     });
//!     hooks.edit(to, |tensor| carried.take().unwrap_or(tensor));
//!     model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)
//! }
//! ```
//!
//! # Precision
//!
//! A layer receives its input in the floating-point type of its own first
//! parameter, and its result is converted back, so an F32 autoencoder runs in an
//! F16 model. A layer without parameters computes in the model's type.
//!
//! # Training
//!
//! The extended model is an ordinary module. Freeze the original parameters with
//! [`map_model`](ExtendedModel::map_model) and Burn's `no_grad`, and only the added
//! layers train.
//!
//! A layer may start as a copy: a transcoder with the weights of the MLP that it
//! replaces, or one adapter at two places. Its parameters become its own when it
//! joins the model, so it trains by itself. Burn would not do that alone. Copies
//! share the identifier by which Burn knows a parameter, and its optimizers give a
//! gradient to the first owner of an identifier, here the model. A copy therefore
//! gets new identifiers. It stays trainable or frozen as it was, so copy a
//! weight before you freeze the model. A layer that you exchange later gets the same
//! treatment from [`set_layer`](ExtendedModel::set_layer), but not when you assign it
//! through [`layers_mut`](ExtendedModel::layers_mut).
//!
//! # Saving and loading
//!
//! A record holds parameters and nothing else, whether it is one of the
//! [`layers`](ExtendedModel::layers) or of the whole extended model. It knows neither
//! the places of the layers nor fields marked `#[module(skip)]`. Before you load one,
//! add the same layers at the same places in the same order;
//! [`load_layers`](ExtendedModel::load_layers) shows how. To let a program check that,
//! write `format!("{:?}", model.added_layers())` beside the record and compare it first.
//!
//! In a training program, save and load the layers of the model that trains, not of the
//! copy that Burn's [`valid`](burn::module::AutodiffModule::valid) makes for evaluation.
//! The attentions and MLPs of this crate store their matrices transposed, and Burn 0.21
//! forgets that in the copy. A record that one of the two saved gives the other wrong
//! weights, without an error if the matrices are square.

mod attention;
mod layer;
mod parameters;
mod run;
#[cfg(all(test, feature = "flex"))]
mod test_support;

use core::{iter::Peekable, marker::PhantomData};
use std::vec::IntoIter;

use burn::{
    module::{Module, ModuleDisplay},
    tensor::backend::Backend,
};

use crate::{
    Error, Result,
    architecture::HookedModel,
    intervention::{AddedLayer, Axis, Component, Layer, Place, Point, PointInfo, Stack},
};

use parameters::OwnParameters;

pub use crate::intervention::LayerStep;
pub use attention::{AttentionCall, AttentionLayer, KeyValueState};
pub use layer::{LayerState, SequenceLayer, TokenLayer};
pub use run::ExtendedDecodeState;

/// A model with layers of the consumer's own inside it.
///
/// It runs, stages, and generates through the traits of the original model `M`, as
/// far as [the family of `M`](self#which-models-take-layers) runs layers. Without
/// layers it computes exactly what `M` does. The [module documentation](self) explains
/// how to write a layer and add it.
#[derive(Module, Debug)]
pub struct ExtendedModel<B: Backend, M: Module<B>, L: Module<B>> {
    /// The model as it was before.
    model: M,
    /// The added layers, in the order they were added.
    layers: Vec<L>,
    /// Address and place of every added layer.
    #[module(skip)]
    places: Vec<AddedLayer>,
    /// The backend, which only the parameters mention.
    backend: PhantomData<B>,
}

// Access that needs nothing from the model or the layers.
impl<B: Backend, M: Module<B>, L: Module<B>> ExtendedModel<B, M, L> {
    /// Wraps a model without changing what it computes.
    #[must_use]
    pub fn new(model: M) -> Self {
        Self {
            model,
            layers: Vec::new(),
            places: Vec::new(),
            backend: PhantomData,
        }
    }

    /// The model as it was before, which computes without the added layers.
    #[must_use]
    pub const fn model(&self) -> &M {
        &self.model
    }

    /// Mutable access to the original model, for example to load other weights.
    ///
    /// When the original model is an extended model too, add further layers to the
    /// outer one: a layer added in here would take an address that is in use, and
    /// every later pass fails. To give the model weights of an added layer, use
    /// [`Self::map_model`], which keeps the parameters of the two apart.
    pub const fn model_mut(&mut self) -> &mut M {
        &mut self.model
    }

    /// The added layers in the order they were added.
    ///
    /// Save them without the model through the record of a copy,
    /// `model.layers().to_vec().into_record()`. [`Self::load_layers`] loads it. During
    /// training, `model` is the one that trains and not its `valid()` form
    /// ([more](self#saving-and-loading)).
    #[must_use]
    pub fn layers(&self) -> &[L] {
        &self.layers
    }

    /// Mutable access to the added layers, for example to change a setting of one.
    ///
    /// To exchange a whole layer, use [`Self::set_layer`]. A copy of model weights that
    /// is assigned here instead shares its parameters with the model, and training
    /// changes the model in the place of the layer.
    /// [`validate_trainable_module`](crate::training::validate_trainable_module)
    /// reports that.
    ///
    /// # Switching a layer off
    ///
    /// A field of the layer can switch it off and on again, while every address stays as
    /// it is. An [inserted](Self::insert) layer that is off returns its input. A layer in
    /// the place of a computation needs the original one for that, so
    /// [wrap](Self::wrap) the computation instead of replacing it, run
    /// [`LayerStep::original`] in every pass, and return its result when the layer is off:
    ///
    /// ```
    /// use burn::{
    ///     module::{Module, ModuleDisplay}, nn::Linear,
    ///     tensor::{Tensor, activation::relu, backend::Backend},
    /// };
    /// use transformers::{
    ///     CausalLanguageModel, CausalLmInput, ForwardOptions, HookedCausalLanguageModel, Result,
    ///     extension::{ExtendedModel, LayerStep, TokenLayer},
    ///     intervention::Layer,
    /// };
    ///
    /// /// Stands in for an MLP while it is on.
    /// #[derive(Module, Debug)]
    /// struct Transcoder<B: Backend> {
    ///     encoder: Linear<B>,
    ///     decoder: Linear<B>,
    ///     #[module(skip)]
    ///     on: bool,
    /// }
    ///
    /// impl<B: Backend> TokenLayer for Transcoder<B> {
    ///     type Backend = B;
    ///
    ///     fn forward(
    ///         &self,
    ///         hidden: Tensor<B, 3>,
    ///         step: &mut LayerStep<'_, '_, B>,
    ///     ) -> Result<Tensor<B, 3>> {
    ///         let original = step.original(hidden.clone())?;
    ///         if !self.on {
    ///             return Ok(original);
    ///         }
    ///         Ok(self.decoder.forward(relu(self.encoder.forward(hidden))))
    ///     }
    /// }
    ///
    /// /// Returns the logits with the transcoder and those without it.
    /// fn compared<B: Backend, M>(
    ///     model: M,
    ///     transcoder: Transcoder<B>,
    ///     input: CausalLmInput<B>,
    /// ) -> Result<[Tensor<B, 3>; 2]>
    /// where
    ///     M: HookedCausalLanguageModel<B> + ModuleDisplay,
    /// {
    ///     let options = ForwardOptions::default();
    ///     let mut model = ExtendedModel::new(model);
    ///     model.wrap(Layer::decoder(1).mlp(), transcoder)?;
    ///     let with = model.forward(input.clone(), &options)?;
    ///     model.layers_mut()[0].on = false;
    ///     let without = model.forward(input, &options)?;
    ///     Ok([with.logits, without.logits])
    /// }
    /// # use burn::nn::LinearConfig;
    /// # use transformers::models::llama::{LlamaFamilyConfig, LlamaForCausalLm, LlamaVariant};
    /// # type B = burn::backend::Flex;
    /// # let config = LlamaFamilyConfig {
    /// #     vocab_size: 32, hidden_size: 16, intermediate_size: 24, num_hidden_layers: 2,
    /// #     num_attention_heads: 4, num_key_value_heads: 2, head_dim: 4,
    /// #     pad_token_id: None, bos_token_id: None, eos_token_id: None,
    /// #     ..LlamaFamilyConfig::new(LlamaVariant::Llama)
    /// # };
    /// # let device = Default::default();
    /// # let model = LlamaForCausalLm::<B>::init(config, &device)?.fork(&device);
    /// # let transcoder = Transcoder {
    /// #     encoder: LinearConfig::new(16, 8).init(&device),
    /// #     decoder: LinearConfig::new(8, 16).init(&device),
    /// #     on: true,
    /// # };
    /// # let input = CausalLmInput::new(Tensor::from_data([[1, 2, 3]], &device));
    /// # let original = model.forward(input.clone(), &ForwardOptions::default())?.logits;
    /// # let [with, without] = compared(model, transcoder, input)?;
    /// # assert_eq!(without.into_data(), original.clone().into_data());
    /// # assert_ne!(with.into_data(), original.into_data());
    /// # Ok::<(), transformers::Error>(())
    /// ```
    ///
    /// Without a switch, [`Self::model`] computes without all added layers.
    pub fn layers_mut(&mut self) -> &mut [L] {
        &mut self.layers
    }

    /// Gives the added layers the parameters of a record of [`Self::layers`].
    ///
    /// The record holds parameters only. Build the model as it was when the record
    /// was made: add the same layers at the same places in the same order, then load.
    /// Layers of equal shapes in another order load without an error and compute
    /// something else, and so may a record that was saved or is loaded in the
    /// [`valid()` form](self#saving-and-loading) of a model in training.
    ///
    /// ```
    /// # use burn::{
    /// #     module::ModuleDisplay, nn::{Linear, LinearConfig}, tensor::{Tensor, backend::Backend},
    /// # };
    /// # use transformers::{
    /// #     CausalLanguageModel, CausalLmInput, ForwardOptions, HookedCausalLanguageModel,
    /// #     extension::{LayerStep, TokenLayer},
    /// #     models::llama::{LlamaFamilyConfig, LlamaForCausalLm, LlamaVariant},
    /// # };
    /// use std::path::PathBuf;
    /// use burn::{module::Module, record::{DefaultRecorder, Recorder}};
    /// use transformers::{extension::ExtendedModel, intervention::Layer};
    /// # #[derive(Module, Debug)]
    /// # struct Edit<B: Backend> {
    /// #     weight: Linear<B>,
    /// # }
    /// # impl<B: Backend> Edit<B> {
    /// #     fn new(device: &B::Device) -> Self {
    /// #         Self { weight: LinearConfig::new(16, 16).init(device) }
    /// #     }
    /// # }
    /// # impl<B: Backend> TokenLayer for Edit<B> {
    /// #     type Backend = B;
    /// #     fn forward(
    /// #         &self, hidden: Tensor<B, 3>, _: &mut LayerStep<'_, '_, B>,
    /// #     ) -> transformers::Result<Tensor<B, 3>> {
    /// #         Ok(hidden.clone() + self.weight.forward(hidden))
    /// #     }
    /// # }
    ///
    /// /// Puts two edits into `model`; saving and loading both start from this.
    /// fn extend<B: Backend, M>(
    ///     model: M,
    ///     device: &B::Device,
    /// ) -> transformers::Result<ExtendedModel<B, M, Edit<B>>>
    /// # where M: HookedCausalLanguageModel<B> + ModuleDisplay,
    /// {
    ///     let mut model = ExtendedModel::new(model);
    ///     model.insert(Layer::decoder(0).residual_post(), Edit::new(device))?;
    ///     model.insert(Layer::decoder(1).mlp_output(), Edit::new(device))?;
    ///     Ok(model)
    /// }
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// # type B = burn::backend::Flex;
    /// # let device = Default::default();
    /// # let config = LlamaFamilyConfig {
    /// #     vocab_size: 32, hidden_size: 16, intermediate_size: 24, num_hidden_layers: 2,
    /// #     num_attention_heads: 4, num_key_value_heads: 2, head_dim: 4,
    /// #     pad_token_id: None, bos_token_id: None, eos_token_id: None,
    /// #     ..LlamaFamilyConfig::new(LlamaVariant::Llama)
    /// # };
    /// # let original = LlamaForCausalLm::<B>::init(config, &device)?.fork(&device);
    /// # let trained = extend(original.clone(), &device)?;
    /// # let folder = tempfile::tempdir()?;
    /// # let file: PathBuf = folder.path().join("edits");
    /// // After training.
    /// let recorder = DefaultRecorder::new();
    /// recorder.record(trained.layers().to_vec().into_record(), file.clone())?;
    ///
    /// // In another program, with the same checkpoint as `original`.
    /// let mut restored = extend(original, &device)?;
    /// restored.load_layers(recorder.load(file, &device)?)?;
    /// # let tokens = Tensor::from_data([[1, 2, 3]], &device);
    /// # let logits = |model: &ExtendedModel<B, _, _>| {
    /// #     let input = CausalLmInput::new(tokens.clone());
    /// #     Ok::<_, transformers::Error>(model.forward(input, &ForwardOptions::default())?.logits)
    /// # };
    /// # let (expected, actual) = (logits(&trained)?, logits(&restored)?);
    /// # let tolerance = burn::tensor::Tolerance::absolute(1e-5);
    /// # expected.into_data().assert_approx_eq::<f32>(&actual.into_data(), tolerance);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// Every parameter keeps the floating-point type it has in this model. A layer
    /// keeps the identifiers of the record, under which an optimizer stores its
    /// state, unless the model or an earlier layer has them already.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] and changes nothing when the record holds
    /// another number of layers, or when it lacks a parameter of a layer or has it in
    /// another shape. Burn leaves out a parameter that only the record has.
    ///
    /// # Panics
    ///
    /// Burn panics when a layer is an enum and the record holds another variant, or
    /// when a layer holds a list and the record's list has another length.
    pub fn load_layers(&mut self, record: Vec<L::Record>) -> Result<()> {
        if record.len() != self.layers.len() {
            return Err(Error::configuration(
                "extension.layers",
                format!(
                    "the record holds {} layers and this model {}; {}",
                    record.len(),
                    self.layers.len(),
                    parameters::SAME_LAYERS
                ),
            ));
        }
        let mut own = OwnParameters::beside(&self.model);
        let layers = self.layers.iter().zip(&self.places).zip(record);
        self.layers = layers
            .map(|((layer, added), record)| {
                let layer = parameters::load(layer, record)
                    .map_err(|reason| Error::configuration(added.layer.to_string(), reason))?;
                Ok(own.claim(layer))
            })
            .collect::<Result<_>>()?;
        Ok(())
    }

    /// The added layer at `address`, if this model holds it.
    #[must_use]
    pub fn layer(&self, address: Layer) -> Option<&L> {
        self.layers.get(self.index_of(address)?)
    }

    /// Returns the index of the added layer at `address`, if this model holds it.
    fn index_of(&self, address: Layer) -> Option<usize> {
        self.places.iter().position(|added| added.layer == address)
    }

    /// Changes the original model and keeps the added layers and their places.
    ///
    /// Freeze every original parameter with `extended.map_model(Module::no_grad)`.
    /// The result of `map` must emit the same activations as before. If it holds a
    /// parameter of an added layer, that layer gets one of its own with the same values,
    /// as when it joined.
    #[must_use]
    pub fn map_model<N: Module<B>>(self, map: impl FnOnce(M) -> N) -> ExtendedModel<B, N, L> {
        let model = map(self.model);
        let mut own = OwnParameters::beside(&model);
        let layers = self.layers.into_iter();
        ExtendedModel {
            layers: layers.map(|layer| own.separate(layer)).collect(),
            model,
            places: self.places,
            backend: PhantomData,
        }
    }

    /// Separates the original model from the added layers, whose places are given up.
    ///
    /// Layers that you add to a model again get new addresses, in the new order.
    /// [`Self::layers_mut`] shows how to switch one off without that.
    #[must_use]
    pub fn into_parts(self) -> (M, Vec<L>) {
        (self.model, self.layers)
    }
}

// Adding layers. Each method asks for a layer itself, so that the compiler explains what
// another type lacks. A bound of the whole block would make the method seem to be missing.
impl<B, M, L> ExtendedModel<B, M, L>
where
    B: Backend,
    M: HookedModel<B> + Module<B> + ModuleDisplay,
    L: Module<B>,
{
    /// Runs `layer` after an activation and lets the model continue with its result.
    ///
    /// `point` is any `[batch, token, channel]` activation of the catalog,
    /// including those of layers added earlier. Layers after the same point run
    /// in the order they were added. Returns the layer's address.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a point that this model does not emit,
    /// that does not hold one state per token, or that is
    /// [read-only](PointInfo::is_read_only), and for a layer whose own points are
    /// not named after its address.
    pub fn insert(&mut self, point: Point<3>, layer: L) -> Result<Layer>
    where
        L: SequenceLayer<Backend = B>,
    {
        let point = point.info();
        if !matches!(point.axes.as_slice(), [Axis::Batch, Axis::Token, _]) {
            return Err(Error::configuration(
                &point.name,
                format!(
                    "a layer needs one state per batch row and token, found axes {:?}",
                    point.axes
                ),
            ));
        }
        if !self
            .extend_catalog(self.model.activation_points()?)
            .contains(&point)
        {
            return Err(Error::configuration(
                &point.name,
                "the model emits no such activation; inspect activation_points()",
            ));
        }
        if point.is_read_only() {
            return Err(Error::configuration(
                &point.name,
                "the model derives this activation and never reads it, so a layer after it would have no effect",
            ));
        }
        let stack = if point.name.starts_with("encoder.") {
            Stack::Encoder
        } else {
            Stack::Decoder
        };
        self.add(stack, Place::After(point), layer)
    }

    /// Runs `layer` instead of a computation of the model.
    ///
    /// The layer maps the activation at [`Component::input`] to the one at
    /// [`Component::output`]. The original computation does not run, and the
    /// points inside it leave the catalog. Experts that do not run report no router
    /// diagnostics either. Returns the layer's address.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a component that this model does not
    /// offer, when a layer added earlier runs inside the component and would
    /// never run again, and for a layer whose own points are not named after its
    /// address.
    pub fn replace(&mut self, component: Component, layer: L) -> Result<Layer>
    where
        L: SequenceLayer<Backend = B>,
    {
        self.check_offered(component)?;
        // A layer behind a point of one that this finds would fall silent with it.
        let runs_inside = |added: &AddedLayer| match &added.place {
            Place::Replacing(inner) | Place::Wrapping(inner) => component.encloses(*inner),
            Place::After(point) => component.contains(point),
        };
        if let Some(inner) = self.all_layers().into_iter().find(runs_inside) {
            return Err(Error::configuration(
                component.to_string(),
                format!(
                    "{} runs inside this computation and would never run again",
                    inner.layer
                ),
            ));
        }
        self.add(
            component.layer().stack(),
            Place::Replacing(component),
            layer,
        )
    }

    /// Runs `layer` around a computation of the model.
    ///
    /// The layer receives the activation at [`Component::input`], runs the
    /// original computation once with [`LayerStep::original`], and returns the
    /// activation at [`Component::output`]. When several layers wrap the same
    /// component, the latest one is the outermost. Returns the layer's address.
    ///
    /// The catalog lists the layer's own points right before the component's output,
    /// behind the points inside the computation. That holds also for a point that the
    /// layer emits before it runs the computation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a component that this model does not
    /// offer, and for a layer whose own points are not named after its address.
    pub fn wrap(&mut self, component: Component, layer: L) -> Result<Layer>
    where
        L: SequenceLayer<Backend = B>,
    {
        self.check_offered(component)?;
        self.add(component.layer().stack(), Place::Wrapping(component), layer)
    }

    /// Puts another layer in the place of the added layer at `address` and returns the old one.
    ///
    /// The address and the place stay. Like a layer that joins the model, the new one gets
    /// parameters of its own, also when it is a copy of a part of the model
    /// ([more](self#training)). A changed copy of the old layer keeps those that it has, so
    /// an optimizer goes on with them.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] and changes nothing when this model holds no layer
    /// at `address`, when the new layer's own points are not named after it, or when
    /// another layer runs after a point that the new layer does not have.
    pub fn set_layer(&mut self, address: Layer, layer: L) -> Result<L>
    where
        L: SequenceLayer<Backend = B>,
    {
        let index = self.index_of(address).ok_or_else(|| {
            Error::configuration(
                address.to_string(),
                "this model holds no added layer at this address; inspect added_layers()",
            )
        })?;
        let points = own_points(&layer, address)?;
        let lost = |point: &PointInfo| {
            address.owns(point) && !points.contains(point) && *point != address.output().info()
        };
        for added in self.all_layers() {
            if let Place::After(point) = &added.place
                && lost(point)
            {
                return Err(Error::configuration(
                    &point.name,
                    format!(
                        "{} runs after this activation, which the new layer does not have",
                        added.layer
                    ),
                ));
            }
        }
        let mut own = OwnParameters::beside(&self.model);
        for (other, layer) in self.layers.iter().enumerate() {
            if other != index {
                layer.visit(&mut own);
            }
        }
        Ok(core::mem::replace(
            &mut self.layers[index],
            own.claim(layer),
        ))
    }
}

/// Lists the points that `layer` emits by itself at `address`.
///
/// # Errors
///
/// Returns [`Error::Configuration`] for a point that is not named after the address, that
/// is listed twice, or that is the layer's output, which the library emits.
fn own_points<L: SequenceLayer>(layer: &L, address: Layer) -> Result<Vec<PointInfo>> {
    let points = SequenceLayer::activation_points(layer, address);
    for (index, point) in points.iter().enumerate() {
        let unique = !points[..index].contains(point) && *point != address.output().info();
        if !address.owns(point) || !unique {
            return Err(Error::configuration(
                &point.name,
                format!(
                    "an added layer needs different points under its own address {address}; create them with Layer::point"
                ),
            ));
        }
    }
    Ok(points)
}

// Places, addresses, and the catalog.
impl<B, M, L> ExtendedModel<B, M, L>
where
    B: Backend,
    M: HookedModel<B> + Module<B> + ModuleDisplay,
    L: SequenceLayer<Backend = B>,
{
    /// Requires that the model runs `component` where layers can take it over.
    fn check_offered(&self, component: Component) -> Result<()> {
        let offered = self.offered_components()?;
        if offered.contains(&component) {
            return Ok(());
        }
        let reason = if offered.is_empty() {
            "layers cannot replace or wrap a computation of this model yet; insert the layer after one of its activation_points() instead"
        } else {
            "the model offers no such computation; inspect components()"
        };
        Err(Error::configuration(component.to_string(), reason))
    }

    /// Stores a layer under the next free address of `stack`.
    fn add(&mut self, stack: Stack, place: Place, layer: L) -> Result<Layer> {
        let address = stack.added(self.all_layers().len());
        own_points(&layer, address)?;
        let hides_pattern = match &place {
            Place::Replacing(component) => {
                let mut patterns = run::block_patterns(self.model.activation_points()?);
                patterns.any(|pattern| component.contains(&pattern))
            }
            Place::After(_) | Place::Wrapping(_) => false,
        };
        let mut own = OwnParameters::beside(&self.model);
        self.layers.visit(&mut own);
        self.layers.push(own.claim(layer));
        self.places.push(AddedLayer {
            layer: address,
            place,
            hides_pattern,
        });
        Ok(address)
    }

    /// Lists the original model's added layers, then this model's.
    fn all_layers(&self) -> Vec<AddedLayer> {
        let mut added = self.model.added_layers();
        added.extend(self.places.iter().cloned());
        added
    }

    /// Lists the original model's computations that still run, or that a layer stands for.
    fn offered_components(&self) -> Result<Vec<Component>> {
        let gone = |component: &Component| {
            self.places.iter().any(|added| {
                matches!(added.place, Place::Replacing(outer)
                    if outer != *component && outer.encloses(*component))
            })
        };
        let mut components = self.model.components()?;
        components.retain(|component| !gone(component));
        Ok(components)
    }

    /// Extends the original model's catalog by the added layers.
    ///
    /// Points of replaced computations disappear. A layer's own points and then
    /// its output follow the point it was inserted after, or precede the output of
    /// the computation it replaces or wraps.
    fn extend_catalog(&self, original: Vec<PointInfo>) -> Vec<PointInfo> {
        let earlier = self.model.added_layers();
        let mut catalog = Vec::with_capacity(original.len());
        let mut original = original.into_iter().peekable();
        while let Some(point) = original.next() {
            self.list_original(point, &mut original, &earlier, &mut catalog);
        }
        catalog
    }

    /// Appends a point of the original catalog and the layers that run around and after it.
    ///
    /// Layers that the original model had `earlier` run before this model's at the
    /// same place. Their points come next in `rest` and are listed first.
    fn list_original(
        &self,
        point: PointInfo,
        rest: &mut Peekable<IntoIter<PointInfo>>,
        earlier: &[AddedLayer],
        catalog: &mut Vec<PointInfo>,
    ) {
        let replaced = self.places.iter().any(|added| {
            matches!(&added.place, Place::Replacing(component) if component.contains(&point))
        });
        if replaced {
            return;
        }
        for (index, added) in self.places.iter().enumerate() {
            let component = added.place.component();
            if component.is_some_and(|component| component.output().info() == point) {
                self.list_layer(index, catalog);
            }
        }
        catalog.push(point.clone());
        let place = Place::After(point);
        let follows = |next: &PointInfo| {
            earlier
                .iter()
                .any(|added| added.place == place && added.layer.owns(next))
        };
        while let Some(next) = rest.next_if(follows) {
            self.list_original(next, rest, earlier, catalog);
        }
        self.list_followers(&place, catalog);
    }

    /// Appends the points of this model's layers inserted at `place`.
    fn list_followers(&self, place: &Place, catalog: &mut Vec<PointInfo>) {
        for (index, added) in self.places.iter().enumerate() {
            if added.place == *place {
                self.list_layer(index, catalog);
            }
        }
    }

    /// Appends the points of one added layer.
    ///
    /// The recursion ends because a layer only follows points that existed before
    /// it was added.
    fn list_layer(&self, index: usize, catalog: &mut Vec<PointInfo>) {
        let address = self.places[index].layer;
        let mut points = SequenceLayer::activation_points(&self.layers[index], address);
        points.push(address.output().info());
        for point in points {
            catalog.push(point.clone());
            self.list_followers(&Place::After(point), catalog);
        }
    }
}

#[cfg(all(test, feature = "flex"))]
#[path = "extension_tests.rs"]
mod tests;
