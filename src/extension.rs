//! Add layers of your own to a loaded model.
//!
//! [`ExtendedModel`] wraps any model with hooks and runs your Burn modules inside
//! it: a sparse autoencoder, a transcoder, a low-rank edit, a probe that writes
//! back, another attention layer. The layers belong to the model. They run in
//! every forward pass and in cached generation, their parameters train and save
//! with Burn's own tools, and their activations are hook points like the built-in
//! ones.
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
//! # Which trait to implement
//!
//! * [`TokenLayer`] for a layer that treats every token on its own. It needs nothing
//!   for cached generation.
//! * [`SequenceLayer`] for a layer that looks at earlier tokens. It names the state
//!   that carries them from one cached pass to the next.
//!
//! One extended model holds layers of one type. To mix types, derive `Module` for
//! an enum of them, or extend the extended model again.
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
//! layers train. Save them without the model through
//! [`layers`](ExtendedModel::layers).

mod layer;
mod run;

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

pub use crate::intervention::LayerStep;
pub use layer::{LayerState, SequenceLayer, TokenLayer};
pub use run::ExtendedDecodeState;

/// A model with layers of the consumer's own inside it.
///
/// It implements every model trait that `M` implements, so it loads, runs,
/// generates, and trains wherever `M` does. See the [module documentation](self).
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
    /// every later pass fails.
    pub const fn model_mut(&mut self) -> &mut M {
        &mut self.model
    }

    /// The added layers in the order they were added.
    ///
    /// Save them without the model by recording a copy, `model.layers().to_vec()`.
    #[must_use]
    pub fn layers(&self) -> &[L] {
        &self.layers
    }

    /// Mutable access to the added layers, for example to load saved ones.
    pub fn layers_mut(&mut self) -> &mut [L] {
        &mut self.layers
    }

    /// The added layer at `address`, if this model holds it.
    #[must_use]
    pub fn layer(&self, address: Layer) -> Option<&L> {
        let index = self
            .places
            .iter()
            .position(|added| added.layer == address)?;
        self.layers.get(index)
    }

    /// Changes the original model and keeps the added layers and their places.
    ///
    /// Freeze every original parameter with `extended.map_model(Module::no_grad)`.
    /// The result of `map` must emit the same activations as before.
    #[must_use]
    pub fn map_model<N: Module<B>>(self, map: impl FnOnce(M) -> N) -> ExtendedModel<B, N, L> {
        ExtendedModel {
            model: map(self.model),
            layers: self.layers,
            places: self.places,
            backend: PhantomData,
        }
    }

    /// Separates the original model from the added layers.
    #[must_use]
    pub fn into_parts(self) -> (M, Vec<L>) {
        (self.model, self.layers)
    }
}

// Adding layers.
impl<B, M, L> ExtendedModel<B, M, L>
where
    B: Backend,
    M: HookedModel<B> + Module<B> + ModuleDisplay,
    L: SequenceLayer<Backend = B>,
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
    pub fn insert(&mut self, point: Point<3>, layer: L) -> Result<Layer> {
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
    /// points inside it leave the catalog. Returns the layer's address.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a component that this model does not
    /// offer, when a layer added earlier runs inside the component and would
    /// never run again, and for a layer whose own points are not named after its
    /// address.
    pub fn replace(&mut self, component: Component, layer: L) -> Result<Layer> {
        self.check_offered(component)?;
        let added = self.all_layers();
        if let Some(inner) = added
            .iter()
            .find(|inner| runs_inside(&added, inner, component))
        {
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
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a component that this model does not
    /// offer, and for a layer whose own points are not named after its address.
    pub fn wrap(&mut self, component: Component, layer: L) -> Result<Layer> {
        self.check_offered(component)?;
        self.add(component.layer().stack(), Place::Wrapping(component), layer)
    }

    /// Requires that the model runs `component` where layers can take it over.
    fn check_offered(&self, component: Component) -> Result<()> {
        if self.offered_components()?.contains(&component) {
            return Ok(());
        }
        Err(Error::configuration(
            component.to_string(),
            "the model offers no such computation; inspect components()",
        ))
    }

    /// Stores a layer under the next free address of `stack`.
    fn add(&mut self, stack: Stack, place: Place, layer: L) -> Result<Layer> {
        let address = stack.added(self.all_layers().len());
        let points = SequenceLayer::activation_points(&layer, address);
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
        self.layers.push(layer);
        self.places.push(AddedLayer {
            layer: address,
            place,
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

/// Whether `added`, one of the layers in `all`, runs as a part of `component`.
fn runs_inside(all: &[AddedLayer], added: &AddedLayer, component: Component) -> bool {
    match &added.place {
        Place::Replacing(inner) | Place::Wrapping(inner) => component.encloses(*inner),
        // A layer behind another layer's point runs wherever that layer runs.
        Place::After(point) => {
            component.contains(point)
                || all
                    .iter()
                    .find(|owner| owner.layer.owns(point))
                    .is_some_and(|owner| runs_inside(all, owner, component))
        }
    }
}

#[cfg(all(test, feature = "flex"))]
#[path = "extension_tests.rs"]
mod tests;
