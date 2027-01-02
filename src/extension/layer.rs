//! What a layer has to provide to become part of a model.

use core::fmt::Debug;

use burn::{
    module::{Module, ModuleDisplay},
    tensor::{
        Tensor,
        backend::{Backend, BackendTypes},
    },
};

use crate::{
    Error, Result,
    cache::CacheConfig,
    intervention::{Layer, LayerStep, PointInfo},
};

/// A layer that treats every token on its own.
///
/// Sparse autoencoders, transcoders, steering vectors, low-rank edits, and
/// adapters are such layers. Because no token depends on another, the same code
/// serves the stateless pass and cached generation.
///
/// Derive `Module` for the type, implement [`Self::forward`], and add it with
/// [`ExtendedModel`](super::ExtendedModel); its [module](super) shows a complete
/// one. Every token layer also is a [`SequenceLayer`] without a state.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be added to a model",
    note = "implement `TokenLayer` for a layer that treats every token on its own, or `SequenceLayer` for one that looks at earlier tokens"
)]
pub trait TokenLayer: Module<<Self as TokenLayer>::Backend> + ModuleDisplay + 'static {
    /// The backend of the layer and of the model that takes it, `B` for a `Layer<B>`.
    type Backend: Backend;

    /// Points that [`Self::forward`] emits, in emission order.
    ///
    /// These are the points of [`LayerStep::apply`], [`LayerStep::observe`], and the
    /// operations that get [`LayerStep::hooks`]. Name them with [`Layer::point`] or an
    /// accessor of `layer`, the address the layer gets in the model. The library adds
    /// [`Layer::output`] itself.
    ///
    /// Give a point the axes of batch and token first, `[batch, token, ..]`. One without
    /// a token axis, such as a mean per row, keeps only the value of the latest pass
    /// while text is generated ([why](Layer::point)).
    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        let _ = layer;
        Vec::new()
    }

    /// Maps the `[batch, token, channel]` states at the layer's place to their replacement.
    ///
    /// The result has the same shape. Entries of padding (see [`LayerStep::valid`])
    /// may hold anything, in `hidden` as in the result, which the library zeroes there.
    /// They may be zero too, and then the gradient of a norm is not a number, even
    /// though nothing depends on the result. A layer that trains therefore keeps a norm
    /// away from zero before it divides by it: `squares.clamp_min(1e-12).sqrt()`.
    ///
    /// # Errors
    ///
    /// Any error stops the pass, reaches the caller as an [`Error::Intervention`] that
    /// names the layer, and leaves a decode state unchanged.
    fn forward(
        &self,
        hidden: Tensor<Self::Backend, 3>,
        step: &mut LayerStep<'_, '_, Self::Backend>,
    ) -> Result<Tensor<Self::Backend, 3>>;
}

/// A layer that may look at earlier tokens, such as attention or a recurrence.
///
/// Without a decode cache the layer receives complete sequences and no state. In a
/// cached pass it receives only the new tokens, and `state` holds what it needs of
/// the earlier ones. Both ways must give a token the same result:
///
/// ```
/// use burn::{module::{Module, Param}, tensor::{Bool, Tensor, backend::Backend}};
/// use transformers::{
///     Result, cache::CacheConfig,
///     extension::{LayerState, LayerStep, SequenceLayer},
///     operations::insert_axis,
/// };
///
/// /// Adds an exponential average `a_t = r a_{t-1} + (1 - r) h_t` of the row's states.
/// #[derive(Module, Debug)]
/// struct Trace<B: Backend> {
///     /// Weight of the average in the residual stream, `[channel]`.
///     gain: Param<Tensor<B, 1>>,
///     /// Decay `r` per token.
///     #[module(skip)]
///     decay: f64,
/// }
///
/// /// The average after the latest token of every row, `[batch, 1, channel]`.
/// #[derive(Clone, Debug)]
/// struct Average<B: Backend>(Tensor<B, 3>);
///
/// impl<B: Backend> LayerState for Average<B> {
///     fn reset(&mut self) -> Result<()> {
///         self.0 = self.0.zeros_like();
///         Ok(())
///     }
///
///     fn reorder(&mut self, rows: &[usize]) -> Result<()> {
///         let rows = Tensor::from_data(
///             rows.iter().map(|&row| row as i64).collect::<Vec<_>>().as_slice(),
///             &self.0.device(),
///         );
///         self.0 = self.0.clone().select(0, rows);
///         Ok(())
///     }
/// }
///
/// impl<B: Backend> SequenceLayer for Trace<B> {
///     type Backend = B;
///     type State = Average<B>;
///
///     fn new_state(&self, cache: &CacheConfig, device: &B::Device) -> Result<Average<B>> {
///         let shape = [cache.sequence_count(), 1, self.gain.dims()[0]];
///         let dtype = self.gain.val().dtype();
///         Ok(Average(Tensor::zeros(shape, (device, dtype))))
///     }
///
///     fn forward(
///         &self,
///         hidden: Tensor<B, 3>,
///         state: Option<&mut Average<B>>,
///         step: &mut LayerStep<'_, '_, B>,
///     ) -> Result<Tensor<B, 3>> {
///         let [batch, tokens, width] = hidden.dims();
///         let mut average = match &state {
///             Some(state) => state.0.clone(),
///             None => hidden.clone().narrow(1, 0, 1).zeros_like(),
///         };
///         let mut trace = Vec::with_capacity(tokens);
///         for token in 0..tokens {
///             let current = hidden.clone().narrow(1, token, 1);
///             let next = average.clone() * self.decay + current * (1.0 - self.decay);
///             // Padding leaves the average of its row alone.
///             average = match step.valid() {
///                 Some(valid) => {
///                     let real: Tensor<B, 3, Bool> = insert_axis(valid.clone(), 2);
///                     let real = real.narrow(1, token, 1).expand([batch, 1, width]);
///                     average.mask_where(real, next)
///                 }
///                 None => next,
///             };
///             trace.push(average.clone());
///         }
///         if let Some(state) = state {
///             state.0 = average;
///         }
///         let gain = self.gain.val().reshape([1, 1, width]);
///         Ok(hidden + Tensor::cat(trace, 1) * gain)
///     }
/// }
/// ```
///
/// # Attention
///
/// [`AttentionLayer`](super::AttentionLayer) is a sequence layer that is ready to be
/// added. An attention with a kernel of its own can keep its keys and values in a
/// [`KeyValueState`](super::KeyValueState), which masks what a token must not see and
/// says which token every key belongs to. An attention that stores its keys in another
/// way tells hooks so with
/// [`Hooks::with_keys`](crate::intervention::Hooks::with_keys).
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be added to a model",
    note = "implement `TokenLayer` for a layer that treats every token on its own, or `SequenceLayer` for one that looks at earlier tokens"
)]
pub trait SequenceLayer:
    Module<<Self as SequenceLayer>::Backend> + ModuleDisplay + 'static
{
    /// The backend of the layer and of the model that takes it, `B` for a `Layer<B>`.
    type Backend: Backend;
    /// What the layer remembers of earlier tokens during cached generation.
    type State: LayerState;

    /// Creates the state of `cache.sequence_count()` rows that hold no token yet.
    ///
    /// Give its tensors the floating-point type of the layer's parameters, which is
    /// also the type of the states that [`Self::forward`] receives. Without a type
    /// Burn creates tensors in the backend's default, usually 32 bits.
    ///
    /// # Errors
    ///
    /// Returns the layer's own errors.
    fn new_state(
        &self,
        cache: &CacheConfig,
        device: &<Self::Backend as BackendTypes>::Device,
    ) -> Result<Self::State>;

    /// Points that [`Self::forward`] emits, as in [`TokenLayer::activation_points`].
    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        let _ = layer;
        Vec::new()
    }

    /// Maps the `[batch, token, channel]` states at the layer's place to their replacement.
    ///
    /// `state` is `None` when `hidden` holds complete sequences. Otherwise `hidden`
    /// holds the tokens after those in the state, and the layer adds them to it.
    /// Rows may hold different numbers of tokens: [`LayerStep::valid`] says which
    /// entries are real, and a finished row has none, which must not change its
    /// state. When the pass fails, the library drops the changed state.
    ///
    /// The other entries are padding and may hold anything, zeros included. As in
    /// [`TokenLayer::forward`], a layer that trains keeps a norm away from zero before
    /// it divides by it.
    ///
    /// # Errors
    ///
    /// As for [`TokenLayer::forward`].
    fn forward(
        &self,
        hidden: Tensor<Self::Backend, 3>,
        state: Option<&mut Self::State>,
        step: &mut LayerStep<'_, '_, Self::Backend>,
    ) -> Result<Tensor<Self::Backend, 3>>;
}

impl<L: TokenLayer> SequenceLayer for L {
    /// The token layer's backend.
    type Backend = <L as TokenLayer>::Backend;
    /// Nothing to remember.
    type State = ();

    /// Needs no memory for any cache.
    fn new_state(
        &self,
        _cache: &CacheConfig,
        _device: &<<L as TokenLayer>::Backend as BackendTypes>::Device,
    ) -> Result<()> {
        Ok(())
    }

    /// Lists the token layer's points.
    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        TokenLayer::activation_points(self, layer)
    }

    /// Runs the token layer, which has no use for earlier tokens.
    fn forward(
        &self,
        hidden: Tensor<<L as TokenLayer>::Backend, 3>,
        _state: Option<&mut ()>,
        step: &mut LayerStep<'_, '_, <L as TokenLayer>::Backend>,
    ) -> Result<Tensor<<L as TokenLayer>::Backend, 3>> {
        TokenLayer::forward(self, hidden, step)
    }
}

/// What a [`SequenceLayer`] remembers of the earlier tokens of every row.
///
/// A copy must be independent of the original and cheap: the library copies the
/// state before each cached pass, so that a failed pass changes nothing. Burn
/// tensors qualify, because copies share their data until one of them changes.
///
/// `()`, options, vectors, and pairs of states are states too, for layers that need
/// none, several, or a different one per variant of an enum.
pub trait LayerState: Clone + Debug + Send + 'static {
    /// Forgets the tokens of every row.
    ///
    /// # Errors
    ///
    /// Returns the state's own errors.
    fn reset(&mut self) -> Result<()>;

    /// Gives every row `i` the memory of row `rows[i]`; rows may repeat.
    ///
    /// The library has checked that `rows` names one existing row per row.
    ///
    /// # Errors
    ///
    /// Returns the state's own errors.
    fn reorder(&mut self, rows: &[usize]) -> Result<()>;

    /// Forgets all but the first `lengths[i]` tokens of every row `i`.
    ///
    /// Speculative decoding and rewinding need it. A recurrence cannot run
    /// backwards, so the default refuses.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Cache`] when the state cannot go back.
    fn truncate(&mut self, lengths: &[usize]) -> Result<()> {
        let _ = lengths;
        Err(Error::Cache(format!(
            "the layer's state cannot forget its latest tokens; implement `LayerState::truncate` for `{}` if it can",
            core::any::type_name::<Self>()
        )))
    }

    /// Whether the state holds nothing that depends on any token.
    ///
    /// Operations on single rows of a decode state, which the
    /// [serving engine](crate::serving) needs, then concern the model's cache
    /// alone. The default is `false`, and these operations refuse the state.
    fn remembers_nothing(&self) -> bool {
        false
    }
}

impl LayerState for () {
    /// Nothing to forget.
    fn reset(&mut self) -> Result<()> {
        Ok(())
    }

    /// Nothing to move.
    fn reorder(&mut self, _rows: &[usize]) -> Result<()> {
        Ok(())
    }

    /// Nothing to forget.
    fn truncate(&mut self, _lengths: &[usize]) -> Result<()> {
        Ok(())
    }

    /// Always.
    fn remembers_nothing(&self) -> bool {
        true
    }
}

/// Implements [`LayerState`] for a collection by visiting every state in it.
macro_rules! each_state {
    ($(#[$doc:meta])* $collection:ident) => {
        $(#[$doc])*
        impl<S: LayerState> LayerState for $collection<S> {
            /// Resets every contained state.
            fn reset(&mut self) -> Result<()> {
                self.iter_mut().try_for_each(LayerState::reset)
            }

            /// Reorders every contained state.
            fn reorder(&mut self, rows: &[usize]) -> Result<()> {
                self.iter_mut().try_for_each(|state| state.reorder(rows))
            }

            /// Truncates every contained state.
            fn truncate(&mut self, lengths: &[usize]) -> Result<()> {
                self.iter_mut().try_for_each(|state| state.truncate(lengths))
            }

            /// Whether this holds for every contained state.
            fn remembers_nothing(&self) -> bool {
                self.iter().all(LayerState::remembers_nothing)
            }
        }
    };
}

each_state!(Option);
each_state!(Vec);

impl<S: LayerState, T: LayerState> LayerState for (S, T) {
    /// Resets both states.
    fn reset(&mut self) -> Result<()> {
        self.0.reset()?;
        self.1.reset()
    }

    /// Reorders both states.
    fn reorder(&mut self, rows: &[usize]) -> Result<()> {
        self.0.reorder(rows)?;
        self.1.reorder(rows)
    }

    /// Truncates both states.
    fn truncate(&mut self, lengths: &[usize]) -> Result<()> {
        self.0.truncate(lengths)?;
        self.1.truncate(lengths)
    }

    /// Whether this holds for both states.
    fn remembers_nothing(&self) -> bool {
        self.0.remembers_nothing() && self.1.remembers_nothing()
    }
}

#[cfg(all(test, feature = "flex"))]
#[path = "layer_tests.rs"]
mod tests;
