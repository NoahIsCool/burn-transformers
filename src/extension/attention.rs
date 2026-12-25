//! Attention as an added layer, and the memory of earlier keys and values that it needs.
//!
//! [`AttentionLayer`] is ready to be added to a model. An attention of your own can
//! build on [`KeyValueState`], which does the bookkeeping that all of them share.
//!
//! # What is computed
//!
//! ```text
//! q_t, k_t, v_t     projections of the state of token t; queries and keys rotated by its position
//! a_tj              softmax over j of q_t · k_j / sqrt(head width), over the tokens j that t sees
//! output of t       W_o Σ_j a_tj v_j
//!
//! t sees j          both are tokens of one row,  j <= t  (in a decoder),
//!                   and  t - W < j  under a window of W tokens (only in a decoder)
//! ```
//!
//! Here `t` and `j` count the tokens of a row without its padding, while the rotation
//! follows the positions that the caller may have given.
//!
//! # Complete and cached passes
//!
//! A complete pass holds every token that its queries can see. A cached pass holds only
//! the new ones, so the state keeps the keys and values of the earlier ones and joins
//! them to those of the pass:
//!
//! ```text
//! state before     keys of the row's tokens       first ........ end
//! state after      those a later token can see         first' ... end ... end + n
//! ```
//!
//! Rows may gain different numbers of tokens, none included. The keys of a row stand next
//! to each other on an axis that all rows share. A shorter row leaves slots of it empty,
//! which are masked.
//!
//! The points of an attention are the same in both cases. Queries, keys, and values are
//! emitted before the state stores them, so an edit is what every later token attends
//! to. Scores and patterns are emitted in the scope of [`Hooks::with_keys`], through
//! which hooks address a key by its token instead of by its slot.
//!
//! [`Hooks::with_keys`]: crate::intervention::Hooks::with_keys

mod plan;

use core::num::NonZeroUsize;

use burn::{
    module::Module,
    tensor::{Bool, DType, FloatDType, Int, Tensor, TensorData, backend::Backend},
};

use super::{LayerState, LayerStep, SequenceLayer};
use crate::{
    Error, Result, TokenMask,
    architecture::bool_tensor_from_values,
    attention::{
        AttentionConnectivity, AttentionProjection, GroupedQueryAttention, MaskGeometry,
        bottom_right_causal_mask, padding_attention_mask, union_exclusions,
    },
    cache::{CacheConfig, KvBatchSegment},
    intervention::{CachedPass, KeyAxis, Layer, PointInfo, Stack},
    position::{RopeConfig, apply_rotary, rotary_angles},
};

use plan::{Assembly, Held, Join, query_positions, rewound};

// The layer.

/// Self-attention that can be added to a model.
///
/// It computes with the crate's [`GroupedQueryAttention`] and adds what a layer needs in
/// every kind of pass: the rotation of queries and keys, the rule for which token sees
/// which, and the keys and values of earlier tokens during a generation. Its hook points
/// are those of [`Layer::self_attention`] at the layer's own address.
///
/// # A new attention layer
///
/// The result of a layer is what the model reads next, so an attention that joins the
/// residual stream adds its input itself. That is a layer of your own around this one:
///
/// ```
/// use burn::{module::Module, nn::{LayerNorm, LayerNormConfig}, tensor::{Tensor, backend::Backend}};
/// use transformers::{
///     Result,
///     attention::GroupedQueryAttentionConfig,
///     cache::CacheConfig,
///     extension::{AttentionLayer, KeyValueState, LayerStep, SequenceLayer},
///     intervention::{Layer, PointInfo},
///     position::{RopeConfig, RopeScaling},
/// };
///
/// /// Computes `h + A(norm(h))`.
/// #[derive(Module, Debug)]
/// struct ExtraHeads<B: Backend> {
///     norm: LayerNorm<B>,
///     attention: AttentionLayer<B>,
/// }
///
/// impl<B: Backend> ExtraHeads<B> {
///     fn new(width: usize, heads: usize, device: &B::Device) -> Result<Self> {
///         let head = width / heads;
///         let attention = GroupedQueryAttentionConfig::new(width, heads, heads, head);
///         let rope = RopeConfig::new(head, head, 10_000.0, RopeScaling::None)?;
///         Ok(Self {
///             norm: LayerNormConfig::new(width).init(device),
///             attention: AttentionLayer::new(attention.init(device)?).with_rope(rope)?,
///         })
///     }
/// }
///
/// impl<B: Backend> SequenceLayer for ExtraHeads<B> {
///     type Backend = B;
///     type State = KeyValueState<B>;
///
///     fn new_state(&self, cache: &CacheConfig, device: &B::Device) -> Result<KeyValueState<B>> {
///         self.attention.new_state(cache, device)
///     }
///
///     fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
///         self.attention.activation_points(layer)
///     }
///
///     fn forward(
///         &self,
///         hidden: Tensor<B, 3>,
///         state: Option<&mut KeyValueState<B>>,
///         step: &mut LayerStep<'_, '_, B>,
///     ) -> Result<Tensor<B, 3>> {
///         let normed = self.norm.forward(hidden.clone());
///         Ok(hidden + self.attention.forward(normed, state, step)?)
///     }
/// }
/// # let layer = ExtraHeads::<burn::backend::Flex>::new(16, 4, &Default::default())?;
/// # let pattern = Layer::decoder(0).self_attention().pattern().info();
/// # assert!(layer.activation_points(Layer::decoder(0)).contains(&pattern));
/// # Ok::<(), transformers::Error>(())
/// ```
///
/// # A copy of the model's attention
///
/// A copy that replaces the original computes the same, up to rounding, and gets
/// parameters of its own. Train it, prune it, or change its settings while the rest of
/// the model stays as it is. This copies block `index` of a Llama-family model:
///
/// ```
/// use burn::tensor::{FloatDType, backend::Backend};
/// use transformers::{
///     HookedModel, Result,
///     extension::{AttentionLayer, ExtendedModel},
///     intervention::Layer,
///     models::llama::{LlamaForCausalLm, RotaryPrecision},
/// };
///
/// fn copied<B: Backend>(model: &LlamaForCausalLm<B>, index: usize) -> Result<AttentionLayer<B>> {
///     let architecture = model.architecture();
///     let schedule = architecture.layers[index];
///     let mut copy = AttentionLayer::new(model.model.layers[index].self_attn.clone());
///     if schedule.rotary {
///         copy = copy.with_rope(architecture.rope)?;
///     }
///     if architecture.rotary_precision == RotaryPrecision::Float32 {
///         copy = copy.with_rotary_dtype(FloatDType::F32);
///     }
///     match schedule.sliding_window() {
///         Some(window) => copy.with_window(window),
///         None => Ok(copy),
///     }
/// }
/// # use burn::{module::Module, tensor::Tensor};
/// # use transformers::{
/// #     CausalLanguageModel, CausalLmInput, ForwardOptions,
/// #     models::llama::{LlamaFamilyConfig, LlamaVariant},
/// # };
/// # let config = LlamaFamilyConfig {
/// #     vocab_size: 32, hidden_size: 16, intermediate_size: 24, num_hidden_layers: 2,
/// #     num_attention_heads: 4, num_key_value_heads: 2, head_dim: 4,
/// #     pad_token_id: None, bos_token_id: None, eos_token_id: None,
/// #     ..LlamaFamilyConfig::new(LlamaVariant::Llama)
/// # };
/// # let device = Default::default();
/// # let model = LlamaForCausalLm::<burn::backend::Flex>::init(config, &device)?.fork(&device);
/// # let input = || CausalLmInput::new(Tensor::from_data([[3, 1, 2, 5]], &device));
/// # let expected = model.forward(input(), &ForwardOptions::default())?.logits;
///
/// let copy = copied(&model, 1)?;
/// let mut model = ExtendedModel::new(model);
/// let address = model.replace(Layer::decoder(1).attention(), copy)?;
/// // The copy's heads are points of the new address; those of the original are gone.
/// let pattern = address.self_attention().pattern().info();
/// assert!(model.activation_points()?.contains(&pattern));
/// # let actual = model.forward(input(), &ForwardOptions::default())?.logits;
/// # let tolerance = burn::tensor::Tolerance::absolute(1e-5);
/// # actual.into_data().assert_approx_eq::<f32>(&expected.into_data(), tolerance);
/// # Ok::<(), transformers::Error>(())
/// ```
///
/// A checkpoint loads as an [`AutoCausalLm`](crate::models::AutoCausalLm). Take the model
/// of the family out of it first: `let AutoCausalLm::Llama(model) = model else { … }`.
///
/// Copy weights that exist. Those of a loaded model do. Burn draws the random ones of a
/// new model at their first use, so a copy made before that gets others; draw them with
/// [`fork`](burn::module::Module::fork) or a first pass.
///
/// OLMo 2 and Gemma normalize the output of an attention. The replaced computation
/// includes that normalization, so there a layer around the copy has to add it.
///
/// # Rules for the pass
///
/// In a decoder a token sees itself and earlier tokens; in an encoder it sees all. A
/// staged run may give its [`HiddenState`](crate::experiment::HiddenState) another
/// policy, which then takes the place of this rule and of the window, as in the model's
/// own blocks; see [`LayerStep::attention_policy`].
///
/// The rope, its type, and the window are settings, which a record does not hold.
#[derive(Module, Debug)]
pub struct AttentionLayer<B: Backend> {
    /// The projections and the way scores are computed.
    pub attention: GroupedQueryAttention<B>,
    /// How positions rotate queries and keys; `None` when they do not.
    #[module(skip)]
    pub rope: Option<RopeConfig>,
    /// Floating-point type of that rotation; `None` for the type of the activations.
    #[module(skip)]
    pub rotary_dtype: Option<FloatDType>,
    /// How many of the latest tokens a token sees, itself included; `None` for all.
    #[module(skip)]
    pub window: Option<NonZeroUsize>,
}

impl<B: Backend> AttentionLayer<B> {
    /// Attention over every token that the pass lets a token see, whatever its position.
    ///
    /// [`Self::with_rope`] adds positions, and [`Self::with_window`] a sliding window.
    #[must_use]
    pub const fn new(attention: GroupedQueryAttention<B>) -> Self {
        Self {
            attention,
            rope: None,
            rotary_dtype: None,
            window: None,
        }
    }

    /// Rotates queries and keys by the positions of their tokens.
    ///
    /// The positions are [`LayerStep::position_ids`], those that the model uses. For GPT-2
    /// and GPT-NeoX that holds over a batch with padding in front only if the input has
    /// `position_ids`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] when `rope` was made for heads of another width.
    pub fn with_rope(mut self, rope: RopeConfig) -> Result<Self> {
        if rope.head_dimension() != self.attention.head_dim {
            return Err(Error::configuration(
                "extension.attention.rope",
                format!(
                    "the rotation is for heads of width {}, and the attention's are {} wide",
                    rope.head_dimension(),
                    self.attention.head_dim
                ),
            ));
        }
        self.rope = Some(rope);
        Ok(self)
    }

    /// Rotates queries and keys in `dtype` and rounds the results once.
    ///
    /// Most models rotate in the type of their activations, which is the default; OLMo 2
    /// rotates in F32. It makes a difference only for a layer with 16-bit parameters.
    #[must_use]
    pub const fn with_rotary_dtype(mut self, dtype: FloatDType) -> Self {
        self.rotary_dtype = Some(dtype);
        self
    }

    /// Lets every token see only the latest `window` tokens, itself included.
    ///
    /// The window counts back from a token, so it belongs into a decoder. In an encoder,
    /// where a token sees later ones too, every pass with it fails.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a window of zero.
    pub fn with_window(mut self, window: usize) -> Result<Self> {
        self.window = Some(NonZeroUsize::new(window).ok_or_else(|| {
            Error::configuration(
                "extension.attention.window",
                "a token always sees itself, so the window holds at least one token",
            )
        })?);
        Ok(self)
    }

    /// Rotates the queries and keys of a pass by the positions of their tokens.
    fn rotate(
        &self,
        mut projection: AttentionProjection<B>,
        cached: bool,
        step: &LayerStep<'_, '_, B>,
    ) -> Result<AttentionProjection<B>> {
        let Some(rope) = self.rope else {
            return Ok(projection);
        };
        let context = rotary_context(rope, cached, step)?;
        let angles = rotary_angles(rope, step.position_ids(), context)?;
        let dtype = projection.query.dtype();
        let rotation = self.rotary_dtype.map_or(dtype, DType::from);
        let query = projection.query.cast(rotation);
        let (query, key) = apply_rotary(query, projection.key.cast(rotation), &angles)?;
        projection.query = query.cast(dtype);
        projection.key = key.cast(dtype);
        Ok(projection)
    }
}

/// Returns the number of positions for which `rope` chooses its frequencies.
///
/// Dynamic NTK and LongRoPE change them once a text outgrows the original context. The
/// keys of earlier passes were rotated with the old ones, so a cached pass that gets
/// that far is refused, as in the models. For every other policy the number is
/// irrelevant, and reading it from the device would cost a synchronization.
fn rotary_context<B: Backend>(
    rope: RopeConfig,
    cached: bool,
    step: &LayerStep<'_, '_, B>,
) -> Result<usize> {
    let scaling = rope.scaling();
    if !scaling.is_context_dependent() {
        return Ok(1);
    }
    let context = step.context()?.evaluated_context;
    match scaling.cached_context_limit() {
        Some(limit) if cached && context > limit => Err(Error::BackendCapability(format!(
            "{}: cached passes with context-dependent RoPE ({scaling:?}) are limited to the original context {limit}; this pass reaches {context}",
            step.layer()
        ))),
        _ => Ok(context),
    }
}

impl<B: Backend> SequenceLayer for AttentionLayer<B> {
    /// The backend of the projections.
    type Backend = B;
    /// The keys and values of the earlier tokens.
    type State = KeyValueState<B>;

    /// Creates a state without keys.
    fn new_state(&self, cache: &CacheConfig, _device: &B::Device) -> Result<KeyValueState<B>> {
        Ok(KeyValueState::new(cache))
    }

    /// Lists the points of the attention, among them its pattern and its keys.
    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        self.attention.activation_points(layer.self_attention())
    }

    /// Attends over the tokens of the pass and, with a state, over those before it.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        state: Option<&mut KeyValueState<B>>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let points = step.layer().self_attention();
        let projection = self.attention.project_self(hidden)?;
        let projection = self.rotate(projection, state.is_some(), step)?;
        let projection = projection.with_hooks(points, step.hooks())?;
        KeyValueState::join(state, projection, self.window, step)?.attend(&self.attention, step)
    }
}

// The state.

/// The keys and values of the earlier tokens of every row, for an attention layer.
///
/// Make it the [`State`](SequenceLayer::State) of a layer that attends. Its one
/// operation, [`Self::join`], turns the projections of a pass into a complete
/// [`AttentionCall`], in a complete pass as well as in a cached one. Resetting, moving,
/// and shortening rows come with [`LayerState`].
///
/// This layer weighs the visible tokens by the squares of their scores instead of a
/// softmax:
///
/// ```
/// use burn::{module::Module, tensor::{Tensor, backend::Backend}};
/// use transformers::{
///     Result,
///     attention::GroupedQueryAttention,
///     cache::CacheConfig,
///     extension::{KeyValueState, LayerStep, SequenceLayer},
///     intervention::{Layer, PointInfo},
///     operations,
/// };
///
/// /// Attention without a softmax, with one key head per query head.
/// #[derive(Module, Debug)]
/// struct Squared<B: Backend> {
///     attention: GroupedQueryAttention<B>,
/// }
///
/// impl<B: Backend> SequenceLayer for Squared<B> {
///     type Backend = B;
///     type State = KeyValueState<B>;
///
///     fn new_state(&self, cache: &CacheConfig, _: &B::Device) -> Result<KeyValueState<B>> {
///         Ok(KeyValueState::new(cache))
///     }
///
///     fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
///         let points = layer.self_attention();
///         let projections = [points.query().info(), points.key().info(), points.value().info()];
///         projections.into_iter().chain([points.pattern().info()]).collect()
///     }
///
///     fn forward(
///         &self,
///         hidden: Tensor<B, 3>,
///         state: Option<&mut KeyValueState<B>>,
///         step: &mut LayerStep<'_, '_, B>,
///     ) -> Result<Tensor<B, 3>> {
///         let shape = hidden.dims();
///         let points = step.layer().self_attention();
///         // Emitted before the state stores them, so that later tokens see an edit too.
///         let projection = self.attention.project_self(hidden)?.with_hooks(points, step.hooks())?;
///         let call = KeyValueState::join(state, projection, None, step)?;
///
///         let excluded = call.exclusion()?;
///         let scores = call.projection.query.matmul(call.projection.key.swap_dims(2, 3));
///         let squares = scores.powi_scalar(2).mask_fill(excluded, 0.0);
///         let pattern = squares.clone() / squares.sum_dim(3).clamp_min(1e-6);
///         // The scope tells hooks which token each key belongs to.
///         let pattern = step.hooks().with_keys(
///             || Ok(call.keys),
///             |hooks| hooks.apply(points.pattern(), pattern),
///         )?;
///         let mixed = pattern.matmul(call.projection.value);
///         operations::linear(mixed.swap_dims(1, 2).reshape(shape), &self.attention.o_proj)
///     }
/// }
/// # use transformers::attention::GroupedQueryAttentionConfig;
/// # let config = GroupedQueryAttentionConfig::new(16, 4, 4, 4);
/// # let layer = Squared::<burn::backend::Flex> { attention: config.init(&Default::default())? };
/// # assert_eq!(layer.activation_points(Layer::decoder(0)).len(), 4);
/// # Ok::<(), transformers::Error>(())
/// ```
///
/// # Cost
///
/// A pass joins the stored keys and its own in a new tensor. Memory and work per pass
/// therefore grow with the number of stored tokens, like those of the attention itself. A
/// window bounds them. The state keeps at most a quarter more slots than its longest row
/// has keys.
///
/// Rows of different lengths cost a mask per pass. Now and then all keys also have to
/// move to new slots, for example once after a prompt whose shorter rows end in padding.
#[derive(Clone, Debug)]
pub struct KeyValueState<B: Backend> {
    /// Which tokens every row holds.
    rows: Vec<Held>,
    /// Their keys and values; `None` before the first pass.
    stored: Option<Stored<B>>,
    /// The window of the latest pass, which decides how far a row can go back.
    window: Option<NonZeroUsize>,
}

/// Keys and values of the rows, each `[batch, key_value_head, slot, head width]`.
///
/// [`Held`] says which slots of a row hold its keys. The others are left from padding, or
/// from tokens that the row gave up or no longer sees. An attention masks them.
#[derive(Clone, Debug)]
struct Stored<B: Backend> {
    /// The keys, as the scores need them: normalized, rotated, and edited.
    key: Tensor<B, 4>,
    /// The values.
    value: Tensor<B, 4>,
}

impl<B: Backend> KeyValueState<B> {
    /// Creates the state of `cache.sequence_count()` rows that hold no token yet.
    ///
    /// The first pass decides the number of heads, their width, and the floating-point
    /// type.
    #[must_use]
    pub fn new(cache: &CacheConfig) -> Self {
        Self {
            rows: vec![Held::default(); cache.sequence_count()],
            stored: None,
            window: None,
        }
    }

    /// Returns the attention call of a pass: its queries and everything that they may see.
    ///
    /// `projection` holds the queries, keys, and values of the tokens of the pass, after
    /// their rotation and after [`AttentionProjection::with_hooks`]. With a `state` the
    /// keys and values of the earlier tokens join them, and the state stores the result.
    /// Without one the pass is complete, and only its padding is masked. Hand on the
    /// `state` that [`SequenceLayer::forward`] receives.
    ///
    /// `window` is the number of tokens that a token sees, itself included, or `None` for
    /// all earlier ones. Older keys leave the state.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a state in a complete pass or a cached pass
    /// without one, [`Error::Shape`] when the projection does not hold one state per token
    /// of the pass or differs from the stored ones in heads, width, type, or device, and
    /// [`Error::Cache`] when the state missed a pass or a wider window needs keys that are
    /// gone.
    pub fn join(
        state: Option<&mut Self>,
        projection: AttentionProjection<B>,
        window: Option<NonZeroUsize>,
        step: &LayerStep<'_, '_, B>,
    ) -> Result<AttentionCall<B>> {
        match (state, step.cached_pass()) {
            (None, None) => AttentionCall::complete(projection, window, step),
            (Some(state), Some(pass)) => state.extend(projection, pass, window),
            (None, Some(_)) => Err(Error::configuration(
                "extension.attention.state",
                "a cached pass holds only its new tokens; hand on the layer's state, which holds the earlier ones",
            )),
            (Some(_), None) => Err(Error::configuration(
                "extension.attention.state",
                "a complete pass holds every token and has no state; pass `None`",
            )),
        }
    }

    /// Adds the tokens of a cached pass and returns its attention call.
    fn extend(
        &mut self,
        projection: AttentionProjection<B>,
        pass: CachedPass,
        window: Option<NonZeroUsize>,
    ) -> Result<AttentionCall<B>> {
        self.check_pass(&projection, &pass)?;
        let CachedPass { slots, tokens, .. } = pass;
        let [batch, heads, ..] = projection.query.dims();
        let stored = self.stored.as_ref();
        let stored_slots = stored.map_or(0, |stored| stored.key.dims()[2]);
        let join = Join::plan(&self.rows, stored_slots, &tokens, slots, window).map_err(|row| {
            Error::Cache(format!(
                "row {row} of an attention layer's state lost keys that this pass sees; a window cannot grow during a generation"
            ))
        })?;
        let AttentionProjection {
            query,
            key,
            value,
            gate,
        } = projection;
        let device = key.device();
        let grid = [batch, join.width];
        let positions = int_grid(&join.key_positions(), grid, &device);
        let valid = join
            .has_gaps()
            .then(|| bool_tensor_from_values(join.occupied(), grid, &device));
        let value = assemble(stored.map(|stored| &stored.value), value, &join);
        let joined = Stored {
            key: assemble(stored.map(|stored| &stored.key), key, &join),
            value: masked_values(value, valid.as_ref()),
        };
        let mask = if join.is_causal(window) {
            None
        } else {
            let queries = query_positions(&self.rows, &join.held, &tokens, slots);
            let queries = int_grid(&queries, [batch, slots], &device);
            let segment = KvBatchSegment::from_parts(
                joined.key.clone(),
                joined.value.clone(),
                positions.clone(),
                valid.clone(),
            );
            Some(segment.exclusion_mask(&queries, heads, window)?)
        };
        let keys = if !join.is_chronological() {
            KeyAxis::stored(positions, valid)
        } else if valid.is_some() {
            KeyAxis::chronological(positions, valid)
        } else {
            KeyAxis::dense()
        };

        self.rows = join.held;
        self.stored = Some(joined.clone());
        self.window = window;
        Ok(AttentionCall {
            projection: AttentionProjection {
                query,
                key: joined.key,
                value: joined.value,
                gate,
            },
            causal: mask.is_none(),
            mask,
            bias: None,
            keys,
        })
    }

    /// Requires that a pass continues the stored rows with projections of the same kind.
    fn check_pass(&self, projection: &AttentionProjection<B>, pass: &CachedPass) -> Result<()> {
        check_grid(projection, [self.rows.len(), pass.slots])?;
        let (key, value) = (&projection.key, &projection.value);
        let [_, heads, _, width] = key.dims();
        if let Some(stored) = &self.stored {
            let [_, stored_heads, _, stored_width] = stored.key.dims();
            let kind = |tensor: &Tensor<B, 4>| (tensor.dtype(), tensor.device());
            if [heads, width] != [stored_heads, stored_width]
                || kind(key) != kind(&stored.key)
                || kind(value) != kind(&stored.value)
            {
                return Err(Error::shape(
                    "extension.attention.projection",
                    format!(
                        "{stored_heads} key heads of width {stored_width} in {:?}, as in the passes before",
                        kind(&stored.key)
                    ),
                    format!("{heads} of width {width} in {:?}", kind(key)),
                ));
            }
        }
        let mut rows = self.rows.iter().zip(&pass.cached);
        match rows.position(|(held, cached)| held.end != *cached) {
            Some(row) => Err(Error::Cache(format!(
                "an attention layer's state holds {} tokens of row {row}, but {} came before this pass; the state has to join every pass",
                self.rows[row].end, pass.cached[row]
            ))),
            None => Ok(()),
        }
    }
}

/// Requires a query, a key, and a value for every slot of a pass, `[batch, slot]`.
fn check_grid<B: Backend>(projection: &AttentionProjection<B>, grid: [usize; 2]) -> Result<()> {
    let AttentionProjection {
        query, key, value, ..
    } = projection;
    let slots = |tensor: &Tensor<B, 4>| [tensor.dims()[0], tensor.dims()[2]];
    if slots(query) == grid && slots(key) == grid && value.dims() == key.dims() {
        return Ok(());
    }
    Err(Error::shape(
        "extension.attention.projection",
        format!("one query, key, and value for each of {grid:?} rows and tokens"),
        format!(
            "query={:?}, key={:?}, value={:?}",
            query.dims(),
            key.dims(),
            value.dims()
        ),
    ))
}

/// Sets the values `[batch, head, slot, width]` to zero in every slot without a token.
///
/// No query sees such a slot: its weight in every sum is zero. That is not enough when a
/// layer computed something infinite or undefined there, because `0 · NaN` is NaN. The
/// caches of the models follow the same rule, in [`KvBatchSegment::masked_values`].
fn masked_values<B: Backend>(
    value: Tensor<B, 4>,
    valid: Option<&Tensor<B, 2, Bool>>,
) -> Tensor<B, 4> {
    let Some(valid) = valid else {
        return value;
    };
    // `[batch, 1, slot, 1]`, added in front and moved to their places. Burn 0.21's GPU backends
    // can read the wrong elements when a mask of one slot per row gets them there directly.
    let empty = valid.clone().bool_not().unsqueeze::<4>();
    let shape = value.dims();
    value.mask_fill(empty.permute([2, 0, 3, 1]).expand(shape), 0.0)
}

/// Joins the stored slots and those of a pass, `[batch, head, slot, width]`, as planned.
fn assemble<B: Backend>(
    stored: Option<&Tensor<B, 4>>,
    pass: Tensor<B, 4>,
    join: &Join,
) -> Tensor<B, 4> {
    let stored = stored.cloned().into_iter();
    match &join.assembly {
        Assembly::Append { kept: 0, .. } => pass,
        Assembly::Append { skip, kept } => {
            let kept = stored.map(|stored| stored.narrow(2, *skip, *kept));
            Tensor::cat(kept.chain([pass]).collect(), 2)
        }
        Assembly::Gather(sources) => {
            let [batch, heads, _, width] = pass.dims();
            let device = pass.device();
            let empty = Tensor::zeros([batch, heads, 1, width], (&device, pass.dtype()));
            let index = int_grid(sources, [batch, join.width], &device)
                .reshape([batch, 1, join.width, 1])
                .expand([batch, heads, join.width, width]);
            Tensor::cat(stored.chain([pass, empty]).collect(), 2).gather(2, index)
        }
    }
}

/// Uploads row-major counts, which always fit a backend integer.
fn int_grid<B: Backend>(
    values: &[usize],
    shape: [usize; 2],
    device: &B::Device,
) -> Tensor<B, 2, Int> {
    let values = values.iter().map(|&value| value as i64).collect::<Vec<_>>();
    Tensor::from_data(TensorData::new(values, shape), device)
}

impl<B: Backend> LayerState for KeyValueState<B> {
    /// Forgets every key and value.
    fn reset(&mut self) -> Result<()> {
        self.rows.fill(Held::default());
        self.stored = None;
        Ok(())
    }

    /// Copies whole rows to their new places.
    fn reorder(&mut self, rows: &[usize]) -> Result<()> {
        let held = rows.iter().map(|&row| self.rows.get(row).copied());
        let held = held.collect::<Option<Vec<_>>>();
        let held = held.filter(|held| held.len() == self.rows.len());
        let held = held.ok_or_else(|| {
            Error::Cache(format!(
                "cannot reorder {} rows of keys by {rows:?}",
                self.rows.len()
            ))
        })?;
        if let Some(stored) = &mut self.stored {
            let index = rows.iter().map(|&row| row as i64).collect::<Vec<_>>();
            let index = Tensor::<B, 1, Int>::from_data(index.as_slice(), &stored.key.device());
            stored.key = stored.key.clone().select(0, index.clone());
            stored.value = stored.value.clone().select(0, index);
        }
        self.rows = held;
        Ok(())
    }

    /// Forgets the latest tokens of every row.
    ///
    /// Without a window every length works. With one, the state has dropped the keys that
    /// no later token sees, so a row can go back as far as the next token still finds its
    /// whole window, and to no token at all.
    fn truncate(&mut self, lengths: &[usize]) -> Result<()> {
        if lengths.len() != self.rows.len() {
            return Err(Error::Cache(format!(
                "{} lengths for {} rows of keys",
                lengths.len(),
                self.rows.len()
            )));
        }
        let rows = self.rows.iter().zip(lengths).enumerate();
        self.rows = rows
            .map(|(row, (&held, &length))| {
                rewound(held, length, self.window).ok_or_else(|| {
                    Error::Cache(format!(
                        "row {row} cannot go back to {length} of its {} tokens: an attention layer with a window keeps only the keys from token {} on",
                        held.end, held.first
                    ))
                })
            })
            .collect::<Result<_>>()?;
        Ok(())
    }
}

// The call.

/// One attention call: the queries of a pass and everything that they may see.
///
/// [`KeyValueState::join`] makes it. [`Self::attend`] runs a [`GroupedQueryAttention`] on
/// it. An attention with weights of its own reads the fields instead, or changes them
/// first, for example by adding to the scores with [`Self::bias`].
#[derive(Clone, Debug)]
pub struct AttentionCall<B: Backend> {
    /// Queries and gate of the pass, and keys and values of every token they may see.
    ///
    /// Queries are `[batch, query_head, query, head width]`, keys and values
    /// `[batch, key_value_head, key, head width]`. The values of slots without a token are
    /// zero.
    pub projection: AttentionProjection<B>,
    /// Links to leave out besides causality, `[batch, query_head, query, key]`.
    ///
    /// `true` excludes a link. `None` excludes nothing.
    pub mask: Option<Tensor<B, 4, Bool>>,
    /// Addends of the scores, in the shape of [`Self::mask`], as the policy of a staged run asks.
    pub bias: Option<Tensor<B, 4>>,
    /// Whether the attention has to hide the keys after every query by itself.
    ///
    /// The queries are then the latest keys: the last query belongs to the last key.
    pub causal: bool,
    /// How hooks address the keys, for [`Hooks::with_keys`](crate::intervention::Hooks::with_keys).
    pub keys: KeyAxis<B>,
}

impl<B: Backend> AttentionCall<B> {
    /// Describes a pass that holds every token.
    ///
    /// The rule for which token sees which is that of the model's own blocks: padding is
    /// never seen, and a policy of a staged run replaces causality and the window.
    fn complete(
        mut projection: AttentionProjection<B>,
        window: Option<NonZeroUsize>,
        step: &LayerStep<'_, '_, B>,
    ) -> Result<Self> {
        let [batch, tokens] = step.grid();
        check_grid(&projection, [batch, tokens])?;
        let heads = projection.query.dims()[1];
        let shape = [batch, heads, tokens, tokens];
        let device = projection.query.device();
        let valid = step.valid().cloned().map(TokenMask::new);
        let (mask, bias, causal) = if let Some(policy) = step.attention_policy() {
            let padding =
                padding_attention_mask(None, valid.as_ref(), batch, heads, tokens, tokens)?;
            let bias = policy.expanded_bias(shape, &device)?;
            (
                policy.exclusion_mask(padding, shape, &device)?,
                bias.map(|bias| bias.cast(projection.query.dtype())),
                policy.causal,
            )
        } else {
            let causal = step.layer().stack() == Stack::Decoder;
            if !causal && window.is_some() {
                return Err(Error::configuration(
                    "extension.attention.window",
                    "a window counts back from a token, and the tokens of an encoder also see later ones; leave the window out there, or give the layer an attention policy in a staged run",
                ));
            }
            let rule = window.map_or(AttentionConnectivity::Global, |window| {
                AttentionConnectivity::SlidingWindow {
                    window: window.get(),
                }
            });
            let mask = if rule == AttentionConnectivity::Global && valid.is_none() {
                // Causality alone runs in the backend's own kernel, without a plane.
                None
            } else {
                let geometry = MaskGeometry::new(batch, heads, tokens, tokens);
                rule.exclusion_mask(causal, geometry, None, valid.as_ref(), &device)?
            };
            let causal = causal && mask.is_none();
            (mask, None, causal)
        };
        projection.value = masked_values(projection.value, step.valid());
        Ok(Self {
            projection,
            mask,
            bias,
            causal,
            // Nothing reads it: in a complete pass a key's slot is its column.
            keys: KeyAxis::dense(),
        })
    }

    /// Runs `attention` on the call and emits its scores, its pattern, and its heads' results.
    ///
    /// The points are those of [`Layer::self_attention`] at the layer's address. The
    /// result is `[batch, query, channel]`, after the output projection.
    ///
    /// # Errors
    ///
    /// Returns shape errors of a changed call and the errors of the registered actions.
    pub fn attend(
        self,
        attention: &GroupedQueryAttention<B>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let points = step.layer().self_attention();
        let Self {
            projection,
            mask,
            bias,
            causal,
            keys,
        } = self;
        step.hooks().with_keys(
            || Ok(keys),
            |hooks| {
                attention.attend_cached_with_hooks(projection, mask, bias, causal, points, hooks)
            },
        )
    }

    /// Returns every link to leave out, `[batch, query_head, query, key]`, causality included.
    ///
    /// `true` excludes a link. An attention that computes its own weights sets those of
    /// excluded links to zero.
    ///
    /// # Errors
    ///
    /// Returns an error when the backend's integers cannot count the keys.
    pub fn exclusion(&self) -> Result<Tensor<B, 4, Bool>> {
        let [batch, heads, queries, _] = self.projection.query.dims();
        let keys = self.projection.key.dims()[2];
        let device = self.projection.query.device();
        let later = self
            .causal
            .then(|| bottom_right_causal_mask(batch, heads, queries, keys, &device))
            .transpose()?;
        Ok(
            union_exclusions(self.mask.clone(), later).unwrap_or_else(|| {
                Tensor::<B, 4, Int>::zeros([1, 1, queries, keys], &device)
                    .bool()
                    .expand([batch, heads, queries, keys])
            }),
        )
    }
}

#[cfg(all(test, feature = "flex"))]
#[path = "attention_tests.rs"]
mod tests;
