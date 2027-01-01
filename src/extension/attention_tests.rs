//! Copies of a model's attention against the original, in every kind of pass.
//!
//! [`Copied`] holds the weights of a block's attention in an [`AttentionLayer`]. A model in
//! which copies replace the originals therefore has to do what the model does: return the
//! same results, show the same activations at the copies' addresses, and react to the same
//! action in the same way. Two kinds of tests show it for cached passes: generations that
//! run on both models at once, and the conformance suite, which compares the passes of one
//! model with a complete pass over the same text.

use burn::{
    module::{Module, ModuleMapper, Param},
    tensor::{
        Bool, DType, FloatDType, Int, Tensor, TensorData,
        backend::{Backend, BackendTypes},
        quantization::QTensorPrimitive,
    },
};
use proptest::{prelude::*, sample::Index};

use super::*;
use crate::{
    CausalLmInput, DecodeInput,
    architecture::{
        CausalLanguageModel, DecodeState, HookedCausalLanguageModel, HookedModel, StagedModel,
    },
    attention::GroupedQueryAttentionConfig,
    experiment::{AttentionPolicy, ExecutionContext, HiddenTransform, RotaryAttention},
    extension::{
        ExtendedModel, TokenLayer,
        test_support::{
            WIDTH, all_tokens, assert_padding_reaches_no_token, dense_case, error, padded_case,
        },
    },
    intervention::{Capture, Hooks, Point, random_actions::random_actions},
    models::{
        gemma::{GemmaLayerType, GemmaVariant, model::test_support::tiny_model as tiny_gemma},
        llama::{
            LlamaForCausalLm, LlamaVariant, RotaryPrecision,
            model::test_support::{B, VOCABULARY, host, input, ints, mask, max_gap, tiny_model},
        },
        shared::hook_conformance::{
            HookCase, assert_abandoned_passes_leave_the_cache, assert_cached_hooks_conform,
            assert_explicit_positions_conform, assert_generation_hooks_conform,
            assert_half_precision_hooks_conform, assert_mixing_edits_conform,
            assert_padding_captures_conform, assert_padding_links_conform,
            assert_random_actions_conform, assert_refused_calls_conform,
            assert_unrequested_matrices_stay_fused, random_cases,
        },
    },
    normalization::RmsNorm,
    operations,
    position::{DynamicNtkScaling, RopeScaling},
};

// The layer under test.

/// The attention of a block, in a layer of its own.
///
/// OLMo 2 and Gemma count the norm of its output to the attention.
#[derive(Module, Debug)]
struct Copied<B: Backend> {
    /// The copy.
    attention: AttentionLayer<B>,
    /// Norm of the output, in families that have one.
    norm: Option<RmsNorm<B>>,
}

impl<B: Backend> SequenceLayer for Copied<B> {
    /// Any backend.
    type Backend = B;
    /// That of the attention.
    type State = KeyValueState<B>;

    /// Creates the state of the attention.
    fn new_state(&self, cache: &CacheConfig, device: &B::Device) -> Result<KeyValueState<B>> {
        self.attention.new_state(cache, device)
    }

    /// Lists the points of the attention.
    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        self.attention.activation_points(layer)
    }

    /// Attends, then normalizes.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        state: Option<&mut KeyValueState<B>>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let output = self.attention.forward(hidden, state, step)?;
        Ok(match &self.norm {
            Some(norm) => norm.forward(output),
            None => output,
        })
    }
}

/// A Llama-family model with copies of its attentions.
type Copies<B> = ExtendedModel<B, LlamaForCausalLm<B>, Copied<B>>;
/// A Llama-family model with attention layers that nothing surrounds.
type Alone = ExtendedModel<B, LlamaForCausalLm<B>, AttentionLayer<B>>;

/// Copies the attention of block `index`.
fn copied<B: Backend>(model: &LlamaForCausalLm<B>, index: usize) -> Copied<B> {
    let architecture = model.architecture();
    let block = &model.model.layers[index];
    let mut attention = AttentionLayer::new(block.self_attn.clone());
    if architecture.rotary_precision == RotaryPrecision::Float32 {
        attention = attention.with_rotary_dtype(FloatDType::F32);
    }
    if block.schedule.rotary {
        attention = attention.with_rope(architecture.rope).unwrap();
    }
    if let Some(window) = block.schedule.sliding_window() {
        attention = attention.with_window(window).unwrap();
    }
    let output_norm = architecture.variant == LlamaVariant::Olmo2;
    Copied {
        attention,
        norm: output_norm.then(|| block.attention_norm.clone()),
    }
}

/// Replaces the attentions of `blocks` by copies.
fn with_copies<B: Backend>(model: &LlamaForCausalLm<B>, blocks: &[usize]) -> Copies<B> {
    let mut copies = ExtendedModel::new(model.clone());
    for &block in blocks {
        let copy = copied(model, block);
        copies
            .replace(Layer::decoder(block).attention(), copy)
            .unwrap();
    }
    copies
}

/// Casts every parameter.
struct Cast(
    /// The new floating-point type.
    DType,
);

impl<B: Backend> ModuleMapper<B> for Cast {
    /// Converts one parameter and keeps its identity.
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        let (id, tensor, mapper) = param.consume();
        Param::from_mapped_value(id, tensor.cast(self.0), mapper)
    }
}

/// Packs every matrix into eight bits per number.
struct Pack;

impl ModuleMapper<B> for Pack {
    /// Packs one matrix and keeps its identity.
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        if D != 2 {
            return param;
        }
        let scheme = <B as BackendTypes>::QuantizedTensorPrimitive::default_scheme();
        let (id, tensor, mapper) = param.consume();
        Param::from_mapped_value(id, tensor.quantize_dynamic(&scheme), mapper)
    }
}

// Comparing two models.

/// Requires equal logits wherever a row holds a token.
fn assert_same_logits(
    context: &str,
    [actual, expected]: [Tensor<B, 3>; 2],
    valid: &[bool],
    tolerance: f32,
) {
    assert_eq!(actual.dims(), expected.dims(), "{context}");
    assert_eq!(actual.dtype(), expected.dtype(), "{context}");
    let width = actual.dims()[2];
    let read = |logits: Tensor<B, 3>| logits.into_data().convert::<f32>().to_vec::<f32>().unwrap();
    let (actual, expected) = (read(actual), read(expected));
    let tokens = actual.chunks(width).zip(expected.chunks(width));
    for (token, ((actual, expected), &valid)) in tokens.zip(valid).enumerate() {
        let gap = max_gap(actual, expected);
        assert!(
            !valid || gap <= tolerance,
            "{context}: logits of token {token} differ by {gap:e}"
        );
    }
}

/// Two rows of five tokens with padding in front, behind, or in between.
fn paddings() -> [[[bool; 5]; 2]; 4] {
    [
        [[true; 5]; 2],
        [[false, false, true, true, true], [true; 5]],
        [[true; 5], [true, true, true, false, false]],
        [
            [true, false, true, true, true],
            [false, true, true, false, true],
        ],
    ]
}

/// The tokens of these rows.
const TOKENS: [[i64; 5]; 2] = [[3, 17, 8, 25, 11], [12, 5, 30, 9, 21]];

/// Positions that leave gaps, repeat, and go back.
const POSITIONS: [[i64; 5]; 2] = [[0, 2, 9, 9, 4], [30, 7, 8, 1, 0]];

/// Uploads the distances from every query back to every key, for all rows and heads.
fn distances() -> Tensor<B, 4> {
    let links = (0..25).map(|link| (link / 5) as f32 - (link % 5) as f32);
    let links = TensorData::new(links.collect::<Vec<_>>(), [1, 1, 5, 5]);
    Tensor::from_data(links, &Default::default())
}

// Complete passes.

/// Replacing any attention by its copy changes no complete pass, however the text is padded.
#[test]
fn copies_compute_complete_passes() {
    for variant in LlamaVariant::ALL {
        let model = tiny_model(variant, 61);
        let copies = with_copies(&model, &[0, 1, 2]);
        for valid in paddings() {
            for positions in [None, Some(ints(POSITIONS))] {
                let text = || input(ints(TOKENS), Some(mask(valid)), positions.clone());
                let actual = copies.forward(text(), &all_tokens()).unwrap();
                let expected = model.forward(text(), &all_tokens()).unwrap();
                assert_same_logits(
                    &format!("{variant:?}, {valid:?}"),
                    [actual.logits, expected.logits],
                    &valid.concat(),
                    1e-5,
                );
            }
        }
    }
}

/// F16 and BF16 copies round like the originals.
///
/// Among the variants are Q/K norms, and OLMo 2's rotation in full precision.
#[test]
fn copies_compute_in_half_precision() {
    for variant in LlamaVariant::ALL {
        for dtype in [DType::F16, DType::BF16] {
            let model = tiny_model(variant, 62).map(&mut Cast(dtype));
            let copies = with_copies(&model, &[0, 1, 2]);
            for valid in paddings() {
                let text = || input(ints(TOKENS), Some(mask(valid)), None);
                let actual = copies.forward(text(), &all_tokens()).unwrap();
                let expected = model.forward(text(), &all_tokens()).unwrap();
                assert_same_logits(
                    &format!("{variant:?} in {dtype:?}"),
                    [actual.logits, expected.logits],
                    &valid.concat(),
                    8.0 * dtype.finfo().unwrap().epsilon as f32,
                );
            }
        }
    }
}

/// A copy of packed matrices runs in the type of the model.
///
/// Mistral's attention has no other parameters, so none of the copy's names a type.
#[test]
fn copies_compute_with_packed_matrices() {
    for variant in [LlamaVariant::Llama, LlamaVariant::Mistral] {
        let mut model = tiny_model(variant, 80);
        for block in &mut model.model.layers {
            block.self_attn = block.self_attn.clone().map(&mut Pack);
        }
        let copies = with_copies(&model, &[0, 1, 2]);
        let packed = copies.layers()[0].attention.attention.q_proj.weight.val();
        assert!(!packed.dtype().is_float(), "{:?}", packed.dtype());
        for valid in paddings() {
            let text = || input(ints(TOKENS), Some(mask(valid)), None);
            let actual = copies.forward(text(), &all_tokens()).unwrap();
            let expected = model.forward(text(), &all_tokens()).unwrap();
            assert_same_logits(
                &format!("{variant:?}, {valid:?}"),
                [actual.logits, expected.logits],
                &valid.concat(),
                1e-5,
            );
        }
    }
}

/// OLMo 2 rotates in F32 and rounds once, which a copy with F16 parameters has to ask for.
#[test]
fn the_rotation_has_a_type_of_its_own() {
    /// Captures the rotated queries at `point`.
    fn queries<M>(model: &M, point: Point<4>) -> Vec<f32>
    where
        M: HookedModel<B, Input = CausalLmInput<B>>,
    {
        let mut hooks = Hooks::new();
        let queries = hooks.capture(point);
        let text = input(ints(TOKENS), None, None);
        model
            .forward_with_hooks(text, &all_tokens(), &mut hooks)
            .unwrap();
        host(hooks.get(&queries).unwrap().cast(DType::F32))
    }
    let model = tiny_model(LlamaVariant::Olmo2, 62).map(&mut Cast(DType::F16));
    let attention = Layer::decoder(0).attention();
    let expected = queries(&model, Layer::decoder(0).self_attention().query());
    let copied = |rotation| {
        let mut copy = copied(&model, 0);
        copy.attention.rotary_dtype = rotation;
        let mut copies = ExtendedModel::new(model.clone());
        let address = copies.replace(attention, copy).unwrap();
        queries(&copies, address.self_attention().query())
    };
    assert_eq!(copied(Some(FloatDType::F32)), expected);
    assert_ne!(copied(None), expected, "F16 rounds the angles as well");
}

/// Gemma's attentions can be copied too: Gemma 2 caps its scores, and Gemma 3 rotates by layer.
#[test]
fn copies_compute_gemma_passes() {
    for variant in [GemmaVariant::Gemma2, GemmaVariant::Gemma3Text] {
        let model = tiny_gemma(variant, 63);
        let architecture = model.architecture().clone();
        let mut copies = ExtendedModel::new(model.clone());
        for (index, block) in model.model.layers.iter().enumerate() {
            let mut attention = AttentionLayer::new(block.self_attn.clone());
            attention = match block.schedule.layer_type {
                GemmaLayerType::SlidingAttention => attention
                    .with_rope(architecture.sliding_rope)
                    .and_then(|layer| layer.with_window(architecture.sliding_window().unwrap())),
                GemmaLayerType::FullAttention => attention.with_rope(architecture.full_rope),
            }
            .unwrap();
            let norm = Some(block.post_attention_layernorm.clone());
            copies
                .replace(
                    Layer::decoder(index).attention(),
                    Copied { attention, norm },
                )
                .unwrap();
        }
        for valid in paddings() {
            let text = || input(ints(TOKENS), Some(mask(valid)), None);
            let actual = copies.forward(text(), &all_tokens()).unwrap();
            let expected = model.forward(text(), &all_tokens()).unwrap();
            assert_same_logits(
                &format!("{variant:?}, {valid:?}"),
                [actual.logits, expected.logits],
                &valid.concat(),
                1e-5,
            );
        }
        assert!(assert_cached_hooks_conform(&copies, &padded_case()).is_empty());
    }
}

/// Every point of a copy shows what the original's does, and an edit there has the same effect.
#[test]
fn copies_show_and_take_the_same_activations() {
    /// Captures a point before and after an edit of some tokens, or of all links to two keys.
    fn act(hooks: &mut Hooks<'_, B>, point: &PointInfo, knock_out: bool) -> [Capture<4>; 2] {
        let point = Point::<4>::try_from(point.clone()).unwrap();
        let before = hooks.capture(&point);
        if knock_out {
            hooks.edit(point.keys(1..3), |links| links.zeros_like());
        } else {
            hooks.edit(point.tokens(1..4), |x| x.clone() * 0.5 + x.clone() * x);
        }
        [before, hooks.capture(&point)]
    }
    let valid = [[false, true, true, true, true], [true; 5]];
    let text = || input(ints(TOKENS), Some(mask(valid)), None);
    for variant in LlamaVariant::ALL {
        let model = tiny_model(variant, 64);
        let copies = with_copies(&model, &[0, 1, 2]);
        let plain = host(model.forward(text(), &all_tokens()).unwrap().logits);
        for index in 0..3 {
            let attention = &model.model.layers[index].self_attn;
            let points = |layer: Layer| attention.activation_points(layer.self_attention());
            let points = points(Layer::decoder(index))
                .into_iter()
                .zip(points(Stack::Decoder.added(index)));
            for (original, copy) in points {
                for knock_out in [false, true] {
                    if knock_out && !original.name.ends_with(".pattern") {
                        continue;
                    }
                    let context = format!("{variant:?}, {}, {knock_out}", original.name);
                    let mut reference = Hooks::new();
                    let expected = act(&mut reference, &original, knock_out);
                    let changed = model
                        .forward_with_hooks(text(), &all_tokens(), &mut reference)
                        .unwrap()
                        .logits;
                    let mut hooks = Hooks::new();
                    let actual = act(&mut hooks, &copy, knock_out);
                    let output = copies
                        .forward_with_hooks(text(), &all_tokens(), &mut hooks)
                        .unwrap()
                        .logits;
                    let effect = max_gap(&host(changed.clone()), &plain);
                    assert!(effect > 1e-4, "{context}: the edit changes only {effect:e}");
                    assert_same_logits(&context, [output, changed], &valid.concat(), 2e-5);
                    for (actual, expected) in actual.iter().zip(&expected) {
                        let actual = hooks.get(actual).unwrap();
                        let expected = reference.get(expected).unwrap();
                        assert_eq!(actual.dims(), expected.dims(), "{context}");
                        let gap = max_gap(&host(actual), &host(expected));
                        assert!(gap < 2e-5, "{context}: activations differ by {gap:e}");
                    }
                }
            }
        }
    }
}

/// A policy of a staged run takes the place of a copy's own rule, as in the model's blocks.
#[test]
fn copies_follow_the_policies_of_a_stage() {
    /// Runs all blocks after `edit` changed the context.
    fn staged<M: StagedModel<B>>(
        model: &M,
        valid: [[bool; 5]; 2],
        policies: &[(Option<Layer>, AttentionPolicy<B>)],
    ) -> Tensor<B, 3> {
        let text = input(ints(TOKENS), Some(mask(valid)), Some(ints(POSITIONS)));
        let mut state = model.embed(text).unwrap();
        for (layer, policy) in policies {
            state.context = match layer {
                Some(layer) => state.context.with_layer_attention(*layer, policy.clone()),
                None => state.context.with_attention(policy.clone()),
            };
        }
        let state = model.run_layers(state, 0..3).unwrap();
        model.normalize(state).unwrap().hidden
    }
    let nearby = distances().abs().lower_elem(1.5);
    let slope = distances() * 0.3;
    let policies = [
        AttentionPolicy::causal(),
        AttentionPolicy::bidirectional(),
        AttentionPolicy::custom(nearby.clone()),
        AttentionPolicy::causal().with_bias(slope.clone()),
        AttentionPolicy::causal()
            .with_allowed(nearby)
            .with_bias(slope),
    ];
    for variant in [LlamaVariant::Mistral, LlamaVariant::Llama] {
        let model = tiny_model(variant, 65);
        let copies = with_copies(&model, &[0, 1, 2]);
        for valid in paddings() {
            let compare = |context: &str, copies, original| {
                assert_same_logits(context, [copies, original], &valid.concat(), 1e-5);
            };
            compare(
                "no policy",
                staged(&copies, valid, &[]),
                staged(&model, valid, &[]),
            );
            for (index, policy) in policies.iter().enumerate() {
                let context = format!("{variant:?}, policy {index}, {valid:?}");
                let everywhere = [(None, policy.clone())];
                let expected = staged(&model, valid, &everywhere);
                compare(&context, staged(&copies, valid, &everywhere), expected);
                let expected = staged(&model, valid, &[(Some(Layer::decoder(1)), policy.clone())]);
                // The address of the block, and the copy's own.
                for layer in [Layer::decoder(1), Stack::Decoder.added(1)] {
                    let actual = staged(&copies, valid, &[(Some(layer), policy.clone())]);
                    compare(&context, actual, expected.clone());
                }
            }
        }
    }
}

/// Puts `layer` in front of the first block and returns the pattern that it has in a stage.
///
/// `policies` changes the context of the stage and knows the address of the layer. Whatever
/// it does to the blocks, they come after the layer.
fn staged_pattern<L>(
    layer: L,
    policies: impl FnOnce(ExecutionContext<B>, Layer) -> ExecutionContext<B>,
) -> Vec<f32>
where
    L: SequenceLayer<Backend = B>,
{
    let mut model = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 81));
    let place = Layer::decoder(0).residual_pre();
    let address = model.insert(place, layer).unwrap();
    let mut state = model.embed(input(ints(TOKENS), None, None)).unwrap();
    state.context = policies(state.context, address);
    let mut hooks = Hooks::new();
    let pattern = hooks.capture(address.self_attention().pattern());
    model
        .run_layers_with_hooks(state, 0..1, &mut hooks)
        .unwrap();
    host(hooks.get(&pattern).unwrap())
}

/// The policy of a whole stage also holds for an attention that no block contains.
#[test]
fn an_inserted_attention_follows_the_policy_of_a_stage() {
    let source = tiny_model(LlamaVariant::Llama, 82);
    let layer = || AttentionLayer::new(source.model.layers[0].self_attn.clone());
    let bidirectional = AttentionPolicy::bidirectional;
    let own_rule = staged_pattern(layer(), |context, _| context);
    assert_eq!(own_rule[4], 0.0, "the first token does not see the last");
    let of_stage = staged_pattern(layer(), |context, _| {
        context.with_attention(bidirectional())
    });
    assert!(of_stage[4] > 0.0, "{of_stage:?}");
    let of_layer = staged_pattern(layer(), |context, address| {
        context.with_layer_attention(address, bidirectional())
    });
    assert!(max_gap(&of_layer, &of_stage) < 1e-6);
}

/// The bias of a policy may have any floating-point type.
#[test]
fn a_bias_takes_the_type_of_the_attention() {
    let source = tiny_model(LlamaVariant::Llama, 82);
    let pattern = |bias: Option<Tensor<B, 4>>| {
        let layer = AttentionLayer::new(source.model.layers[0].self_attn.clone());
        staged_pattern(layer, |context, address| {
            let mut policy = AttentionPolicy::causal();
            policy.bias = bias;
            context.with_layer_attention(address, policy)
        })
    };
    // Quarters are exact in every type.
    let bias = distances() * 0.25;
    let expected = pattern(Some(bias.clone()));
    assert!(max_gap(&expected, &pattern(None)) > 1e-2);
    for dtype in [DType::F16, DType::F64] {
        let actual = pattern(Some(bias.clone().cast(dtype)));
        assert!(max_gap(&actual, &expected) < 1e-6, "{dtype:?}");
    }
}

// Padding.

/// Attends to the directions `h / |h|` of its input, which has none where `h` is zero.
#[derive(Module, Debug)]
struct Directed<B: Backend> {
    /// The attention.
    attention: AttentionLayer<B>,
}

impl<B: Backend> SequenceLayer for Directed<B> {
    /// Any backend.
    type Backend = B;
    /// That of the attention.
    type State = KeyValueState<B>;

    /// Creates the state of the attention.
    fn new_state(&self, cache: &CacheConfig, device: &B::Device) -> Result<KeyValueState<B>> {
        self.attention.new_state(cache, device)
    }

    /// Computes `h + A(h / |h|)`.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        state: Option<&mut KeyValueState<B>>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let length = hidden.clone().powi_scalar(2).sum_dim(2).sqrt();
        let attended = self
            .attention
            .forward(hidden.clone() / length, state, step)?;
        Ok(hidden + attended)
    }
}

/// An undefined state at padding reaches no token, in no kind of pass.
///
/// The second layer at a place reads zero at padding, and zero has no direction.
#[test]
fn undefined_padding_reaches_no_token_of_an_attention() {
    let model = tiny_model(LlamaVariant::Llama, 83);
    for window in [None, Some(2)] {
        let mut extended = ExtendedModel::new(model.clone());
        for block in [0, 1] {
            let mut attention = copied(&model, block).attention;
            attention.window = window.and_then(NonZeroUsize::new);
            let place = Layer::decoder(0).residual_post();
            extended.insert(place, Directed { attention }).unwrap();
        }
        let context = format!("window {window:?}");
        assert_padding_reaches_no_token(&context, &extended, |_| {});
    }
}

/// A row that starts anew forgets an undefined value of its earlier text.
///
/// The other row goes on, so the slot of the forgotten value stays in the state.
#[test]
fn a_new_text_sees_no_undefined_value_of_the_old_one() {
    let device = Default::default();
    let copies = with_copies(&tiny_model(LlamaVariant::Llama, 84), &[0]);
    let cache = CacheConfig::new(2, 8).unwrap();
    let start = || copies.new_decode_state_for(cache, &device).unwrap();
    let step = |state: &mut <Copies<B> as CausalLanguageModel<B>>::State,
                tokens: [i64; 2],
                valid: [bool; 2],
                hooks: &mut Hooks<'_, B>| {
        let input = DecodeInput::new(ints(tokens.map(|token| [token])))
            .with_mask(mask(valid.map(|valid| [valid])));
        let output = copies.decode_with_hooks(input, state, &all_tokens(), hooks);
        host(output.unwrap().logits)
    };

    // The value of the first row's first token is undefined.
    let mut hooks = Hooks::new();
    let value = Stack::Decoder.added(0).self_attention().value();
    hooks.edit(value, |value| {
        let factors = [[[[f32::NAN]]], [[[1.0]]]];
        value * Tensor::from_data(factors, &Default::default())
    });
    let mut state = start();
    let broken = step(&mut state, [3, 12], [true, true], &mut hooks);
    assert!(broken[0].is_nan());
    state.truncate(&[0, 1]).unwrap();

    let mut fresh = start();
    step(&mut fresh, [0, 12], [false, true], &mut Hooks::new());
    for tokens in [[17, 5], [8, 30]] {
        let actual = step(&mut state, tokens, [true, true], &mut Hooks::new());
        let expected = step(&mut fresh, tokens, [true, true], &mut Hooks::new());
        let gap = max_gap(&actual, &expected);
        assert!(gap < 1e-5, "{tokens:?}: {gap}");
    }
}

// Generations.

/// One call of a generation with two rows.
#[derive(Clone, Debug)]
enum Call {
    /// A pass.
    Pass(
        /// The columns of new tokens, `None` where a row has none.
        [Vec<Option<i64>>; 2],
        /// Positions of the caller's own, row after row, if there are any.
        Option<Vec<i64>>,
    ),
    /// New places for the rows.
    Reorder(
        /// Which row each row continues.
        [usize; 2],
    ),
    /// A return to an earlier length.
    Forget(
        /// How many of its latest tokens every row forgets, if it has as many.
        [usize; 2],
    ),
    /// Both rows start anew.
    Reset,
}

/// Draws the calls of a generation: up to eight, with at most three columns each.
fn calls() -> impl Strategy<Value = Vec<Call>> {
    let token = prop::option::weighted(0.75, 0..VOCABULARY as i64);
    let pass = (1_usize..4).prop_flat_map(move |columns| {
        let row = prop::collection::vec(token.clone(), columns);
        let positions = prop::collection::vec(0..60_i64, 2 * columns);
        let positions = prop::option::weighted(0.25, positions);
        (prop::array::uniform2(row), positions)
    });
    let call = prop_oneof![
        6 => pass.prop_map(|(rows, positions)| Call::Pass(rows, positions)),
        1 => prop::array::uniform2(0..2_usize).prop_map(Call::Reorder),
        2 => prop::array::uniform2(0..5_usize).prop_map(Call::Forget),
        1 => Just(Call::Reset),
    ];
    prop::collection::vec(call, 1..9)
}

/// Runs one call and returns the logits of a pass.
fn run_call<M: CausalLanguageModel<B>>(
    model: &M,
    state: &mut M::State,
    call: &Call,
) -> Result<Option<Tensor<B, 3>>> {
    match call {
        Call::Reset => state.reset().map(|()| None),
        Call::Reorder(rows) => state.reorder(rows).map(|()| None),
        Call::Forget(tokens) => {
            let lengths = state.lengths().iter().zip(tokens);
            let lengths = lengths.map(|(length, tokens)| length.saturating_sub(*tokens));
            state.truncate(&lengths.collect::<Vec<_>>()).map(|()| None)
        }
        Call::Pass(rows, positions) => {
            let shape = [2, rows[0].len()];
            let device = Default::default();
            let tokens = rows.concat().into_iter();
            let valid = tokens.clone().map(|token| i64::from(token.is_some()));
            let valid = TensorData::new(valid.collect::<Vec<_>>(), shape);
            let valid: Tensor<B, 2, Bool> =
                Tensor::<B, 2, Int>::from_data(valid, &device).equal_elem(1);
            let tokens = tokens.map(|token| token.unwrap_or(0)).collect::<Vec<_>>();
            let mut input =
                DecodeInput::new(Tensor::from_data(TensorData::new(tokens, shape), &device))
                    .with_mask(TokenMask::new(valid));
            input.position_ids = positions
                .clone()
                .map(|positions| Tensor::from_data(TensorData::new(positions, shape), &device));
            let output = model.decode(input, state, &all_tokens())?;
            Ok(Some(output.logits))
        }
    }
}

/// Requires the results of the original model from every call of a generation with copies.
///
/// A sliding window makes some returns impossible, and then both models refuse them.
fn assert_same_generation(variant: LlamaVariant, calls: &[Call]) {
    let model = tiny_model(variant, 66);
    let copies = with_copies(&model, &[0, 1, 2]);
    let cache = CacheConfig::new(2, 24).unwrap();
    let device = Default::default();
    let mut original = model.new_decode_state_for(cache, &device).unwrap();
    let mut state = copies.new_decode_state_for(cache, &device).unwrap();
    for (index, call) in calls.iter().enumerate() {
        let context = format!("{variant:?}, call {index}, {call:?}");
        let expected = run_call(&model, &mut original, call);
        let actual = run_call(&copies, &mut state, call);
        match (actual, expected) {
            (Ok(Some(actual)), Ok(Some(expected))) => {
                let Call::Pass(rows, _) = call else {
                    unreachable!("only a pass has logits");
                };
                let valid: Vec<bool> = rows.concat().iter().map(Option::is_some).collect();
                assert_same_logits(&context, [actual, expected], &valid, 2e-5);
            }
            (Ok(None), Ok(None)) => {}
            // The states of the copies word a refused return in their own way.
            (Err(_), Err(_)) if matches!(call, Call::Forget(_)) => {}
            (Err(actual), Err(expected)) => {
                assert_eq!(actual.to_string(), expected.to_string(), "{context}");
            }
            (actual, expected) => panic!("{context}: {actual:?} instead of {expected:?}"),
        }
        assert_eq!(state.lengths(), original.lengths(), "{context}");
    }
}

/// The rows of a copy's state move, go back, and start anew like those of the model's cache.
#[test]
fn rows_of_a_copy_follow_those_of_the_cache() {
    let pass = |first: &[Option<i64>], second: &[Option<i64>]| {
        Call::Pass([first.to_vec(), second.to_vec()], None)
    };
    let calls = [
        pass(&[Some(3), Some(17), Some(8)], &[None, Some(12), None]),
        Call::Reorder([1, 0]),
        pass(&[Some(5)], &[Some(30)]),
        Call::Reorder([1, 1]),
        pass(&[Some(9)], &[None]),
        Call::Forget([1, 1]),
        pass(&[Some(25), None], &[Some(21), Some(14)]),
        Call::Reset,
        pass(&[Some(7), Some(4)], &[Some(11), None]),
    ];
    for variant in LlamaVariant::ALL {
        assert_same_generation(variant, &calls);
    }
}

proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(96))]

    /// A generation with copies is the original one, whatever its calls are and whichever fail.
    ///
    /// Passes have padding anywhere, leave out rows, and may bring positions of their own.
    /// Rows change places, go back by different numbers of tokens, and start anew.
    #[test]
    fn generations_with_copies_are_the_original_ones(
        variant in prop::sample::select(LlamaVariant::ALL.to_vec()),
        calls in calls(),
    ) {
        assert_same_generation(variant, &calls);
    }

    /// Any actions on any text act as in one complete pass, however the text is split.
    #[test]
    fn random_actions_on_copies_conform(
        variant in prop::sample::select(LlamaVariant::ALL.to_vec()),
        case in random_cases(VOCABULARY),
        actions in random_actions(),
    ) {
        let copies = with_copies(&tiny_model(variant, 67), &[0, 2]);
        assert_random_actions_conform(&copies, &case, &actions);
    }

    /// Edits may combine rows, heads, and channels, and a failed pass leaves nothing behind.
    #[test]
    fn mixing_edits_and_failures_conform(
        variant in prop::sample::select(LlamaVariant::ALL.to_vec()),
        case in random_cases(VOCABULARY),
        point in any::<Index>(),
        axis in any::<Index>(),
    ) {
        let copies = with_copies(&tiny_model(variant, 68), &[0, 1, 2]);
        assert_mixing_edits_conform(&copies, &case, point, axis);
        assert_abandoned_passes_leave_the_cache(&copies, &case, point);
    }
}

/// Captures of padding have their usual shape in copies and in the blocks between them.
///
/// `random_actions_on_copies_conform` once drew such a case: the scores of block 1, and the
/// head outputs of the same block at a column of padding that no pass computes.
#[test]
fn captures_of_padding_conform_beside_every_point() {
    for variant in LlamaVariant::ALL {
        let copies = with_copies(&tiny_model(variant, 67), &[0, 2]);
        assert_padding_captures_conform(&copies);
    }
}

/// Hooks do not notice the state of a copy: every point, edit, and failure, in every variant.
#[test]
fn cached_passes_of_copies_conform() {
    for variant in LlamaVariant::ALL {
        let copies = with_copies(&tiny_model(variant, 69), &[0, 1, 2]);
        for case in [dense_case(), padded_case()] {
            assert!(assert_cached_hooks_conform(&copies, &case).is_empty());
        }
        assert_refused_calls_conform(&copies);
    }
}

/// F16 and BF16 copies keep their type in the state and give the results of a complete pass.
#[test]
fn half_precision_passes_of_copies_conform() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        &[Some(12), Some(5), Some(30), Some(9), Some(21), None],
    ];
    for variant in [
        LlamaVariant::Mistral,
        LlamaVariant::Llama,
        LlamaVariant::Olmo2,
    ] {
        let copies = with_copies(&tiny_model(variant, 70), &[0, 1, 2]);
        assert_half_precision_hooks_conform(&copies, &HookCase::new(&rows, 4).chunked(3));
    }
}

/// A copy keeps its fused kernel as long as nobody asks for its scores or pattern.
///
/// The first block stays, because the check materializes its matrix.
#[test]
fn copies_materialize_no_matrix_without_need() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        &[12, 5, 30, 9, 21, 7].map(Some),
    ];
    for variant in [LlamaVariant::Mistral, LlamaVariant::Llama] {
        let copies = with_copies(&tiny_model(variant, 71), &[1, 2]);
        assert_unrequested_matrices_stay_fused(&copies, &HookCase::new(&rows, 3));
    }
}

/// Positions of the caller, links to padding, and complete generations with hooks.
#[test]
fn special_passes_of_copies_conform() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, None, None, Some(8), Some(25)],
        &[None, None, Some(5), Some(30), Some(9)],
    ];
    for variant in [LlamaVariant::Mistral, LlamaVariant::Llama] {
        let copies = with_copies(&tiny_model(variant, 34), &[0, 2]);
        assert_explicit_positions_conform(&copies);
        assert_padding_links_conform(&copies);
        let prompt = HookCase::new(&rows, 5).chunked(2);
        assert_generation_hooks_conform(&copies, &prompt, 5, VOCABULARY);
    }
}

/// The library's other rotary attention, which computes complete passes only.
#[derive(Module, Debug)]
struct Reference<B: Backend> {
    /// The transform.
    attention: RotaryAttention<B>,
}

impl<B: Backend> TokenLayer for Reference<B> {
    /// Any backend.
    type Backend = B;

    /// Lists the points of the attention.
    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        self.attention.activation_points(layer)
    }

    /// Runs the transform in the context of the pass.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let (context, layer) = (step.context()?, step.layer());
        self.attention
            .forward(hidden, &context, layer, step.hooks())
    }
}

/// Dynamic NTK frequencies follow the length of a complete pass, and end a cached one in time.
///
/// The first four tokens rotate as without scaling. The keys of a cached pass cannot follow
/// the change that the fifth one brings, so it is refused before anything is stored.
#[test]
fn context_dependent_rotation_follows_the_pass() {
    let model = tiny_model(LlamaVariant::Llama, 72);
    let attention = &model.model.layers[1].self_attn;
    let place = Layer::decoder(1).attention();
    // With a small base five tokens already turn far enough to tell two bases apart.
    let rope = |scaling| RopeConfig::new(4, 4, 4.0, scaling).unwrap();
    let scaled = rope(DynamicNtkScaling::new(2.0, 4).unwrap().into());
    let with_rope = |rope| -> Alone {
        let mut copies = ExtendedModel::new(model.clone());
        let layer = AttentionLayer::new(attention.clone()).with_rope(rope);
        copies.replace(place, layer.unwrap()).unwrap();
        copies
    };
    let (copies, plain) = (with_rope(scaled), with_rope(rope(RopeScaling::None)));
    let mut reference = ExtendedModel::new(model.clone());
    let attention = RotaryAttention::new(attention.clone(), scaled).unwrap();
    reference.replace(place, Reference { attention }).unwrap();

    let run = |columns: usize| {
        let text = || input(ints(TOKENS).narrow(1, 0, columns), None, None);
        let copy = copies.forward(text(), &all_tokens()).unwrap();
        let reference = reference.forward(text(), &all_tokens()).unwrap();
        let unscaled = plain.forward(text(), &all_tokens()).unwrap();
        [copy.logits, reference.logits, unscaled.logits].map(host)
    };
    let [short, expected, unscaled] = run(4);
    assert!(max_gap(&short, &expected) < 1e-5);
    assert!(max_gap(&short, &unscaled) < 1e-5);
    let [long, expected, unscaled] = run(5);
    assert!(max_gap(&long, &expected) < 1e-5);
    let gap = max_gap(&long, &unscaled);
    assert!(
        gap > 1e-3,
        "the fifth token changes the frequencies by {gap:e}"
    );

    let cache = CacheConfig::new(2, 8).unwrap();
    let mut state = copies
        .new_decode_state_for(cache, &Default::default())
        .unwrap();
    let prompt = input(ints(TOKENS).narrow(1, 0, 4), None, None);
    let prompt = copies.prefill(prompt, &mut state, &all_tokens()).unwrap();
    assert!(max_gap(&host(prompt.logits), &short) < 1e-5);
    let next = DecodeInput::new(ints(TOKENS).narrow(1, 4, 1));
    let refused = error(copies.decode(next, &mut state, &all_tokens()));
    for part in ["added.0", "original context 4", "reaches 5"] {
        assert!(refused.contains(part), "{refused}");
    }
    assert_eq!(state.lengths(), [4, 4]);
}

// Attentions of an author's own.

/// Attention in the residual stream whose weights are squared scores, divided by their sum.
#[derive(Module, Debug)]
struct Squared<B: Backend> {
    /// Its projections, with four heads of width four for queries, keys, and values.
    attention: GroupedQueryAttention<B>,
    /// How many tokens a token sees.
    #[module(skip)]
    window: Option<NonZeroUsize>,
}

impl<B: Backend> SequenceLayer for Squared<B> {
    /// Any backend.
    type Backend = B;
    /// The keys and values of the earlier tokens.
    type State = KeyValueState<B>;

    /// Creates a state without keys.
    fn new_state(&self, cache: &CacheConfig, _: &B::Device) -> Result<KeyValueState<B>> {
        Ok(KeyValueState::new(cache))
    }

    /// Lists the projections and the pattern.
    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        let points = layer.self_attention();
        let projections = [
            points.query().info(),
            points.key().info(),
            points.value().info(),
        ];
        projections
            .into_iter()
            .chain([points.pattern().info()])
            .collect()
    }

    /// Adds the weighted values of the visible tokens.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        state: Option<&mut KeyValueState<B>>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let shape = hidden.dims();
        let points = step.layer().self_attention();
        let projection = self.attention.project_self(hidden.clone())?;
        let projection = projection.with_hooks(points, step.hooks())?;
        let call = KeyValueState::join(state, projection, self.window, step)?;
        let excluded = call.exclusion()?;
        let scores = call
            .projection
            .query
            .matmul(call.projection.key.swap_dims(2, 3));
        let squares = scores.powi_scalar(2).mask_fill(excluded, 0.0);
        let pattern = squares.clone() / squares.sum_dim(3).clamp_min(1e-6);
        let pattern = step.hooks().with_keys(
            || Ok(call.keys),
            |hooks| hooks.apply(points.pattern(), pattern),
        )?;
        let mixed = pattern.matmul(call.projection.value);
        let mixed = mixed.swap_dims(1, 2).reshape(shape);
        Ok(hidden + operations::linear(mixed, &self.attention.o_proj)?)
    }
}

/// An attention with a kernel of its own sees the right tokens in every kind of pass.
#[test]
fn own_kernels_conform() {
    let config = GroupedQueryAttentionConfig::new(WIDTH, 4, 4, 4);
    let attention: GroupedQueryAttention<B> = config.init(&Default::default()).unwrap();
    for window in [None, NonZeroUsize::new(2), NonZeroUsize::new(100)] {
        let mut model = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 73));
        let layer = Squared {
            attention: attention.clone(),
            window,
        };
        let place = Layer::decoder(1).residual_post();
        let pattern = model
            .insert(place, layer)
            .unwrap()
            .self_attention()
            .pattern();
        for case in [dense_case(), padded_case()] {
            assert!(assert_cached_hooks_conform(&model, &case).is_empty());
        }

        // Column 0 of the first row is padding; the others count one to four tokens.
        let valid = [[false, true, true, true, true], [true; 5]];
        let mut hooks = Hooks::new();
        let pattern = hooks.capture(pattern);
        let text = input(ints(TOKENS), Some(mask(valid)), None);
        model
            .forward_with_hooks(text, &all_tokens(), &mut hooks)
            .unwrap();
        let weights = host(hooks.get(&pattern).unwrap());
        let seen = window.map_or(usize::MAX, NonZeroUsize::get);
        // Two rows with four heads of five queries, each with five keys.
        for (index, weights) in weights.chunks(5).enumerate() {
            let (row, query) = (index / 20, index % 5);
            let first = usize::from(row == 0).max((query + 1).saturating_sub(seen));
            let context = format!("window {window:?}, row {row}, query {query}: {weights:?}");
            for (key, &weight) in weights.iter().enumerate() {
                assert_eq!(weight > 0.0, (first..=query).contains(&key), "{context}");
            }
            let total = if first <= query { 1.0 } else { 0.0 };
            assert!(
                (weights.iter().sum::<f32>() - total).abs() < 1e-6,
                "{context}"
            );
        }
    }
}

/// A kernel of its own that may see every token gets no link excluded.
#[test]
fn an_own_kernel_may_see_everything() {
    let config = GroupedQueryAttentionConfig::new(WIDTH, 4, 4, 4);
    let layer = Squared {
        attention: config.init(&Default::default()).unwrap(),
        window: None,
    };
    let pattern = staged_pattern(layer, |context, _| {
        context.with_attention(AttentionPolicy::bidirectional())
    });
    assert!(pattern.iter().all(|&weight| weight > 0.0), "{pattern:?}");
}

// Rules.

/// What a careless layer does in some passes.
#[derive(Clone, Copy, Debug)]
enum Fault {
    /// Leaves out the state of a cached pass.
    Forgets,
    /// Makes up a state for a complete pass.
    Invents,
    /// Hands on no cached pass.
    Skips,
    /// Sees more tokens than before.
    Widens,
    /// Computes every query twice.
    Repeats,
    /// Computes every key and its value twice.
    Doubles,
    /// Computes narrower values than keys.
    Narrows,
    /// Changes the width of its key heads.
    Resizes,
    /// Doubles the number of its key heads.
    Splits,
    /// Computes values of another type.
    Casts,
}

/// An attention with a [`Fault`].
#[derive(Module, Debug)]
struct Careless<B: Backend> {
    /// Its projections.
    attention: GroupedQueryAttention<B>,
    /// The fault.
    #[module(skip)]
    fault: Fault,
    /// The number of tokens of the passes that show it.
    #[module(skip)]
    tokens: usize,
}

impl<B: Backend> SequenceLayer for Careless<B> {
    /// Any backend.
    type Backend = B;
    /// The keys and values of the earlier tokens.
    type State = KeyValueState<B>;

    /// Creates a state without keys.
    fn new_state(&self, cache: &CacheConfig, _: &B::Device) -> Result<KeyValueState<B>> {
        Ok(KeyValueState::new(cache))
    }

    /// Joins the pass wrongly and returns its input.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        state: Option<&mut KeyValueState<B>>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let mut projection = self.attention.project_self(hidden.clone())?;
        let mut window = 2;
        let mut state = state;
        let [batch, tokens, _] = hidden.dims();
        let mut invented = KeyValueState::new(&CacheConfig::new(batch, 8)?);
        match self.fault {
            _ if tokens != self.tokens => {}
            Fault::Forgets => state = None,
            Fault::Invents if state.is_none() => state = Some(&mut invented),
            Fault::Skips if state.is_some() => return Ok(hidden),
            Fault::Invents | Fault::Skips => {}
            Fault::Widens => window = 100,
            Fault::Repeats => projection.query = Tensor::cat(vec![projection.query; 2], 2),
            Fault::Doubles => {
                projection.key = Tensor::cat(vec![projection.key; 2], 2);
                projection.value = Tensor::cat(vec![projection.value; 2], 2);
            }
            Fault::Narrows => projection.value = projection.value.narrow(3, 0, 2),
            Fault::Resizes => {
                projection.key = projection.key.narrow(3, 0, 2);
                projection.value = projection.value.narrow(3, 0, 2);
            }
            Fault::Splits => {
                projection.key = Tensor::cat(vec![projection.key; 2], 1);
                projection.value = Tensor::cat(vec![projection.value; 2], 1);
            }
            Fault::Casts => projection.value = projection.value.cast(DType::F16),
        }
        let _call = KeyValueState::join(state, projection, NonZeroUsize::new(window), step)?;
        Ok(hidden)
    }
}

/// A state that is missing, foreign, or out of date is an error, and so is a changed attention.
#[test]
fn careless_attentions_are_reported() {
    let config = GroupedQueryAttentionConfig::new(WIDTH, 4, 2, 4);
    let attention: GroupedQueryAttention<B> = config.init(&Default::default()).unwrap();
    // The fault and the number of tokens of the passes that have it. Then the first call
    // that fails: a complete pass or a prompt, both of five tokens, a step of one, or one
    // of two. Last a part of the message. The step of one token drops the keys that a
    // wider window needs.
    let cases = [
        (Fault::Invents, 5, 0, "a complete pass holds every token"),
        (Fault::Forgets, 5, 1, "hand on the layer's state"),
        (Fault::Skips, 5, 2, "the state has to join every pass"),
        (Fault::Widens, 2, 3, "a window cannot grow"),
        (Fault::Repeats, 5, 0, "one query, key, and value"),
        (Fault::Repeats, 1, 2, "one query, key, and value"),
        (Fault::Doubles, 5, 0, "one query, key, and value"),
        (Fault::Doubles, 1, 2, "one query, key, and value"),
        (Fault::Narrows, 5, 0, "one query, key, and value"),
        (Fault::Narrows, 1, 2, "one query, key, and value"),
        (Fault::Resizes, 1, 2, "2 key heads of width 4"),
        (Fault::Splits, 1, 2, "2 key heads of width 4"),
        (Fault::Casts, 1, 2, "as in the passes before"),
    ];
    for (fault, tokens, failing, expected) in cases {
        let mut model = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 74));
        let layer = Careless {
            attention: attention.clone(),
            fault,
            tokens,
        };
        model
            .insert(Layer::decoder(0).residual_post(), layer)
            .unwrap();
        let cache = CacheConfig::new(2, 8).unwrap();
        let mut state = model
            .new_decode_state_for(cache, &Default::default())
            .unwrap();
        let options = all_tokens();
        let prompt = || input(ints(TOKENS), None, None);
        let outcomes = [
            model.forward(prompt(), &options).map(drop),
            model.prefill(prompt(), &mut state, &options).map(drop),
            model
                .decode(DecodeInput::new(ints([[1], [2]])), &mut state, &options)
                .map(drop),
            model
                .decode(
                    DecodeInput::new(ints([[4, 6], [5, 7]])),
                    &mut state,
                    &options,
                )
                .map(drop),
        ];
        for (call, outcome) in outcomes.into_iter().enumerate() {
            if call == failing {
                let message = error(outcome);
                assert!(message.contains(expected), "{fault:?}: {message}");
            } else if call < failing {
                outcome.unwrap_or_else(|error| panic!("{fault:?}, call {call}: {error}"));
            }
        }
    }
}

/// Settings that fit no attention are refused.
#[test]
fn impossible_settings_are_refused() {
    let config = GroupedQueryAttentionConfig::new(WIDTH, 4, 2, 4);
    let layer = || AttentionLayer::<B>::new(config.init(&Default::default()).unwrap());
    let wide = RopeConfig::new(8, 8, 10_000.0, RopeScaling::None).unwrap();
    let message = error(layer().with_rope(wide));
    assert!(message.contains("heads of width 8"), "{message}");
    let message = error(layer().with_window(0));
    assert!(message.contains("at least one token"), "{message}");
}

/// A state inside the state of another layer checks that it hears about all of its rows.
#[test]
fn a_state_needs_one_entry_per_row() {
    let mut state = KeyValueState::<B>::new(&CacheConfig::new(2, 8).unwrap());
    for lengths in [vec![0], vec![0; 3]] {
        let message = error(state.truncate(&lengths));
        assert!(message.contains("lengths for 2 rows"), "{message}");
    }
    for rows in [vec![0], vec![0, 2], vec![1, 0, 1]] {
        let message = error(state.reorder(&rows));
        assert!(message.contains("cannot reorder 2 rows"), "{message}");
    }
    state.truncate(&[0, 0]).unwrap();
    state.reorder(&[1, 1]).unwrap();
}

/// The type of the keys stays for a generation, and a reset ends it.
#[test]
fn a_reset_state_takes_keys_of_another_type() {
    let model = tiny_model(LlamaVariant::Llama, 77);
    let layer = copied(&model, 1).attention;
    let mut copies: Alone = ExtendedModel::new(model);
    copies
        .replace(Layer::decoder(1).attention(), layer)
        .unwrap();
    let cache = CacheConfig::new(2, 8).unwrap();
    let mut state = copies
        .new_decode_state_for(cache, &Default::default())
        .unwrap();
    let prompt = || input(ints(TOKENS), None, None);
    copies.prefill(prompt(), &mut state, &all_tokens()).unwrap();
    for layer in copies.layers_mut() {
        *layer = layer.clone().map(&mut Cast(DType::F16));
    }
    let step = DecodeInput::new(ints([[1], [2]]));
    let message = error(copies.decode(step, &mut state, &all_tokens()));
    assert!(message.contains("as in the passes before"), "{message}");
    state.reset().unwrap();
    copies.prefill(prompt(), &mut state, &all_tokens()).unwrap();
}

/// A row goes back as far as its next token still finds its window, and all rows or none do.
#[test]
fn a_window_limits_the_way_back() {
    let model = tiny_model(LlamaVariant::Llama, 75);
    let layer = copied(&model, 1).attention.with_window(3).unwrap();
    let mut copies = ExtendedModel::new(model);
    copies
        .replace(Layer::decoder(1).attention(), layer)
        .unwrap();
    let cache = CacheConfig::new(2, 8).unwrap();
    let mut state = copies
        .new_decode_state_for(cache, &Default::default())
        .unwrap();
    let append = |state: &mut <Alone as CausalLanguageModel<B>>::State, tokens: [i64; 2]| {
        let step = DecodeInput::new(ints(tokens.map(|token| [token])));
        let output = copies.decode(step, state, &all_tokens()).unwrap();
        host(output.logits)
    };
    let first = append(&mut state, [3, 12]);
    for tokens in [[17, 5], [8, 30], [25, 9], [11, 21]] {
        append(&mut state, tokens);
    }
    let sixth = append(&mut state, [4, 7]);

    // The state holds the window of the sixth token: the tokens 3, 4, and 5, counted from
    // zero. A token after five would see the same ones, one after three also token 1.
    let message = error(state.truncate(&[5, 3]));
    for part in ["added.0", "row 1", "3 of its 6 tokens", "from token 3 on"] {
        assert!(message.contains(part), "{message}");
    }
    assert_eq!(state.lengths(), [6, 6]);
    state.truncate(&[5, 5]).unwrap();
    assert!(max_gap(&append(&mut state, [4, 7]), &sixth) < 1e-5);
    // Starting anew needs no key.
    state.truncate(&[0, 6]).unwrap();
    let restarted = append(&mut state, [3, 1]);
    assert!(max_gap(&restarted[..VOCABULARY], &first[..VOCABULARY]) < 1e-5);
}

#[cfg(feature = "autodiff")]
mod training {
    //! Copies learn like any other layer, and gradients pass through their states.

    use burn::{
        backend::Autodiff,
        module::{AutodiffModule, Module},
        optim::GradientsParams,
    };

    use super::*;
    use crate::models::shared::hook_conformance::assert_cached_gradients_conform;

    /// The differentiable backend.
    type Ad = Autodiff<B>;

    /// Gradients flow from a generated token through the state to activations of earlier passes.
    #[test]
    fn gradients_through_the_state_conform() {
        let rows: [&[Option<i64>]; 2] = [
            &[None, None, Some(8), Some(25), Some(11), Some(4), Some(29)],
            &[12, 5, 30, 9, 21, 14, 7].map(Some),
        ];
        for variant in [LlamaVariant::Mistral, LlamaVariant::Llama] {
            let model = LlamaForCausalLm::<Ad>::from_inner(tiny_model(variant, 37));
            let copies = with_copies(&model, &[0, 2]);
            assert_cached_gradients_conform(&copies, &HookCase::new(&rows, 5).chunked(2));
        }
    }

    /// Every matrix of a new attention gets a finite gradient on a padded text.
    #[test]
    fn a_new_attention_trains_on_a_padded_text() {
        let device = Default::default();
        let model = LlamaForCausalLm::<Ad>::from_inner(tiny_model(LlamaVariant::Mistral, 76));
        let rope = model.architecture().rope;
        let config = GroupedQueryAttentionConfig::new(WIDTH, 4, 2, 4);
        let layer = AttentionLayer::new(config.init(&device).unwrap());
        let layer = layer.with_rope(rope).unwrap().with_window(3).unwrap();
        let mut model = ExtendedModel::new(model.no_grad());
        model.replace(Layer::decoder(1).attention(), layer).unwrap();

        let valid = [[false, false, true, true, true], [true; 5]];
        let mask = Tensor::<Ad, 2, Bool>::from_data(TensorData::from(valid), &device);
        let tokens = Tensor::<Ad, 2, Int>::from_data(TensorData::from(TOKENS), &device);
        let text = CausalLmInput::new(tokens).with_mask(TokenMask::new(mask.clone()));
        let logits = model.forward(text, &all_tokens()).unwrap().logits;
        let padding = mask.bool_not().unsqueeze_dim::<3>(2).expand(logits.dims());
        let loss = logits.mask_fill(padding, 0.0).powi_scalar(2).sum();
        let gradients = GradientsParams::from_grads(loss.backward(), &model);

        let attention = &model.layers()[0].attention;
        let matrices = [
            &attention.q_proj,
            &attention.k_proj,
            &attention.v_proj,
            &attention.o_proj,
        ];
        assert_eq!(gradients.len(), matrices.len(), "only the layer trains");
        for (index, matrix) in matrices.into_iter().enumerate() {
            let gradient = gradients.get::<B, 2>(matrix.weight.id).unwrap();
            let largest = host(gradient.abs().max());
            assert!(
                largest[0].is_finite() && largest[0] > 0.0,
                "matrix {index}: {largest:?}"
            );
        }
    }
}
