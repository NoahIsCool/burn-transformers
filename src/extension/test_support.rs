//! Layers and tiny models shared by the tests of extended models.

use burn::{
    module::{Module, ModuleDisplay, Param},
    tensor::{Bool, Int, Tensor, TensorData, backend::Backend},
};

use super::{ExtendedModel, LayerState, LayerStep, SequenceLayer};
use crate::{
    CausalLmInput, DecodeInput, ForwardOptions, LogitsSelection, Result, TokenMask,
    architecture::{
        CausalLanguageModel, HookedCausalLanguageModel, StagedModel, tensor_bool_values,
    },
    cache::CacheConfig,
    intervention::{Axis, Hooks, Layer, Point, PointInfo, Stack},
    models::{
        llama::{
            LlamaForCausalLm, LlamaVariant,
            model::test_support::{B, host, input, max_gap, tiny_model},
        },
        shared::hook_conformance::HookCase,
    },
    operations::insert_axis,
};

/// Width of the tiny models' residual stream.
pub(super) const WIDTH: usize = 16;

// Layers under test.

/// A small set of layers whose computations differ in what they use of a step.
#[derive(Module, Debug)]
pub(super) enum Probe<B: Backend> {
    /// `h + W(R h)` through three latent channels, which are a point of the layer.
    LowRank(
        /// The two matrices.
        LowRank<B>,
    ),
    /// Runs the wrapped computation on a scaled input and adds a bias to its result.
    Around(
        /// The scale and the bias.
        Around<B>,
    ),
    /// Adds an exponential average of the row's earlier states.
    Trace(
        /// The weight of the average.
        Trace<B>,
    ),
}

/// Parameters of a low-rank edit.
#[derive(Module, Debug)]
pub(super) struct LowRank<B: Backend> {
    /// Residual to latent, `[16, 3]`.
    pub(super) read: Param<Tensor<B, 2>>,
    /// Latent to residual, `[3, 16]`.
    pub(super) write: Param<Tensor<B, 2>>,
}

/// Parameters of a wrapper.
#[derive(Module, Debug)]
pub(super) struct Around<B: Backend> {
    /// Factor of the input, `[16]`.
    pub(super) scale: Param<Tensor<B, 1>>,
    /// Addend of the output, `[16]`.
    pub(super) bias: Param<Tensor<B, 1>>,
}

/// Parameters of a recurrent layer.
#[derive(Module, Debug)]
pub(super) struct Trace<B: Backend> {
    /// Weight of the average, `[16]`.
    pub(super) gain: Param<Tensor<B, 1>>,
}

/// The average after each row's latest token.
#[derive(Clone, Debug)]
pub(super) struct Average<B: Backend>(
    /// Averages, `[batch, 1, 16]`.
    pub(super) Tensor<B, 3>,
);

/// Uploads values in `(-0.5, 0.5)` that depend only on `seed` and the position.
pub(super) fn values<B: Backend, const D: usize>(
    seed: u64,
    shape: [usize; D],
) -> Param<Tensor<B, D>> {
    let count = shape.iter().product::<usize>() as u64;
    let values = (0..count)
        .map(|index| ((seed * 37 + index * 61) % 97) as f32 / 97.0 - 0.5)
        .collect::<Vec<_>>();
    Param::from_data(TensorData::new(values, shape), &Default::default())
}

/// Builds the low-rank edit of `seed`.
pub(super) fn low_rank<B: Backend>(seed: u64) -> Probe<B> {
    Probe::LowRank(LowRank {
        read: values(seed, [WIDTH, 3]),
        write: values(seed + 1, [3, WIDTH]),
    })
}

/// Builds the wrapper of `seed`.
pub(super) fn around<B: Backend>(seed: u64) -> Probe<B> {
    Probe::Around(Around {
        scale: values(seed, [WIDTH]),
        bias: values(seed + 1, [WIDTH]),
    })
}

/// Builds the recurrent layer of `seed`.
pub(super) fn trace<B: Backend>(seed: u64) -> Probe<B> {
    Probe::Trace(Trace {
        gain: values(seed, [WIDTH]),
    })
}

/// Addresses the latents of a low-rank edit.
pub(super) fn latents(layer: Layer) -> Point<3> {
    layer.point("latents", [Axis::Batch, Axis::Token, Axis::Channel])
}

impl<B: Backend> LayerState for Average<B> {
    /// Returns to the average of no token.
    fn reset(&mut self) -> Result<()> {
        self.0 = self.0.zeros_like();
        Ok(())
    }

    /// Gathers rows.
    fn reorder(&mut self, rows: &[usize]) -> Result<()> {
        let rows = rows.iter().map(|&row| row as i64).collect::<Vec<_>>();
        let count = rows.len();
        let rows = Tensor::from_data(TensorData::new(rows, [count]), &self.0.device());
        self.0 = self.0.clone().select(0, rows);
        Ok(())
    }
}

impl<B: Backend> SequenceLayer for Probe<B> {
    /// Any backend.
    type Backend = B;
    /// Only the recurrent layer remembers anything.
    type State = Option<Average<B>>;

    /// Starts every row at a zero average.
    fn new_state(&self, cache: &CacheConfig, device: &B::Device) -> Result<Self::State> {
        Ok(match self {
            Self::Trace(layer) => {
                let shape = [cache.sequence_count(), 1, WIDTH];
                let dtype = layer.gain.val().dtype();
                Some(Average(Tensor::zeros(shape, (device, dtype))))
            }
            _ => None,
        })
    }

    /// Lists the latents of a low-rank edit.
    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        match self {
            Self::LowRank(_) => vec![latents(layer).info()],
            _ => Vec::new(),
        }
    }

    /// Runs the variant's computation.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        state: Option<&mut Self::State>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        match self {
            Self::LowRank(edit) => {
                let latent = hidden.clone().matmul(edit.read.val().unsqueeze());
                let latent = step.apply(latents(step.layer()), latent)?;
                Ok(hidden + latent.matmul(edit.write.val().unsqueeze()))
            }
            Self::Around(wrapper) => {
                let output = step.original(hidden * wrapper.scale.val().unsqueeze())?;
                Ok(output + wrapper.bias.val().unsqueeze())
            }
            Self::Trace(layer) => {
                let state = state.map(|state| state.as_mut().expect("the layer's own state"));
                let average = trace_average(hidden.clone(), state, step);
                Ok(hidden + average * layer.gain.val().unsqueeze())
            }
        }
    }
}

/// Returns `a_t = 0.7 a_{t-1} + 0.3 h_t` over the valid tokens of every row, updating the state.
fn trace_average<B: Backend>(
    hidden: Tensor<B, 3>,
    state: Option<&mut Average<B>>,
    step: &LayerStep<'_, '_, B>,
) -> Tensor<B, 3> {
    let [batch, tokens, width] = hidden.dims();
    let mut average = match &state {
        Some(state) => state.0.clone(),
        None => hidden.clone().narrow(1, 0, 1).zeros_like(),
    };
    let mut averages = Vec::with_capacity(tokens);
    for token in 0..tokens {
        let next = average.clone() * 0.7 + hidden.clone().narrow(1, token, 1) * 0.3;
        average = match step.valid() {
            Some(valid) => {
                let real: Tensor<B, 3, Bool> = insert_axis(valid.clone(), 2);
                let real = real.narrow(1, token, 1).expand([batch, 1, width]);
                average.mask_where(real, next)
            }
            None => next,
        };
        averages.push(average.clone());
    }
    if let Some(state) = state {
        state.0 = average;
    }
    Tensor::cat(averages, 1)
}

/// Numbers of tokens, one per row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Count(
    /// The numbers.
    pub(super) Vec<usize>,
);

impl LayerState for Count {
    /// Starts every row anew.
    fn reset(&mut self) -> Result<()> {
        self.0.fill(0);
        Ok(())
    }

    /// Moves the numbers.
    fn reorder(&mut self, rows: &[usize]) -> Result<()> {
        self.0 = rows.iter().map(|&row| self.0[row]).collect();
        Ok(())
    }

    /// Goes back, and panics for lengths that the library should have refused.
    fn truncate(&mut self, lengths: &[usize]) -> Result<()> {
        assert_eq!(lengths.len(), self.0.len(), "one length per row");
        for (count, &length) in self.0.iter_mut().zip(lengths) {
            assert!(length <= *count, "no row has {length} tokens");
            *count = length;
        }
        Ok(())
    }
}

/// Returns its input and counts the tokens of every row in cached passes.
#[derive(Module, Debug)]
pub(super) struct Counting<B: Backend> {
    /// Keeps the backend; the layer has no parameters.
    backend: core::marker::PhantomData<B>,
}

impl<B: Backend> Counting<B> {
    /// The only value.
    pub(super) const NEW: Self = Self {
        backend: core::marker::PhantomData,
    };
}

impl<B: Backend> SequenceLayer for Counting<B> {
    /// Any backend.
    type Backend = B;
    /// The numbers so far.
    type State = Count;

    /// Starts at zero.
    fn new_state(&self, cache: &CacheConfig, _device: &B::Device) -> Result<Count> {
        Ok(Count(vec![0; cache.sequence_count()]))
    }

    /// Adds the tokens of the pass.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        state: Option<&mut Count>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let [rows, slots, _] = hidden.dims();
        let valid = match step.valid() {
            Some(valid) => tensor_bool_values(valid.clone(), "tokens to count")?,
            None => vec![true; rows * slots],
        };
        if let Some(Count(counts)) = state {
            for (count, row) in counts.iter_mut().zip(valid.chunks(slots)) {
                *count += row.iter().filter(|&&token| token).count();
            }
        }
        Ok(hidden)
    }
}

// Texts and helpers.

/// A tiny Llama model with layers of the test's own.
pub(super) type Extended = ExtendedModel<B, LlamaForCausalLm<B>, Probe<B>>;

/// Extends the seeded tiny model of `variant` without adding a layer.
pub(super) fn extend(variant: LlamaVariant, seed: u64) -> Extended {
    ExtendedModel::new(tiny_model(variant, seed))
}

/// Adds one layer of every kind at every kind of place.
pub(super) fn add_everywhere<M>(model: &mut ExtendedModel<B, M, Probe<B>>) -> Vec<Layer>
where
    M: HookedCausalLanguageModel<B> + ModuleDisplay,
{
    let (first, second) = (Layer::decoder(0), Layer::decoder(1));
    let edit = model.insert(first.residual_post(), low_rank(1)).unwrap();
    let state = model.insert(second.attention_input(), trace(2)).unwrap();
    let mlp = model.wrap(second.mlp(), around(3)).unwrap();
    let attention = model.wrap(first.attention(), around(4)).unwrap();
    let block = model.wrap(Layer::decoder(2).block(), around(5)).unwrap();
    let last = model.insert(Stack::Decoder.final_norm(), trace(6)).unwrap();
    vec![edit, state, mlp, attention, block, last]
}

/// Two unpadded rows, read in one prompt pass of four tokens and three steps.
pub(super) fn dense_case() -> HookCase {
    HookCase::new(
        &[
            &[3, 17, 8, 25, 11, 4, 29].map(Some),
            &[12, 5, 30, 9, 21, 14, 7].map(Some),
        ],
        4,
    )
}

/// Left padding, chunks without any token of a row, and a row that ends early.
pub(super) fn padded_case() -> HookCase {
    let rows: [&[Option<i64>]; 2] = [
        &[
            None,
            None,
            None,
            Some(12),
            Some(5),
            Some(30),
            Some(9),
            Some(21),
        ],
        &[
            None,
            Some(17),
            Some(8),
            Some(25),
            Some(11),
            Some(4),
            None,
            None,
        ],
    ];
    HookCase::new(&rows, 5).chunked(2)
}

/// Reads the logits of a stateless pass.
pub(super) fn logits<M: CausalLanguageModel<B>>(model: &M, tokens: Tensor<B, 2, Int>) -> Vec<f32> {
    let options = ForwardOptions::default();
    host(
        model
            .forward(input(tokens, None, None), &options)
            .unwrap()
            .logits,
    )
}

/// Reads the logits of a hooked stateless pass.
pub(super) fn hooked_logits<M>(
    model: &M,
    tokens: Tensor<B, 2, Int>,
    hooks: &mut Hooks<'_, B>,
) -> Vec<f32>
where
    M: HookedCausalLanguageModel<B>,
{
    let input = input(tokens, None, None);
    let output = model.forward_with_hooks(input, &ForwardOptions::default(), hooks);
    host(output.unwrap().logits)
}

/// Options that return the logits of every token.
pub(super) fn all_tokens() -> ForwardOptions {
    ForwardOptions {
        logits: LogitsSelection::All,
        ..ForwardOptions::default()
    }
}

/// Requires that each row of a padded batch computes what its tokens compute alone.
///
/// This holds in complete, staged, and cached passes. `act` registers the actions of every
/// pass, at points of the blocks. Alone, no slot is padding, so whatever stands at padding
/// would show here if it reached a token, an undefined value included.
pub(super) fn assert_padding_reaches_no_token<M>(
    context: &str,
    model: &M,
    act: impl Fn(&mut Hooks<'_, B>),
) where
    M: HookedCausalLanguageModel<B> + StagedModel<B>,
{
    let hooks = || {
        let mut hooks = Hooks::new();
        act(&mut hooks);
        hooks
    };
    // The results of a text, `[row, column, channel]`, from every kind of pass.
    let compute = |text: CausalLmInput<B>| -> Result<[Tensor<B, 3>; 3]> {
        let options = all_tokens();
        let complete = model.forward_with_hooks(text.clone(), &options, &mut hooks())?;
        let state = model.embed(text.clone())?;
        let state = model.run_layers_with_hooks(state, 0..model.num_layers(), &mut hooks())?;
        let staged = model.normalize(state)?;
        // The cached passes read one column each, so a row may have none of their tokens.
        let [rows, columns] = text.token_ids.dims();
        let cache = CacheConfig::new(rows, columns)?;
        let mut state = model.new_decode_state_for(cache, &Default::default())?;
        let mut cached = Vec::new();
        for column in 0..columns {
            let mut step = DecodeInput::new(text.token_ids.clone().narrow(1, column, 1));
            step.token_mask = text.token_mask.as_ref().map(|mask| {
                let mask = mask.as_tensor().clone();
                TokenMask::new(mask.narrow(1, column, 1))
            });
            let output = model.decode_with_hooks(step, &mut state, &options, &mut hooks())?;
            cached.push(output.logits);
        }
        Ok([complete.logits, staged.hidden, Tensor::cat(cached, 1)])
    };
    let padded = compute(padded_text()).expect(context);
    // The tokens of each row, and the first column of the batch that holds them.
    let rows = [(0, 2, vec![8, 25]), (1, 0, vec![12, 5, 30])];
    for (row, first, tokens) in rows {
        let count = tokens.len();
        let tokens = TensorData::new(tokens, [1, count]);
        let alone = Tensor::<B, 2, Int>::from_data(tokens, &Default::default());
        let alone = compute(CausalLmInput::new(alone)).expect(context);
        let kinds = ["complete", "staged", "cached"];
        for ((kind, padded), alone) in kinds.iter().zip(&padded).zip(alone) {
            let tokens = padded.clone().narrow(0, row, 1).narrow(1, first, count);
            let gap = max_gap(&host(tokens), &host(alone));
            assert!(gap < 2e-5, "{context}, {kind}: row {row} differs by {gap}");
        }
    }
}

/// Two rows of four columns: two tokens behind padding, and three in front of it.
pub(super) fn padded_text<B: Backend>() -> CausalLmInput<B> {
    let device = Default::default();
    let valid = [[false, false, true, true], [true, true, true, false]];
    CausalLmInput {
        token_mask: Some(TokenMask::new(Tensor::from_data(valid, &device))),
        ..CausalLmInput::new(Tensor::from_data([[0, 0, 8, 25], [12, 5, 30, 0]], &device))
    }
}

/// Returns the error of `result`, which must have failed.
pub(super) fn error<T>(result: Result<T>) -> String {
    match result {
        Ok(_) => panic!("expected an error"),
        Err(error) => error.to_string(),
    }
}
