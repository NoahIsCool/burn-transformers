//! Serving a model that was written outside this crate.
//!
//! [`OwnModel`] is a small decoder of Burn modules that uses the public
//! interface only. Its decode state is `cache::TensorDecodeState` itself, as
//! `EXPERIMENTS.md` ("Cached decoding for your own modules") suggests. That is
//! all the engine needs: each answer must equal the one that `generate_causal`
//! gives to its request alone. The operations that move and save rows
//! (`SERVING.md`) must work on it, too.
//!
//! [`OwnModel::read`] shows what a model has to do in a call of the engine: read
//! rows of different lengths, some of them without any token, and continue each
//! row where the state says that it ended.

#![cfg(feature = "flex")]

#[path = "support/deterministic_parameters.rs"]
mod deterministic_parameters;
#[path = "support/serving.rs"]
mod serving;

use std::path::Path;

use burn::{
    module::Module,
    nn::{Embedding, EmbeddingConfig, Linear, LinearConfig},
    tensor::{Int, Tensor, TensorData, activation::softmax, backend::Backend},
};
use deterministic_parameters::deterministic_parameters;
use serving::{CONTEXT, TestBackend, VOCABULARY, alone, assert_clear_choices, row, serve};
use transformers::{
    ArchitectureConfig, CausalLanguageModel, CausalLmInput, CausalLmOutput, DecodeInput,
    DecodeState, Error, ForwardOptions, LogitsSelection, Result, TokenMask,
    cache::{CacheConfig, KvCacheStorage, NativeKvCacheSpec, RowCopy, TensorDecodeState},
    generate_causal,
};

/// Width of the hidden states.
const HIDDEN: usize = 32;

/// Attention heads of a layer.
const HEADS: usize = 4;

/// Attention layers.
const LAYERS: usize = 2;

/// The state's only group of caches, which holds all layers.
const GROUP: usize = 0;

/// Settings of an [`OwnModel`]; all its sizes are constants.
#[derive(Clone, Debug)]
struct OwnConfig;

impl ArchitectureConfig for OwnConfig {
    /// No checkpoint has this type.
    const MODEL_TYPES: &'static [&'static str] = &["own"];

    /// There is nothing to check.
    fn validate(&self) -> Result<()> {
        Ok(())
    }
}

/// One attention layer.
#[derive(Module, Debug)]
struct OwnLayer<B: Backend> {
    /// Queries.
    query: Linear<B>,
    /// Keys.
    key: Linear<B>,
    /// Values.
    value: Linear<B>,
    /// What the heads read, back in the hidden width.
    output: Linear<B>,
}

/// A decoder with learned positions and attention layers only.
#[derive(Module, Debug)]
struct OwnModel<B: Backend> {
    /// One vector per token of the vocabulary.
    tokens: Embedding<B>,
    /// One vector per position, so that a wrongly numbered token changes the scores.
    positions: Embedding<B>,
    /// The layers.
    layers: Vec<OwnLayer<B>>,
    /// Scores of the next token.
    scores: Linear<B>,
}

/// Counts the tokens in each row of a mask, which must come before the row's padding.
fn token_counts<B: Backend>(mask: &TokenMask<B>) -> Result<Vec<usize>> {
    let [_, columns] = mask.as_tensor().dims();
    let mask: Vec<bool> = mask.as_tensor().to_data().iter::<bool>().collect();
    mask.chunks(columns)
        .map(|row| {
            let count = row.iter().filter(|&&is_token| is_token).count();
            if row[count..].contains(&true) {
                return Err(Error::configuration(
                    "token_mask",
                    "this model needs the padding behind the tokens",
                ));
            }
            Ok(count)
        })
        .collect()
}

impl<B: Backend> OwnModel<B> {
    /// Creates the model.
    fn new(device: &B::Device) -> Self {
        let linear = |outputs| {
            LinearConfig::new(HIDDEN, outputs)
                .with_bias(false)
                .init(device)
        };
        Self {
            tokens: EmbeddingConfig::new(VOCABULARY, HIDDEN).init(device),
            positions: EmbeddingConfig::new(CONTEXT, HIDDEN).init(device),
            layers: (0..LAYERS)
                .map(|_| OwnLayer {
                    query: linear(HIDDEN),
                    key: linear(HIDDEN),
                    value: linear(HIDDEN),
                    output: linear(HIDDEN),
                })
                .collect(),
            scores: linear(VOCABULARY),
        }
    }

    /// Reads the new tokens of every row, `[rows, columns]`, and appends them to the state.
    ///
    /// Row `b` of the input continues row `b` of the state after its
    /// `state.lengths()[b]` tokens. A row may hold fewer tokens than others, or
    /// none; the mask then tells them from padding. If something fails, the
    /// state keeps its tokens, because only `publish_step` adds the new ones.
    fn read(
        &self,
        input: CausalLmInput<B>,
        state: &mut TensorDecodeState<B>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        let only_scores = ForwardOptions {
            logits: options.logits.clone(),
            ..ForwardOptions::default()
        };
        if *options != only_scores || input.position_ids.is_some() {
            return Err(Error::BackendCapability(
                "this model numbers its tokens itself and returns only scores".into(),
            ));
        }
        let [rows, columns] = input.token_ids.dims();
        let device = input.token_ids.device();
        let counts = match &input.token_mask {
            Some(mask) => token_counts(mask)?,
            None => vec![columns; rows],
        };
        let mut positions = Vec::with_capacity(rows * columns);
        for (&length, &count) in state.lengths().iter().zip(&counts) {
            positions.extend((0..count).map(|column| (length + column) as i32));
            // Padding has no position. Any that exists will do.
            positions.extend((count..columns).map(|_| 0));
        }

        // These two also refuse another number of rows, and more tokens than fit.
        let mut step = state.step(&counts)?;
        let plan = state.kv_read_plan_through(&step, GROUP)?;

        let positions = TensorData::new(positions, [rows, columns]);
        let positions = Tensor::<B, 2, Int>::from_data(positions, &device);
        let embedded =
            self.tokens.forward(input.token_ids) + self.positions.forward(positions.clone());
        let mut hidden = embedded * (HIDDEN as f64).sqrt();
        for (index, layer) in self.layers.iter().enumerate() {
            let [query, key, value] = [&layer.query, &layer.key, &layer.value].map(|projection| {
                projection
                    .forward(hidden.clone())
                    .reshape([rows, columns, HEADS, HIDDEN / HEADS])
                    .swap_dims(1, 2)
            });
            state.write_kv_ahead(&mut step, GROUP, index, key, value)?;
            let read = state.read_kv_through(&step, GROUP, index, &plan)?;
            let Some(stored) = read.materialize() else {
                return Err(Error::shape(
                    "token_mask",
                    "a token in at least one row",
                    "padding only",
                ));
            };
            let similarity = query.matmul(stored.keys().clone().swap_dims(2, 3));
            let similarity = similarity / ((HIDDEN / HEADS) as f64).sqrt();
            // A slot without a token can hold anything, even NaN: replace, do not add.
            let excluded = stored.exclusion_mask(&positions, HEADS, None)?;
            let pattern = softmax(similarity.mask_fill(excluded, -1.0e9), 3);
            let read = pattern.matmul(stored.masked_values());
            let read = read.swap_dims(1, 2).reshape([rows, columns, HIDDEN]);
            hidden = hidden + layer.output.forward(read);
        }
        state.publish_step(step)?;

        let hidden = match &options.logits {
            LogitsSelection::All => hidden,
            LogitsSelection::Last => {
                // The last token of each row. A row without tokens can return anything.
                let last = counts.iter().map(|&count| count.saturating_sub(1) as i32);
                let last = TensorData::new(last.collect::<Vec<_>>(), [rows, 1, 1]);
                let last = Tensor::<B, 3, Int>::from_data(last, &device);
                hidden.gather(1, last.expand([rows, 1, HIDDEN]))
            }
            LogitsSelection::Positions(columns) => {
                let chosen: Vec<i32> = columns.iter().map(|&column| column as i32).collect();
                let chosen = TensorData::new(chosen, [columns.len()]);
                hidden.select(1, Tensor::<B, 1, Int>::from_data(chosen, &device))
            }
        };
        Ok(CausalLmOutput::from_logits(self.scores.forward(hidden)))
    }
}

impl<B: Backend> CausalLanguageModel<B> for OwnModel<B> {
    /// Sizes that never change.
    type Config = OwnConfig;
    /// The shared state, without a wrapper.
    type State = TensorDecodeState<B>;

    /// Reads the tokens into a state of its own, which is enough for inference.
    fn forward(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        let [rows, columns] = input.token_ids.dims();
        let cache = CacheConfig::new(rows, columns)?;
        let mut state = self.new_decode_state_for(cache, &input.token_ids.device())?;
        self.read(input, &mut state, options)
    }

    /// Creates a state with one key and value per token, head, and layer.
    fn new_decode_state(
        &self,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<Self::State> {
        if batch_size != config.sequence_count() || config.capacity() > CONTEXT {
            return Err(Error::configuration(
                "cache",
                format!("needs {batch_size} rows of at most {CONTEXT} tokens, found {config:?}"),
            ));
        }
        let mut state = TensorDecodeState::with_config(config, device);
        let dtype = self.scores.weight.val().dtype();
        let storage = KvCacheStorage::Full;
        let caches = NativeKvCacheSpec::new(LAYERS, HEADS, HIDDEN / HEADS, storage, dtype)?;
        state.main_mut().add_native_kv(caches)?;
        Ok(state)
    }

    /// Reads a prompt or a piece of one.
    fn prefill(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.read(input, state, options)
    }

    /// Reads the next tokens in the same way.
    fn decode(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        let input = CausalLmInput {
            token_ids: input.token_ids,
            token_mask: input.token_mask,
            position_ids: input.position_ids,
        };
        self.read(input, state, options)
    }
}

/// The model with weights that are the same in every run.
fn own_model() -> OwnModel<TestBackend> {
    deterministic_parameters(OwnModel::new(&Default::default()), 5)
}

/// Requires equal scores up to the tolerance of the tiny models.
fn assert_close(left: &[f32], right: &[f32]) {
    assert_eq!(left.len(), right.len());
    for (left, right) in left.iter().zip(right) {
        assert!((left - right).abs() < 1e-4, "{left} and {right}");
    }
}

/// Returns the scores after `text`, read alone and at once.
fn scores_alone(model: &OwnModel<TestBackend>, text: &[u32]) -> Vec<f32> {
    let input = CausalLmInput::new(row(text));
    let output = model.forward(input, &ForwardOptions::default()).unwrap();
    output.logits.into_data().to_vec().unwrap()
}

/// Reads one piece of text per row in one call and returns the scores after each row.
fn read_pieces(
    model: &OwnModel<TestBackend>,
    state: &mut TensorDecodeState<TestBackend>,
    pieces: [&[u32]; 3],
) -> Vec<Vec<f32>> {
    let device = Default::default();
    let longest = pieces.iter().map(|piece| piece.len()).max().unwrap();
    let places = || {
        pieces
            .iter()
            .flat_map(|piece| (0..longest).map(|place| piece.get(place)))
    };
    let ids: Vec<i32> = places()
        .map(|token| token.map_or(0, |&token| token as i32))
        .collect();
    let mask: Vec<bool> = places().map(|token| token.is_some()).collect();
    let shape = [pieces.len(), longest];
    let input =
        CausalLmInput::new(Tensor::from_data(TensorData::new(ids, shape), &device)).with_mask(
            TokenMask::new(Tensor::from_data(TensorData::new(mask, shape), &device)),
        );
    let output = model
        .prefill(input, state, &ForwardOptions::default())
        .unwrap();
    let scores = output.logits.into_data().to_vec::<f32>().unwrap();
    scores.chunks(VOCABULARY).map(<[f32]>::to_vec).collect()
}

/// One call continues rows of different lengths by four, two, and no tokens.
///
/// A row without tokens stays as it is and can go on later.
#[test]
fn a_call_reads_rows_of_different_lengths() {
    let model = own_model();
    let cache = CacheConfig::new(3, CONTEXT).unwrap();
    let mut state = model
        .new_decode_state_for(cache, &Default::default())
        .unwrap();
    let (long, short, idle) = ([7, 40, 3, 88, 21, 9], [12, 5, 61], [33, 8, 70]);
    read_pieces(&model, &mut state, [&long[..2], &short[..1], &idle[..2]]);
    assert_eq!(state.lengths(), [2, 1, 2]);
    let scores = read_pieces(&model, &mut state, [&long[2..], &short[1..], &[]]);
    assert_eq!(state.lengths(), [6, 3, 2]);
    assert_close(&scores[0], &scores_alone(&model, &long));
    assert_close(&scores[1], &scores_alone(&model, &short));
    let scores = read_pieces(&model, &mut state, [&[], &[], &idle[2..]]);
    assert_eq!(state.lengths(), [6, 3, 3]);
    assert_close(&scores[2], &scores_alone(&model, &idle));
}

/// Every answer of the served model is the one that its request gets alone.
///
/// The engine must accept the state, and has moved, emptied, and narrowed its
/// rows by the time the answers are complete.
#[test]
fn an_own_model_serves_what_it_generates_alone() {
    let model = own_model();
    let mut answers = Vec::new();
    for (prompt, generation, served) in serve(&model) {
        let alone = generate_causal(&model, alone(&prompt, generation)).unwrap();
        assert_eq!(served, alone.sequences[0].token_ids, "{prompt:?}");
        assert_clear_choices(&model, &prompt, &served);
        answers.push(served);
    }
    // A model that always gives one answer would prove nothing.
    answers.sort();
    answers.dedup_by(|longer, shorter| longer.starts_with(shorter));
    assert!(answers.len() > 4, "{answers:?}");
}

/// Reads `text` once and returns the scores after each of `endings`, all from that one row.
///
/// The row is forked, copied into a larger state, and loaded from a file. This
/// function knows only the traits, like any code for all models.
fn scores_after<M>(model: &M, text: &[u32], endings: &[u32], file: &Path) -> Result<Vec<Vec<f32>>>
where
    M: CausalLanguageModel<TestBackend>,
{
    let device = Default::default();
    let options = ForwardOptions::default();
    let one_row = CacheConfig::new(1, CONTEXT)?;
    let mut read = model.new_decode_state_for(one_row, &device)?;
    model.prefill(CausalLmInput::new(row(text)), &mut read, &options)?;

    let rows = endings.len();
    let mut all = model.new_decode_state_for(CacheConfig::new(rows, CONTEXT)?, &device)?;
    let copies: Vec<RowCopy> = (0..rows).map(|row| RowCopy::whole(0, row)).collect();
    all.copy_rows(&read, &copies)?;
    let ids: Vec<i32> = endings.iter().map(|&token| token as i32).collect();
    let ids = Tensor::from_data(TensorData::new(ids, [rows, 1]), &device);
    let together = model.decode(DecodeInput::new(ids), &mut all, &options)?;
    let together = together.logits.into_data().to_vec::<f32>().unwrap();

    read.save(file, "own model")?;
    let mut loaded = model.new_decode_state_for(one_row, &device)?;
    loaded.load(file, "own model")?;
    let mut scores = Vec::new();
    for (&ending, together) in endings.iter().zip(together.chunks(VOCABULARY)) {
        for state in [&read, &loaded] {
            let input = DecodeInput::new(row(&[ending]));
            let output = model.decode(input, &mut state.fork()?, &options)?;
            let alone = output.logits.into_data().to_vec::<f32>().unwrap();
            assert_close(&alone, together);
        }
        scores.push(together.to_vec());
    }
    // The forks have read the endings, and the rows that they share have not.
    assert_eq!(
        (read.lengths(), loaded.lengths()),
        (&[text.len()][..], &[text.len()][..])
    );
    Ok(scores)
}

/// A text that was read once continues in other rows and from a file as if it were read there.
#[test]
fn rows_of_an_own_model_can_be_shared_and_saved() {
    let model = own_model();
    let folder = tempfile::tempdir().unwrap();
    let (text, endings) = ([7, 40, 3, 88, 21], [5, 60, 17]);
    let file = folder.path().join("text.safetensors");
    let scores = scores_after(&model, &text, &endings, &file).unwrap();
    for (ending, scores) in endings.into_iter().zip(scores) {
        let whole = [&text[..], &[ending]].concat();
        assert_close(&scores, &scores_alone(&model, &whole));
        // Wrong contents of a row would show: its first token alone moves the scores far more.
        let other = [&[text[0] + 1], &whole[1..]].concat();
        let moved = scores.iter().zip(scores_alone(&model, &other));
        let moved = moved.map(|(score, other)| (score - other).abs());
        let moved = moved.fold(0.0, f32::max);
        assert!(moved > 1e-2, "the first token moves the scores by {moved}");
    }
}
