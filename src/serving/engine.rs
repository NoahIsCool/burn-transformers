//! The engine: a scheduler's plans carried out on a model and its decode state.
//!
//! One decode state with a fixed number of rows is allocated once; every
//! running request occupies one row. A [`step`](Engine::step) first applies
//! the row changes the scheduler asks for (emptying a finished row, copying a
//! shared prompt beginning, bringing the running rows together), then runs the
//! planned model calls, then chooses the next token of every request that is
//! due, with a single device read.
//!
//! # A model call
//!
//! A call over neighbouring rows `[a, b)` narrows the state's row focus to
//! them, so the model computes a rectangle of `b - a` rows and no padding for
//! the others. If the call holds single tokens only, it is a
//! [`decode`](CausalLanguageModel::decode); rows in between that have no work
//! are masked out. If some row reads a longer chunk, every row in the call
//! has work, and the call is a [`prefill`](CausalLanguageModel::prefill), the
//! path that every family optimizes for long inputs. A generated token inside
//! such a call is computed like a prompt token, which gives the same result
//! up to rounding.
//!
//! # Failures
//!
//! A model call that rejects its input, such as a wrong shape, ends the
//! requests that took part in it; their rows are emptied, and all others go
//! on.
//!
//! A failure of the device is another matter. GPU backends compute in the
//! background. A kernel that could not run is reported once, to whoever reads
//! from the device next, and a buffer that did not fit in memory is not
//! reported at all, so the engine asks its [`DeviceWatch`] after every read. By
//! then any row may lack its results. The engine therefore starts over: it
//! ends every running request with the error, empties the whole state, and
//! asks the device whether that worked. It does the same when a row operation
//! fails, and when the token count of some row, compared after every step,
//! differs from the state's own count. Requests that were still waiting are
//! not affected.

use core::{fmt, ops::Deref, ops::Range};
use std::{collections::HashMap, sync::Arc};

use burn::tensor::{Tensor, TensorData, backend::Backend};

use crate::{
    CausalLanguageModel, CausalLmInput, DecodeInput, DecodeState, Error, ForwardOptions,
    GenerationConfig, LogitsSelection, Result, TokenMask,
    architecture::bool_tensor_from_values,
    cache::{CacheConfig, RowCopy},
    operations, upcast_half_precision,
};

use super::{
    device::DeviceWatch,
    request::{Event, Request, RequestId, SubmitError},
    scheduler::{Limits, Prompt, RowChange, Scheduler},
    selection::{Chooser, choose},
};

/// Decode state of the model behind a pointer.
type StateOf<B, P> = <<P as Deref>::Target as CausalLanguageModel<B>>::State;

/// Sizes and policies of an [`Engine`].
///
/// Memory: the decode state holds `slots + spare_rows` rows of `context`
/// tokens each and is allocated once, when the engine is created.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct EngineConfig {
    /// Number of output categories of the model's language head.
    pub vocabulary_size: usize,
    /// Tokens one request can use, prompt and generated ones together.
    pub context: usize,
    /// Requests that run at the same time.
    pub slots: usize,
    /// Rows beyond the slots, so that some rows are free even when all slots are busy.
    ///
    /// Free rows keep states for reuse until a request needs the row. Models
    /// with full key-value caches find beginnings in the rows of running and
    /// finished requests and rarely need more. Recurrent layers and sliding
    /// windows forget, so every state that is to be reused takes a row of its
    /// own: plan one for each system prompt or conversation to remember.
    pub spare_rows: usize,
    /// Requests that may wait for a slot before [`Engine::submit`] refuses more.
    pub queue: usize,
    /// Most prompt tokens computed in one step, over all requests.
    ///
    /// Running requests get one token per step, so this bounds how long a
    /// long prompt can hold them up. At least three.
    pub prompt_tokens: usize,
    /// Shortest shared beginning that is copied instead of computed again.
    ///
    /// `usize::MAX` turns reuse off.
    pub minimum_reuse: usize,
    /// Cost of launching one model call, in units of one computed token.
    ///
    /// The engine uses it to decide between one call over several rows, which
    /// pads those with fewer new tokens, and several calls. It affects speed
    /// only. `None` takes a value that suits the backend: 0 on the Flex CPU
    /// backend and 64 on all others.
    pub call_overhead: Option<usize>,
}

impl EngineConfig {
    /// Creates a configuration with default policies.
    ///
    /// Four slots, no spare rows, a queue of 64 requests, 512 prompt tokens
    /// per step, reuse from 16 tokens on, and the backend's cost of a call.
    #[must_use]
    pub const fn new(vocabulary_size: usize, context: usize) -> Self {
        Self {
            vocabulary_size,
            context,
            slots: 4,
            spare_rows: 0,
            queue: 64,
            prompt_tokens: 512,
            minimum_reuse: 16,
            call_overhead: None,
        }
    }

    /// Checks every field and returns the number of rows.
    fn validate(&self) -> Result<usize> {
        for (field, value, least) in [
            ("vocabulary_size", self.vocabulary_size, 1),
            ("context", self.context, 1),
            ("slots", self.slots, 1),
            ("prompt_tokens", self.prompt_tokens, 3),
        ] {
            if value < least {
                return Err(Error::configuration(
                    format!("serving.{field}"),
                    format!("must be at least {least}, found {value}"),
                ));
            }
        }
        self.slots.checked_add(self.spare_rows).ok_or_else(|| {
            Error::configuration("serving.spare_rows", "the number of rows overflows usize")
        })
    }
}

/// Returns what launching a model call costs, in units of one computed token.
///
/// A CPU spends its time on the tokens, not on launching. Padding costs the
/// Flex backend as much as tokens do, so it is best left out: for SmolLM-135M,
/// two calls with one row each take half as long as one call over both and a
/// row without work in between.
///
/// On an accelerator a call has a large fixed cost, mostly for launching
/// kernels and reading all weights. For Qwen3.5-0.8B in F16 on Metal,
/// `BENCHMARKS.md` has 27.8 ms for a call with one token and 0.23 ms for each
/// further prompt token, a ratio of 120. The value here is lower, because
/// faster kernels reduce the fixed part.
fn usual_call_overhead<B: Backend>(device: &B::Device) -> usize {
    if operations::is_inference_flex::<B>(device) {
        0
    } else {
        64
    }
}

/// Returns whether an error may be a failure of the device.
///
/// It can then belong to anything computed since the last successful read,
/// not only to the call that returned it. Every failed read in this crate is
/// an [`Error::BackendCapability`].
fn may_come_from_device(error: &Error) -> bool {
    match error {
        Error::BackendCapability(_) => true,
        Error::Intervention {
            cause: Some(cause), ..
        } => may_come_from_device(cause),
        _ => false,
    }
}

/// Counters since an engine was created.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct EngineStatistics {
    /// Steps that computed something.
    pub steps: u64,
    /// Model calls.
    pub model_calls: u64,
    /// Prompt tokens computed.
    pub prompt_tokens: u64,
    /// Prompt tokens copied from other rows instead.
    pub reused_tokens: u64,
    /// Exchanges of two rows that brought running requests together.
    ///
    /// Requests whose rows are neighbours share a model call.
    pub row_swaps: u64,
    /// Tokens generated.
    pub generated_tokens: u64,
    /// Requests that ended with a finish reason.
    pub finished_requests: u64,
    /// Requests that the caller canceled.
    pub canceled_requests: u64,
    /// Requests that ended with an error.
    pub failed_requests: u64,
}

/// What the engine keeps for a request besides its tokens.
#[derive(Debug)]
struct Session<B: Backend> {
    /// The request's settings, until its first token is due.
    generation: GenerationConfig,
    /// Token choice, from the end of the prompt on.
    chooser: Option<Chooser<B>>,
    /// Whether [`Event::Started`] was sent.
    started: bool,
}

/// What one step's model calls computed for the rows whose next token is due.
#[derive(Debug)]
struct Scores<B: Backend> {
    /// `[rows, vocabulary]` scores after the last token of each row of a call.
    calls: Vec<Tensor<B, 2>>,
    /// Rows whose next token is due, ascending.
    due: Vec<usize>,
    /// Call, and row within the call, that holds the scores of each due row.
    places: Vec<(usize, usize)>,
}

impl<B: Backend> Default for Scores<B> {
    /// Returns the scores of a step without model calls.
    fn default() -> Self {
        Self {
            calls: Vec::new(),
            due: Vec::new(),
            places: Vec::new(),
        }
    }
}

/// Runs many generation requests on one model at the same time.
///
/// `P` is any pointer to a model: `&M`, `Arc<M>`, or `Box<M>`. The engine is
/// synchronous and single-threaded; the caller drives it:
///
/// ```
/// # use burn::backend::Flex;
/// # use transformers::{architecture::*, models::custom::ModularCausalLm};
/// use transformers::{
///     GenerationConfig,
///     serving::{Engine, EngineConfig, Event, Request},
/// };
///
/// # type B = Flex<f32, i32>;
/// # let norm = NormalizationSpec::Rms { epsilon: 1e-5, zero_centered: false };
/// # let spec = DecoderSpec {
/// #     vocabulary_size: 32,
/// #     hidden_size: 8,
/// #     layers: vec![DecoderLayerSpec {
/// #         mixer: MixerSpec::Attention(AttentionSpec {
/// #             query_heads: 2,
/// #             key_value_heads: 2,
/// #             head_dim: 4,
/// #             query_key_norm: false,
/// #             output_gate: false,
/// #             position: PositionEncodingSpec::None,
/// #         }),
/// #         feed_forward: FeedForwardSpec::Dense(DenseFeedForwardSpec {
/// #             intermediate_size: 16,
/// #             activation: Activation::Silu,
/// #             bias: false,
/// #         }),
/// #         mixer_norm: norm,
/// #         feed_forward_norm: norm,
/// #         norm_placement: NormPlacement::Pre,
/// #         residual: ResidualTopology::Add,
/// #     }],
/// #     final_norm: norm,
/// #     tie_word_embeddings: true,
/// #     max_position_embeddings: 64,
/// #     embedding_scale: None,
/// #     final_logit_softcap: None,
/// # };
/// # let device = Default::default();
/// # let model = ModularCausalLm::<B>::init(spec, &device)?;
/// let mut engine = Engine::new(&model, EngineConfig::new(32, 64), &device)?;
/// let settings = GenerationConfig { max_new_tokens: 4, ..Default::default() };
/// let first = engine.submit(Request::new(vec![1, 2, 3], settings.clone()))?;
/// let second = engine.submit(Request::new(vec![7, 8], settings))?;
/// let mut tokens = std::collections::HashMap::<_, Vec<u32>>::new();
/// while !engine.is_idle() {
///     for event in engine.step() {
///         if let Event::Token { request, token_id, .. } = event {
///             tokens.entry(request).or_default().push(token_id);
///         }
///     }
/// }
/// assert_eq!((tokens[&first].len(), tokens[&second].len()), (4, 4));
/// # Ok::<_, Box<dyn std::error::Error>>(())
/// ```
pub struct Engine<B, P>
where
    B: Backend,
    P: Deref,
    P::Target: CausalLanguageModel<B>,
{
    /// The model.
    model: P,
    /// One row per slot and spare row.
    state: StateOf<B, P>,
    /// Number of these rows, whichever of them a call sees.
    rows: usize,
    /// Sizes and policies.
    config: EngineConfig,
    /// Queue and contents of the rows.
    scheduler: Scheduler,
    /// Requests that wait or run.
    sessions: HashMap<RequestId, Session<B>>,
    /// Requests accepted so far.
    accepted: u64,
    /// Counters since creation.
    statistics: EngineStatistics,
    /// Set when the decode state could not even be reset.
    broken: Option<Arc<Error>>,
    /// Device of the model's inputs.
    device: B::Device,
    /// Notices what the device could not do.
    watch: DeviceWatch<B>,
}

impl<B, P> fmt::Debug for Engine<B, P>
where
    B: Backend,
    P: Deref,
    P::Target: CausalLanguageModel<B>,
{
    /// Shows sizes and load, not the model or its state.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Engine")
            .field("config", &self.config)
            .field("running", &self.running())
            .field("waiting", &self.waiting())
            .field("statistics", &self.statistics)
            .finish_non_exhaustive()
    }
}

impl<B, P> Engine<B, P>
where
    B: Backend,
    P: Deref,
    P::Target: CausalLanguageModel<B>,
{
    /// Allocates the decode state and creates an idle engine.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid configuration, a context that the
    /// model does not support, a state that does not fit in memory, and a
    /// model whose decode state lacks the row operations of [`DecodeState`].
    ///
    /// On a GPU backend this installs a panic hook; see [`DeviceWatch`].
    pub fn new(model: P, config: EngineConfig, device: &B::Device) -> Result<Self> {
        let rows = config.validate()?;
        let mut watch = DeviceWatch::start(device);
        let mut state =
            model.new_decode_state_for(CacheConfig::new(rows, config.context)?, device)?;
        // Fail now, not in the middle of a request, if an operation is missing.
        state.focus_rows(0..1)?;
        state.focus_rows(0..rows)?;
        state.clear_rows(&[0])?;
        state.copy_rows_within(&[RowCopy::whole(0, 0)])?;
        state.reusable_prefix(0, 0)?;
        watch.finish("allocate the decode state")?;
        let limits = Limits {
            rows,
            slots: config.slots,
            queue: config.queue,
            prompt_tokens: config.prompt_tokens,
            minimum_reuse: config.minimum_reuse,
            call_overhead: config
                .call_overhead
                .unwrap_or_else(|| usual_call_overhead::<B>(device)),
            reuse_generated: state.decode_matches_prefill(),
            keeps_every_prefix: state.keeps_every_prefix(),
        };
        Ok(Self {
            model,
            state,
            rows,
            config,
            scheduler: Scheduler::new(limits),
            sessions: HashMap::new(),
            accepted: 0,
            statistics: EngineStatistics::default(),
            broken: None,
            device: device.clone(),
            watch,
        })
    }

    /// Returns the sizes and policies the engine was created with.
    pub const fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// Returns the counters.
    pub const fn statistics(&self) -> EngineStatistics {
        self.statistics
    }

    /// Returns the number of requests that occupy a slot.
    pub fn running(&self) -> usize {
        self.scheduler.running()
    }

    /// Returns the number of requests that wait for a slot.
    pub fn waiting(&self) -> usize {
        self.scheduler.waiting()
    }

    /// Returns whether no request waits or runs.
    pub fn is_idle(&self) -> bool {
        self.sessions.is_empty()
    }

    /// Returns the error that stopped the engine for good, if there was one.
    ///
    /// Failed model calls do not stop an engine. It stops when even the empty
    /// decode state cannot be restored, for example because the device is
    /// lost. All its requests have ended by then, and it accepts no new ones;
    /// only a new engine can go on.
    pub fn failure(&self) -> Option<&Error> {
        self.broken.as_deref()
    }

    /// Accepts a request, or says why not.
    ///
    /// Accepted requests start in the order of submission. Nothing is
    /// computed before the next [`step`](Self::step).
    ///
    /// # Errors
    ///
    /// Returns [`SubmitError::QueueFull`] when all slots are taken and the
    /// queue is full, [`SubmitError::TooLong`] when the prompt and
    /// `max_new_tokens` exceed the context, [`SubmitError::Invalid`] for an
    /// empty prompt, a token outside the vocabulary, or invalid settings, and
    /// [`SubmitError::Stopped`] after a [`failure`](Self::failure).
    pub fn submit(&mut self, request: Request) -> core::result::Result<RequestId, SubmitError> {
        if let Some(error) = &self.broken {
            return Err(SubmitError::Stopped(Arc::clone(error)));
        }
        let Request {
            prompt,
            generation,
            variant,
        } = request;
        generation.validate(self.config.vocabulary_size)?;
        if prompt.is_empty() {
            return Err(Error::shape("serving.prompt", "at least one token", "none").into());
        }
        if let Some(position) = prompt
            .iter()
            .position(|&token| token as usize >= self.config.vocabulary_size)
        {
            return Err(Error::shape(
                "serving.prompt",
                format!("token IDs below {}", self.config.vocabulary_size),
                format!("{} at position {position}", prompt[position]),
            )
            .into());
        }
        // The last generated token never enters the state.
        let needed = prompt.len().checked_add(generation.max_new_tokens - 1);
        if needed.is_none_or(|needed| needed > self.config.context) {
            return Err(SubmitError::TooLong {
                prompt: prompt.len(),
                max_new_tokens: generation.max_new_tokens,
                context: self.config.context,
            });
        }
        let id = RequestId(self.accepted);
        let prompt = Prompt {
            tokens: prompt,
            variant,
        };
        if !self.scheduler.submit(id, prompt) {
            return Err(SubmitError::QueueFull {
                waiting: self.waiting(),
            });
        }
        self.accepted += 1;
        self.sessions.insert(
            id,
            Session {
                generation,
                chooser: None,
                started: false,
            },
        );
        Ok(id)
    }

    /// Ends a request without a closing event; returns whether it was known.
    ///
    /// The slot is free at the next step, and what was computed can still be
    /// reused by requests with the same beginning.
    pub fn cancel(&mut self, request: RequestId) -> bool {
        self.scheduler.remove(request);
        let known = self.sessions.remove(&request).is_some();
        self.statistics.canceled_requests += u64::from(known);
        known
    }

    /// Computes one step for every request that can use it.
    ///
    /// Each decoding request receives one token; prompts advance by up to
    /// [`EngineConfig::prompt_tokens`] tokens in total. Returns what happened,
    /// in no particular order between requests. Errors are events, too:
    /// they end the requests they concern, never the engine as a whole. Does
    /// nothing when the engine is idle.
    pub fn step(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        let done = match self.advance_rows(&mut events) {
            Ok(scores) => self.emit(scores, &mut events),
            Err(error) => Err(error),
        };
        if let Err(error) = done {
            self.restart(error, &mut events);
        }
        events
    }

    /// Steps until no request is left and passes every event to `on_event`.
    pub fn run(&mut self, mut on_event: impl FnMut(Event)) {
        while !self.is_idle() {
            self.step().into_iter().for_each(&mut on_event);
        }
    }

    /// Computes the planned tokens of every row, the first half of a step.
    ///
    /// A model call that rejects its input is reported in `events` and costs
    /// only the requests in it. An error means that the rows can no longer be
    /// trusted.
    fn advance_rows(&mut self, events: &mut Vec<Event>) -> Result<Scores<B>> {
        self.change_rows()?;
        let plan = self.scheduler.plan();
        let mut scores = Scores::default();
        self.statistics.steps += u64::from(!plan.calls.is_empty());
        for call in &plan.calls {
            self.statistics.model_calls += 1;
            let working = call.clone().filter(|&row| plan.tokens[row] > 0);
            match self.compute(call, &plan.tokens) {
                Ok(logits) => {
                    for row in working {
                        self.announce(row, events);
                        if self.advance(row, plan.tokens[row]) {
                            scores.due.push(row);
                            scores.places.push((scores.calls.len(), row - call.start));
                        }
                    }
                    scores.calls.push(logits);
                }
                Err(error) if may_come_from_device(&error) => return Err(error),
                Err(error) => {
                    let rows: Vec<usize> = working.collect();
                    self.fail(&rows, &Arc::new(error), events)?;
                }
            }
        }
        self.check_rows()?;
        Ok(scores)
    }

    /// Applies the row changes that the scheduler wants before the next step.
    fn change_rows(&mut self) -> Result<()> {
        loop {
            let state = &self.state;
            let change = self
                .scheduler
                .next_change(|row, limit| state.reusable_prefix(row, limit).unwrap_or(0));
            match change {
                None => return Ok(()),
                Some(RowChange::Clear { row }) => self.state.clear_rows(&[row])?,
                Some(RowChange::Copy {
                    source,
                    destination,
                    tokens,
                }) => {
                    self.state
                        .copy_rows_within(&[RowCopy::prefix(source, destination, tokens)])?;
                }
                Some(RowChange::Swap(one, other)) => {
                    self.statistics.row_swaps += 1;
                    self.state.copy_rows_within(&[
                        RowCopy::whole(one, other),
                        RowCopy::whole(other, one),
                    ])?;
                }
            }
        }
    }

    /// Runs the model on the planned tokens of the rows in `call`.
    ///
    /// Returns the `[rows, vocabulary]` scores after each row's last token,
    /// in at least F32; rows without work have arbitrary scores.
    ///
    /// This is where a [`ModelVariant`](super::ModelVariant) other than the
    /// loaded model will be passed on, one per row of the call.
    fn compute(&mut self, call: &Range<usize>, tokens: &[usize]) -> Result<Tensor<B, 2>> {
        let rows = call.len();
        let counts = &tokens[call.clone()];
        let longest = counts.iter().copied().max().unwrap_or(0);
        let mut ids = Vec::with_capacity(rows * longest);
        let mut valid = Vec::with_capacity(rows * longest);
        for (row, &count) in call.clone().zip(counts) {
            let input = self.scheduler.input(row, count);
            ids.extend(input.iter().map(|&token| i64::from(token)));
            ids.resize(ids.len() + longest - count, 0);
            valid.extend(core::iter::repeat_n(true, count));
            valid.extend(core::iter::repeat_n(false, longest - count));
        }
        let token_ids = Tensor::from_data(TensorData::new(ids, [rows, longest]), &self.device);
        let token_mask = counts.iter().any(|&count| count < longest).then(|| {
            TokenMask::new(bool_tensor_from_values(
                valid,
                [rows, longest],
                &self.device,
            ))
        });
        let options = ForwardOptions {
            logits: LogitsSelection::Last,
            ..Default::default()
        };
        self.state.focus_rows(call.clone())?;
        let output = if longest > 1 {
            let input = CausalLmInput {
                token_ids,
                token_mask,
                position_ids: None,
            };
            self.model.prefill(input, &mut self.state, &options)
        } else {
            let input = DecodeInput {
                token_ids,
                token_mask,
                position_ids: None,
            };
            self.model.decode(input, &mut self.state, &options)
        };
        let focused = self.state.focus_rows(0..self.rows);
        let logits = output?.logits;
        focused?;
        if logits.dims() != [rows, 1, self.config.vocabulary_size] {
            return Err(Error::shape(
                "serving.model_logits",
                format!("[{rows}, 1, {}]", self.config.vocabulary_size),
                format!("{:?}", logits.dims()),
            ));
        }
        Ok(upcast_half_precision(logits.squeeze_dim::<2>(1)))
    }

    /// Announces a request whose first prompt tokens were just computed.
    fn announce(&mut self, row: usize, events: &mut Vec<Event>) {
        let Some(request) = self.scheduler.request(row) else {
            return;
        };
        let Some(session) = self.sessions.get_mut(&request) else {
            return;
        };
        if !core::mem::replace(&mut session.started, true) {
            let reused_tokens = self.scheduler.tokens(row).len();
            self.statistics.reused_tokens += reused_tokens as u64;
            events.push(Event::Started {
                request,
                reused_tokens,
            });
        }
    }

    /// Records a row's computed tokens; returns whether its next token is due.
    fn advance(&mut self, row: usize, count: usize) -> bool {
        if self.scheduler.is_reading_prompt(row) {
            self.statistics.prompt_tokens += count as u64;
        }
        self.scheduler.computed(row, count)
    }

    /// Chooses and reports the tokens that are due, the second half of a step.
    ///
    /// An error means that the rows can no longer be trusted: the scores could
    /// not be read, or something was lost that they depend on, and the reason
    /// may lie in any earlier computation.
    fn emit(&mut self, scores: Scores<B>, events: &mut Vec<Event>) -> Result<()> {
        let mut requests = Vec::with_capacity(scores.due.len());
        let mut choosers = Vec::with_capacity(scores.due.len());
        let mut places = Vec::with_capacity(scores.due.len());
        for (row, place) in scores.due.into_iter().zip(scores.places) {
            match self.chooser(row) {
                Ok((request, chooser)) => {
                    requests.push((row, request));
                    choosers.push(chooser);
                    places.push(place);
                }
                Err(error) => self.fail(&[row], &Arc::new(error), events)?,
            }
        }
        let results = choose(&scores.calls, &places, &mut choosers)?;
        self.watch.check("compute a step")?;
        for (((row, request), chooser), result) in requests.into_iter().zip(choosers).zip(results) {
            let chosen = match result {
                Ok(chosen) => chosen,
                Err(error) => {
                    self.fail(&[row], &error, events)?;
                    continue;
                }
            };
            self.statistics.generated_tokens += 1;
            if chosen.finish_reason.is_some() {
                self.scheduler.free(row);
                self.sessions.remove(&request);
                self.statistics.finished_requests += 1;
            } else {
                self.scheduler.continue_with(row, chosen.token_id);
                if let Some(session) = self.sessions.get_mut(&request) {
                    session.chooser = Some(chooser);
                }
            }
            events.push(Event::Token {
                request,
                step: chosen.step,
                token_id: chosen.token_id,
                log_probability: chosen.log_probability,
                finish_reason: chosen.finish_reason,
            });
        }
        Ok(())
    }

    /// Takes the token choice of a row's request out of its session.
    ///
    /// It is created when the first token is due, so that a waiting request
    /// holds no device memory.
    fn chooser(&mut self, row: usize) -> Result<(RequestId, Chooser<B>)> {
        let request = self
            .scheduler
            .request(row)
            .ok_or_else(|| Error::Cache(format!("serving row {row} has no request")))?;
        let session = self
            .sessions
            .get_mut(&request)
            .ok_or_else(|| Error::Cache(format!("serving row {row} has an unknown request")))?;
        let chooser = match session.chooser.take() {
            Some(chooser) => chooser,
            None => Chooser::new(
                core::mem::take(&mut session.generation),
                self.config.vocabulary_size,
                self.scheduler.tokens(row),
                &self.device,
            )?,
        };
        Ok((request, chooser))
    }

    /// Ends the requests of `rows` with an error and empties the rows.
    fn fail(&mut self, rows: &[usize], error: &Arc<Error>, events: &mut Vec<Event>) -> Result<()> {
        for &row in rows {
            if let Some(request) = self.scheduler.request(row) {
                self.sessions.remove(&request);
                self.statistics.failed_requests += 1;
                events.push(Event::Failed {
                    request,
                    error: Arc::clone(error),
                });
            }
            self.scheduler.forget(row);
        }
        self.state.clear_rows(rows)
    }

    /// Compares every row's token count with the decode state's own count.
    fn check_rows(&self) -> Result<()> {
        let expected: Vec<usize> = self.scheduler.lengths().collect();
        if self.state.lengths() == expected {
            Ok(())
        } else {
            Err(Error::Cache(format!(
                "the decode state holds {:?} tokens per row, but {expected:?} were computed",
                self.state.lengths()
            )))
        }
    }

    /// Ends every running request with an error and starts over with empty rows.
    fn restart(&mut self, error: Error, events: &mut Vec<Event>) {
        let error = Arc::new(error);
        let every_row: Vec<usize> = (0..self.rows).collect();
        // The rows are emptied by the reset below, whether or not this works.
        let _ = self.fail(&every_row, &error, events);
        // Errors that are still to be reported belong to what is given up here.
        let _ = self.watch.finish("end the running requests");
        let reset = self
            .state
            .focus_rows(0..self.rows)
            .and_then(|()| self.state.reset())
            .and_then(|()| self.watch.finish("empty the decode state"));
        if let Err(reset) = reset {
            let reset = Arc::new(reset);
            for request in self.scheduler.abandon_queue() {
                self.sessions.remove(&request);
                self.statistics.failed_requests += 1;
                events.push(Event::Failed {
                    request,
                    error: Arc::clone(&reset),
                });
            }
            self.broken = Some(reset);
        }
    }
}

#[cfg(test)]
#[path = "engine_tests.rs"]
mod tests;
