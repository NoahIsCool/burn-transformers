//! The way of a generating request through the server.
//!
//! 1. It takes one of as many permits as the engine can hold answers. There
//!    is no use in reading more requests than that, and this bounds the
//!    memory that request bodies can take.
//! 2. Its body is read, within limits of size and time.
//! 3. It is understood and turned into tokens on a thread for blocking work,
//!    because a long text takes a while to tokenize. This cannot be
//!    interrupted, so the permit stays with it, even if the client leaves.
//! 4. The engine accepts or refuses it.
//! 5. The answer is collected, or streamed as server-sent events by a task of
//!    its own.
//!
//! If the client leaves, everything that waits for it is dropped: the handler
//! in steps 1 to 5, or the channel of the streaming task, which then ends.
//! Either way the [`Submission`] is dropped, and the engine stops computing.
//!
//! A [`Record`] accompanies the request from the beginning and counts how it
//! ended, whatever the way out was.

use std::{
    convert::Infallible,
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    body::{self, Bytes},
    extract::Request,
    http::{HeaderValue, StatusCode, header},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures_util::stream::poll_fn;
use serde_json::Value;
use tokio::sync::{OwnedSemaphorePermit, mpsc};
use transformers::{
    EncodeOptions, LocalTokenizer,
    serving::{Request as EngineRequest, SubmitError},
};

use super::App;
use crate::{
    ApiError,
    answer::{Answers, Collected, Envelope, Form, Usage},
    error::json_response,
    metrics::Outcome,
    model::Model,
    protocol::{ChatRequest, CompletionRequest, Context, Fields, MaxTokens, Prompts, Settings},
    text::AnswerText,
    worker::{Refusal, Submission},
};

/// Time in which a request's body must arrive.
const BODY_TIME: Duration = Duration::from_secs(30);

/// Pause after which a stream shows that it is still alive.
///
/// Proxies and clients give up on connections that stay silent, and a long
/// prompt can take longer than that to compute.
const KEEP_ALIVE: Duration = Duration::from_secs(10);

/// Parts of a stream that may wait for a slow client.
///
/// The engine is not held up when this is reached, only the task that writes
/// the stream.
const PARTS_IN_FLIGHT: usize = 32;

/// Counts and logs one request when it ends.
struct Record {
    /// Holds the counters.
    app: Arc<App>,
    /// Route of the request.
    form: Form,
    /// Arrival of the request.
    start: Instant,
    /// How it ended; until then, as if the client had left.
    outcome: Outcome,
    /// Its tokens so far.
    usage: Usage,
    /// Allows another request in when this one ends.
    permit: Option<OwnedSemaphorePermit>,
}

impl Record {
    /// Starts the record of a request that just arrived.
    fn new(app: Arc<App>, form: Form) -> Self {
        Self {
            app,
            form,
            start: Instant::now(),
            outcome: Outcome::Canceled,
            usage: Usage::default(),
            permit: None,
        }
    }

    /// Notes the tokens of the answers so far.
    fn progress(&mut self, answers: &Answers<'_>, answers_per_prompt: usize) {
        if self.usage.generated == 0 {
            self.app.metrics.first_token(self.start.elapsed());
        }
        self.usage.generated = answers.generated();
        self.usage.reused = answers.reused(answers_per_prompt);
    }

    /// Notes that the whole answer was sent.
    const fn finished(&mut self) {
        self.outcome = Outcome::Finished;
    }

    /// Notes an error and returns it.
    fn failed(&mut self, error: ApiError) -> ApiError {
        self.outcome = match error.status {
            StatusCode::TOO_MANY_REQUESTS => Outcome::Busy,
            status if status.is_client_error() => Outcome::Invalid,
            _ => {
                let reason = error.detail.as_ref().unwrap_or(&error.message);
                tracing::error!(error = reason, "a request failed");
                Outcome::Failed
            }
        };
        error
    }
}

impl Drop for Record {
    /// Counts and logs the request, and lets another one in.
    fn drop(&mut self) {
        // First, so that whoever sees the counters change can count on the
        // permit, unless work still holds it; see `with_permit`.
        drop(self.permit.take());
        let time = self.start.elapsed();
        if self.outcome == Outcome::Finished {
            self.app.metrics.whole_request(time);
        }
        self.app.metrics.count(self.outcome);
        tracing::info!(
            route = ?self.form,
            outcome = self.outcome.label(),
            prompt_tokens = self.usage.prompt,
            reused_tokens = self.usage.reused,
            generated_tokens = self.usage.generated,
            seconds = time.as_secs_f64(),
            "request ended"
        );
    }
}

/// Serves one request.
pub(super) async fn respond(app: Arc<App>, form: Form, request: Request) -> Response {
    let mut record = Record::new(Arc::clone(&app), form);
    let (job, submission) = match prepare(&app, form, request, &mut record).await {
        Ok(prepared) => prepared,
        Err(error) => return record.failed(error).into_response(),
    };
    if job.settings.stream {
        return stream(app, job, submission, record);
    }
    match collect(&app, &job, submission, &mut record).await {
        Ok(answer) => {
            record.finished();
            json_response(StatusCode::OK, &answer)
        }
        Err(error) => record.failed(error).into_response(),
    }
}

/// An understood request.
#[derive(Debug)]
struct Job {
    /// Fields of every response object.
    envelope: Envelope,
    /// Tokens of the prompts.
    prompts: Vec<Vec<u32>>,
    /// The other wishes of the client.
    settings: Settings,
}

/// Lets a request in, reads and understands it, and submits it to the engine.
async fn prepare(
    app: &Arc<App>,
    form: Form,
    request: Request,
    record: &mut Record,
) -> Result<(Job, Submission), ApiError> {
    let permit = Arc::clone(&app.open).try_acquire_owned();
    record.permit = Some(permit.map_err(|_| ApiError::busy())?);
    let body = read_body(request, app.policy.max_body).await?;
    let shared = Arc::clone(app);
    let work = move || -> Result<_, ApiError> {
        let job = understand(&shared, form, &body)?;
        let requests = engine_requests(&shared.model, &job)?;
        Ok((job, requests))
    };
    let (permit, understood) = with_permit(record.permit.take(), work).await?;
    record.permit = permit;
    let (job, requests) = understood?;
    record.usage.prompt = job.prompts.iter().map(Vec::len).sum();
    let submission = app.engine.submit(requests).await.map_err(refused)?;
    Ok((job, submission))
}

/// Does work that takes a while on a thread for blocking work.
///
/// Such work goes on when nobody waits for it any more. Its permit therefore
/// goes with it and is free again only when the work is done: otherwise clients
/// that leave early could start more of it than there are permits, and with it
/// take more memory than the permits allow.
///
/// # Errors
///
/// Returns an error if the work panicked; the permit is free then.
async fn with_permit<T: Send + 'static>(
    permit: Option<OwnedSemaphorePermit>,
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<(Option<OwnedSemaphorePermit>, T), ApiError> {
    let done = tokio::task::spawn_blocking(move || {
        let result = work();
        (permit, result)
    });
    done.await
        .map_err(|_| ApiError::internal("the request could not be processed"))
}

/// Reads a JSON body within the limits of size and time.
async fn read_body(request: Request, limit: usize) -> Result<Bytes, ApiError> {
    let headers = request.headers();
    let is_json = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|kind| kind.trim().eq_ignore_ascii_case("application/json"));
    if !is_json {
        return Err(ApiError::new(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "the request must have the content type `application/json`",
        ));
    }
    let too_large = || {
        ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("the request body has more than {limit} bytes"),
        )
    };
    // A client that announces too much is refused before it sends anything.
    let announced = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok());
    if announced.is_some_and(|bytes| bytes > limit as u64) {
        return Err(too_large());
    }
    match tokio::time::timeout(BODY_TIME, body::to_bytes(request.into_body(), limit)).await {
        Ok(Ok(body)) => Ok(body),
        // The other cause is a broken connection, on which no answer arrives anyway.
        Ok(Err(_)) => Err(too_large()),
        Err(_) => Err(ApiError::new(
            StatusCode::REQUEST_TIMEOUT,
            "the request body did not arrive in time",
        )),
    }
}

/// Turns a body into prompts and settings.
fn understand(app: &App, form: Form, body: &[u8]) -> Result<Job, ApiError> {
    let model = &app.model;
    let context = Context {
        model_name: &model.name,
        defaults: &model.defaults,
        vocabulary_size: model.vocabulary_size,
        seed: app.numbers.next(),
    };
    let fields = Fields::parse(body)?;
    let (prompts, settings) = match form {
        Form::Completion => {
            let request = CompletionRequest::parse(fields, context)?;
            let (prompts, settings) = (request.prompts, request.settings);
            // Before the work of tokenizing them.
            check_count(prompts.len(), settings.choices, app.policy.capacity)?;
            let prompts = match prompts {
                Prompts::Tokens(prompts) => prompts,
                Prompts::Texts(texts) => tokenize(&model.tokenizer, &texts)?,
            };
            (prompts, settings)
        }
        Form::Chat => {
            if model.tokenizer.metadata().chat_templates.is_empty() {
                return Err(ApiError::invalid(
                    "the model has no chat template; start the server with `--chat-template`, \
                     or use `/v1/completions`",
                ));
            }
            let request = ChatRequest::parse(fields, context)?;
            check_count(1, request.settings.choices, app.policy.capacity)?;
            let encoding = model
                .tokenizer
                .encode_chat(
                    &request.messages,
                    &request.template,
                    &EncodeOptions::default(),
                )
                .map_err(|error| ApiError::field("messages", error.to_string()))?;
            (encoding.token_ids().to_vec(), request.settings)
        }
    };
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs());
    Ok(Job {
        envelope: Envelope::new(form, app.numbers.next(), created, &model.name),
        prompts,
        settings,
    })
}

/// Refuses requests for more answers than the engine can hold.
fn check_count(prompts: usize, choices: usize, capacity: usize) -> Result<(), ApiError> {
    match prompts.checked_mul(choices) {
        Some(answers) if answers <= capacity => Ok(()),
        _ => Err(ApiError::field(
            "n",
            format!(
                "this server can hold {capacity} answers, and {prompts} prompts with {choices} \
                 answers each are more"
            ),
        )),
    }
}

/// Turns the texts of a plain completion into tokens.
fn tokenize(tokenizer: &LocalTokenizer, texts: &[String]) -> Result<Vec<Vec<u32>>, ApiError> {
    let options = EncodeOptions::default();
    let mut prompts = Vec::with_capacity(texts.len());
    for text in texts {
        let encoding = tokenizer
            .encode(text, &options)
            .map_err(|error| ApiError::field("prompt", error.to_string()))?;
        prompts.extend_from_slice(encoding.token_ids());
    }
    Ok(prompts)
}

/// Creates one request to the engine per answer, those of one prompt together.
///
/// The answers to one prompt differ by their seeds, which count up from the
/// request's. A field that asks for another form of the model would be
/// passed on here, as the variant of the engine's request.
fn engine_requests(model: &Model, job: &Job) -> Result<Vec<EngineRequest>, ApiError> {
    let settings = &job.settings;
    let mut requests = Vec::with_capacity(job.prompts.len() * settings.choices);
    for prompt in &job.prompts {
        let new_tokens = new_tokens(model, settings.max_tokens, prompt.len())?;
        for choice in 0..settings.choices {
            let mut generation = settings.generation.clone();
            generation.max_new_tokens = new_tokens;
            generation.min_new_tokens = generation.min_new_tokens.min(new_tokens);
            generation.seed = generation.seed.wrapping_add(choice as u64);
            requests.push(EngineRequest::new(prompt.clone(), generation));
        }
    }
    Ok(requests)
}

/// Decides how many tokens an answer may have.
///
/// A limit that the client asked for is kept or refused, never changed. A
/// default gives way to the server's limits. Whether the prompt itself fits
/// is left to the engine.
fn new_tokens(model: &Model, limit: MaxTokens, prompt: usize) -> Result<usize, ApiError> {
    match limit {
        MaxTokens::Requested(tokens) if tokens > model.max_new_tokens => Err(ApiError::field(
            "max_tokens",
            format!(
                "this server generates at most {} tokens per answer, not {tokens}",
                model.max_new_tokens
            ),
        )),
        MaxTokens::Requested(tokens) => Ok(tokens),
        MaxTokens::Default(tokens) => Ok(tokens
            .min(model.max_new_tokens)
            .min(model.room(prompt))
            .max(1)),
    }
}

/// Translates the engine's refusal.
fn refused(refusal: Refusal) -> ApiError {
    match refusal {
        Refusal::Engine(SubmitError::QueueFull { .. }) => ApiError::busy(),
        Refusal::Engine(error @ SubmitError::TooLong { .. }) => {
            ApiError::invalid(error.to_string()).with_code("context_length_exceeded")
        }
        Refusal::Engine(SubmitError::Invalid(error)) => ApiError::invalid(error.to_string()),
        Refusal::Engine(SubmitError::Stopped(_)) | Refusal::Stopped => ApiError::unavailable(),
        Refusal::Engine(error) => ApiError::internal(error.to_string()),
    }
}

/// Prepares to follow the answers of a job.
fn follow<'a>(
    tokenizer: &'a LocalTokenizer,
    job: &Job,
    submission: Submission,
) -> Result<Answers<'a>, ApiError> {
    let settings = &job.settings;
    let mut texts = Vec::with_capacity(job.prompts.len() * settings.choices);
    for prompt in &job.prompts {
        for _ in 0..settings.choices {
            let stops = settings.stop.clone();
            texts.push(match job.envelope.form {
                Form::Completion => AnswerText::continuing(tokenizer, prompt, stops)
                    .map_err(|error| ApiError::field("prompt", error.to_string()))?,
                Form::Chat => AnswerText::new(tokenizer, stops),
            });
        }
    }
    Ok(Answers::new(
        submission,
        texts,
        tokenizer,
        settings.log_probabilities,
    ))
}

/// Waits for all answers and writes them down as a whole.
async fn collect(
    app: &App,
    job: &Job,
    submission: Submission,
    record: &mut Record,
) -> Result<Value, ApiError> {
    let settings = &job.settings;
    let mut answers = follow(&app.model.tokenizer, job, submission)?;
    let count = job.prompts.len() * settings.choices;
    let mut collected = vec![Collected::new(settings.log_probabilities); count];
    while let Some(update) = answers.next().await {
        let update = update?;
        record.progress(&answers, settings.choices);
        collected[update.choice].add(update);
    }
    Ok(job.envelope.whole(&collected, record.usage))
}

/// Answers with a stream that a task of its own fills.
fn stream(app: Arc<App>, job: Job, submission: Submission, mut record: Record) -> Response {
    let (sender, mut receiver) = mpsc::channel::<Event>(PARTS_IN_FLIGHT);
    tokio::spawn(async move {
        let result = tokio::select! {
            result = write_stream(&app, &job, submission, &sender, &mut record) => result,
            // Noticed at once, even if the engine is busy with other requests.
            () = sender.closed() => return,
        };
        match result {
            Ok(()) => record.finished(),
            Err(Interruption::ClientLeft) => {}
            Err(Interruption::Failed(error)) => {
                let error = record.failed(error);
                let _ = send(&sender, event(&error.body())).await;
            }
        }
    });
    let events = poll_fn(move |context| {
        receiver
            .poll_recv(context)
            .map(|event| event.map(Ok::<_, Infallible>))
    });
    let keep_alive = KeepAlive::new().interval(KEEP_ALIVE);
    let mut response = Sse::new(events).keep_alive(keep_alive).into_response();
    // Asks proxies to pass every part on at once.
    let headers = response.headers_mut();
    headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
    response
}

/// Why a stream ends early.
enum Interruption {
    /// Nobody reads it any more.
    ClientLeft,
    /// The answer failed; the client learns why.
    Failed(
        /// What the client is told.
        ApiError,
    ),
}

impl From<ApiError> for Interruption {
    /// Ends the stream with an error.
    fn from(error: ApiError) -> Self {
        Self::Failed(error)
    }
}

/// Creates the server-sent event of a JSON object.
fn event(value: &Value) -> Event {
    Event::default().data(value.to_string())
}

/// Hands one event to the connection, waiting for it if it is slow.
async fn send(sender: &mpsc::Sender<Event>, event: Event) -> Result<(), Interruption> {
    let sent = sender.send(event).await;
    sent.map_err(|_| Interruption::ClientLeft)
}

/// Writes all parts of a streamed answer.
async fn write_stream(
    app: &App,
    job: &Job,
    submission: Submission,
    sender: &mpsc::Sender<Event>,
    record: &mut Record,
) -> Result<(), Interruption> {
    let Job {
        envelope, settings, ..
    } = job;
    let mut answers = follow(&app.model.tokenizer, job, submission)?;
    for choice in 0..job.prompts.len() * settings.choices {
        if let Some(part) = envelope.beginning(choice, settings.include_usage) {
            send(sender, event(&part)).await?;
        }
    }
    while let Some(update) = answers.next().await {
        let update = update?;
        record.progress(&answers, settings.choices);
        if let Some(part) = envelope.update(&update, settings.include_usage) {
            send(sender, event(&part)).await?;
        }
    }
    if settings.include_usage {
        send(sender, event(&envelope.counts(record.usage))).await?;
    }
    send(sender, Event::default().data("[DONE]")).await
}

#[cfg(test)]
#[path = "generate_tests.rs"]
mod tests;
