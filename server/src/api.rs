//! The routes, and the rules that every request must obey.
//!
//! Requests without the key, or under a foreign host name, are refused before
//! anything of their body is read. The routes that generate text are in
//! `generate`.

mod generate;

use std::{
    collections::hash_map::RandomState,
    hash::BuildHasher,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use axum::{
    Router,
    extract::{Path, Request, State, rejection::PathRejection},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::{Value, json};
use tokio::sync::Semaphore;

use crate::{
    ApiError,
    access::{ApiKey, names_this_machine},
    answer::Form,
    error::json_response,
    metrics::Metrics,
    model::Model,
    worker::Client,
};

/// Rules for requests.
#[derive(Debug, Clone)]
pub struct Policy {
    /// Key that every request but `GET /health` must carry.
    pub key: Option<ApiKey>,
    /// Whether requests must address the server by a name of this machine.
    pub local_names_only: bool,
    /// Largest request body in bytes.
    pub max_body: usize,
    /// Answers that the engine can hold, running and waiting ones together.
    pub capacity: usize,
}

/// What all requests share.
#[derive(Debug)]
pub struct App {
    /// The model's name, limits, and tokenizer.
    model: Model,
    /// The way to the engine.
    engine: Client,
    /// Rules for requests.
    policy: Policy,
    /// Counters.
    metrics: Metrics,
    /// Permits for requests that are being worked on.
    open: Arc<Semaphore>,
    /// Source of identifiers and seeds.
    numbers: Numbers,
}

/// Numbers that differ from each other and from those of another run.
#[derive(Debug, Default)]
struct Numbers {
    /// Random keys of this run.
    keys: RandomState,
    /// Numbers given out.
    count: AtomicU64,
}

impl Numbers {
    /// Returns the next number.
    fn next(&self) -> u64 {
        self.keys
            .hash_one(self.count.fetch_add(1, Ordering::Relaxed))
    }
}

impl App {
    /// Brings a model, its engine, and the rules together.
    pub fn new(model: Model, engine: Client, policy: Policy) -> Self {
        let permits = policy.capacity.min(Semaphore::MAX_PERMITS);
        Self {
            model,
            engine,
            policy,
            metrics: Metrics::default(),
            open: Arc::new(Semaphore::new(permits)),
            numbers: Numbers::default(),
        }
    }

    /// Returns the model's name, limits, and tokenizer.
    pub const fn model(&self) -> &Model {
        &self.model
    }

    /// Refuses a request that this server must not answer.
    fn check(&self, path: &str, headers: &HeaderMap) -> Result<(), ApiError> {
        // Every browser sends the header, so its absence is no attack.
        let foreign = |host: &HeaderValue| !host.to_str().is_ok_and(names_this_machine);
        if self.policy.local_names_only && headers.get(header::HOST).is_some_and(foreign) {
            return Err(ApiError::new(
                StatusCode::FORBIDDEN,
                "without an API key, this server answers requests to `localhost` or a loopback \
                 address only",
            )
            .with_code("foreign_host"));
        }
        if path == "/health" {
            return Ok(());
        }
        let offered = headers
            .get(header::AUTHORIZATION)
            .map(HeaderValue::as_bytes);
        match &self.policy.key {
            Some(key) if !key.allows(offered) => Err(ApiError::new(
                StatusCode::UNAUTHORIZED,
                "a valid API key is needed, as `Authorization: Bearer KEY`",
            )
            .with_code("invalid_api_key")),
            _ => Ok(()),
        }
    }
}

/// Creates the routes.
pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/v1/models/{*name}", get(model))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .fallback(unknown_route)
        .method_not_allowed_fallback(wrong_method)
        .layer(middleware::from_fn_with_state(Arc::clone(&app), guard))
        .with_state(app)
}

/// Checks a request before its route sees it, and logs it without its content.
async fn guard(State(app): State<Arc<App>>, request: Request, next: Next) -> Response {
    let method = request.method().clone();
    // The query is left out: clients have been known to put secrets there.
    let path = request.uri().path().to_owned();
    let response = match app.check(&path, request.headers()) {
        Ok(()) => next.run(request).await,
        Err(error) => error.into_response(),
    };
    let status = response.status().as_u16();
    tracing::debug!(%method, path, status, "answered");
    response
}

/// Refuses a path that does not exist.
async fn unknown_route(request: Request) -> ApiError {
    let path = request.uri().path();
    ApiError::new(StatusCode::NOT_FOUND, format!("there is no `{path}` here"))
}

/// Refuses a method that a path does not have.
async fn wrong_method(request: Request) -> ApiError {
    let (method, path) = (request.method(), request.uri().path());
    ApiError::new(
        StatusCode::METHOD_NOT_ALLOWED,
        format!("`{path}` does not take {method} requests"),
    )
}

/// Tells whether the engine runs.
async fn health(State(app): State<Arc<App>>) -> Response {
    if app.engine.is_alive() {
        json_response(StatusCode::OK, &json!({"status": "ok"}))
    } else {
        ApiError::unavailable().into_response()
    }
}

/// Returns the counters.
async fn metrics(State(app): State<Arc<App>>) -> Response {
    let text = app.metrics.render(&app.engine.load());
    let mut response = text.into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    response
}

/// Describes the model the way the API does.
fn model_object(model: &Model) -> Value {
    json!({
        "id": model.name,
        "object": "model",
        "created": model.created,
        "owned_by": "local",
        "max_model_len": model.context,
    })
}

/// Lists the model.
async fn models(State(app): State<Arc<App>>) -> Response {
    let list = json!({"object": "list", "data": [model_object(&app.model)]});
    json_response(StatusCode::OK, &list)
}

/// Describes the model by its name.
///
/// A path that is no valid text names no model either.
async fn model(State(app): State<Arc<App>>, name: Result<Path<String>, PathRejection>) -> Response {
    if name.is_ok_and(|Path(name)| name == app.model.name) {
        json_response(StatusCode::OK, &model_object(&app.model))
    } else {
        ApiError::new(StatusCode::NOT_FOUND, "there is no model with this name")
            .with_code("model_not_found")
            .into_response()
    }
}

/// Continues texts.
async fn completions(State(app): State<Arc<App>>, request: Request) -> Response {
    generate::respond(app, Form::Completion, request).await
}

/// Answers conversations.
async fn chat_completions(State(app): State<Arc<App>>, request: Request) -> Response {
    generate::respond(app, Form::Chat, request).await
}

#[cfg(test)]
#[path = "api_tests.rs"]
mod tests;
