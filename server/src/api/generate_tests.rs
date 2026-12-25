//! Tests of limits, refusals, and of failures while answers are computed.
//!
//! What a working model answers is tested from outside, in `tests/http.rs`.

use std::{net::SocketAddr, sync::mpsc as blocking};

use axum::body::Body;
use proptest::prelude::*;
use serde_json::json;
use tokio::{
    net::TcpListener,
    sync::{Semaphore, oneshot},
};

use super::*;
use crate::{
    api::{Policy, router},
    client::{Reply, get, post, send_json, soon},
    faulty::{self, FAIL, FOREVER, PANIC},
    worker::Worker,
};

/// A model of which only the limits matter.
fn model(context: usize, max_new_tokens: usize) -> Model {
    Model {
        context,
        max_new_tokens,
        ..faulty::model()
    }
}

/// Default limits give way to what fits, requested ones are kept or refused.
#[test]
fn token_limits_are_kept_or_refused() {
    let tiny = model(10, usize::MAX);
    let default = |tokens| MaxTokens::Default(tokens);
    // The last new token needs no room.
    assert_eq!(new_tokens(&tiny, default(usize::MAX), 1), Ok(10));
    assert_eq!(new_tokens(&tiny, default(usize::MAX), 10), Ok(1));
    assert_eq!(new_tokens(&tiny, default(4), 9), Ok(2));
    assert_eq!(new_tokens(&tiny, default(4), 1), Ok(4));
    // Prompts that do not fit are left to the engine, which explains it.
    assert_eq!(new_tokens(&tiny, default(4), 11), Ok(1));
    assert_eq!(new_tokens(&tiny, default(4), 500), Ok(1));
    assert_eq!(new_tokens(&tiny, MaxTokens::Requested(400), 1), Ok(400));

    let limited = model(10, 3);
    assert_eq!(new_tokens(&limited, default(usize::MAX), 1), Ok(3));
    assert_eq!(new_tokens(&limited, MaxTokens::Requested(3), 1), Ok(3));
    let refused = new_tokens(&limited, MaxTokens::Requested(4), 1).unwrap_err();
    assert_eq!(refused.parameter.as_deref(), Some("max_tokens"));
}

/// No request may ask for more answers than can ever be held.
#[test]
fn the_number_of_answers_is_limited() {
    assert_eq!(check_count(2, 3, 6), Ok(()));
    for (prompts, choices) in [(7, 1), (1, 7), (2, 4), (3, usize::MAX)] {
        let error = check_count(prompts, choices, 6).unwrap_err();
        assert_eq!(error.parameter.as_deref(), Some("n"));
        assert_eq!(error.status, 400);
    }
}

/// Every kind of refusal has the status that clients act upon.
#[test]
fn refusals_have_the_right_status() {
    let error = || transformers::Error::Generation("bad".into());
    let too_long = SubmitError::TooLong {
        prompt: 5,
        max_new_tokens: 6,
        context: 7,
    };
    for (refusal, status, code) in [
        (
            Refusal::Engine(SubmitError::QueueFull { waiting: 1 }),
            429,
            Some("queue_full"),
        ),
        (
            Refusal::Engine(too_long),
            400,
            Some("context_length_exceeded"),
        ),
        (Refusal::Engine(SubmitError::Invalid(error())), 400, None),
        (
            Refusal::Engine(SubmitError::Stopped(Arc::new(error()))),
            503,
            None,
        ),
        (Refusal::Stopped, 503, None),
    ] {
        let error = refused(refusal);
        assert_eq!(
            (error.status.as_u16(), error.code),
            (status, code),
            "{error:?}"
        );
    }
}

/// Reads a body with some headers; returns the status of a refusal.
async fn read(headers: &[(&str, &str)], body: &'static str, limit: usize) -> Result<Bytes, u16> {
    let mut request = axum::http::Request::builder();
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    let request = request.body(Body::from(body)).unwrap();
    read_body(request, limit)
        .await
        .map_err(|error| error.status.as_u16())
}

/// Only JSON of a limited size is read.
#[tokio::test]
async fn bodies_are_limited_and_typed() {
    let json = ("content-type", "application/json");
    assert_eq!(read(&[json], "{}", 2).await.unwrap(), "{}");
    let with_charset = ("content-type", "Application/JSON; charset=utf-8");
    assert!(read(&[with_charset], "{}", 2).await.is_ok());
    assert_eq!(read(&[json], "{} ", 2).await, Err(413));
    // An announced length is enough to refuse a body.
    let announced = ("content-length", "3");
    assert_eq!(read(&[json, announced], "", 2).await, Err(413));
    for other in [
        "text/plain",
        "application/x-www-form-urlencoded",
        "application/jsonp",
        "",
    ] {
        let refused = read(&[("content-type", other)], "{}", 2).await;
        assert_eq!(refused, Err(415), "{other}");
    }
    assert_eq!(read(&[], "{}", 2).await, Err(415));
}

/// A body that never ends does not hold a place forever.
#[tokio::test(start_paused = true)]
async fn slow_bodies_are_given_up() {
    let body = Body::from_stream(futures_util::stream::pending::<Result<Bytes, Infallible>>());
    let request = axum::http::Request::builder()
        .header("content-type", "application/json")
        .body(body)
        .unwrap();
    let error = read_body(request, 10).await.unwrap_err();
    assert_eq!(error.status, 408);
}

/// Work whose client has left keeps its permit until it is done.
#[tokio::test]
async fn abandoned_work_keeps_its_permit() {
    let permits = Arc::new(Semaphore::new(1));
    let permit = || Arc::clone(&permits).try_acquire_owned().ok();
    let (begun, has_begun) = oneshot::channel();
    let (finish, may_finish) = blocking::channel::<()>();
    let mut work = Box::pin(with_permit(permit(), move || {
        begun.send(()).unwrap();
        // Ends with an error if the test fails first.
        may_finish.recv()
    }));
    tokio::select! {
        _ = &mut work => panic!("the work waits for this test"),
        begun = soon(has_begun) => begun.unwrap(),
    }
    drop(work);
    assert_eq!(permits.available_permits(), 0);
    finish.send(()).unwrap();
    assert!(soon(permits.acquire()).await.is_ok());
    assert_eq!(permits.available_permits(), 1);

    // Work that ends in the usual way returns it, and a panic frees it.
    let (held, result) = with_permit(permit(), || 7).await.unwrap();
    assert_eq!((permits.available_permits(), result), (0, 7));
    drop(held);
    let error = with_permit::<()>(permit(), || panic!("injected panic")).await;
    assert_eq!(error.unwrap_err().status, 500);
    assert_eq!(permits.available_permits(), 1);
}

proptest! {
    /// Whatever the limits, a default never exceeds them and is never zero.
    #[test]
    fn default_limits_always_fit(
        context in 1..50_usize,
        most in 1..60_usize,
        wanted in 1..70_usize,
        prompt in 1..80_usize,
    ) {
        thread_local! {
            /// The tokenizer is loaded once; only the limits change.
            static MODEL: std::cell::RefCell<Model> = std::cell::RefCell::new(faulty::model());
        }
        let chosen = MODEL.with_borrow_mut(|model| {
            model.context = context;
            model.max_new_tokens = most;
            new_tokens(model, MaxTokens::Default(wanted), prompt)
        });
        let chosen = chosen.unwrap();
        prop_assert!(chosen >= 1 && chosen <= most && chosen <= wanted);
        // It fits whenever the prompt does.
        prop_assert!(prompt > context || prompt + chosen - 1 <= context);
    }
}

/// Serves the faulty model on a free port, with one slot and a queue of four.
async fn serve() -> (SocketAddr, Arc<App>, Worker) {
    let (client, worker) = tokio::task::spawn_blocking(|| faulty::start(1, 4))
        .await
        .unwrap();
    let policy = Policy {
        key: None,
        local_names_only: true,
        max_body: 1 << 20,
        capacity: 5,
    };
    let app = Arc::new(App::new(faulty::model(), client, policy));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let routes = router(Arc::clone(&app));
    tokio::spawn(axum::serve(listener, routes).into_future());
    (address, app, worker)
}

/// A request for tokens that the faulty model never chooses.
fn body(prompt: &[u32], max_tokens: usize, stream: bool) -> Value {
    json!({
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": stream,
        "logit_bias": {FAIL.to_string(): -100, PANIC.to_string(): -100},
    })
}

/// A failed model call is an error of the server, and the next request works.
#[tokio::test]
async fn failures_of_the_model_reach_the_client() {
    let (address, app, _worker) = serve().await;
    let reply = post(address, "/v1/completions", &body(&[FAIL], 3, false)).await;
    assert_eq!(reply.status, 500);
    let error = reply.json().await;
    assert_eq!(error["error"]["type"], "server_error");
    let message = error["error"]["message"].as_str().unwrap();
    assert!(message.contains("the server failed"), "{message}");

    let mut reply = post(address, "/v1/completions", &body(&[FAIL], 3, true)).await;
    // The status was sent before the failure.
    assert_eq!(reply.status, 200);
    let event = reply.event().await.unwrap().unwrap();
    assert!(event.contains("the server failed"), "{event}");
    // Nothing pretends that the answer is complete.
    assert_eq!(reply.event().await.unwrap(), None);

    let reply = post(address, "/v1/completions", &body(&[5], 3, false)).await;
    assert_eq!(reply.json().await["usage"]["completion_tokens"], 3);
    let metrics = app.metrics.render(&app.engine.load());
    assert!(metrics.contains("requests_total{outcome=\"failed\"} 2"));
    assert!(metrics.contains("requests_total{outcome=\"finished\"} 1"));
}

/// If the engine is lost, running and waiting requests end with an error, and
/// the server says that it is not healthy.
#[tokio::test]
async fn a_lost_engine_is_reported() {
    let (address, _app, mut worker) = serve().await;
    assert_eq!(get(address, "/health").await.status, 200);
    let mut running = post(address, "/v1/completions", &body(&[5], FOREVER, true)).await;
    assert!(running.event().await.unwrap().is_some());
    let waiting = send_json(address, "/v1/completions", &body(&[PANIC], 3, false)).await;
    drop(running);

    let reply = Reply::read(waiting).await;
    assert_eq!(reply.status, 503);
    soon(worker.ended()).await;
    assert_eq!(get(address, "/health").await.status, 503);
    let reply = post(address, "/v1/completions", &body(&[5], 3, false)).await;
    assert_eq!(reply.status, 503);
}
