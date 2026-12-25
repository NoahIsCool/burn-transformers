//! Tests of the engine's thread with a tiny model that can fail.

use super::*;
use crate::{
    client::soon,
    faulty::{FAIL, FOREVER, Faulty, PANIC, TestBackend, request, start, wait_for},
};

/// Counts the tokens of each request until all have ended; `None` if one failed.
async fn count_tokens(submission: &mut Submission, requests: usize) -> Vec<Option<usize>> {
    let mut counts = vec![Some(0); requests];
    let mut open = requests;
    while open > 0 {
        let (position, event) = soon(submission.next()).await.expect("the worker is alive");
        open -= usize::from(event.closes());
        match event {
            Event::Token { .. } => *counts[position].as_mut().unwrap() += 1,
            Event::Failed { .. } => counts[position] = None,
            _ => {}
        }
    }
    counts
}

/// Requests of one submission report under their positions, and the load follows.
#[tokio::test]
async fn submissions_are_answered_and_counted() {
    let (client, worker) = start(2, 4);
    let requests = vec![
        request(&[5, 6], 3),
        request(&[7], 5),
        request(&[8, 9, 10], 1),
    ];
    let mut submission = client.submit(requests).await.unwrap();
    assert_eq!(
        count_tokens(&mut submission, 3).await,
        [Some(3), Some(5), Some(1)]
    );
    let load = wait_for(&client, |load| load.running + load.waiting == 0).await;
    assert_eq!(load.statistics.generated_tokens, 9);
    assert_eq!(load.statistics.prompt_tokens, 6);
    assert!(load.busy > Duration::ZERO);
    assert!(soon(submission.next()).await.is_none());
    client.stop();
    worker.join().unwrap();
}

/// If one request of a submission is refused, none of it runs.
#[tokio::test]
async fn submissions_are_accepted_whole_or_not_at_all() {
    let (client, _worker) = start(1, 1);
    let refusal = client.submit(vec![request(&[5], 2); 3]).await.unwrap_err();
    assert!(
        matches!(refusal, Refusal::Engine(SubmitError::QueueFull { .. })),
        "{refusal:?}"
    );
    let invalid = vec![request(&[5], 2), request(&[], 2)];
    let refusal = client.submit(invalid).await.unwrap_err();
    assert!(
        matches!(refusal, Refusal::Engine(SubmitError::Invalid(_))),
        "{refusal:?}"
    );
    let mut accepted = client.submit(vec![request(&[5], 2); 2]).await.unwrap();
    assert_eq!(count_tokens(&mut accepted, 2).await, [Some(2), Some(2)]);
}

/// A client that does not read its events delays nobody.
#[tokio::test]
async fn unread_events_do_not_delay_the_engine() {
    let (client, _worker) = start(1, 4);
    let mut unread = client.submit(vec![request(&[5], 500)]).await.unwrap();
    // There is one slot, so this one runs after all of the first.
    let mut other = client.submit(vec![request(&[6], 2)]).await.unwrap();
    assert_eq!(count_tokens(&mut other, 1).await, [Some(2)]);
    assert_eq!(count_tokens(&mut unread, 1).await, [Some(500)]);
}

/// A client that leaves frees its slot and its places in the queue.
#[tokio::test]
async fn dropping_a_submission_cancels_its_requests() {
    let (client, _worker) = start(1, 4);
    let mut submission = client
        .submit(vec![request(&[5], FOREVER); 3])
        .await
        .unwrap();
    // It runs, and the other two wait.
    assert!(soon(submission.next()).await.is_some());
    let load = wait_for(&client, |load| load.running == 1).await;
    assert_eq!(load.waiting, 2);
    drop(submission);
    let load = wait_for(&client, |load| load.running + load.waiting == 0).await;
    assert!(load.statistics.generated_tokens < FOREVER as u64);
    let mut next = client.submit(vec![request(&[6], 2)]).await.unwrap();
    assert_eq!(count_tokens(&mut next, 1).await, [Some(2)]);
}

/// Whoever comes right after a client left can have its places.
#[tokio::test]
async fn abandoned_places_are_free_at_once() {
    let (client, _worker) = start(1, 1);
    // One request runs and one waits, so there is no place for another.
    let mut full = client
        .submit(vec![request(&[5], FOREVER); 2])
        .await
        .unwrap();
    assert!(soon(full.next()).await.is_some());
    let refusal = client.submit(vec![request(&[6], 2)]).await.unwrap_err();
    assert!(
        matches!(refusal, Refusal::Engine(SubmitError::QueueFull { .. })),
        "{refusal:?}"
    );
    for _ in 0..20 {
        drop(full);
        full = client
            .submit(vec![request(&[6], FOREVER); 2])
            .await
            .expect("both places are free");
    }
}

/// One canceled request does not disturb the others of its submission.
#[tokio::test]
async fn single_requests_can_be_canceled() {
    let (client, _worker) = start(2, 2);
    let requests = vec![request(&[5], FOREVER), request(&[6], 40)];
    let mut submission = client.submit(requests).await.unwrap();
    submission.cancel(0);
    submission.cancel(7);
    let mut second = 0;
    while let Some((position, _)) = soon(submission.next()).await {
        second += usize::from(position == 1);
    }
    // Its start and forty tokens; the channel closed although the first never ended.
    assert_eq!(second, 41);
    assert!(client.load().statistics.generated_tokens < FOREVER as u64);
}

/// A failed model call ends its own request, and the worker goes on.
#[tokio::test]
async fn failures_end_their_own_requests() {
    let (client, _worker) = start(1, 4);
    let requests = vec![request(&[5], 2), request(&[FAIL], 2), request(&[6], 3)];
    let mut submission = client.submit(requests).await.unwrap();
    assert_eq!(
        count_tokens(&mut submission, 3).await,
        [Some(2), None, Some(3)]
    );
    assert!(client.is_alive());
}

/// When the engine panics, waiting clients learn it and nobody waits forever.
#[tokio::test]
async fn a_panic_ends_the_worker_and_is_noticed() {
    let (client, mut worker) = start(1, 4);
    let requests = vec![request(&[PANIC], 2), request(&[5], 2)];
    let mut submission = client.submit(requests).await.unwrap();
    assert!(soon(submission.next()).await.is_none());
    soon(worker.ended()).await;
    assert!(!client.is_alive());
    let refusal = client.submit(vec![request(&[5], 2)]).await.unwrap_err();
    assert!(matches!(refusal, Refusal::Stopped));
    assert!(matches!(worker.join(), Err(ServerError::EngineStopped)));
}

/// Stopping ends running requests without an answer.
#[tokio::test]
async fn stopping_ends_running_requests() {
    let (client, mut worker) = start(1, 4);
    let mut submission = client.submit(vec![request(&[5], FOREVER)]).await.unwrap();
    client.stop();
    while soon(submission.next()).await.is_some() {}
    soon(worker.ended()).await;
    worker.join().unwrap();
}

/// An engine that cannot be built is reported to whoever wanted it.
#[test]
fn failures_while_building_are_returned() {
    /// Starts a worker whose engine is built by `build`.
    fn attempt(
        build: impl FnOnce() -> Result<(Engine<TestBackend, Box<Faulty<TestBackend>>>, ()), ServerError>
        + Send
        + 'static,
    ) -> ServerError {
        spawn(build).expect_err("there is no engine")
    }
    let error = attempt(|| Err(ServerError::Options("no model".into())));
    assert_eq!(error.to_string(), "no model");
    let error = attempt(|| panic!("injected panic"));
    assert!(matches!(error, ServerError::EngineStopped));
}
