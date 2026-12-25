//! The thread that owns the model and the engine.
//!
//! The engine is synchronous, and one step of it can take a second on a slow
//! machine, so it must not run on the threads that serve connections. It gets
//! a thread of its own, which loads the model, tells whether that worked, and
//! then alternates between commands and steps until it is told to stop. An
//! idle engine waits for the next command without using the processor.
//!
//! # Events
//!
//! All requests of one [`Client::submit`] report to one channel, each event
//! with the position of its request. The channel has no limit of its own, so
//! a slow client never delays the engine; what can pile up in it is limited by
//! the number of tokens the requests may generate.
//!
//! # The end of the thread
//!
//! The thread ends when it is told to, when the engine's memory fails for
//! good, and when the engine panics, as backends do when a device is lost.
//! In every case the channels close, waiting requests learn that there will
//! be no answer, and [`Worker::ended`] tells the server.
//!
//! # Clients that leave
//!
//! Dropping a [`Submission`] is all it takes to cancel its requests: the
//! worker notices the closed channel before the next step, and before the next
//! submission, which may need the places. This covers clients that disconnect,
//! while their requests still wait as well as later, because the task that
//! serves a connection is dropped together with it.

use std::{
    collections::HashMap,
    ops::Deref,
    sync::{Arc, Mutex, PoisonError, mpsc as blocking},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use burn::tensor::backend::Backend;
use tokio::sync::{mpsc, oneshot};
use transformers::{
    CausalLanguageModel,
    serving::{Engine, EngineStatistics, Event, Request, RequestId, SubmitError},
};

use crate::ServerError;

/// Stack of the engine's thread, as large as a main thread's usually is.
const STACK_BYTES: usize = 8 << 20;

/// An event of one request, with the request's position in its submission.
type PlacedEvent = (usize, Event);

/// What the worker is told between two steps.
#[derive(Debug)]
enum Command {
    /// Accept all of these requests, or none.
    Submit {
        /// The requests.
        requests: Vec<Request>,
        /// Receives the engine's names for the requests, and their events.
        reply: oneshot::Sender<Result<Accepted, SubmitError>>,
    },
    /// End one request.
    Cancel(
        /// The engine's name for it.
        RequestId,
    ),
    /// End all requests and the thread.
    Stop,
}

/// The worker's answer to a submission it accepted.
#[derive(Debug)]
struct Accepted {
    /// The engine's names for the requests, in the order of submission.
    requests: Vec<RequestId>,
    /// Their events.
    events: mpsc::UnboundedReceiver<PlacedEvent>,
}

/// How much the engine has done and has to do.
#[derive(Debug, Clone, Copy, Default)]
pub struct Load {
    /// The engine's counters.
    pub statistics: EngineStatistics,
    /// Requests that occupy a slot.
    pub running: usize,
    /// Requests that wait for a slot.
    pub waiting: usize,
    /// Time spent in steps.
    pub busy: Duration,
}

/// Sends requests to the worker; any number of clones may exist.
#[derive(Debug, Clone)]
pub struct Client {
    /// The way to the worker.
    commands: mpsc::UnboundedSender<Command>,
    /// Written by the worker after every step.
    load: Arc<Mutex<Load>>,
}

/// Why the worker did not accept a submission.
#[derive(Debug)]
pub enum Refusal {
    /// The engine refused a request.
    Engine(
        /// The engine's reason.
        SubmitError,
    ),
    /// The worker has stopped.
    Stopped,
}

impl Client {
    /// Hands requests to the engine, which accepts all of them or none.
    ///
    /// # Errors
    ///
    /// Returns the engine's reason, or that the worker has stopped.
    pub async fn submit(&self, requests: Vec<Request>) -> Result<Submission, Refusal> {
        let (reply, answer) = oneshot::channel();
        self.commands
            .send(Command::Submit { requests, reply })
            .map_err(|_| Refusal::Stopped)?;
        let accepted = answer
            .await
            .map_err(|_| Refusal::Stopped)?
            .map_err(Refusal::Engine)?;
        Ok(Submission {
            requests: accepted.requests,
            events: accepted.events,
            commands: self.commands.clone(),
        })
    }

    /// Returns the state of the engine after its latest step.
    pub fn load(&self) -> Load {
        *self.load.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Returns whether the worker still takes commands.
    pub fn is_alive(&self) -> bool {
        !self.commands.is_closed()
    }

    /// Ends all requests without an answer, and the worker.
    pub fn stop(&self) {
        // A worker that is gone needs no command.
        let _ = self.commands.send(Command::Stop);
    }
}

/// Accepted requests; dropping it cancels those that are not finished.
#[derive(Debug)]
pub struct Submission {
    /// The engine's names for the requests.
    requests: Vec<RequestId>,
    /// Their events.
    events: mpsc::UnboundedReceiver<PlacedEvent>,
    /// The way to the worker.
    commands: mpsc::UnboundedSender<Command>,
}

impl Submission {
    /// Waits for the next event and the position of its request.
    ///
    /// Returns `None` when all requests have ended, or when the worker has.
    pub async fn next(&mut self) -> Option<PlacedEvent> {
        self.events.recv().await
    }

    /// Ends one request; events that are already on their way still arrive.
    pub fn cancel(&self, position: usize) {
        if let Some(&request) = self.requests.get(position) {
            let _ = self.commands.send(Command::Cancel(request));
        }
    }
}

/// The worker's thread.
#[derive(Debug)]
pub struct Worker {
    /// The thread.
    thread: JoinHandle<()>,
    /// Closed when the thread ends, however it ends.
    ended: oneshot::Receiver<()>,
}

impl Worker {
    /// Waits until the thread has ended.
    pub async fn ended(&mut self) {
        // Nothing is ever sent; the sender is dropped with the thread.
        let _ = (&mut self.ended).await;
    }

    /// Waits for the thread, which must have been told to stop.
    ///
    /// # Errors
    ///
    /// Returns [`ServerError::EngineStopped`] if it panicked.
    pub fn join(self) -> Result<(), ServerError> {
        self.thread.join().map_err(|_| ServerError::EngineStopped)
    }
}

/// Starts a thread that builds an engine and then serves it.
///
/// Returns when the engine is ready, together with whatever else `build`
/// returned. Building happens on the engine's own thread, because some
/// backends keep a stream of commands per thread.
///
/// # Errors
///
/// Returns the error of `build`, and [`ServerError::EngineStopped`] if it
/// panicked.
pub fn spawn<B, P, T, F>(build: F) -> Result<(Client, Worker, T), ServerError>
where
    B: Backend,
    P: Deref,
    P::Target: CausalLanguageModel<B>,
    T: Send + 'static,
    F: FnOnce() -> Result<(Engine<B, P>, T), ServerError> + Send + 'static,
{
    let (commands, received) = mpsc::unbounded_channel();
    let (ready, is_ready) = blocking::channel();
    let (alive, ended) = oneshot::channel::<()>();
    let load = Arc::new(Mutex::new(Load::default()));
    let client = Client {
        commands,
        load: Arc::clone(&load),
    };
    let thread = thread::Builder::new()
        .name("engine".into())
        .stack_size(STACK_BYTES)
        .spawn(move || {
            let _alive = alive;
            match build() {
                Ok((engine, extra)) => {
                    if ready.send(Ok(extra)).is_ok() {
                        serve(engine, received, &load);
                    }
                }
                Err(error) => {
                    // If the caller is gone, nobody can be told.
                    let _ = ready.send(Err(error));
                }
            }
        })
        .map_err(|source| ServerError::Io {
            context: "cannot start the engine's thread".into(),
            source,
        })?;
    let extra = is_ready.recv().map_err(|_| ServerError::EngineStopped)??;
    Ok((client, Worker { thread, ended }, extra))
}

/// Where the events of a request go.
#[derive(Debug)]
struct Listener {
    /// Position of the request in its submission.
    position: usize,
    /// Channel of the submission.
    events: mpsc::UnboundedSender<PlacedEvent>,
}

/// Alternates between commands and steps until told to stop.
fn serve<B, P>(
    mut engine: Engine<B, P>,
    mut commands: mpsc::UnboundedReceiver<Command>,
    load: &Mutex<Load>,
) where
    B: Backend,
    P: Deref,
    P::Target: CausalLanguageModel<B>,
{
    let mut listeners = HashMap::<RequestId, Listener>::new();
    let mut busy = Duration::ZERO;
    loop {
        // Wait only when there is nothing to compute.
        let mut next = if engine.is_idle() {
            match commands.blocking_recv() {
                Some(command) => Some(command),
                None => return,
            }
        } else {
            commands.try_recv().ok()
        };
        while let Some(command) = next {
            match command {
                Command::Submit { requests, reply } => {
                    cancel_abandoned(&mut engine, &mut listeners);
                    let accepted = submit(&mut engine, requests, &mut listeners);
                    // If the client left meanwhile, its channel is closed now.
                    let _ = reply.send(accepted);
                }
                Command::Cancel(request) => {
                    engine.cancel(request);
                    listeners.remove(&request);
                }
                Command::Stop => return,
            }
            next = commands.try_recv().ok();
        }
        cancel_abandoned(&mut engine, &mut listeners);
        if !engine.is_idle() {
            let start = Instant::now();
            let events = engine.step();
            busy += start.elapsed();
            for event in events {
                let request = event.request();
                let closes = event.closes();
                if let Some(listener) = listeners.get(&request) {
                    // A closed channel is noticed before the next step.
                    let _ = listener.events.send((listener.position, event));
                }
                if closes {
                    listeners.remove(&request);
                }
            }
            if let Some(error) = engine.failure() {
                tracing::error!(%error, "the engine's memory failed; the engine stops");
                return;
            }
        }
        *load.lock().unwrap_or_else(PoisonError::into_inner) = Load {
            statistics: engine.statistics(),
            running: engine.running(),
            waiting: engine.waiting(),
            busy,
        };
    }
}

/// Cancels every request whose events nobody will read any more.
fn cancel_abandoned<B, P>(engine: &mut Engine<B, P>, listeners: &mut HashMap<RequestId, Listener>)
where
    B: Backend,
    P: Deref,
    P::Target: CausalLanguageModel<B>,
{
    listeners.retain(|&request, listener| {
        let open = !listener.events.is_closed();
        if !open {
            engine.cancel(request);
        }
        open
    });
}

/// Submits all requests, or none if the engine refuses one of them.
fn submit<B, P>(
    engine: &mut Engine<B, P>,
    requests: Vec<Request>,
    listeners: &mut HashMap<RequestId, Listener>,
) -> Result<Accepted, SubmitError>
where
    B: Backend,
    P: Deref,
    P::Target: CausalLanguageModel<B>,
{
    let mut accepted = Vec::with_capacity(requests.len());
    for request in requests {
        match engine.submit(request) {
            Ok(request) => accepted.push(request),
            Err(error) => {
                for request in accepted {
                    engine.cancel(request);
                }
                return Err(error);
            }
        }
    }
    let (sender, events) = mpsc::unbounded_channel();
    for (position, &request) in accepted.iter().enumerate() {
        let events = sender.clone();
        listeners.insert(request, Listener { position, events });
    }
    Ok(Accepted {
        requests: accepted,
        events,
    })
}

#[cfg(test)]
#[path = "worker_tests.rs"]
mod tests;
