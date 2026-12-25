//! Starting, running, and stopping the whole server.

use std::{env, ffi::OsStr, path::Path, sync::Arc, time::Duration};

use axum::serve::ListenerExt;
use tokio::{net::TcpListener, sync::watch};

use crate::{
    Options, ServerError,
    access::{API_KEY_VARIABLE, ApiKey},
    api::{self, App, Policy},
    backend,
    model::Model,
    worker::{Client, Worker},
};

/// Time for the last bytes of canceled answers to reach their clients.
const FAREWELL: Duration = Duration::from_secs(2);

/// A loaded model with a running engine, ready to serve.
#[derive(Debug)]
pub struct Service {
    /// What the routes need.
    app: Arc<App>,
    /// The way to the engine.
    client: Client,
    /// The engine's thread.
    worker: Worker,
}

impl Service {
    /// Loads the model that the options name and starts its engine.
    ///
    /// This takes as long as reading the weights, and blocks.
    ///
    /// # Errors
    ///
    /// Returns an error for unusable options and for a model that cannot be
    /// loaded.
    pub fn start(options: &Options, key: Option<ApiKey>) -> Result<Self, ServerError> {
        options.check()?;
        let policy = Policy {
            // With a key, a foreign page cannot do anything even if it reaches the server.
            local_names_only: key.is_none() && options.address.ip().is_loopback(),
            key,
            max_body: options.max_body,
            capacity: options.slots.saturating_add(options.queue),
        };
        if policy.key.is_none() && !options.address.ip().is_loopback() {
            tracing::warn!(
                address = %options.address,
                "no API key is set: everyone who can reach the address can use the server"
            );
        }
        let (client, worker, model) = backend::start(options)?;
        Ok(Self {
            app: Arc::new(App::new(model, client.clone(), policy)),
            client,
            worker,
        })
    }

    /// Returns what the server knows about its model.
    pub fn model(&self) -> &Model {
        self.app.model()
    }

    /// Answers requests on `listener` until `stop` is ready.
    ///
    /// Then no new connections are accepted, and running and waiting answers
    /// get the time `grace` to finish. What is left after that ends with an
    /// error.
    ///
    /// # Errors
    ///
    /// Returns [`ServerError::EngineStopped`] if the engine ends by itself,
    /// which also stops the server.
    pub async fn serve(
        self,
        listener: TcpListener,
        stop: impl Future<Output = ()>,
        grace: Duration,
    ) -> Result<(), ServerError> {
        let Self {
            app,
            client,
            mut worker,
        } = self;
        // Small parts of a stream must not wait for more to be sent with them.
        let listener = listener.tap_io(|connection| {
            if let Err(error) = connection.set_nodelay(true) {
                tracing::debug!(%error, "cannot turn off Nagle's algorithm");
            }
        });
        let (drain, mut draining) = watch::channel(false);
        let connections =
            axum::serve(listener, api::router(app)).with_graceful_shutdown(async move {
                // The sender lives until the connections are done.
                let _ = draining.wait_for(|&draining| draining).await;
            });
        let mut connections = tokio::spawn(connections.into_future());

        let engine_ended = tokio::select! {
            () = stop => false,
            () = worker.ended() => true,
        };
        drain.send_replace(true);
        if engine_ended {
            tracing::error!("the engine ended by itself; stopping the server");
        } else {
            tracing::info!(
                seconds = grace.as_secs(),
                "stopping; running answers may finish"
            );
            if tokio::time::timeout(grace, &mut connections).await.is_err() {
                tracing::warn!("some answers did not finish in time and are canceled");
            }
        }
        client.stop();
        // Connections that are already done return at once.
        if !connections.is_finished() {
            let _ = tokio::time::timeout(FAREWELL, &mut connections).await;
        }
        connections.abort();
        let joined = tokio::task::spawn_blocking(move || worker.join()).await;
        joined.map_err(|_| ServerError::EngineStopped)??;
        if engine_ended {
            Err(ServerError::EngineStopped)
        } else {
            Ok(())
        }
    }
}

/// Reads the API key from the file that the options name, or from the
/// environment.
///
/// # Errors
///
/// Returns an error for an unusable key, and if there are two.
pub fn api_key(options: &Options) -> Result<Option<ApiKey>, ServerError> {
    let variable = env::var_os(API_KEY_VARIABLE);
    key_from(options.api_key_file.as_deref(), variable.as_deref())
}

/// Reads the API key from a file or from the value of the variable.
///
/// # Errors
///
/// Returns an error for an unusable key, and if there are two.
fn key_from(file: Option<&Path>, variable: Option<&OsStr>) -> Result<Option<ApiKey>, ServerError> {
    match (file, variable) {
        (Some(_), Some(_)) => Err(ServerError::Options(format!(
            "both --api-key-file and {API_KEY_VARIABLE} are set; use one of them"
        ))),
        (Some(path), None) => ApiKey::from_file(path).map(Some),
        (None, Some(value)) => {
            let value = value.to_str().ok_or_else(|| {
                ServerError::Options(format!("{API_KEY_VARIABLE} is not valid UTF-8"))
            })?;
            ApiKey::new(value).map(Some)
        }
        (None, None) => Ok(None),
    }
}

#[cfg(test)]
#[path = "service_tests.rs"]
mod tests;
