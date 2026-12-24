//! The program: options, log, listener, signals.

use std::process::ExitCode;

use clap::Parser;
use tokio::{net::TcpListener, runtime};
use transformers_server::{Options, ServerError, Service, service::api_key};

/// Threads that serve connections; they only pass data on.
const CONNECTION_THREADS: usize = 2;

/// Runs the server until a signal arrives.
fn main() -> ExitCode {
    let options = Options::parse();
    tracing_subscriber::fmt()
        .with_max_level(options.log.filter())
        .with_writer(std::io::stderr)
        .with_target(false)
        .init();
    match run(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            tracing::error!("{error}");
            ExitCode::FAILURE
        }
    }
}

/// Binds the address, loads the model, and serves.
///
/// The address comes first: if it is taken, that is known at once, and not
/// after a large model was read. Clients that connect meanwhile wait.
fn run(options: &Options) -> Result<(), ServerError> {
    let key = api_key(options)?;
    let runtime = runtime::Builder::new_multi_thread()
        .worker_threads(CONNECTION_THREADS)
        .enable_all()
        .build()
        .map_err(|source| ServerError::Io {
            context: "cannot start the runtime".into(),
            source,
        })?;
    let failed = |source| ServerError::Io {
        context: format!("cannot listen on {}", options.address),
        source,
    };
    let listener = runtime
        .block_on(TcpListener::bind(options.address))
        .map_err(failed)?;
    let address = listener.local_addr().map_err(failed)?;
    let service = Service::start(options, key)?;
    let result = runtime.block_on(async {
        // Before the announcement, so that a signal is never missed after it.
        let stop = stop_signal()?;
        tracing::info!("listening on http://{address}");
        service.serve(listener, stop, options.grace_period()).await
    });
    // Connections of clients that do not read their answers end here.
    runtime.shutdown_background();
    result
}

/// Returns a future that is ready at the first signal to stop.
///
/// A second signal ends the program at once.
#[cfg(unix)]
fn stop_signal() -> Result<impl Future<Output = ()>, ServerError> {
    use tokio::signal::unix::{Signal, SignalKind, signal};

    /// Waits for either signal.
    async fn either(interrupt: &mut Signal, terminate: &mut Signal) {
        tokio::select! {
            _ = interrupt.recv() => {}
            _ = terminate.recv() => {}
        }
    }

    let failed = |source| ServerError::Io {
        context: "cannot listen for signals".into(),
        source,
    };
    let mut interrupt = signal(SignalKind::interrupt()).map_err(failed)?;
    let mut terminate = signal(SignalKind::terminate()).map_err(failed)?;
    Ok(async move {
        either(&mut interrupt, &mut terminate).await;
        tokio::spawn(async move {
            either(&mut interrupt, &mut terminate).await;
            tracing::warn!("stopped at once by a second signal");
            std::process::exit(1);
        });
    })
}

/// Returns a future that is ready at the first Ctrl-C.
///
/// A second one ends the program at once.
#[cfg(not(unix))]
fn stop_signal() -> Result<impl Future<Output = ()>, ServerError> {
    Ok(async {
        // Without signals, only the end of the engine stops the server.
        if tokio::signal::ctrl_c().await.is_err() {
            std::future::pending::<()>().await;
        }
        tokio::spawn(async {
            if tokio::signal::ctrl_c().await.is_ok() {
                std::process::exit(1);
            }
        });
    })
}
