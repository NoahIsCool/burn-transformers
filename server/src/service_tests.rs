//! Tests of how a server ends when its engine does.
//!
//! Starting, serving, and stopping are tested from outside, in `tests/http.rs`.

use clap::Parser;

use super::*;
use crate::{
    client::{post, soon},
    faulty::{self, PANIC},
};

/// When the engine is lost, the server ends with an error instead of staying
/// up without being of use.
#[tokio::test]
async fn a_lost_engine_ends_the_server() {
    let (client, worker) = tokio::task::spawn_blocking(|| faulty::start(1, 1))
        .await
        .unwrap();
    let policy = Policy {
        key: None,
        local_names_only: true,
        max_body: 1000,
        capacity: 2,
    };
    let app = Arc::new(App::new(faulty::model(), client.clone(), policy));
    let service = Service {
        app,
        client,
        worker,
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let never = std::future::pending::<()>();
    let server = tokio::spawn(service.serve(listener, never, Duration::from_secs(60)));
    let body = serde_json::json!({"prompt": [PANIC]});
    let reply = post(address, "/v1/completions", &body).await;
    assert_eq!(reply.status, 503);
    let result = soon(server).await.unwrap();
    assert!(matches!(result, Err(ServerError::EngineStopped)));
}

/// Options without a use are refused before the model is loaded.
#[test]
fn a_body_limit_of_zero_is_refused() {
    let options = Options::parse_from(["transformers-server", "/nowhere", "--max-body=0"]);
    let error = Service::start(&options, None).unwrap_err();
    assert!(error.to_string().contains("--max-body"), "{error}");
}

/// A key file is read, and a missing one is an error.
///
/// The variable is not set here: tests run at the same time in one process.
#[test]
fn keys_come_from_a_file() {
    let directory = tempfile::TempDir::new().unwrap();
    let path = directory.path().join("key");
    let flag = format!("--api-key-file={}", path.display());
    let options = Options::parse_from(["transformers-server", "/nowhere", &flag]);
    let error = api_key(&options).unwrap_err();
    assert!(error.to_string().contains("key"), "{error}");
    std::fs::write(&path, "secret\n").unwrap();
    assert!(api_key(&options).unwrap().unwrap().matches(b"secret"));
    let options = Options::parse_from(["transformers-server", "/nowhere"]);
    assert!(api_key(&options).unwrap().is_none());
}
