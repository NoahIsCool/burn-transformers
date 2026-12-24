//! Tests of the rules that every request must obey.

use super::*;
use crate::faulty;

/// An app with these rules; its engine is not used.
fn app(key: Option<&str>, local_names_only: bool) -> App {
    let (client, _worker) = faulty::start(1, 0);
    let policy = Policy {
        key: key.map(|key| ApiKey::new(key).unwrap()),
        local_names_only,
        max_body: 1,
        capacity: 1,
    };
    App::new(faulty::model(), client, policy)
}

/// Checks a request with these headers; returns the status of the refusal.
fn check(app: &App, path: &str, headers: &[(&'static str, &str)]) -> Result<(), u16> {
    let headers = headers
        .iter()
        .map(|(name, value)| (name.parse().unwrap(), HeaderValue::from_str(value).unwrap()))
        .collect();
    app.check(path, &headers)
        .map_err(|error| error.status.as_u16())
}

/// With a key, everything but the health check needs it.
#[test]
fn a_key_protects_every_route_but_one() {
    let app = app(Some("secret"), false);
    let right = ("authorization", "Bearer secret");
    let wrong = ("authorization", "Bearer secreT");
    for path in ["/v1/completions", "/v1/models", "/metrics", "/health/", "/"] {
        assert_eq!(check(&app, path, &[]), Err(401), "{path}");
        assert_eq!(check(&app, path, &[wrong]), Err(401), "{path}");
        assert_eq!(check(&app, path, &[right]), Ok(()), "{path}");
    }
    assert_eq!(check(&app, "/health", &[]), Ok(()));
}

/// Without a key, pages of other sites cannot reach a local server.
#[test]
fn foreign_host_names_are_refused() {
    let guarded = app(None, true);
    let foreign = ("host", "attacker.example:8080");
    for path in ["/v1/completions", "/health"] {
        assert_eq!(check(&guarded, path, &[foreign]), Err(403), "{path}");
        assert_eq!(check(&guarded, path, &[("host", "localhost:8080")]), Ok(()));
        assert_eq!(check(&guarded, path, &[("host", "[::1]:8080")]), Ok(()));
        assert_eq!(check(&guarded, path, &[]), Ok(()));
    }
    let open = app(None, false);
    assert_eq!(check(&open, "/v1/completions", &[foreign]), Ok(()));
}

/// Identifiers and seeds differ within a run and between runs.
#[test]
fn numbers_do_not_repeat() {
    let numbers = Numbers::default();
    let mut seen: Vec<u64> = (0..1000).map(|_| numbers.next()).collect();
    let other = Numbers::default();
    seen.extend((0..1000).map(|_| other.next()));
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), 2000);
}
