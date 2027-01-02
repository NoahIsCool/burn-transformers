//! Tests of the API key and of the browser guard.

use std::io::Write;

use super::*;

/// A key matches itself and nothing else, whatever the lengths.
#[test]
fn keys_match_exactly() {
    let key = ApiKey::new("  s3cret-key\n").unwrap();
    assert!(key.matches(b"s3cret-key"));
    let long = vec![b'a'; MAX_KEY_BYTES];
    for other in [
        &b""[..],
        b"s3cret-ke",
        b"s3cret-key ",
        b"s3cret-key\0",
        b"S3cret-key",
        b"x3cret-key",
        &long,
    ] {
        assert!(!key.matches(other), "{other:?}");
    }
    let longest = ApiKey::new(&"a".repeat(MAX_KEY_BYTES)).unwrap();
    assert!(longest.matches(&long));
    assert!(!longest.matches(&vec![b'a'; MAX_KEY_BYTES + 1]));
    assert!(!longest.matches(&vec![b'a'; MAX_KEY_BYTES - 1]));
}

/// Unusable keys are refused without quoting them.
#[test]
fn invalid_keys_are_refused_without_quoting_them() {
    for text in [
        "",
        " \n",
        "two words",
        "tab\tkey",
        "schlüssel",
        &"a".repeat(257),
    ] {
        let error = ApiKey::new(text).unwrap_err().to_string();
        assert!(error.contains("API key"), "{error}");
        assert!(text.trim().is_empty() || !error.contains(text.trim()));
    }
}

/// Debug output shows no part of the key.
#[test]
fn debug_output_hides_the_key() {
    let key = ApiKey::new("s3cret-key").unwrap();
    assert_eq!(format!("{key:?}"), "ApiKey(..)");
}

/// The header needs the bearer scheme, in any case, and the key.
#[test]
fn authorization_headers_need_the_bearer_scheme() {
    let key = ApiKey::new("s3cret").unwrap();
    for header in ["Bearer s3cret", "bearer s3cret", "BEARER  s3cret "] {
        assert!(key.allows(Some(header.as_bytes())), "{header}");
    }
    for header in [
        "",
        "s3cret",
        "Bearer",
        "Bearer ",
        "Basic s3cret",
        "Bearers3cret",
        "Bearer s3cre",
    ] {
        assert!(!key.allows(Some(header.as_bytes())), "{header}");
    }
    assert!(!key.allows(None));
}

/// Keys are read from a file, and problems name the file only.
#[test]
fn keys_are_read_from_files() {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    writeln!(file, "s3cret").unwrap();
    assert!(ApiKey::from_file(file.path()).unwrap().matches(b"s3cret"));
    write!(file, "{}", "a".repeat(100_000)).unwrap();
    assert!(ApiKey::from_file(file.path()).is_err());
    let missing = file.path().with_extension("missing");
    let error = ApiKey::from_file(&missing).unwrap_err().to_string();
    assert!(error.contains("missing"), "{error}");
}

/// Only names of the machine itself pass the browser guard.
#[test]
fn only_loopback_hosts_name_this_machine() {
    for host in [
        "localhost",
        "LocalHost:8080",
        "localhost.",
        "api.localhost:1",
        "127.0.0.1",
        "127.0.0.1:8080",
        "127.8.9.1:8080",
        "[::1]",
        "[::1]:8080",
    ] {
        assert!(names_this_machine(host), "{host}");
    }
    for host in [
        "",
        "example.com",
        "example.com:8080",
        "localhost.example.com",
        "notlocalhost",
        "127.0.0.1.example.com",
        "10.0.0.7:8080",
        "[::2]:8080",
        "[::1",
        "[::1]x",
        "::1",
    ] {
        assert!(!names_this_machine(host), "{host}");
    }
}
