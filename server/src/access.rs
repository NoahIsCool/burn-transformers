//! Who may use the server: the optional API key and the browser guard.
//!
//! # API key
//!
//! With a key, every request except `GET /health` must carry it as
//! `Authorization: Bearer KEY`. The comparison takes the same time whether the
//! first or the last byte differs, so response times do not reveal how much of
//! a guess was right. The key comes from a file or an environment variable,
//! never from the command line, where every user of the machine could read it
//! in the process list. [`ApiKey`] shows nothing of itself in debug output or
//! errors.
//!
//! # Browser guard
//!
//! A server on a loopback address without a key is reachable by any web page
//! that the user of the machine visits, in two ways. A page can send requests
//! to `http://127.0.0.1` directly; browsers let only "simple" requests through
//! without asking the server first, and the API refuses those because their
//! content type cannot be `application/json`. And a page can point its own
//! host name at `127.0.0.1` (DNS rebinding), which makes the server look like
//! part of the page's site. Such requests still name the page's host in the
//! `Host` header, so [`names_this_machine`] tells them apart.

use std::{fmt, fs::File, io::Read, net::IpAddr, path::Path};

use subtle::ConstantTimeEq;

use crate::ServerError;

/// Environment variable that may hold the API key.
pub const API_KEY_VARIABLE: &str = "TRANSFORMERS_SERVER_API_KEY";

/// Longest accepted API key in bytes.
const MAX_KEY_BYTES: usize = 256;

/// The secret that clients must send.
#[derive(Clone)]
pub struct ApiKey {
    /// The key, padded with zeros to a fixed length.
    padded: [u8; MAX_KEY_BYTES],
    /// Number of bytes of the key.
    length: usize,
}

impl fmt::Debug for ApiKey {
    /// Shows that there is a key, and nothing else about it.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("ApiKey(..)")
    }
}

impl ApiKey {
    /// Checks and stores a key; whitespace around it is ignored.
    ///
    /// # Errors
    ///
    /// Returns an error, which does not quote the key, unless the key has 1
    /// to 256 visible ASCII characters.
    pub fn new(key: &str) -> Result<Self, ServerError> {
        let key = key.trim().as_bytes();
        if key.is_empty() {
            return Err(ServerError::Options("the API key is empty".into()));
        }
        if key.len() > MAX_KEY_BYTES {
            return Err(ServerError::Options(format!(
                "the API key has more than {MAX_KEY_BYTES} characters"
            )));
        }
        if !key.iter().all(u8::is_ascii_graphic) {
            return Err(ServerError::Options(
                "the API key may contain visible ASCII characters only, without spaces".into(),
            ));
        }
        let mut padded = [0; MAX_KEY_BYTES];
        padded[..key.len()].copy_from_slice(key);
        Ok(Self {
            padded,
            length: key.len(),
        })
    }

    /// Reads a key from a file that holds nothing else.
    ///
    /// # Errors
    ///
    /// Returns an error when the file cannot be read or holds no valid key.
    pub fn from_file(path: &Path) -> Result<Self, ServerError> {
        let failed = |source| ServerError::Io {
            context: format!("cannot read the API key file {}", path.display()),
            source,
        };
        let mut text = String::new();
        // Enough for the longest key and some whitespace; a longer file is not a key.
        File::open(path)
            .map_err(failed)?
            .take(4 * MAX_KEY_BYTES as u64)
            .read_to_string(&mut text)
            .map_err(failed)?;
        Self::new(&text)
    }

    /// Returns whether a client offered this key.
    ///
    /// The time depends on the length of the offered bytes only.
    pub fn matches(&self, offered: &[u8]) -> bool {
        let mut padded = [0; MAX_KEY_BYTES];
        let copied = offered.len().min(MAX_KEY_BYTES);
        padded[..copied].copy_from_slice(&offered[..copied]);
        let same_bytes = self.padded.ct_eq(&padded);
        let same_length = (self.length as u64).ct_eq(&(offered.len() as u64));
        (same_bytes & same_length).into()
    }

    /// Returns whether an `Authorization` header offers this key.
    pub fn allows(&self, authorization: Option<&[u8]>) -> bool {
        /// Name of the scheme in lower case, with the space after it.
        const SCHEME: &[u8] = b"bearer ";
        authorization
            .and_then(|value| value.split_at_checked(SCHEME.len()))
            .is_some_and(|(scheme, key)| {
                scheme.eq_ignore_ascii_case(SCHEME) && self.matches(key.trim_ascii())
            })
    }
}

/// Returns whether a `Host` header names the machine itself.
///
/// These are `localhost`, names that end in `.localhost`, and loopback
/// addresses, each with or without a port.
pub fn names_this_machine(host: &str) -> bool {
    let name = if let Some(rest) = host.strip_prefix('[') {
        // `[::1]` or `[::1]:8080`.
        let Some((address, port)) = rest.split_once(']') else {
            return false;
        };
        if !(port.is_empty() || port.starts_with(':')) {
            return false;
        }
        address
    } else {
        host.split_once(':').map_or(host, |(name, _)| name)
    };
    if let Ok(address) = name.parse::<IpAddr>() {
        return address.is_loopback();
    }
    let name = name.strip_suffix('.').unwrap_or(name).to_ascii_lowercase();
    name == "localhost" || name.ends_with(".localhost")
}

#[cfg(test)]
#[path = "access_tests.rs"]
mod tests;
