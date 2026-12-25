//! Lookup of the exceptions to the strict key check.
//!
//! A checkpoint may list millions of keys, and a family may except one name
//! per layer. Trying every exception for every key would then take minutes, so
//! the list is prepared once and every key costs one hash lookup and one
//! binary search.

use std::collections::HashSet;

use super::KeyMatcher;

/// One list of exceptions, prepared for lookups.
pub(super) struct Allowlist<'a> {
    /// Complete keys.
    exact: HashSet<&'a str>,
    /// Leading parts of keys in ascending order. None starts with another one.
    prefixes: Vec<&'a str>,
}

impl<'a> Allowlist<'a> {
    /// Prepares `matchers` and drops every prefix that a shorter one covers.
    pub(super) fn new(matchers: &'a [KeyMatcher]) -> Self {
        let mut exact = HashSet::new();
        let mut prefixes = Vec::new();
        for matcher in matchers {
            match matcher {
                KeyMatcher::Exact(key) => {
                    exact.insert(key.as_str());
                }
                KeyMatcher::Prefix(prefix) => prefixes.push(prefix.as_str()),
            }
        }
        // In ascending order, all extensions of a prefix directly follow it.
        prefixes.sort_unstable();
        prefixes.dedup_by(|next, kept| next.starts_with(*kept));
        Self { exact, prefixes }
    }

    /// Reports whether an exception selects `key`.
    ///
    /// Only one prefix has to be compared. Let `q` be a listed prefix of the
    /// key, and `p` the last listed prefix that is not greater than the key, so
    /// `q <= p <= key`. Every string between `q` and a string that starts with
    /// `q` starts with `q` itself. Thus `p` starts with `q`, and as no listed
    /// prefix starts with another one, `p = q`.
    pub(super) fn contains(&self, key: &str) -> bool {
        let not_greater = self.prefixes.partition_point(|prefix| *prefix <= key);
        let candidate = self.prefixes[..not_greater].last();
        self.exact.contains(key) || candidate.is_some_and(|prefix| key.starts_with(prefix))
    }
}

#[cfg(test)]
#[path = "allowlist_tests.rs"]
mod tests;
