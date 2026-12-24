//! An OpenAI-compatible HTTP server for one local checkpoint.
//!
//! The library `transformers` does the work: its
//! [`serving::Engine`](transformers::serving::Engine) computes many answers at
//! the same time and streams their tokens. This package puts HTTP in front of
//! it. It is a package of its own, so that the library does not depend on an
//! HTTP stack. `SERVING.md` in the library's repository describes how to use
//! it.
//!
//! # Parts
//!
//! - [`options`] is the command line and [`service`] the life of the server:
//!   start, serve, stop.
//! - [`backend`] and [`model`] load a checkpoint, and [`worker`] is the thread
//!   that owns it and runs the engine.
//! - [`access`] decides who may use the server, and [`api`] holds the routes.
//! - [`protocol`] understands requests, [`answer`] writes responses, and
//!   [`text`] turns tokens into text and finds stop strings.
//! - [`metrics`] counts, and [`error`] explains failures.
//!
//! # Privacy
//!
//! Prompts, answers, and keys are never logged. The log names routes, token
//! counts, and times.

#![deny(missing_docs)]
#![forbid(unsafe_code)]

pub mod access;
pub mod answer;
pub mod api;
pub mod backend;
pub mod error;
pub mod metrics;
pub mod model;
pub mod options;
pub mod protocol;
pub mod service;
pub mod text;
pub mod worker;

#[cfg(test)]
#[path = "../tests/support/client.rs"]
mod client;
#[cfg(test)]
mod faulty;
#[cfg(test)]
#[path = "../tests/support/fixture.rs"]
mod fixture;

pub use backend::Backend;
pub use error::{ApiError, ServerError};
pub use options::Options;
pub use service::Service;
