//! Continuous batching: many generation requests on one model at the same time.
//!
//! [`generate_causal`](crate::generate_causal) takes a fixed batch and runs it
//! to the end. A server cannot work like that: requests arrive at any time,
//! have prompts and answers of very different lengths, and share the model.
//! An [`Engine`] keeps one preallocated decode state and lets requests join
//! and leave it between two steps. In every step each running request
//! receives its next token, and part of the remaining work is spent on new
//! prompts.
//!
//! # The contract
//!
//! Every request gets the tokens that `generate_causal` gives it alone, with
//! the same prompt, settings, and seed, whatever else the engine is doing.
//! Batching changes the shapes of the matrix products and with them the
//! rounding of the last bits, so the scores agree up to that rounding; a
//! token could differ only where two candidates are that close. The tests
//! hold every architecture family to this contract for random arrivals,
//! prompt lengths, slot counts, chunk sizes, and settings.
//!
//! # Parts
//!
//! - `plan` and `scheduler` decide on integers and token lists alone what to
//!   compute. They know nothing about tensors, and their properties are
//!   testable (and provable) by themselves.
//! - `selection` turns the scores of unrelated requests into tokens with one
//!   device read per step.
//! - `device` notices work that a GPU backend loses without an error.
//! - `engine` runs the plans on any
//!   [`CausalLanguageModel`](crate::CausalLanguageModel) through the row
//!   operations of its [`DecodeState`](crate::DecodeState).
//!
//! # Prompt reuse
//!
//! The state after a prompt depends on its tokens only, so requests that
//! begin alike (a system prompt, the earlier turns of a conversation, several
//! answers to one question) share the work: the later one starts from a copy
//! of the earlier one's row. Copying is far cheaper than computing, and
//! [`Event::Started`] reports how much was copied.
//!
//! Recurrent layers and sliding windows forget earlier states. For models that
//! have them, the engine keeps copies in free rows: of the state after each
//! prompt, and of the states where prompts were seen to part. See
//! [`EngineConfig::spare_rows`].

mod device;
mod engine;
mod plan;
mod request;
mod scheduler;
mod selection;
#[cfg(test)]
mod test_support;

pub use device::DeviceWatch;
pub use engine::{Engine, EngineConfig, EngineStatistics};
pub use request::{Event, ModelVariant, Request, RequestId, SubmitError};
