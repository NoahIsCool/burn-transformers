//! What goes into a serving engine and what comes out.
//!
//! A [`Request`] is a prompt with its own [`GenerationConfig`]; the engine
//! answers with a stream of [`Event`]s that carry the request's
//! [`RequestId`]. Every accepted request ends with exactly one closing event
//! ([`Event::closes`]), unless the caller cancels it.

use std::sync::Arc;

use crate::{Error, FinishReason, GenerationConfig};

/// Identifies one request of one engine.
///
/// Numbers are given in the order of submission and never repeat within an
/// engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RequestId(
    /// Requests that the engine accepted before this one.
    pub(crate) u64,
);

impl RequestId {
    /// Returns the number, for logs and maps outside the engine.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Which form of the loaded model computes a request.
///
/// This is the place for per-request changes of the model, such as a LoRA
/// adapter or activation steering. None exists yet, so [`Base`](Self::Base)
/// is the only variant. The engine already treats the variant as part of a
/// row's contents: a prompt is only reused between requests with equal
/// variants, because a state computed under one adapter is wrong under
/// another.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ModelVariant {
    /// The model as it was loaded.
    #[default]
    Base,
    /// Stands for any other form; only the tests have one.
    #[cfg(test)]
    Test(
        /// Tells the forms apart.
        u8,
    ),
}

/// One prompt to continue, with its own settings.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Request {
    /// Prompt token IDs; at least one.
    pub prompt: Vec<u32>,
    /// Sampling, penalties, seed, and stopping rules of this request.
    ///
    /// The engine produces the tokens that [`generate_causal`] produces for
    /// the same prompt and settings. [`GenerationConfig::pad_token_id`] is
    /// not used.
    ///
    /// [`generate_causal`]: crate::generate_causal
    pub generation: GenerationConfig,
    /// Per-request changes of the model.
    pub variant: ModelVariant,
}

impl Request {
    /// Creates a request to the model as it was loaded.
    #[must_use]
    pub fn new(prompt: Vec<u32>, generation: GenerationConfig) -> Self {
        Self {
            prompt,
            generation,
            variant: ModelVariant::Base,
        }
    }
}

/// Why an engine refused a request.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SubmitError {
    /// All slots are busy and the queue is full; try again later.
    #[error("the queue is full ({waiting} requests are waiting)")]
    QueueFull {
        /// Requests waiting at the time.
        waiting: usize,
    },
    /// The prompt and its continuation do not fit into one row.
    #[error(
        "a prompt of {prompt} tokens with up to {max_new_tokens} new tokens needs more than the {context} tokens a request can use"
    )]
    TooLong {
        /// Tokens of the prompt.
        prompt: usize,
        /// Requested limit of new tokens.
        max_new_tokens: usize,
        /// Tokens that one row holds.
        context: usize,
    },
    /// The prompt or a setting is invalid.
    #[error(transparent)]
    Invalid(
        /// What is wrong with it.
        #[from]
        Error,
    ),
    /// The engine takes no more requests; see
    /// [`Engine::failure`](super::Engine::failure).
    #[error("the serving engine stopped after its decode state failed: {0}")]
    Stopped(
        /// The error of the decode state.
        Arc<Error>,
    ),
}

/// Something that happened to a request during a step.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Event {
    /// The engine computed the first tokens of the request's prompt.
    Started {
        /// The request.
        request: RequestId,
        /// Leading prompt tokens that were copied from another request's
        /// state instead of being computed.
        reused_tokens: usize,
    },
    /// The request produced a token.
    Token {
        /// The request.
        request: RequestId,
        /// Zero-based position within the continuation.
        step: usize,
        /// Chosen vocabulary ID.
        token_id: u32,
        /// Natural-log probability after penalties and sampling truncation.
        log_probability: f64,
        /// Why the request is finished, on its last token.
        finish_reason: Option<FinishReason>,
    },
    /// The request ended without finishing.
    Failed {
        /// The request.
        request: RequestId,
        /// What went wrong; shared by all requests that ended for this reason.
        error: Arc<Error>,
    },
}

impl Event {
    /// Returns the request the event belongs to.
    #[must_use]
    pub const fn request(&self) -> RequestId {
        match self {
            Self::Started { request, .. }
            | Self::Token { request, .. }
            | Self::Failed { request, .. } => *request,
        }
    }

    /// Returns whether this is the request's last event.
    #[must_use]
    pub const fn closes(&self) -> bool {
        match self {
            Self::Started { .. } => false,
            Self::Token { finish_reason, .. } => finish_reason.is_some(),
            Self::Failed { .. } => true,
        }
    }
}
