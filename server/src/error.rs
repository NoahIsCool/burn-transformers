//! Failures: of the server as a whole, and of single requests.

use std::io;

use axum::{
    body::Body,
    http::{HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use serde_json::{Value, json};

/// Why the server could not start or had to stop.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ServerError {
    /// A flag, a variable, or the content of a named file is unusable.
    #[error("{0}")]
    Options(
        /// What is wrong.
        String,
    ),
    /// A file or a socket failed.
    #[error("{context}: {source}")]
    Io {
        /// What was being done.
        context: String,
        /// Error of the operating system.
        source: io::Error,
    },
    /// The model could not be loaded or prepared.
    #[error("{context}: {source}")]
    Model {
        /// What was being done.
        context: String,
        /// Error of the library.
        source: transformers::Error,
    },
    /// The engine's thread ended although nobody asked it to.
    #[error("the engine stopped unexpectedly")]
    EngineStopped,
}

/// Why a request was refused or failed, as the client learns it.
///
/// The JSON body has the shape that clients of the OpenAI API expect:
/// `{"error": {"message", "type", "param", "code"}}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    /// HTTP status.
    pub status: StatusCode,
    /// Explanation for people.
    pub message: String,
    /// What went wrong inside the server; for its log, never for the client.
    pub detail: Option<String>,
    /// Request field that caused the error, if it was one.
    pub parameter: Option<String>,
    /// Stable identifier for programs, where the API has one.
    pub code: Option<&'static str>,
}

impl ApiError {
    /// Creates an error without a field or an identifier.
    pub fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            detail: None,
            parameter: None,
            code: None,
        }
    }

    /// Refuses a request because of its content.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, message)
    }

    /// Refuses a request because of one field.
    pub fn field(name: &str, message: impl Into<String>) -> Self {
        Self {
            parameter: Some(name.into()),
            ..Self::invalid(message)
        }
    }

    /// Reports that all slots and the queue are full.
    pub fn busy() -> Self {
        Self::new(
            StatusCode::TOO_MANY_REQUESTS,
            "all slots are busy and the queue is full; try again later",
        )
        .with_code("queue_full")
    }

    /// Reports that the engine takes no more requests.
    pub fn unavailable() -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "the server is stopping; the request was not finished",
        )
    }

    /// Reports a failure that the client did not cause.
    ///
    /// The client learns only that it happened: the errors of a GPU backend
    /// quote file names of this machine and the text of whole kernels.
    pub fn internal(detail: impl Into<String>) -> Self {
        Self {
            detail: Some(detail.into()),
            ..Self::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "the server failed on this request; its log has the reason",
            )
        }
    }

    /// Adds a stable identifier.
    #[must_use]
    pub fn with_code(self, code: &'static str) -> Self {
        Self {
            code: Some(code),
            ..self
        }
    }

    /// Returns the kind of error in the API's own words.
    fn kind(&self) -> &'static str {
        match self.status {
            StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
            status if status.is_server_error() => "server_error",
            _ => "invalid_request_error",
        }
    }

    /// Returns the JSON body.
    pub fn body(&self) -> Value {
        json!({
            "error": {
                "message": self.message,
                "type": self.kind(),
                "param": self.parameter,
                "code": self.code,
            }
        })
    }
}

impl IntoResponse for ApiError {
    /// Sends the status and the JSON body.
    fn into_response(self) -> Response {
        let mut response = json_response(self.status, &self.body());
        let headers = response.headers_mut();
        match self.status {
            StatusCode::UNAUTHORIZED => {
                headers.insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
            }
            StatusCode::TOO_MANY_REQUESTS => {
                headers.insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
            }
            _ => {}
        }
        response
    }
}

/// Creates a response with a JSON body.
pub fn json_response(status: StatusCode, body: &Value) -> Response {
    let mut response = Response::new(Body::from(body.to_string()));
    *response.status_mut() = status;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    response
}

#[cfg(test)]
#[path = "error_tests.rs"]
mod tests;
