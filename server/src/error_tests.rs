//! Tests of the error bodies.

use super::*;

/// The body names the field and the identifier, and the kind follows the status.
#[test]
fn bodies_have_the_shape_of_the_api() {
    let error = ApiError::field("temperature", "must be a number");
    assert_eq!(
        error.body(),
        json!({"error": {
            "message": "must be a number",
            "type": "invalid_request_error",
            "param": "temperature",
            "code": null,
        }})
    );
    let kinds = [
        (ApiError::busy(), "rate_limit_error", json!("queue_full")),
        (ApiError::unavailable(), "server_error", Value::Null),
        (ApiError::internal("x"), "server_error", Value::Null),
        (ApiError::invalid("x"), "invalid_request_error", Value::Null),
    ];
    for (error, kind, code) in kinds {
        let body = error.body();
        assert_eq!(
            (&body["error"]["type"], &body["error"]["code"]),
            (&json!(kind), &code)
        );
    }
}

/// What went wrong inside the server stays out of the answer.
#[test]
fn internal_details_are_kept_from_the_client() {
    let error = ApiError::internal("cannot open /home/me/kernel.h");
    assert_eq!(error.status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(!error.body().to_string().contains("kernel.h"));
    assert_eq!(
        error.detail.as_deref(),
        Some("cannot open /home/me/kernel.h")
    );
}

/// Responses carry the headers that tell a client how to go on.
#[test]
fn responses_carry_status_and_headers() {
    let busy = ApiError::busy().into_response();
    assert_eq!(busy.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(busy.headers()[header::RETRY_AFTER], "1");
    assert_eq!(busy.headers()[header::CONTENT_TYPE], "application/json");
    let unauthorized = ApiError::new(StatusCode::UNAUTHORIZED, "no").into_response();
    assert_eq!(unauthorized.headers()[header::WWW_AUTHENTICATE], "Bearer");
    let invalid = ApiError::invalid("no").into_response();
    assert!(!invalid.headers().contains_key(header::RETRY_AFTER));
}
