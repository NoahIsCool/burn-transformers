//! Tests of the JSON that answers become.
//!
//! How the engine's events become updates is tested over HTTP, because only a
//! running engine makes events.

use super::*;

/// An envelope whose identifier and time are known.
fn envelope(form: Form) -> Envelope {
    Envelope::new(form, 0xAB, 1_700_000_000, "tiny")
}

/// One token's report.
fn token(text: &str, log_probability: f64, offset: usize) -> TokenReport {
    TokenReport {
        text: text.into(),
        log_probability,
        offset,
    }
}

/// An update of the first answer.
fn update(text: &str, token: Option<TokenReport>, finish: Option<Finish>) -> Update {
    Update {
        choice: 0,
        text: text.into(),
        token,
        finish,
    }
}

/// Counts for one prompt of seven tokens.
const USAGE: Usage = Usage {
    prompt: 7,
    reused: 4,
    generated: 2,
};

/// A whole plain completion has the API's shape.
#[test]
fn whole_completions_have_the_shape_of_the_api() {
    let mut answer = Collected::new(true);
    answer.add(update("a", Some(token("a", -0.5, 0)), None));
    answer.add(update(
        "",
        Some(token("\u{FFFD}", -1.5, 1)),
        Some(Finish::Length),
    ));
    let response = envelope(Form::Completion).whole(&[answer], USAGE);
    assert_eq!(
        response,
        json!({
            "id": "cmpl-00000000000000ab",
            "object": "text_completion",
            "created": 1_700_000_000,
            "model": "tiny",
            "choices": [{
                "index": 0,
                "text": "a",
                "logprobs": {
                    "tokens": ["a", "\u{FFFD}"],
                    "token_logprobs": [-0.5, -1.5],
                    "top_logprobs": null,
                    "text_offset": [0, 1],
                },
                "finish_reason": "length",
            }],
            "usage": {
                "prompt_tokens": 7,
                "completion_tokens": 2,
                "total_tokens": 9,
                "prompt_tokens_details": {"cached_tokens": 4},
            },
        })
    );
}

/// A whole chat answer has the API's shape.
#[test]
fn whole_chat_answers_have_the_shape_of_the_api() {
    let mut first = Collected::new(true);
    first.add(update("é", Some(token("é", -0.25, 0)), None));
    first.add(update("", None, Some(Finish::Stop)));
    let mut second = Collected::new(false);
    second.add(update("x", None, Some(Finish::Length)));
    let response = envelope(Form::Chat).whole(&[first, second], USAGE);
    assert_eq!(response["id"], "chatcmpl-00000000000000ab");
    assert_eq!(response["object"], "chat.completion");
    assert_eq!(
        response["choices"],
        json!([
            {
                "index": 0,
                "message": {"role": "assistant", "content": "é", "refusal": null},
                "logprobs": {
                    "content": [
                        {"token": "é", "logprob": -0.25, "bytes": [195, 169], "top_logprobs": []},
                    ],
                    "refusal": null,
                },
                "finish_reason": "stop",
            },
            {
                "index": 1,
                "message": {"role": "assistant", "content": "x", "refusal": null},
                "logprobs": null,
                "finish_reason": "length",
            },
        ])
    );
}

/// The parts of a chat stream have the API's shape.
#[test]
fn chat_streams_have_the_shape_of_the_api() {
    let envelope = envelope(Form::Chat);
    let beginning = envelope.beginning(1, false).unwrap();
    assert_eq!(beginning["object"], "chat.completion.chunk");
    assert_eq!(
        beginning["choices"],
        json!([{
            "index": 1,
            "delta": {"role": "assistant", "content": ""},
            "logprobs": null,
            "finish_reason": null,
        }])
    );
    assert!(beginning.get("usage").is_none());
    let part = envelope.update(&update("hi", None, None), true).unwrap();
    assert_eq!(part["choices"][0]["delta"], json!({"content": "hi"}));
    assert_eq!(part["usage"], Value::Null);
    assert!(part.get("usage").is_some());
    let end = envelope
        .update(&update("", None, Some(Finish::Stop)), false)
        .unwrap();
    assert_eq!(end["choices"][0]["delta"], json!({}));
    assert_eq!(end["choices"][0]["finish_reason"], "stop");
    let counts = envelope.counts(USAGE);
    assert_eq!(counts["choices"], json!([]));
    assert_eq!(counts["usage"]["total_tokens"], 9);
}

/// The parts of a plain stream have the API's shape, and empty ones are left out.
#[test]
fn completion_streams_have_the_shape_of_the_api() {
    let envelope = envelope(Form::Completion);
    assert_eq!(envelope.beginning(0, true), None);
    assert_eq!(envelope.update(&update("", None, None), true), None);
    let part = envelope.update(&update("", Some(token("\u{FFFD}", -2.0, 3)), None), false);
    assert_eq!(
        part.unwrap()["choices"],
        json!([{
            "index": 0,
            "text": "",
            "logprobs": {
                "tokens": ["\u{FFFD}"],
                "token_logprobs": [-2.0],
                "top_logprobs": null,
                "text_offset": [3],
            },
            "finish_reason": null,
        }])
    );
}

/// Bytes are reported only where the text says what they are.
#[test]
fn bytes_of_incomplete_characters_are_unknown() {
    let whole = probabilities(Form::Chat, &[token("é", -1.0, 0)]);
    assert_eq!(whole["content"][0]["bytes"], json!([195, 169]));
    let part = probabilities(Form::Chat, &[token("\u{FFFD}", -1.0, 0)]);
    assert_eq!(part["content"][0]["bytes"], Value::Null);
}
