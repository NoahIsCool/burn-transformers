//! Tests of the request parser: every field, its errors, and what is refused.

use serde_json::json;

use super::*;

/// Tokens of the test vocabulary.
const VOCABULARY: usize = 100;

/// A checkpoint that says nothing about generation.
fn silent() -> GenerationConfig {
    GenerationConfig {
        eos_token_ids: vec![2],
        ..Default::default()
    }
}

/// A checkpoint that asks for sampling, as many chat models do.
fn sampling() -> GenerationConfig {
    GenerationConfig {
        strategy: SamplingStrategy::Sample,
        temperature: 0.6,
        top_k: Some(20),
        top_p: Some(0.95),
        repetition_penalty: 1.05,
        min_new_tokens: 3,
        ..silent()
    }
}

/// The context of a request to a model called `tiny`.
fn context(defaults: &GenerationConfig) -> Context<'_> {
    Context {
        model_name: "tiny",
        defaults,
        vocabulary_size: VOCABULARY,
        seed: 77,
    }
}

/// Reads the fields of a JSON object.
fn fields(value: Value) -> Fields {
    Fields::parse(value.to_string().as_bytes()).unwrap()
}

/// Parses a plain completion against a silent checkpoint, with a prompt added.
fn completion(mut value: Value) -> Result<CompletionRequest, ApiError> {
    if value.get("prompt").is_none() {
        value["prompt"] = json!("x");
    }
    CompletionRequest::parse(fields(value), context(&silent()))
}

/// Parses a chat request against a silent checkpoint, with a message added.
fn chat(mut value: Value) -> Result<ChatRequest, ApiError> {
    if value.get("messages").is_none() {
        value["messages"] = json!([{"role": "user", "content": "x"}]);
    }
    ChatRequest::parse(fields(value), context(&silent()))
}

/// Without fields, the API's defaults and the checkpoint's settings apply.
#[test]
fn absent_fields_have_the_documented_defaults() {
    let settings = completion(json!({})).unwrap().settings;
    assert_eq!(settings.max_tokens, MaxTokens::Default(16));
    assert_eq!((settings.choices, settings.stream), (1, false));
    assert!(!settings.include_usage && !settings.log_probabilities);
    assert!(settings.stop.is_empty());
    // The API samples with temperature 1 unless told otherwise.
    assert_eq!(settings.generation.strategy, SamplingStrategy::Sample);
    assert_eq!(settings.generation.temperature, 1.0);
    assert_eq!(settings.generation.seed, 77);
    assert_eq!(settings.generation.eos_token_ids, [2]);
    assert_eq!(
        chat(json!({})).unwrap().settings.max_tokens,
        MaxTokens::Default(usize::MAX)
    );

    let defaults = sampling();
    let request =
        CompletionRequest::parse(fields(json!({"prompt": "x"})), context(&defaults)).unwrap();
    let expected = GenerationConfig {
        seed: 77,
        max_new_tokens: 3,
        ..defaults
    };
    assert_eq!(request.settings.generation, expected);
}

/// Every setting reaches the library's field, over the checkpoint's own.
#[test]
fn settings_reach_the_library() {
    let defaults = sampling();
    let request = json!({
        "model": "tiny",
        "prompt": [5, 6],
        "max_tokens": 9,
        "temperature": 0.25,
        "top_p": 0.5,
        "top_k": 7,
        "min_p": 0.125,
        "repetition_penalty": 1.5,
        "presence_penalty": -0.5,
        "frequency_penalty": 2.0,
        "logit_bias": {"4": -100, "99": 1.5},
        "seed": -1,
        "stop": ["a", "b"],
        "n": 3,
        "best_of": 3,
        "stream": true,
        "stream_options": {"include_usage": true},
        "ignore_eos": true,
        "logprobs": 0,
        "user": "someone",
        "suffix": null,
        "echo": false,
    });
    let request = CompletionRequest::parse(fields(request), context(&defaults)).unwrap();
    assert_eq!(request.prompts, Prompts::Tokens(vec![vec![5, 6]]));
    let settings = request.settings;
    assert_eq!(settings.max_tokens, MaxTokens::Requested(9));
    assert_eq!(settings.stop, ["a", "b"]);
    assert_eq!(settings.choices, 3);
    assert!(settings.stream && settings.include_usage && settings.log_probabilities);
    let expected = GenerationConfig {
        temperature: 0.25,
        top_p: Some(0.5),
        top_k: Some(7),
        min_p: Some(0.125),
        repetition_penalty: 1.5,
        presence_penalty: -0.5,
        frequency_penalty: 2.0,
        logit_bias: BTreeMap::from([(4, -100.0), (99, 1.5)]),
        seed: u64::MAX,
        eos_token_ids: Vec::new(),
        max_new_tokens: 3,
        ..defaults
    };
    assert_eq!(settings.generation, expected);
}

/// Temperature 0 is greedy search, and other forms of "no limit" turn filters off.
#[test]
fn special_values_have_their_usual_meaning() {
    let defaults = sampling();
    let parse = |value: Value| {
        let mut value = value;
        value["prompt"] = json!("x");
        CompletionRequest::parse(fields(value), context(&defaults))
            .unwrap()
            .settings
            .generation
    };
    assert_eq!(
        parse(json!({"temperature": 0})).strategy,
        SamplingStrategy::Greedy
    );
    assert_eq!(parse(json!({"temperature": 0.0})).temperature, 1.0);
    for no_limit in [-1, 0, 100, 5000] {
        assert_eq!(parse(json!({"top_k": no_limit})).top_k, None, "{no_limit}");
    }
    assert_eq!(parse(json!({"top_k": 99})).top_k, Some(99));
    // `null` is the same as leaving a field out.
    assert_eq!(
        parse(json!({"temperature": null, "top_k": null})),
        parse(json!({}))
    );
}

/// A prompt may have any of the API's four forms.
#[test]
fn prompts_have_four_forms() {
    let prompts =
        |value: Value| completion(json!({"prompt": value})).map(|request| request.prompts);
    assert_eq!(prompts(json!("a")), Ok(Prompts::Texts(vec!["a".into()])));
    assert_eq!(
        prompts(json!(["a", "b"])),
        Ok(Prompts::Texts(vec!["a".into(), "b".into()]))
    );
    assert_eq!(
        prompts(json!([1, 2])),
        Ok(Prompts::Tokens(vec![vec![1, 2]]))
    );
    assert_eq!(
        prompts(json!([[1], [2, 3]])),
        Ok(Prompts::Tokens(vec![vec![1], vec![2, 3]]))
    );
    for wrong in [
        json!(1),
        json!({}),
        json!([]),
        json!([1, "a"]),
        json!(["a", 1]),
        json!([[1], "a"]),
        json!([1.5]),
        json!([-1]),
        json!([5_000_000_000_u64]),
        json!([null]),
    ] {
        let error = prompts(wrong.clone()).unwrap_err();
        assert_eq!(error.parameter.as_deref(), Some("prompt"), "{wrong}");
    }
    let missing = CompletionRequest::parse(fields(json!({})), context(&silent())).unwrap_err();
    assert!(missing.message.contains("missing"), "{}", missing.message);
}

/// Every wrong value is refused with the name of its field.
#[test]
fn wrong_values_name_their_field() {
    for (request, field) in [
        (json!({"temperature": "hot"}), "temperature"),
        (json!({"top_k": -2}), "top_k"),
        (json!({"top_k": 1.5}), "top_k"),
        (json!({"logit_bias": {"cat": 1}}), "logit_bias"),
        (json!({"logit_bias": [1]}), "logit_bias"),
        (json!({"seed": 1.5}), "seed"),
        (json!({"n": 0}), "n"),
        (json!({"n": -1}), "n"),
        (json!({"max_tokens": 0}), "max_tokens"),
        (json!({"max_tokens": -5}), "max_tokens"),
        (json!({"stream": "yes"}), "stream"),
        (
            json!({"stream_options": {"include_usage": true}}),
            "stream_options",
        ),
        (
            json!({"stream": true, "stream_options": {"other": 1}}),
            "stream_options",
        ),
        (
            json!({"stream": true, "stream_options": {"include_obfuscation": true}}),
            "stream_options",
        ),
        (json!({"stop": 5}), "stop"),
        (json!({"stop": ""}), "stop"),
        (json!({"stop": ["a", ""]}), "stop"),
        (json!({"stop": "x".repeat(257)}), "stop"),
        (json!({"stop": vec!["x"; 17]}), "stop"),
        (json!({"model": 5}), "model"),
        (json!({"logprobs": 5}), "logprobs"),
        (json!({"best_of": 2}), "best_of"),
    ] {
        let error = completion(request.clone()).unwrap_err();
        assert_eq!(error.parameter.as_deref(), Some(field), "{request}");
        assert_eq!(error.status, 400, "{request}");
    }
    // Ranges are the library's, whose messages name the field.
    for (request, field) in [
        (json!({"temperature": -1}), "temperature"),
        (json!({"temperature": 1e-60}), "temperature"),
        (json!({"top_p": 0}), "top_p"),
        (json!({"top_p": 1.5}), "top_p"),
        (json!({"min_p": 2}), "min_p"),
        (json!({"repetition_penalty": 0}), "repetition_penalty"),
        (json!({"presence_penalty": 1e60}), "presence_penalty"),
        (json!({"logit_bias": {"100": 1}}), "logit_bias"),
    ] {
        let error = completion(request.clone()).unwrap_err();
        assert!(
            error.message.contains(field),
            "{request}: {}",
            error.message
        );
        assert_eq!(error.status, 400, "{request}");
    }
}

/// Fields that would change the answer are refused, others are not.
#[test]
fn unsupported_fields_are_refused_by_name() {
    for (name, value) in [
        ("echo", json!(true)),
        ("suffix", json!("end")),
        ("tools", json!([{"type": "function"}])),
        ("tool_choice", json!("required")),
        ("response_format", json!({"type": "json_object"})),
        ("guided_json", json!({})),
        ("min_tokens", json!(5)),
        ("reasoning_effort", json!("low")),
        ("no_such_field", json!(false)),
    ] {
        let error = chat(json!({name: value})).unwrap_err();
        assert_eq!(error.parameter.as_deref(), Some(name));
        assert_eq!(error.code, Some("unsupported_parameter"));
        assert!(error.message.contains(name), "{}", error.message);
    }
    for name in RESERVED {
        let error = completion(json!({name: "x"})).unwrap_err();
        assert!(error.message.contains("reserved"), "{}", error.message);
    }
    for name in NOT_USED {
        assert!(chat(json!({name: {"any": "value"}})).is_ok(), "{name}");
    }
    let neutral = json!({
        "tools": [],
        "tool_choice": "auto",
        "parallel_tool_calls": true,
        "response_format": {"type": "text"},
        "top_logprobs": 0,
        "no_such_field": null,
    });
    assert!(chat(neutral).is_ok());
}

/// Only the served model exists.
#[test]
fn other_models_do_not_exist() {
    let error = completion(json!({"model": "other"})).unwrap_err();
    assert_eq!(
        (error.status.as_u16(), error.code),
        (404, Some("model_not_found"))
    );
    assert!(error.message.contains("tiny"), "{}", error.message);
}

/// A body must be a JSON object.
#[test]
fn bodies_must_be_objects() {
    for body in [
        &b""[..],
        b"{",
        b"[1]",
        b"\"text\"",
        b"{\"a\": NaN}",
        b"{\"a\": \"\xFF\"}",
    ] {
        let error = Fields::parse(body).unwrap_err();
        assert_eq!(error.status, 400, "{body:?}");
    }
    let deep = "[".repeat(100_000);
    assert!(Fields::parse(format!("{{\"prompt\": {deep}").as_bytes()).is_err());
}

/// The two names of the chat API's token limit may not disagree.
#[test]
fn the_token_limit_has_two_names() {
    let limit = |value: Value| chat(value).map(|request| request.settings.max_tokens);
    assert_eq!(limit(json!({"max_tokens": 5})), Ok(MaxTokens::Requested(5)));
    assert_eq!(
        limit(json!({"max_completion_tokens": 5})),
        Ok(MaxTokens::Requested(5))
    );
    let both = json!({"max_tokens": 5, "max_completion_tokens": 5});
    assert_eq!(limit(both), Ok(MaxTokens::Requested(5)));
    let differing = limit(json!({"max_tokens": 5, "max_completion_tokens": 6})).unwrap_err();
    assert_eq!(differing.parameter.as_deref(), Some("max_tokens"));
    let zero = limit(json!({"max_completion_tokens": 0})).unwrap_err();
    assert_eq!(zero.parameter.as_deref(), Some("max_completion_tokens"));
}

/// Messages lose their empty fields, and text parts become one text.
#[test]
fn messages_take_the_form_templates_expect() {
    let request = chat(json!({"messages": [
        {"role": "system", "content": "s"},
        {"role": "user", "content": [
            {"type": "text", "text": "a"},
            {"type": "text", "text": "b"},
        ], "name": "me"},
        // What a client sends back after it received this from the API.
        {"role": "assistant", "content": "c", "refusal": null, "tool_calls": null, "audio": null},
        {"role": "assistant", "content": null, "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "f", "arguments": "{\"x\": 1}"}},
            // Some clients send an object, or no arguments at all.
            {"id": "2", "type": "function", "function": {"name": "g", "arguments": {"y": 2}}},
            {"id": "3", "type": "function", "function": {"name": "h"}},
        ]},
        {"role": "tool", "content": "42", "tool_call_id": "1"},
    ]}))
    .unwrap();
    let expected = [
        ChatMessage::text("system", "s"),
        ChatMessage::text("user", "a\nb").with_name("me"),
        ChatMessage::text("assistant", "c"),
        ChatMessage::text("assistant", "").with_tool_calls(json!([
            {"id": "1", "type": "function", "function": {"name": "f", "arguments": {"x": 1}}},
            {"id": "2", "type": "function", "function": {"name": "g", "arguments": {"y": 2}}},
            {"id": "3", "type": "function", "function": {"name": "h"}},
        ])),
        ChatMessage::text("tool", "42").with_tool_call_id("1"),
    ];
    assert_eq!(request.messages, expected);
    assert!(request.template.add_generation_prompt);
    assert!(!request.template.continue_final_message);
}

/// A wrong message is refused with its position.
#[test]
fn wrong_messages_name_their_position() {
    let image = json!({"type": "image_url", "image_url": {"url": "https://example.com"}});
    for (message, part) in [
        (json!("text"), "messages[1]"),
        (json!({"content": "x"}), "role"),
        (json!({"role": "user"}), "messages[1].content"),
        (
            json!({"role": "user", "content": null}),
            "messages[1].content",
        ),
        (json!({"role": "user", "content": 5}), "messages[1].content"),
        (
            json!({"role": "user", "content": [image]}),
            "messages[1].content[0]",
        ),
        (json!({"role": 5, "content": "x"}), "messages[1]"),
        (
            json!({"role": "assistant", "tool_calls": [{"function": {"arguments": "[1]"}}]}),
            "messages[1].tool_calls[0].function.arguments",
        ),
        (
            json!({"role": "assistant", "tool_calls": 5}),
            "messages[1].tool_calls",
        ),
    ] {
        let first = json!({"role": "user", "content": "x"});
        let error = chat(json!({"messages": [first, message]})).unwrap_err();
        assert_eq!(error.parameter.as_deref(), Some("messages"));
        assert!(error.message.contains(part), "{part}: {}", error.message);
    }
    for messages in [json!([]), json!("x"), Value::Null] {
        let request = fields(json!({"messages": messages}));
        assert!(ChatRequest::parse(request, context(&silent())).is_err());
    }
}

/// Variables reach the template, and a turn can be left open.
#[test]
fn template_options_are_passed_on() {
    let request = chat(json!({
        "chat_template_kwargs": {"enable_thinking": false, "date": "today"},
        "continue_final_message": true,
    }))
    .unwrap();
    assert_eq!(request.template.enable_thinking, Some(false));
    assert_eq!(
        request.template.extra_context,
        BTreeMap::from([("date".into(), json!("today"))])
    );
    assert!(request.template.continue_final_message);
    assert!(!request.template.add_generation_prompt);
    let request = chat(json!({"chat_template_kwargs": {"enable_thinking": null}})).unwrap();
    assert_eq!(request.template.enable_thinking, None);
    assert!(request.template.extra_context.is_empty());
    let error = chat(json!({"chat_template_kwargs": {"enable_thinking": "no"}})).unwrap_err();
    assert_eq!(error.parameter.as_deref(), Some("chat_template_kwargs"));
}

/// Alternatives to the chosen tokens are not available.
#[test]
fn only_chosen_tokens_have_probabilities() {
    assert!(
        chat(json!({"logprobs": true}))
            .unwrap()
            .settings
            .log_probabilities
    );
    assert!(
        !chat(json!({"logprobs": false}))
            .unwrap()
            .settings
            .log_probabilities
    );
    let error = chat(json!({"logprobs": true, "top_logprobs": 3})).unwrap_err();
    assert_eq!(error.parameter.as_deref(), Some("top_logprobs"));
}
