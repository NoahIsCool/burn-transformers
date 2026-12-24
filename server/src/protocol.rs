//! What clients send: the fields of the OpenAI API and what they mean here.
//!
//! A request is taken apart field by field, so that an error names the field.
//! What remains afterwards is not supported, and the request is refused:
//! computing an answer as if a field had not been there would be a silent
//! change of its meaning. Three kinds of remaining fields are accepted: `null`,
//! which the API treats as absent, fields that say nothing about the answer
//! (`NOT_USED`), and fields with their neutral value (`is_neutral`).
//!
//! # Settings
//!
//! Settings that a request leaves out come from the checkpoint's
//! `generation_config.json`, as the library reads it. `temperature` is the
//! exception where that file asks for greedy search or says nothing: the
//! API's own default is to sample with temperature 1, and clients rely on
//! it. `temperature: 0` is greedy search.
//!
//! # Fields beyond the API
//!
//! `top_k`, `min_p`, `repetition_penalty`, `ignore_eos`,
//! `chat_template_kwargs`, and `continue_final_message` have the names and
//! meanings that other servers of open models gave them.
//!
//! `adapter` and `intervention` are reserved for per-request changes of the
//! model (LoRA adapters, activation steering). They will become a
//! [`ModelVariant`](transformers::serving::ModelVariant) of the engine's
//! request; until then they are refused like any other unsupported field.

use std::collections::BTreeMap;

use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Map, Value};
use transformers::{ChatMessage, ChatTemplateOptions, GenerationConfig, SamplingStrategy};

use crate::ApiError;

/// Most stop strings in one request.
const MAX_STOP_STRINGS: usize = 16;
/// Longest stop string in bytes.
const MAX_STOP_BYTES: usize = 256;
/// New tokens of a plain completion that names no limit, as in the API.
const COMPLETION_TOKENS: usize = 16;

/// Fields that say nothing about the answer; they are accepted and not used.
const NOT_USED: [&str; 6] = [
    "metadata",
    "prompt_cache_key",
    "safety_identifier",
    "service_tier",
    "store",
    "user",
];

/// Fields that will select a changed form of the model for one request.
const RESERVED: [&str; 2] = ["adapter", "intervention"];

/// The fields of one request that nobody has taken yet.
#[derive(Debug)]
pub struct Fields(
    /// Field names and values.
    Map<String, Value>,
);

impl Fields {
    /// Reads the JSON object of a request body.
    ///
    /// # Errors
    ///
    /// Refuses anything but a JSON object.
    pub fn parse(body: &[u8]) -> Result<Self, ApiError> {
        match serde_json::from_slice(body) {
            Ok(Value::Object(fields)) => Ok(Self(fields)),
            Ok(_) => Err(ApiError::invalid("the request body must be a JSON object")),
            Err(error) => Err(ApiError::invalid(format!(
                "the request body is not valid JSON: {error}"
            ))),
        }
    }

    /// Takes one field; `null` counts as absent.
    fn take<T: DeserializeOwned>(&mut self, name: &str) -> Result<Option<T>, ApiError> {
        match self.0.remove(name) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => serde_json::from_value(value)
                .map(Some)
                .map_err(|error| ApiError::field(name, format!("`{name}` is invalid: {error}"))),
        }
    }

    /// Takes a field that the request must have.
    fn require<T: DeserializeOwned>(&mut self, name: &str) -> Result<T, ApiError> {
        self.take(name)?
            .ok_or_else(|| ApiError::field(name, format!("`{name}` is missing")))
    }

    /// Checks the name of the model, which a request may leave out.
    fn check_model(&mut self, served: &str) -> Result<(), ApiError> {
        match self.take::<String>("model")? {
            Some(name) if name != served => Err(ApiError {
                status: axum::http::StatusCode::NOT_FOUND,
                ..ApiError::field(
                    "model",
                    format!("the model `{name}` does not exist; this server has `{served}`"),
                )
                .with_code("model_not_found")
            }),
            _ => Ok(()),
        }
    }

    /// Refuses the request if a field remains that would change the answer.
    fn finish(self) -> Result<(), ApiError> {
        for (name, value) in self.0 {
            if NOT_USED.contains(&name.as_str()) || is_neutral(&name, &value) {
                continue;
            }
            let reason = if RESERVED.contains(&name.as_str()) {
                "is reserved for per-request changes of the model, which this server cannot make yet"
            } else {
                "is not supported by this server"
            };
            return Err(ApiError::field(&name, format!("`{name}` {reason}"))
                .with_code("unsupported_parameter"));
        }
        Ok(())
    }
}

/// Returns whether an unsupported field asks for what happens anyway.
fn is_neutral(name: &str, value: &Value) -> bool {
    match name {
        _ if value.is_null() => true,
        "echo" => value == &Value::Bool(false),
        "suffix" => value.as_str() == Some(""),
        "tools" | "functions" => value.as_array().is_some_and(Vec::is_empty),
        "tool_choice" | "function_call" => matches!(value.as_str(), Some("none" | "auto")),
        "parallel_tool_calls" => value.is_boolean(),
        "response_format" => value.get("type").and_then(Value::as_str) == Some("text"),
        _ => false,
    }
}

/// A field that holds one value or a list of them.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum OneOrMany<T> {
    /// One value.
    One(
        /// The value.
        T,
    ),
    /// A list.
    Many(
        /// The values in the client's order.
        Vec<T>,
    ),
}

/// The prompts of a plain completion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Prompts {
    /// Texts to tokenize.
    Texts(
        /// One text per prompt.
        Vec<String>,
    ),
    /// Token IDs.
    Tokens(
        /// One list of token IDs per prompt.
        Vec<Vec<u32>>,
    ),
}

impl Prompts {
    /// Returns the number of prompts.
    pub fn len(&self) -> usize {
        match self {
            Self::Texts(texts) => texts.len(),
            Self::Tokens(lists) => lists.len(),
        }
    }

    /// Returns whether there is no prompt.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Takes the field `prompt`.
    fn take(fields: &mut Fields) -> Result<Self, ApiError> {
        let refused = |message: &str| Err(ApiError::field("prompt", message));
        let Some(value) = fields.take::<Value>("prompt")? else {
            return refused("`prompt` is missing");
        };
        // A list of numbers is one prompt; a list of lists or texts is several.
        let prompts = match value {
            Value::String(text) => Some(Self::Texts(vec![text])),
            Value::Array(items) if items.first().is_some_and(Value::is_number) => {
                serde_json::from_value(Value::Array(items))
                    .ok()
                    .map(|tokens| Self::Tokens(vec![tokens]))
            }
            Value::Array(items) if items.first().is_some_and(Value::is_array) => {
                serde_json::from_value(Value::Array(items))
                    .ok()
                    .map(Self::Tokens)
            }
            Value::Array(items) => serde_json::from_value(Value::Array(items))
                .ok()
                .map(Self::Texts),
            _ => None,
        };
        match prompts {
            Some(prompts) if prompts.is_empty() => refused("`prompt` is an empty list"),
            Some(prompts) => Ok(prompts),
            None => refused(
                "`prompt` must be a text, a list of texts, a list of token IDs, or a list of such lists",
            ),
        }
    }
}

/// How the tokens of one request are chosen and how the answer is sent.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Everything about the choice of tokens except the number of new tokens.
    pub generation: GenerationConfig,
    /// Most new tokens, if the request or its kind says so.
    pub max_tokens: MaxTokens,
    /// Strings that end an answer.
    pub stop: Vec<String>,
    /// Answers per prompt.
    pub choices: usize,
    /// Whether the answer is sent piece by piece.
    pub stream: bool,
    /// Whether a stream ends with the token counts.
    pub include_usage: bool,
    /// Whether the probability of every chosen token is reported.
    pub log_probabilities: bool,
}

/// Limit on the new tokens of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaxTokens {
    /// The request's own limit; an error if it cannot be kept.
    Requested(
        /// Most new tokens; at least 1.
        usize,
    ),
    /// A default limit, which gives way to smaller limits of the server.
    Default(
        /// Most new tokens if nothing else limits them.
        usize,
    ),
}

/// The options of a stream.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct StreamOptions {
    /// Whether the token counts are sent at the end.
    include_usage: bool,
    /// Padding against traffic analysis; there is none here.
    include_obfuscation: bool,
}

impl Settings {
    /// Takes every setting that both kinds of requests have.
    ///
    /// `defaults` are the checkpoint's settings, and `seed` is used unless
    /// the request brings its own.
    fn take(
        fields: &mut Fields,
        defaults: &GenerationConfig,
        vocabulary_size: usize,
        seed: u64,
        max_tokens: MaxTokens,
    ) -> Result<Self, ApiError> {
        let mut generation = defaults.clone();
        match fields.take::<f64>("temperature")? {
            Some(0.0) => {
                generation.strategy = SamplingStrategy::Greedy;
                generation.temperature = 1.0;
            }
            Some(temperature) => {
                generation.strategy = SamplingStrategy::Sample;
                generation.temperature = temperature;
            }
            None if generation.strategy != SamplingStrategy::Sample => {
                generation.strategy = SamplingStrategy::Sample;
                generation.temperature = 1.0;
            }
            None => {}
        }
        if let Some(top_p) = fields.take("top_p")? {
            generation.top_p = Some(top_p);
        }
        if let Some(top_k) = fields.take::<i64>("top_k")? {
            generation.top_k = match top_k {
                -1 | 0 => None,
                _ => Some(usize::try_from(top_k).map_err(|_| {
                    ApiError::field("top_k", "`top_k` must be positive, or -1 or 0 for no limit")
                })?),
            };
        }
        // More candidates than there are tokens is no limit.
        generation.top_k = generation.top_k.filter(|&top_k| top_k < vocabulary_size);
        if let Some(min_p) = fields.take("min_p")? {
            generation.min_p = Some(min_p);
        }
        for (name, value) in [
            ("repetition_penalty", &mut generation.repetition_penalty),
            ("presence_penalty", &mut generation.presence_penalty),
            ("frequency_penalty", &mut generation.frequency_penalty),
        ] {
            if let Some(penalty) = fields.take(name)? {
                *value = penalty;
            }
        }
        if let Some(bias) = fields.take::<BTreeMap<String, f64>>("logit_bias")? {
            generation.logit_bias = bias
                .into_iter()
                .map(|(token, bias)| match token.parse() {
                    Ok(token) => Ok((token, bias)),
                    Err(_) => Err(ApiError::field(
                        "logit_bias",
                        format!("`logit_bias` has the key `{token}`, which is not a token ID"),
                    )),
                })
                .collect::<Result<_, _>>()?;
        }
        // Any 64-bit number is a seed; the sign has no meaning.
        generation.seed = fields.take::<i64>("seed")?.map_or(seed, i64::cast_unsigned);
        if fields.take("ignore_eos")?.unwrap_or(false) {
            generation.eos_token_ids.clear();
        }
        // The real limit follows from the length of the prompt.
        generation.max_new_tokens = generation.min_new_tokens.max(1);
        generation
            .validate(vocabulary_size)
            .map_err(|error| ApiError::invalid(error.to_string()))?;

        let choices = fields.take("n")?.unwrap_or(1);
        if choices == 0 {
            return Err(ApiError::field("n", "`n` must be at least 1"));
        }
        let max_tokens = match fields.take::<usize>("max_tokens")? {
            Some(0) => {
                return Err(ApiError::field(
                    "max_tokens",
                    "`max_tokens` must be at least 1",
                ));
            }
            Some(tokens) => MaxTokens::Requested(tokens),
            None => max_tokens,
        };
        let stream = fields.take("stream")?.unwrap_or(false);
        let options = fields.take::<StreamOptions>("stream_options")?;
        if options.is_some() && !stream {
            return Err(ApiError::field(
                "stream_options",
                "`stream_options` needs `stream: true`",
            ));
        }
        let options = options.unwrap_or_default();
        if options.include_obfuscation {
            return Err(ApiError::field(
                "stream_options",
                "`stream_options.include_obfuscation` is not supported by this server",
            ));
        }
        Ok(Self {
            generation,
            max_tokens,
            stop: stop_strings(fields)?,
            choices,
            stream,
            include_usage: options.include_usage,
            log_probabilities: false,
        })
    }
}

/// Takes the field `stop`.
fn stop_strings(fields: &mut Fields) -> Result<Vec<String>, ApiError> {
    let stops = match fields.take::<OneOrMany<String>>("stop") {
        Ok(None) => return Ok(Vec::new()),
        Ok(Some(OneOrMany::One(stop))) => vec![stop],
        Ok(Some(OneOrMany::Many(stops))) => stops,
        Err(_) => {
            return Err(ApiError::field(
                "stop",
                "`stop` must be a text or a list of texts",
            ));
        }
    };
    if stops.len() > MAX_STOP_STRINGS {
        return Err(ApiError::field(
            "stop",
            format!("`stop` has more than {MAX_STOP_STRINGS} texts"),
        ));
    }
    if stops
        .iter()
        .any(|stop| stop.is_empty() || stop.len() > MAX_STOP_BYTES)
    {
        return Err(ApiError::field(
            "stop",
            format!("every text in `stop` must have 1 to {MAX_STOP_BYTES} bytes"),
        ));
    }
    Ok(stops)
}

/// What the request parsers need to know about the model.
#[derive(Debug, Clone, Copy)]
pub struct Context<'a> {
    /// Name that requests may use for the model.
    pub model_name: &'a str,
    /// The checkpoint's generation settings.
    pub defaults: &'a GenerationConfig,
    /// Number of token IDs.
    pub vocabulary_size: usize,
    /// Seed for a request that brings none.
    pub seed: u64,
}

/// A request to `/v1/completions`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompletionRequest {
    /// Texts or tokens to continue.
    pub prompts: Prompts,
    /// Everything else.
    pub settings: Settings,
}

impl CompletionRequest {
    /// Understands the fields of a request, or names the one that is wrong.
    ///
    /// # Errors
    ///
    /// See [`Fields`].
    pub fn parse(mut fields: Fields, context: Context<'_>) -> Result<Self, ApiError> {
        fields.check_model(context.model_name)?;
        let prompts = Prompts::take(&mut fields)?;
        let mut settings = Settings::take(
            &mut fields,
            context.defaults,
            context.vocabulary_size,
            context.seed,
            MaxTokens::Default(COMPLETION_TOKENS),
        )?;
        settings.log_probabilities = match fields.take::<u32>("logprobs")? {
            None => false,
            Some(0) => true,
            Some(_) => return Err(no_alternatives("logprobs")),
        };
        if fields
            .take::<usize>("best_of")?
            .is_some_and(|best_of| best_of != settings.choices)
        {
            return Err(ApiError::field(
                "best_of",
                "`best_of` must equal `n`; this server returns every answer it computes",
            ));
        }
        fields.finish()?;
        Ok(Self { prompts, settings })
    }
}

/// Refuses a request for the probabilities of tokens that were not chosen.
fn no_alternatives(field: &str) -> ApiError {
    ApiError::field(
        field,
        format!(
            "`{field}` must be 0: this server reports the probability of the chosen tokens only"
        ),
    )
}

/// A request to `/v1/chat/completions`.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatRequest {
    /// The conversation.
    pub messages: Vec<ChatMessage>,
    /// How the chat template turns it into a prompt.
    pub template: ChatTemplateOptions,
    /// Everything else.
    pub settings: Settings,
}

impl ChatRequest {
    /// Understands the fields of a request, or names the one that is wrong.
    ///
    /// # Errors
    ///
    /// See [`Fields`].
    pub fn parse(mut fields: Fields, context: Context<'_>) -> Result<Self, ApiError> {
        fields.check_model(context.model_name)?;
        let messages = fields.require::<Vec<Value>>("messages")?;
        if messages.is_empty() {
            return Err(ApiError::field("messages", "`messages` is empty"));
        }
        let messages = messages
            .into_iter()
            .enumerate()
            .map(|(index, message)| chat_message(index, message))
            .collect::<Result<_, _>>()?;
        let continue_final_message = fields.take("continue_final_message")?.unwrap_or(false);
        let mut template = ChatTemplateOptions {
            add_generation_prompt: !continue_final_message,
            continue_final_message,
            ..ChatTemplateOptions::default()
        };
        if let Some(variables) = fields.take::<BTreeMap<String, Value>>("chat_template_kwargs")? {
            template.extra_context = variables;
            // The library has a switch of its own for this one.
            template.enable_thinking = match template.extra_context.remove("enable_thinking") {
                None | Some(Value::Null) => None,
                Some(Value::Bool(enabled)) => Some(enabled),
                Some(_) => {
                    return Err(ApiError::field(
                        "chat_template_kwargs",
                        "`chat_template_kwargs.enable_thinking` must be true or false",
                    ));
                }
            };
        }
        let newer_name = fields.take::<usize>("max_completion_tokens")?;
        let mut settings = Settings::take(
            &mut fields,
            context.defaults,
            context.vocabulary_size,
            context.seed,
            MaxTokens::Default(usize::MAX),
        )?;
        settings.max_tokens = match (newer_name, settings.max_tokens) {
            (Some(0), _) => {
                return Err(ApiError::field(
                    "max_completion_tokens",
                    "`max_completion_tokens` must be at least 1",
                ));
            }
            (Some(newer), MaxTokens::Requested(older)) if newer != older => {
                return Err(ApiError::field(
                    "max_tokens",
                    "`max_tokens` and `max_completion_tokens` differ; send one of them",
                ));
            }
            (Some(newer), _) => MaxTokens::Requested(newer),
            (None, max_tokens) => max_tokens,
        };
        settings.log_probabilities = fields.take("logprobs")?.unwrap_or(false);
        if fields
            .take::<u32>("top_logprobs")?
            .is_some_and(|count| count > 0)
        {
            return Err(no_alternatives("top_logprobs"));
        }
        fields.finish()?;
        Ok(Self {
            messages,
            template,
            settings,
        })
    }
}

/// Turns one message into the form that chat templates expect.
///
/// Fields with the value `null` are dropped, because clients send back the
/// API's own answers, which are full of them, and templates ask whether a
/// field exists. A content that is a list of text parts becomes one text, the
/// parts joined by line breaks, because most templates handle only a text.
fn chat_message(index: usize, message: Value) -> Result<ChatMessage, ApiError> {
    let place = format!("messages[{index}]");
    let refused = |message: String| ApiError::field("messages", message);
    let Value::Object(mut message) = message else {
        return Err(refused(format!("`{place}` must be an object")));
    };
    message.retain(|_, value| !value.is_null());
    let content = match message.remove("content") {
        Some(Value::String(text)) => text,
        Some(Value::Array(parts)) => join_parts(&place, &parts)?,
        // An assistant's turn may consist of tool calls alone.
        None if message.contains_key("tool_calls") => String::new(),
        None => return Err(refused(format!("`{place}.content` is missing"))),
        Some(_) => {
            return Err(refused(format!(
                "`{place}.content` must be a text or a list of text parts"
            )));
        }
    };
    message.insert("content".into(), Value::String(content));
    if let Some(calls) = message.get_mut("tool_calls") {
        parse_arguments(&place, calls)?;
    }
    serde_json::from_value(Value::Object(message))
        .map_err(|error| refused(format!("`{place}` is invalid: {error}")))
}

/// Joins the texts of a message's content parts.
fn join_parts(place: &str, parts: &[Value]) -> Result<String, ApiError> {
    let mut texts = Vec::with_capacity(parts.len());
    for (index, part) in parts.iter().enumerate() {
        let text = part
            .get("text")
            .and_then(Value::as_str)
            .filter(|_| part.get("type").and_then(Value::as_str) == Some("text"));
        texts.push(text.ok_or_else(|| {
            ApiError::field(
                "messages",
                format!(
                    "`{place}.content[{index}]` is not a text part; this server reads text only"
                ),
            )
        })?);
    }
    Ok(texts.join("\n"))
}

/// Turns the arguments of earlier tool calls from JSON text into objects.
///
/// The API carries them as text, and chat templates expect the object.
fn parse_arguments(place: &str, calls: &mut Value) -> Result<(), ApiError> {
    let refused = |place: String| {
        ApiError::field(
            "messages",
            format!("`{place}` must be the JSON text of an object"),
        )
    };
    let Value::Array(calls) = calls else {
        return Err(ApiError::field(
            "messages",
            format!("`{place}.tool_calls` must be a list"),
        ));
    };
    for (index, call) in calls.iter_mut().enumerate() {
        let Some(arguments) = call.pointer_mut("/function/arguments") else {
            continue;
        };
        if let Value::String(text) = arguments {
            let parsed = serde_json::from_str::<Map<String, Value>>(text)
                .map_err(|_| refused(format!("{place}.tool_calls[{index}].function.arguments")))?;
            *arguments = Value::Object(parsed);
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "protocol_tests.rs"]
mod tests;
