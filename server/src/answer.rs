//! From the engine's events to the JSON of an answer.
//!
//! [`Answers`] follows all requests of one submission and turns every event
//! into an [`Update`]. The whole form of an answer and the streamed one are
//! both made from these updates, so they cannot disagree. [`Form`] knows how
//! the two routes write them down.

use serde_json::{Value, json};
use transformers::{FinishReason, LocalTokenizer, serving::Event};

use crate::{
    ApiError,
    text::{AnswerText, Piece},
    worker::Submission,
};

/// One chosen token, for clients that ask for probabilities.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenReport {
    /// The token's text; bytes that are no character by themselves become `�`.
    pub text: String,
    /// Natural logarithm of its probability.
    pub log_probability: f64,
    /// Characters of the answer before it.
    pub offset: usize,
}

impl TokenReport {
    /// Returns the token's bytes, if its text says what they are.
    fn bytes(&self) -> Option<&[u8]> {
        (!self.text.contains('\u{FFFD}')).then_some(self.text.as_bytes())
    }
}

/// Why an answer ended, in the API's words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// The model ended it, or a stop string did.
    Stop,
    /// It reached its limit of tokens.
    Length,
}

impl Finish {
    /// Returns the API's word.
    pub const fn word(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
        }
    }
}

/// What one token added to an answer.
#[derive(Debug, Clone, PartialEq)]
pub struct Update {
    /// Position of the answer.
    pub choice: usize,
    /// New text; empty while a character or a stop string is incomplete.
    pub text: String,
    /// The token, if it belongs to the text and the client asked for it.
    pub token: Option<TokenReport>,
    /// Why the answer ended, if it did.
    pub finish: Option<Finish>,
}

/// Progress of one answer.
struct Choice<'a> {
    /// Its text.
    text: AnswerText<'a>,
    /// Tokens generated for it, the end-of-sequence token included.
    generated: usize,
    /// Prompt tokens that were not computed.
    reused: usize,
    /// Whether it ended.
    finished: bool,
}

/// Follows the requests of one submission until all have ended.
pub struct Answers<'a> {
    /// The requests.
    submission: Submission,
    /// Their answers, in the same order.
    choices: Vec<Choice<'a>>,
    /// Turns tokens into text for the reports.
    tokenizer: &'a LocalTokenizer,
    /// Whether tokens are reported.
    report_tokens: bool,
}

impl<'a> Answers<'a> {
    /// Follows a submission whose answers are to become these texts.
    pub fn new(
        submission: Submission,
        texts: Vec<AnswerText<'a>>,
        tokenizer: &'a LocalTokenizer,
        report_tokens: bool,
    ) -> Self {
        let choices = texts
            .into_iter()
            .map(|text| Choice {
                text,
                generated: 0,
                reused: 0,
                finished: false,
            })
            .collect();
        Self {
            submission,
            choices,
            tokenizer,
            report_tokens,
        }
    }

    /// Returns the number of tokens generated so far.
    pub fn generated(&self) -> usize {
        self.choices.iter().map(|choice| choice.generated).sum()
    }

    /// Returns how many prompt tokens were copied instead of computed.
    ///
    /// Several answers to one prompt share its computation. What the later
    /// ones save is not counted, as the API counts the prompt only once.
    pub fn reused(&self, answers_per_prompt: usize) -> usize {
        self.choices
            .iter()
            .step_by(answers_per_prompt.max(1))
            .map(|choice| choice.reused)
            .sum()
    }

    /// Waits for the next token of any answer; `None` when all have ended.
    ///
    /// An error ends all answers.
    pub async fn next(&mut self) -> Option<Result<Update, ApiError>> {
        while self.choices.iter().any(|choice| !choice.finished) {
            let Some((position, event)) = self.submission.next().await else {
                return Some(Err(ApiError::unavailable()));
            };
            match self.take(position, event) {
                Ok(None) => {}
                Ok(Some(update)) => return Some(Ok(update)),
                Err(error) => return Some(Err(error)),
            }
        }
        None
    }

    /// Turns one event into an update, unless it adds nothing to an answer.
    fn take(&mut self, position: usize, event: Event) -> Result<Option<Update>, ApiError> {
        let Some(choice) = self.choices.get_mut(position) else {
            return Err(ApiError::internal("the engine answered an unknown request"));
        };
        let (token, log_probability, reason) = match event {
            // A few tokens may still come after a stop string was found.
            _ if choice.finished => return Ok(None),
            Event::Started { reused_tokens, .. } => {
                choice.reused = reused_tokens;
                return Ok(None);
            }
            Event::Token {
                token_id,
                log_probability,
                finish_reason,
                ..
            } => (token_id, log_probability, finish_reason),
            Event::Failed { error, .. } => return Err(ApiError::internal(error.to_string())),
            _ => return Ok(None),
        };
        choice.generated += 1;
        let undecodable = |error: transformers::Error| ApiError::internal(error.to_string());
        let ends_sequence = matches!(reason, Some(FinishReason::EndOfSequence { .. }));
        let mut report = None;
        let mut piece = Piece::default();
        // The end-of-sequence token ends the text and is no part of it.
        if !ends_sequence {
            if self.report_tokens {
                report = Some(TokenReport {
                    text: self
                        .tokenizer
                        .decode(&[token], false)
                        .map_err(undecodable)?,
                    log_probability,
                    offset: choice.text.characters(),
                });
            }
            piece = choice.text.push(token).map_err(undecodable)?;
        }
        let finish = match reason {
            _ if piece.stopped => Some(Finish::Stop),
            Some(FinishReason::Length) => Some(Finish::Length),
            Some(FinishReason::EndOfSequence { .. } | FinishReason::StopSequence { .. }) => {
                Some(Finish::Stop)
            }
            None => None,
        };
        if finish.is_some() {
            choice.finished = true;
            if !piece.stopped {
                piece.text += &choice.text.finish();
            } else if reason.is_none() {
                self.submission.cancel(position);
            }
        }
        Ok(Some(Update {
            choice: position,
            text: piece.text,
            token: report,
            finish,
        }))
    }
}

/// Token counts of one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Usage {
    /// Tokens of all prompts, each counted once.
    pub prompt: usize,
    /// How many of them were copied from another request.
    pub reused: usize,
    /// Tokens of all answers.
    pub generated: usize,
}

impl Usage {
    /// Returns the API's object.
    pub fn json(self) -> Value {
        json!({
            "prompt_tokens": self.prompt,
            "completion_tokens": self.generated,
            "total_tokens": self.prompt + self.generated,
            "prompt_tokens_details": {"cached_tokens": self.reused},
        })
    }
}

/// How a route writes its answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// `/v1/completions`.
    Completion,
    /// `/v1/chat/completions`.
    Chat,
}

/// The fields that every object of one response repeats.
#[derive(Debug, Clone)]
pub struct Envelope {
    /// How the route writes.
    pub form: Form,
    /// Identifier of the response.
    pub id: String,
    /// Unix time in seconds.
    pub created: u64,
    /// Name of the model.
    pub model: String,
}

impl Envelope {
    /// Creates an envelope with an identifier made from a number.
    pub fn new(form: Form, number: u64, created: u64, model: &str) -> Self {
        let prefix = match form {
            Form::Completion => "cmpl",
            Form::Chat => "chatcmpl",
        };
        Self {
            form,
            id: format!("{prefix}-{number:016x}"),
            created,
            model: model.to_owned(),
        }
    }

    /// Writes the common fields around some choices.
    fn wrap(&self, object: &str, choices: Vec<Value>) -> Value {
        json!({
            "id": self.id,
            "object": object,
            "created": self.created,
            "model": self.model,
            "choices": choices,
        })
    }

    /// Writes a response that is sent as a whole.
    pub fn whole(&self, answers: &[Collected], usage: Usage) -> Value {
        let choices = answers
            .iter()
            .enumerate()
            .map(|(index, answer)| answer.json(self.form, index))
            .collect();
        let object = match self.form {
            Form::Completion => "text_completion",
            Form::Chat => "chat.completion",
        };
        let mut response = self.wrap(object, choices);
        response["usage"] = usage.json();
        response
    }

    /// Writes one part of a stream.
    ///
    /// If the client wants the token counts at the end, the API announces
    /// them with a `usage` of `null` in every other part.
    fn part(&self, choices: Vec<Value>, include_usage: bool) -> Value {
        let object = match self.form {
            Form::Completion => "text_completion",
            Form::Chat => "chat.completion.chunk",
        };
        let mut part = self.wrap(object, choices);
        if include_usage {
            part["usage"] = Value::Null;
        }
        part
    }

    /// Writes the part that begins an answer, where the route has one.
    pub fn beginning(&self, choice: usize, include_usage: bool) -> Option<Value> {
        match self.form {
            Form::Completion => None,
            Form::Chat => {
                let choice = json!({
                    "index": choice,
                    "delta": {"role": "assistant", "content": ""},
                    "logprobs": null,
                    "finish_reason": null,
                });
                Some(self.part(vec![choice], include_usage))
            }
        }
    }

    /// Writes an update, unless it holds nothing for the client.
    pub fn update(&self, update: &Update, include_usage: bool) -> Option<Value> {
        if update.text.is_empty() && update.token.is_none() && update.finish.is_none() {
            return None;
        }
        let probabilities = update
            .token
            .as_ref()
            .map(|token| probabilities(self.form, core::slice::from_ref(token)));
        let mut choice = json!({
            "index": update.choice,
            "logprobs": probabilities,
            "finish_reason": update.finish.map(Finish::word),
        });
        match self.form {
            Form::Completion => choice["text"] = json!(update.text),
            Form::Chat if update.text.is_empty() => choice["delta"] = json!({}),
            Form::Chat => choice["delta"] = json!({"content": update.text}),
        }
        Some(self.part(vec![choice], include_usage))
    }

    /// Writes the part with the token counts, which has no choices.
    pub fn counts(&self, usage: Usage) -> Value {
        let mut part = self.part(Vec::new(), true);
        part["usage"] = usage.json();
        part
    }
}

/// Writes the probabilities of tokens the way a route does.
fn probabilities(form: Form, tokens: &[TokenReport]) -> Value {
    match form {
        Form::Completion => {
            let texts: Vec<&str> = tokens.iter().map(|token| token.text.as_str()).collect();
            let values: Vec<f64> = tokens.iter().map(|token| token.log_probability).collect();
            let offsets: Vec<usize> = tokens.iter().map(|token| token.offset).collect();
            json!({
                "tokens": texts,
                "token_logprobs": values,
                "top_logprobs": null,
                "text_offset": offsets,
            })
        }
        Form::Chat => {
            let content: Vec<Value> = tokens
                .iter()
                .map(|token| {
                    json!({
                        "token": token.text,
                        "logprob": token.log_probability,
                        "bytes": token.bytes(),
                        "top_logprobs": [],
                    })
                })
                .collect();
            json!({"content": content, "refusal": null})
        }
    }
}

/// A whole answer, put together from its updates.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Collected {
    /// The text.
    text: String,
    /// The tokens, if the client asked for probabilities.
    tokens: Option<Vec<TokenReport>>,
    /// Why it ended.
    finish: Option<Finish>,
}

impl Collected {
    /// Creates an empty answer that will hold tokens or not.
    pub fn new(report_tokens: bool) -> Self {
        Self {
            tokens: report_tokens.then(Vec::new),
            ..Self::default()
        }
    }

    /// Adds what one token brought.
    pub fn add(&mut self, update: Update) {
        self.text += &update.text;
        if let (Some(tokens), Some(token)) = (&mut self.tokens, update.token) {
            tokens.push(token);
        }
        self.finish = update.finish.or(self.finish);
    }

    /// Writes the answer the way a route does.
    fn json(&self, form: Form, index: usize) -> Value {
        let mut choice = json!({
            "index": index,
            "logprobs": self.tokens.as_deref().map(|tokens| probabilities(form, tokens)),
            "finish_reason": self.finish.map(Finish::word),
        });
        match form {
            Form::Completion => choice["text"] = json!(self.text),
            Form::Chat => {
                choice["message"] = json!({
                    "role": "assistant",
                    "content": self.text,
                    "refusal": null,
                });
            }
        }
        choice
    }
}

#[cfg(test)]
#[path = "answer_tests.rs"]
mod tests;
