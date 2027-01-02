//! From generated tokens to the text of an answer, one token at a time.
//!
//! Two things keep a token's text from being sent as soon as the token exists.
//! A character may be spread over several tokens, which the library's
//! [`TokenStreamDecoder`] waits for. And the text may be the beginning of a
//! stop string, whose text must not reach the client: [`StopFilter`] holds it
//! back until the match is complete or impossible.
//!
//! The streamed and the whole form of an answer are made by the same code, so
//! the pieces of a stream always add up to the text of the whole form.
//!
//! # The end of an answer
//!
//! An answer ends at the first character with which its text ends in a stop
//! string. If several stop strings end there, the longest counts, so as much
//! text as possible is removed. This does not depend on how the text is
//! divided into tokens.

use transformers::{LocalTokenizer, Result, TokenStreamDecoder};

/// Prompt tokens that a continuation is decoded with.
///
/// A character has at most four bytes and a token at least one, so four
/// tokens would do for a character that the prompt left incomplete.
const CONTEXT_TOKENS: usize = 6;

/// Text that is certain to belong to an answer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Piece {
    /// The text; often empty.
    pub text: String,
    /// Whether a stop string ended the answer.
    pub stopped: bool,
}

/// Finds stop strings in text that arrives in pieces.
#[derive(Debug, Clone)]
pub struct StopFilter {
    /// Strings that end the answer; none is empty.
    stops: Vec<String>,
    /// Text that may be the beginning of a stop string.
    held: String,
}

impl StopFilter {
    /// Creates a filter for non-empty stop strings; without any, all text passes.
    pub fn new(stops: Vec<String>) -> Self {
        debug_assert!(stops.iter().all(|stop| !stop.is_empty()));
        Self {
            stops,
            held: String::new(),
        }
    }

    /// Takes the next text and returns what is certain to belong to the answer.
    ///
    /// After a piece with `stopped`, the filter is empty; later text would be
    /// treated as a new answer.
    pub fn push(&mut self, text: &str) -> Piece {
        self.held.push_str(text);
        if let Some(start) = first_match(&self.held, &self.stops) {
            let mut text = core::mem::take(&mut self.held);
            text.truncate(start);
            return Piece {
                text,
                stopped: true,
            };
        }
        let kept = possible_beginning(&self.held, &self.stops);
        let later = self.held.split_off(self.held.len() - kept);
        Piece {
            text: core::mem::replace(&mut self.held, later),
            stopped: false,
        }
    }

    /// Returns the text that was held back, at the end of an answer.
    pub fn finish(&mut self) -> String {
        core::mem::take(&mut self.held)
    }
}

/// Returns where the stop string begins that ends first in `text`.
///
/// Of several that end at the same place, the longest counts. The start is a
/// byte offset on a character boundary.
fn first_match(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter_map(|stop| {
            text.find(stop.as_str())
                .map(|start| (start + stop.len(), start))
        })
        .min()
        .map(|(_, start)| start)
}

/// Returns the length in bytes of the longest end of `text` with which some
/// stop string begins.
///
/// `text` contains no whole stop string.
fn possible_beginning(text: &str, stops: &[String]) -> usize {
    let longest = stops.iter().map(String::len).max().unwrap_or(0);
    let first = text.len().saturating_sub(longest.saturating_sub(1));
    (first..text.len())
        .filter(|&start| text.is_char_boundary(start))
        .find(|&start| stops.iter().any(|stop| stop.starts_with(&text[start..])))
        .map_or(0, |start| text.len() - start)
}

/// Turns the tokens of one answer into text.
#[derive(Debug)]
pub struct AnswerText<'a> {
    /// Joins the tokens of a character.
    decoder: TokenStreamDecoder<'a>,
    /// Finds the stop strings.
    filter: StopFilter,
    /// Characters decoded so far, held-back ones included.
    characters: usize,
}

impl<'a> AnswerText<'a> {
    /// Starts the text of an answer that stands by itself.
    ///
    /// Special tokens, such as an end-of-turn marker, leave no text.
    pub fn new(tokenizer: &'a LocalTokenizer, stops: Vec<String>) -> Self {
        Self {
            decoder: tokenizer.decode_stream(true),
            filter: StopFilter::new(stops),
            characters: 0,
        }
    }

    /// Starts the text of an answer that continues `prompt`.
    ///
    /// Some tokenizers drop the space before the first word of a text. A
    /// continuation needs that space, so its first tokens are decoded after
    /// the last tokens of the prompt.
    ///
    /// # Errors
    ///
    /// Returns an error when the tokenizer cannot decode the prompt.
    pub fn continuing(
        tokenizer: &'a LocalTokenizer,
        prompt: &[u32],
        stops: Vec<String>,
    ) -> Result<Self> {
        let mut answer = Self::new(tokenizer, stops);
        for &token in &prompt[prompt.len().saturating_sub(CONTEXT_TOKENS)..] {
            answer.decoder.step(token)?;
        }
        Ok(answer)
    }

    /// Takes the next token and returns the text that is certain now.
    ///
    /// # Errors
    ///
    /// Returns an error when the tokenizer cannot decode the token.
    pub fn push(&mut self, token: u32) -> Result<Piece> {
        Ok(match self.decoder.step(token)? {
            Some(text) => {
                self.characters += text.chars().count();
                self.filter.push(&text)
            }
            None => Piece::default(),
        })
    }

    /// Returns the number of characters decoded so far.
    ///
    /// Characters that a stop string removes, or may yet remove, are included.
    pub const fn characters(&self) -> usize {
        self.characters
    }

    /// Returns the text that was held back, when the answer ends for another
    /// reason than a stop string.
    ///
    /// The bytes of an incomplete character are left out.
    pub fn finish(&mut self) -> String {
        self.filter.finish()
    }
}

#[cfg(test)]
#[path = "text_tests.rs"]
mod tests;
