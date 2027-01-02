//! Choosing the next tokens of unrelated requests together.
//!
//! Alone, a request turns its `[1, vocabulary]` logits into a token with its
//! own [`LogitsProcessor`], which holds its settings and random stream. Doing
//! that row by row for every running request would launch the same few device
//! operations once per request, and a top-k or top-p sort even copies the
//! logits to the host and back on GPU backends of Burn 0.21. So rows whose
//! settings lead to the same arithmetic are processed as one batch, with each
//! row's own random draw. Everything the processor computes is computed per
//! row, so a row's result does not depend on its batch.
//!
//! Settings that look at earlier tokens (penalties, `no_repeat_ngram_size`,
//! `min_new_tokens`) need the request's own [`TokenHistory`]; such a request
//! forms a batch of one.
//!
//! All chosen IDs and log probabilities reach the host in one transfer per
//! step, whatever the number of requests.

use std::sync::Arc;

use burn::tensor::{Int, Tensor, TensorData, backend::Backend};

use crate::{
    Error, FinishReason, GenerationConfig, GenerationTracker, LogitsProcessor, Result,
    SamplingStrategy, TokenHistory, TokenSelection, generation::read_token_selection,
};

/// Settings, history, and stopping state of one request.
#[derive(Debug)]
pub(crate) struct Chooser<B: Backend> {
    /// The request's settings applied to logits.
    processor: LogitsProcessor<B>,
    /// Tokens seen so far, for settings that depend on them.
    history: Option<TokenHistory<B>>,
    /// Generated tokens and the reason to stop.
    tracker: GenerationTracker,
}

/// One chosen token.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Chosen {
    /// Zero-based position within the continuation.
    pub(crate) step: usize,
    /// Vocabulary ID.
    pub(crate) token_id: u32,
    /// Natural-log probability after processing.
    pub(crate) log_probability: f64,
    /// Why the request is finished, if this token ends it.
    pub(crate) finish_reason: Option<FinishReason>,
}

impl<B: Backend> Chooser<B> {
    /// Prepares the choice of a request's tokens after `prompt`.
    ///
    /// # Errors
    ///
    /// Fails for invalid settings, and for prompt tokens outside the
    /// vocabulary when a penalty has to count them.
    pub(crate) fn new(
        config: GenerationConfig,
        vocabulary_size: usize,
        prompt: &[u32],
        device: &B::Device,
    ) -> Result<Self> {
        let history = depends_on_history(&config)
            .then(|| {
                TokenHistory::from_token_rows(
                    &config,
                    vocabulary_size,
                    &[prompt],
                    &[prompt.len()],
                    device,
                )
            })
            .transpose()?;
        Ok(Self {
            history,
            tracker: GenerationTracker::new(config.clone(), vocabulary_size, 1)?,
            processor: LogitsProcessor::new(config, vocabulary_size, device)?,
        })
    }

    /// Returns the request's settings.
    fn config(&self) -> &GenerationConfig {
        self.processor.config()
    }

    /// Returns how many tokens the request has generated.
    fn step(&self) -> usize {
        self.tracker.generated(0).map_or(0, <[u32]>::len)
    }

    /// Whether both requests' logits can be processed in one batch.
    fn shares_batch(&self, other: &Self) -> bool {
        self.history.is_none()
            && other.history.is_none()
            && processed_alike(self.config(), other.config())
    }

    /// Records a chosen token and decides whether it ends the request.
    fn accept(&mut self, token_id: u32, log_probability: f64) -> Result<Chosen> {
        let step = self.step();
        if !log_probability.is_finite() {
            return Err(Error::Generation(format!(
                "token {step} has the non-finite log probability {log_probability}"
            )));
        }
        let finish_reason = self.tracker.push(0, token_id)?.cloned();
        if let Some(history) = &mut self.history {
            history.record(&[token_id], &[true])?;
        }
        Ok(Chosen {
            step,
            token_id,
            log_probability,
            finish_reason,
        })
    }
}

/// Chooses the next token of every request in `choosers` with one device read.
///
/// `logits[c]` holds the `[rows, vocabulary]` scores of model call `c`, and
/// `places[i] = (c, r)` names the row that request `i` reads; places are in
/// ascending order. The result has one entry per request. A failure that
/// concerns only some requests (a setting this backend cannot process, a
/// non-finite score) is reported for those. The outer error means that no
/// token could be read at all, for a reason that may lie in the choice or in
/// anything the device computed before it.
pub(crate) fn choose<B: Backend>(
    logits: &[Tensor<B, 2>],
    places: &[(usize, usize)],
    choosers: &mut [Chooser<B>],
) -> Result<Vec<core::result::Result<Chosen, Arc<Error>>>> {
    let mut results: Vec<Option<core::result::Result<Chosen, Arc<Error>>>> = Vec::new();
    results.resize_with(choosers.len(), || None);
    let mut selected = Vec::with_capacity(choosers.len());
    let mut token_ids = Vec::new();
    let mut log_probabilities = Vec::new();
    for group in batches(choosers) {
        let rows: Vec<(usize, usize)> = group.iter().map(|&index| places[index]).collect();
        match select(gather(logits, &rows), &group, choosers) {
            Ok(selection) => {
                token_ids.push(selection.token_ids);
                log_probabilities.push(selection.log_probabilities);
                selected.extend(group);
            }
            Err(error) => {
                let error = Arc::new(error);
                for index in group {
                    results[index] = Some(Err(Arc::clone(&error)));
                }
            }
        }
    }
    if let Some(&first) = selected.first() {
        let selection = TokenSelection {
            token_ids: join(token_ids),
            log_probabilities: join(log_probabilities),
        };
        let vocabulary_size = choosers[first].processor.vocabulary_size();
        let (token_ids, log_probabilities) = read_token_selection(selection, vocabulary_size)?;
        for ((index, token_id), log_probability) in
            selected.into_iter().zip(token_ids).zip(log_probabilities)
        {
            results[index] = Some(
                choosers[index]
                    .accept(token_id, log_probability)
                    .map_err(Arc::new),
            );
        }
    }
    Ok(results
        .into_iter()
        .map(|result| {
            result.unwrap_or_else(|| {
                Err(Arc::new(Error::Generation(
                    "no token was selected for the request".into(),
                )))
            })
        })
        .collect())
}

/// Splits the requests into groups whose logits are processed together.
fn batches<B: Backend>(choosers: &[Chooser<B>]) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (index, chooser) in choosers.iter().enumerate() {
        match groups
            .iter_mut()
            .find(|group| choosers[group[0]].shares_batch(chooser))
        {
            Some(group) => group.push(index),
            None => groups.push(vec![index]),
        }
    }
    groups
}

/// Processes one group's `[group, vocabulary]` logits and selects a token per row.
fn select<B: Backend>(
    logits: Tensor<B, 2>,
    group: &[usize],
    choosers: &[Chooser<B>],
) -> Result<TokenSelection<B>> {
    let first = &choosers[group[0]];
    let processed = match &first.history {
        Some(history) => first.processor.process_with_history(logits, history)?,
        None => {
            let history = TokenHistory::empty(
                first.config(),
                first.processor.vocabulary_size(),
                group.len(),
                &logits.device(),
            )?;
            first.processor.process_with_history(logits, &history)?
        }
    };
    let draws: Vec<(u64, u64)> = group
        .iter()
        .map(|&index| {
            let chooser = &choosers[index];
            (chooser.config().seed, chooser.step() as u64)
        })
        .collect();
    first.processor.select_independent_rows(processed, &draws)
}

/// Collects rows of several calls' logits, `rows[i] = (call, row)`, into one tensor.
///
/// `rows` is ascending. Neighbouring rows of one call are a view; others are
/// gathered.
fn gather<B: Backend>(logits: &[Tensor<B, 2>], rows: &[(usize, usize)]) -> Tensor<B, 2> {
    let parts = rows
        .chunk_by(|left, right| left.0 == right.0)
        .map(|chunk| {
            let (call, first) = chunk[0];
            let logits = logits[call].clone();
            let neighbours = chunk
                .iter()
                .enumerate()
                .all(|(offset, &(_, row))| row == first + offset);
            if neighbours {
                return logits.narrow(0, first, chunk.len());
            }
            let indices: Vec<i64> = chunk.iter().map(|&(_, row)| row as i64).collect();
            let indices = Tensor::<B, 1, Int>::from_data(
                TensorData::new(indices, [chunk.len()]),
                &logits.device(),
            );
            logits.select(0, indices)
        })
        .collect();
    join(parts)
}

/// Concatenates tensors along their first axis; one tensor is returned as it is.
fn join<B: Backend, const D: usize, K>(mut parts: Vec<Tensor<B, D, K>>) -> Tensor<B, D, K>
where
    K: burn::tensor::BasicOps<B>,
{
    if parts.len() == 1 {
        parts.swap_remove(0)
    } else {
        Tensor::cat(parts, 0)
    }
}

/// Whether processing a row's logits needs the row's earlier tokens.
fn depends_on_history(config: &GenerationConfig) -> bool {
    config.repetition_penalty != 1.0
        || config.presence_penalty != 0.0
        || config.frequency_penalty != 0.0
        || config.no_repeat_ngram_size > 0
        || (config.min_new_tokens > 0 && !config.eos_token_ids.is_empty())
}

/// Whether two settings without history apply the same arithmetic to logits.
///
/// Seeds, limits, and stopping rules do not matter here. Greedy choice
/// ignores the temperature and every truncation.
fn processed_alike(left: &GenerationConfig, right: &GenerationConfig) -> bool {
    left.strategy == right.strategy
        && left.logit_bias == right.logit_bias
        && (left.strategy == SamplingStrategy::Greedy
            || (left.temperature == right.temperature
                && left.top_k == right.top_k
                && left.top_p == right.top_p
                && left.min_p == right.min_p))
}

#[cfg(test)]
#[path = "selection_tests.rs"]
mod tests;
