//! Repeated random sequences, the task that induction heads solve.
//!
//! Each row draws a period `p`, samples `p` *distinct* tokens, and repeats them
//! until the row is full. Nothing predicts the first copy. From then on every
//! token follows the neighbor it followed one period earlier, so a model that can
//! look back and copy predicts it perfectly. Each row has its own period because
//! with a fixed one the model could learn "copy from 12 tokens ago", which needs
//! no matching of content.

use burn::tensor::{Int, Tensor, TensorData, backend::Backend};
use transformers::{CausalLmInput, SplitMix64};

/// Number of distinct tokens in the synthetic language.
pub const VOCABULARY: usize = 64;
/// Input tokens per row; a row stores one more so that targets can shift by one.
pub const TOKENS: usize = 48;
/// Shortest repeated segment.
pub const MIN_PERIOD: usize = 8;
/// Longest repeated segment; every row then holds at least two full copies.
pub const MAX_PERIOD: usize = 20;

// ANCHOR: batch
/// A batch of repeated sequences, kept on the host until a backend needs it.
#[derive(Clone, Debug)]
pub struct RepeatedBatch {
    /// One row of `TOKENS + 1` token IDs per sequence.
    pub rows: Vec<Vec<i32>>,
    /// Length of the repeated segment in each row.
    pub periods: Vec<usize>,
}

impl RepeatedBatch {
    /// Samples `count` independent sequences from a seeded generator.
    pub fn sample(count: usize, random: &mut SplitMix64) -> Self {
        let mut below = |bound: usize| (random.next_u64() % bound as u64) as usize;
        let (mut rows, mut periods) = (Vec::new(), Vec::new());
        for _ in 0..count {
            let period = MIN_PERIOD + below(MAX_PERIOD - MIN_PERIOD + 1);
            // A partial Fisher-Yates shuffle leaves `period` distinct tokens in front.
            let mut tokens = (0..VOCABULARY as i32).collect::<Vec<_>>();
            for index in 0..period {
                tokens.swap(index, index + below(VOCABULARY - index));
            }
            rows.push(
                (0..=TOKENS)
                    .map(|position| tokens[position % period])
                    .collect(),
            );
            periods.push(period);
        }
        Self { rows, periods }
    }
}
// ANCHOR_END: batch

// ANCHOR: tensors
impl RepeatedBatch {
    /// Model input `[batch, TOKENS]`: every token except each row's last.
    pub fn input<B: Backend>(&self, device: &B::Device) -> CausalLmInput<B> {
        CausalLmInput {
            token_ids: self.ids(device).narrow(1, 0, TOKENS),
            token_mask: None,   // every token is real
            position_ids: None, // positions count from zero
        }
    }

    /// Next-token targets `[batch, TOKENS]`: every token except each row's first.
    pub fn targets<B: Backend>(&self, device: &B::Device) -> Tensor<B, 2, Int> {
        self.ids(device).narrow(1, 1, TOKENS)
    }

    /// One where the target is predictable from an earlier copy, otherwise zero.
    ///
    /// Position `t` repeats position `t - period`, so its next token is known
    /// exactly when `t >= period`.
    pub fn repeats<B: Backend>(&self, device: &B::Device) -> Tensor<B, 2> {
        let mask = self
            .periods
            .iter()
            .flat_map(|&period| (0..TOKENS).map(move |position| f32::from(position >= period)))
            .collect::<Vec<_>>();
        Tensor::from_data(TensorData::new(mask, [self.rows.len(), TOKENS]), device)
    }
}
// ANCHOR_END: tensors

impl RepeatedBatch {
    /// All token IDs as `[batch, TOKENS + 1]`.
    fn ids<B: Backend>(&self, device: &B::Device) -> Tensor<B, 2, Int> {
        let shape = [self.rows.len(), TOKENS + 1];
        Tensor::from_data(TensorData::new(self.rows.concat(), shape), device)
    }
}
