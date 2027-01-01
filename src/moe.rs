//! Sparse mixture-of-experts routing and dispatch.
//!
//! A router assigns scores to `E` experts and evaluates only `K` of them for
//! each token. The output is `sum_{j in S} w_j Expert_j(x)`, optionally plus
//! always-active shared experts `g(x) * sum_s Shared_s(x)` with an optional
//! sigmoid gate `g`. The routing policy (softmax or sigmoid scores, ordering,
//! group pruning, selection-only correction bias, renormalization, scale, and
//! projection precision) lives in [`router`] and is shared by every family;
//! the defaults reproduce Qwen/Mixtral softmax top-k routing.
//!
//! Dispatch reads the compact `[tokens, K]` expert IDs to the host once (one
//! synchronization, which also carries a per-token non-finite flag), groups
//! the flattened `(token, slot)` assignments by expert with a verified stable
//! counting sort, and uploads that permutation once. Experts are then taken
//! in blocks of whole experts holding at most `max(tokens, 16384)` routed rows:
//! each block gathers its input rows and weights with one `select`, evaluates
//! each active expert on a contiguous slice, and accumulates its weighted
//! contributions with one `select_assign`. Decode and short prompts fit one
//! block; a long prefill takes about `K` blocks, so the gathered buffers stay
//! near the residual input's size instead of `K` times larger. The
//! permutation is expert-major and token-major within an expert, so each
//! token's contributions are summed in the same order as a per-expert loop
//! and results are bit-identical to it for any block size. Unselected experts
//! are never evaluated. Expert inputs and mixture weights remain
//! differentiable tensors; only the discrete IDs leave the device.

use std::ops::Range;

use burn::{
    module::{Module, Param},
    nn::{LinearConfig, LinearLayout},
    tensor::{
        Bool, DType, ElementConversion, FloatDType, IndexingUpdateOp, Int, Tensor, TensorData,
        activation, backend::Backend,
    },
};

use crate::{
    Error, Result,
    architecture::{Activation, TokenMask},
    feed_forward::{ClampedSwiGlu, GatedFeedForward, GatedFeedForwardConfig},
    intervention::{Hooks, Layer, PointInfo},
    layout, operations,
    projection::{
        Projection,
        rows::{RowMap, RowScaled, flattened_rows, row_view},
    },
};

mod assignment;
pub(crate) mod experts;
mod geometry;
pub(crate) mod hooks;
#[cfg(test)]
/// A sparse layer evaluated by loops on the host, for tests of the activation points.
pub(crate) mod host;
pub mod router;
mod slots;
#[cfg(test)]
/// Host-side grouping oracle and the uniform-precision dispatch shorthand used by tests.
mod test_oracle;
mod weights;

use assignment::{ExpertAssignmentPlan, InvalidExpertId, RoutedIdsError, plan_expert_assignments};
use experts::{ExpertBank, GatedExperts};
use geometry::{
    ExpertBankViolation, check_expert_bank, check_router_cardinality, expert_ids_within,
};
use hooks::MoeHooks;
pub(crate) use router::deterministic_top_k;
pub use router::{
    ExpertSelection, GroupLimitedSelection, GroupScore, PrunedExpertScore,
    RenormalizationDenominator, RouteDecision, RouterConfig, RouterProjectionPrecision,
    RouterScoring, RoutingPolicy, ScoringOrder, router_logits,
};
#[cfg(test)]
pub(crate) use test_oracle::group_selected_experts;
pub use weights::ExpertsRef;

/// Rounding boundary for selected router weights in a sparse expert block.
///
/// This is independent of router-softmax precision. Both modes may rank and
/// normalize in FP32; they differ in whether a selected probability is rounded
/// before or after multiplication by a reduced-precision expert output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutedWeightingPrecision {
    /// Round selected weights to the residual dtype before multiplication.
    #[default]
    Residual,
    /// Multiply expert outputs and selected weights in FP32, then round each contribution.
    Fp32ThenResidual,
}

/// Configuration for routed and optionally shared gated experts.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SparseMoeConfig {
    /// Residual-stream width accepted and returned by every expert.
    pub hidden_size: usize,
    /// Intermediate width of each routed and shared expert.
    pub intermediate_size: usize,
    /// Number of independently parameterized routed experts.
    pub routed_experts: usize,
    /// Number of routed experts selected for each token.
    pub experts_per_token: usize,
    /// Number of experts evaluated for every token.
    pub shared_experts: usize,
    /// Expert gate activation.
    pub activation: Activation,
    /// Whether selected router weights are normalized to sum to one.
    pub renormalize_selected: bool,
    /// Scale applied to the complete routed-expert contribution.
    pub routed_scale: f64,
    /// Rounding boundary for selected probabilities and expert outputs.
    #[serde(default)]
    pub weighting_precision: RoutedWeightingPrecision,
    /// Whether expert projections contain additive biases.
    pub expert_bias: bool,
    /// Scoring, ordering, eligibility, bias, and precision policy of the router.
    #[serde(default)]
    pub routing: RoutingPolicy,
    /// Whether a sigmoid gate `sigmoid(x w)` scales the summed shared experts
    /// (Qwen3-Next / Qwen3.5-MoE `shared_expert_gate`).
    #[serde(default)]
    pub shared_expert_gate: bool,
}

impl SparseMoeConfig {
    /// Creates a bias-free top-k SwiGLU router without shared experts.
    pub fn new(
        hidden_size: usize,
        intermediate_size: usize,
        routed_experts: usize,
        experts_per_token: usize,
    ) -> Self {
        Self {
            hidden_size,
            intermediate_size,
            routed_experts,
            experts_per_token,
            shared_experts: 0,
            activation: Activation::Silu,
            renormalize_selected: true,
            routed_scale: 1.0,
            weighting_precision: RoutedWeightingPrecision::Residual,
            expert_bias: false,
            routing: RoutingPolicy::default(),
            shared_expert_gate: false,
        }
    }

    /// Returns the complete routing specification implied by this configuration.
    #[must_use]
    pub fn router_config(&self) -> RouterConfig {
        RouterConfig {
            experts: self.routed_experts,
            experts_per_token: self.experts_per_token,
            policy: self.routing,
            renormalize_selected: self.renormalize_selected,
            routed_scale: self.routed_scale,
        }
    }

    /// Validates sparse cardinalities and expert numerical parameters.
    pub fn validate(&self) -> Result<()> {
        let overflow = |projection: &str| {
            Error::configuration(
                "moe.projection_shape",
                format!("{projection} matrix element count overflows usize"),
            )
        };
        match check_expert_bank(
            self.hidden_size,
            self.intermediate_size,
            self.routed_experts,
            self.experts_per_token,
        ) {
            Ok(()) => {}
            Err(ExpertBankViolation::ZeroWidth) => {
                return Err(Error::configuration(
                    "moe",
                    "hidden_size, intermediate_size, and routed_experts must be non-zero",
                ));
            }
            Err(ExpertBankViolation::ExpertMatrixOverflow) => return Err(overflow("expert")),
            Err(ExpertBankViolation::RouterMatrixOverflow) => return Err(overflow("router")),
            Err(ExpertBankViolation::ExpertsPerToken) => {
                return Err(Error::configuration(
                    "moe.experts_per_token",
                    "must be in 1..=routed_experts",
                ));
            }
        }
        if !self.routed_scale.is_finite() || self.routed_scale <= 0.0 {
            return Err(Error::configuration(
                "moe.routed_scale",
                "must be finite and greater than zero",
            ));
        }
        if self.shared_expert_gate && self.shared_experts == 0 {
            return Err(Error::configuration(
                "moe.shared_expert_gate",
                "requires at least one shared expert to gate",
            ));
        }
        self.router_config().validate()
    }

    /// Initializes the router and all expert parameter sets.
    pub fn init<B: Backend>(&self, device: &B::Device) -> Result<SparseMoe<B>> {
        self.validate()?;
        let expert_config = GatedFeedForwardConfig::new(self.hidden_size, self.intermediate_size)
            .with_activation(self.activation)
            .with_bias(self.expert_bias);
        let routed = (0..self.routed_experts)
            .map(|_| expert_config.init(device))
            .collect::<Result<Vec<_>>>()?;
        let shared = (0..self.shared_experts)
            .map(|_| expert_config.init(device))
            .collect::<Result<Vec<_>>>()?;
        let router = operations::init_linear(
            &LinearConfig::new(self.hidden_size, self.routed_experts)
                .with_bias(self.routing.router_bias)
                .with_layout(LinearLayout::Col),
            device,
        );
        // Like DeepSeek-V3 and Nemotron-H, the selection bias is an FP32
        // buffer: it changes discrete choices but is not trained by gradients.
        let correction_bias = self.routing.correction_bias.then(|| {
            Param::from_tensor(Tensor::zeros([self.routed_experts], (device, DType::F32)))
                .set_require_grad(false)
        });
        let shared_expert_gate = self.shared_expert_gate.then(|| {
            operations::init_linear(
                &LinearConfig::new(self.hidden_size, 1)
                    .with_bias(false)
                    .with_layout(LinearLayout::Col),
                device,
            )
        });
        Ok(SparseMoe {
            router,
            routed,
            shared,
            experts_per_token: self.experts_per_token,
            renormalize_selected: self.renormalize_selected,
            routed_scale: self.routed_scale,
            weighting_precision: self.weighting_precision,
            hidden_size: self.hidden_size,
            routing: self.routing,
            correction_bias,
            shared_expert_gate,
        })
    }
}

/// Sparse router output and optional inspection data.
#[derive(Clone, Debug)]
pub struct SparseMoeOutput<B: Backend> {
    /// Weighted routed and shared expert output.
    pub hidden_state: Tensor<B, 3>,
    /// Pre-softmax router scores shaped `[batch, sequence, experts]`.
    pub router_logits: Tensor<B, 3>,
    /// Selected expert IDs shaped `[batch, sequence, experts_per_token]`.
    pub selected_experts: Tensor<B, 3, Int>,
    /// Selected probabilities after optional renormalization and routed scaling.
    pub selected_weights: Tensor<B, 3>,
    /// Number of token assignments dispatched to each routed expert.
    ///
    /// The sum is `batch * sequence * experts_per_token`. A zero entry proves
    /// that the portable dispatcher skipped that expert's feed-forward graph.
    pub expert_token_counts: Vec<usize>,
    /// Number of routed expert graphs that were actually evaluated.
    pub evaluated_experts: usize,
}

/// Device output and host-side accounting from one selected-expert dispatch.
///
/// This internal result deliberately excludes routing tensors: callers retain
/// those tensors for diagnostics while this value owns only the differentiable
/// weighted expert sum and inexpensive assignment counts.
#[derive(Clone, Debug)]
pub(crate) struct RoutedExpertDispatch<B: Backend> {
    /// Weighted routed-expert sum shaped `[tokens, hidden]`.
    pub(crate) hidden_state: Tensor<B, 2>,
    /// Number of `(token, slot)` assignments owned by every expert.
    pub(crate) expert_token_counts: Vec<usize>,
    /// Number of expert graphs evaluated by this invocation.
    pub(crate) evaluated_experts: usize,
}

/// Numerical policy for weighting and accumulating routed expert outputs.
///
/// The distinction is observable in reduced precision. Qwen multiplies each
/// reduced-precision expert output by its FP32 routing weight, rounds that
/// weighted contribution to the residual dtype, and only then performs
/// `index_add`. DeepSeek instead retains the weighted contributions and their
/// complete sum in FP32 before one final cast at the routed-block boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RoutedExpertPrecision {
    /// Dtype used for the elementwise expert-output/router-weight product.
    pub(crate) multiplication_dtype: DType,
    /// Dtype of the destination and every contribution entering index-add.
    pub(crate) accumulation_dtype: DType,
}

impl RoutedExpertPrecision {
    /// Uses one dtype for multiplication and accumulation.
    pub(crate) const fn uniform(dtype: DType) -> Self {
        Self {
            multiplication_dtype: dtype,
            accumulation_dtype: dtype,
        }
    }

    /// Keeps routing weights FP32 but rounds each contribution before summing.
    pub(crate) const fn fp32_weights_round_each(accumulation_dtype: DType) -> Self {
        Self {
            multiplication_dtype: DType::F32,
            accumulation_dtype,
        }
    }

    /// Rejects integer or Boolean policies before backend kernels execute.
    fn validate(self) -> Result<()> {
        if !self.multiplication_dtype.is_float() || !self.accumulation_dtype.is_float() {
            return Err(Error::configuration(
                "moe.dispatch.precision",
                format!(
                    "multiplication and accumulation dtypes must be floating point, found {:?} and {:?}",
                    self.multiplication_dtype, self.accumulation_dtype
                ),
            ));
        }
        Ok(())
    }
}

/// Multiplies an expert output by its routing weights at the configured precision.
///
/// Explicit casts make the rounding point backend-independent. In particular,
/// this does not rely on implicit mixed-dtype promotion when an F16 expert is
/// multiplied by an FP32 routing probability.
fn weighted_expert_contribution<B: Backend>(
    expert_output: Tensor<B, 2>,
    weights: Tensor<B, 2>,
    precision: RoutedExpertPrecision,
) -> Tensor<B, 2> {
    (expert_output.cast(precision.multiplication_dtype)
        * weights.cast(precision.multiplication_dtype))
    .cast(precision.accumulation_dtype)
}

/// Reads `[tokens, K]` expert IDs (and optional NaN flags) in one transfer and plans dispatch.
///
/// The NaN flags, when present, are appended as an extra integer column so a
/// single device-to-host copy carries both. A flagged token is reported as a
/// contextual error rather than being dispatched with meaningless weights.
fn read_assignment_plan<B: Backend>(
    selected_experts: Tensor<B, 2, Int>,
    non_finite_tokens: Option<Tensor<B, 1, Bool>>,
    routed_experts: usize,
) -> Result<ExpertAssignmentPlan> {
    let [tokens, slots] = selected_experts.dims();
    if routed_experts == 0 || tokens == 0 || slots == 0 {
        return Err(Error::shape(
            "moe.selected_experts",
            "[tokens>0, top_k>0] with at least one routed expert",
            format!("shape=[{tokens}, {slots}], routed_experts={routed_experts}"),
        ));
    }
    let assignments = assignment::routed_assignment_count(tokens, slots).ok_or_else(|| {
        Error::shape(
            "moe.selected_experts",
            "a tokens * top_k product representable by the i64 index type",
            format!("{tokens} * {slots}"),
        )
    })?;
    let flagged = non_finite_tokens.is_some();
    let host = match non_finite_tokens {
        Some(flags) => Tensor::cat(
            vec![selected_experts, layout::insert_axis(flags.int(), 1)],
            1,
        ),
        None => selected_experts,
    };
    let values = host
        .try_into_data()
        .map_err(|error| {
            Error::BackendCapability(format!(
                "failed to read selected expert IDs from backend: {error}"
            ))
        })?
        .to_vec::<B::IntElem>()
        .map_err(|error| {
            Error::BackendCapability(format!(
                "failed to decode selected expert IDs from backend: {error}"
            ))
        })?
        .into_iter()
        .map(|value| value.elem::<i64>())
        .collect::<Vec<_>>();
    // `slots > 0`, and `tokens * slots <= i64::MAX` with `tokens > 0` keeps `slots + 1` in range.
    let ids =
        assignment::routed_ids(&values, tokens, slots, flagged).map_err(|error| match error {
            RoutedIdsError::Length { found } => Error::shape(
                "moe.selected_experts",
                format!("{assignments} integer routing IDs"),
                format!("{found} values"),
            ),
            RoutedIdsError::NonFinite { token } => Error::shape(
                "moe.router_scores",
                "finite router scores and weights for every token",
                format!("non-finite router score or weight for flattened token {token}"),
            ),
        })?;
    plan_expert_assignments(&ids, routed_experts).map_err(
        |InvalidExpertId { assignment, expert }| {
            Error::shape(
                "moe.selected_experts",
                format!("expert IDs in 0..{routed_experts}"),
                format!("expert ID {expert} at flattened assignment {assignment}"),
            )
        },
    )
}

/// Fewest routed rows that sparse dispatch gathers at once.
///
/// Dispatch materializes the gathered inputs and weighted outputs of a block
/// of experts together. Blocks hold up to `max(tokens, this)` assignments, so
/// those buffers stay about as large as the residual input itself (or a few
/// MiB for short inputs) instead of `top_k` times larger, while still taking
/// only about `top_k` gather/scatter rounds for a long prefill and a single
/// round for decode-sized inputs.
pub(crate) const MIN_DISPATCH_BLOCK_ASSIGNMENTS: usize = 16_384;

/// The routed rows of one dispatch, grouped by expert on the host and on the device.
///
/// Row `r` holds assignment `a = order[r] = token * K + slot`: expert `e` evaluates the
/// state of that token, and weight `a` scales the result. The rows of one expert are
/// contiguous and in token order.
struct RoutedRows<B: Backend> {
    /// Token states `[tokens, width]`.
    input: Tensor<B, 2>,
    /// Batch row of every token, if some adapter of an expert weighs rows differently.
    batch_rows: Option<RowMap<B>>,
    /// Mixture weight of every flattened assignment, `[tokens * K]`.
    weights: Tensor<B, 1>,
    /// The verified order of the assignments and the range of each expert.
    plan: ExpertAssignmentPlan,
    /// The same order on the device, `[tokens * K]`.
    order: Tensor<B, 1, Int>,
    /// Slots per token `K` in the backend's index type.
    slots: i64,
    /// First expert of every block, and the number of experts at the end.
    blocks: Vec<usize>,
    /// Dtypes of the weighted products and of their sum.
    precision: RoutedExpertPrecision,
}

/// Consecutive whole experts whose rows are gathered together.
struct DispatchBlock<B: Backend> {
    /// Experts of the block; some of them may have no row.
    experts: Range<usize>,
    /// The block's part of the dispatch order.
    rows: Range<usize>,
    /// Flattened assignment of each row, `[rows]`.
    assignments: Tensor<B, 1, Int>,
    /// Flattened token of each row, `[rows]`.
    tokens: Tensor<B, 1, Int>,
}

impl<B: Backend> RoutedRows<B> {
    /// Reads the expert IDs, groups the assignments, and uploads their order.
    ///
    /// `budget` bounds the rows of a block (see [`assignment::dispatch_blocks`]).
    ///
    /// # Errors
    ///
    /// Returns the errors of [`read_assignment_plan`] for routes to `experts` experts.
    #[allow(clippy::too_many_arguments)]
    fn new(
        input: Tensor<B, 2>,
        batch_rows: Option<RowMap<B>>,
        weights: Tensor<B, 2>,
        selected_experts: Tensor<B, 2, Int>,
        non_finite_tokens: Option<Tensor<B, 1, Bool>>,
        experts: usize,
        precision: RoutedExpertPrecision,
        budget: usize,
    ) -> Result<Self> {
        let slots = selected_experts.dims()[1];
        let plan = read_assignment_plan(selected_experts, non_finite_tokens, experts)?;
        let assignments = plan.order.len();
        // `read_assignment_plan` accepted `tokens * K <= i64::MAX` with `tokens > 0`,
        // and every order entry is an assignment index below that count, so both
        // exact conversions succeed.
        let (Some(signed_order), Some(slots)) = (
            assignment::signed_order(&plan.order),
            assignment::signed_index(slots),
        ) else {
            return Err(Error::shape(
                "moe.selected_experts",
                "a tokens * top_k product representable by the i64 index type",
                format!("{assignments} assignments of {slots} slots"),
            ));
        };
        let order = TensorData::new(signed_order, [assignments]);
        Ok(Self {
            order: Tensor::from_data(order, &input.device()),
            weights: weights.reshape([assignments]),
            input,
            batch_rows,
            slots,
            // The plan's offsets are ordered pairwise, which is the precondition of
            // the block planners; the blocks partition the experts into runs.
            blocks: assignment::dispatch_blocks(&plan.offsets, budget),
            plan,
            precision,
        })
    }

    /// Returns the blocks that have rows, in expert order.
    fn blocks(&self) -> impl Iterator<Item = DispatchBlock<B>> + '_ {
        self.blocks.windows(2).filter_map(|bounds| {
            let experts = bounds[0]..bounds[1];
            let (start, count) =
                assignment::block_row_range(&self.plan.offsets, experts.start, experts.end);
            (count > 0).then(|| {
                let assignments = self.order.clone().narrow(0, start, count);
                DispatchBlock {
                    experts,
                    rows: start..start + count,
                    tokens: assignments.clone().div_scalar(self.slots),
                    assignments,
                }
            })
        })
    }

    /// Gathers the states that the rows of a block read, `[rows, width]`.
    fn gather_inputs(&self, block: &DispatchBlock<B>) -> Tensor<B, 2> {
        self.input.clone().select(0, block.tokens.clone())
    }

    /// Returns the batch row of every state that `expert` evaluates, if it needs them.
    ///
    /// Almost no expert does, and listing them takes a device operation. `tokens` names
    /// the flattened token of every state.
    fn rows_for(
        &self,
        experts: &impl ExpertBank<B>,
        expert: usize,
        tokens: impl FnOnce() -> Tensor<B, 1, Int>,
    ) -> Option<RowMap<B>> {
        self.batch_rows
            .as_ref()
            .filter(|_| experts.has_row_weights(expert))
            .map(|rows| rows.select(tokens()))
    }

    /// Lets every expert that has rows in a block compute from its part of `inputs`.
    ///
    /// `inputs` are those of [`Self::gather_inputs`]. `compute(expert, input, rows, local)`
    /// gets the expert's `[rows, width]` states, their batch rows from
    /// [`Self::rows_for`], and their place `local` within the block. The results are
    /// joined in dispatch order.
    ///
    /// # Errors
    ///
    /// Returns the first error of `compute`.
    fn evaluate_block(
        &self,
        experts: &impl ExpertBank<B>,
        block: &DispatchBlock<B>,
        inputs: &Tensor<B, 2>,
        mut compute: impl FnMut(
            usize,
            Tensor<B, 2>,
            Option<&RowMap<B>>,
            Range<usize>,
        ) -> Result<Tensor<B, 2>>,
    ) -> Result<Tensor<B, 2>> {
        let mut results = Vec::with_capacity(block.experts.len());
        for expert in block.experts.clone() {
            // Rows `local..local + count` of the gathered block, never past its end.
            let (local, count) =
                assignment::block_expert_rows(&self.plan.offsets, block.experts.start, expert);
            if count > 0 {
                let input = inputs.clone().narrow(0, local, count);
                let rows = self.rows_for(experts, expert, || {
                    block.tokens.clone().narrow(0, local, count)
                });
                results.push(compute(expert, input, rows.as_ref(), local..local + count)?);
            }
        }
        Ok(Tensor::cat(results, 0))
    }

    /// Returns the number of slots `K` of every token.
    fn slots(&self) -> usize {
        self.plan.order.len() / self.input.dims()[0]
    }

    /// Lets every expert compute from its input rows, block by block.
    ///
    /// `compute(expert, input, rows)` is that of [`Self::evaluate_block`].
    /// Returns the `[tokens * K, ..]` results of all rows in dispatch order.
    ///
    /// # Errors
    ///
    /// Returns the first error of `compute`.
    fn evaluate(
        &self,
        experts: &impl ExpertBank<B>,
        mut compute: impl FnMut(usize, Tensor<B, 2>, Option<&RowMap<B>>) -> Result<Tensor<B, 2>>,
    ) -> Result<Tensor<B, 2>> {
        let results = self
            .blocks()
            .map(|block| {
                let inputs = self.gather_inputs(&block);
                self.evaluate_block(experts, &block, &inputs, |expert, input, rows, _| {
                    compute(expert, input, rows)
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Tensor::cat(results, 0))
    }

    /// Lets every expert that has rows compute from their range in the dispatch order.
    ///
    /// `compute(expert, range, rows)` also gets the batch rows from [`Self::rows_for`].
    /// Returns the `[tokens * K, ..]` results of all rows, joined in that order.
    ///
    /// # Errors
    ///
    /// Returns the first error of `compute`.
    fn map_experts(
        &self,
        experts: &impl ExpertBank<B>,
        mut compute: impl FnMut(usize, Range<usize>, Option<&RowMap<B>>) -> Result<Tensor<B, 2>>,
    ) -> Result<Tensor<B, 2>> {
        let ranges = self
            .plan
            .offsets
            .windows(2)
            .map(|bounds| bounds[0]..bounds[1]);
        let results = ranges
            .enumerate()
            .filter(|(_, range)| !range.is_empty())
            .map(|(expert, range)| {
                let rows = self.rows_for(experts, expert, || {
                    self.order
                        .clone()
                        .narrow(0, range.start, range.len())
                        .div_scalar(self.slots)
                });
                compute(expert, range, rows.as_ref())
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Tensor::cat(results, 0))
    }
}

/// Evaluates selected experts with one ID transfer and a few gathers and scatter-adds.
///
/// `flat_input` is `[tokens, width]`, and `flat_weights` and `selected_experts` are
/// `[tokens, K]`. Expert `e` of the bank evaluates its gathered `[assignments_e, width]`
/// rows, returning `[assignments_e, out]`. Contributions `expert(x) * w` are formed with
/// `precision` and accumulated in expert-major, token-major order, which matches a
/// per-expert loop of `select_assign` calls bit for bit. Experts are processed in blocks
/// of at most `max(tokens, MIN_DISPATCH_BLOCK_ASSIGNMENTS)` routed rows (an expert is
/// never split), which bounds peak memory without changing that order. A `[tokens]`
/// non-finite flag tensor can ride along with the ID transfer; any flagged token is a
/// contextual error. `batch_rows` names the batch row of every token; experts need it
/// only if [`ExpertBank::has_row_weights`].
///
/// With `hooks`, a pass in which something needs [`Layer::expert_neurons`] or
/// [`Layer::expert_outputs`] computes all contributions first and holds them per token
/// and slot (see [`hooks`]). Every other pass runs as if there were none.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_routed_experts<B: Backend>(
    flat_input: Tensor<B, 2>,
    batch_rows: Option<&RowMap<B>>,
    flat_weights: Tensor<B, 2>,
    selected_experts: Tensor<B, 2, Int>,
    non_finite_tokens: Option<Tensor<B, 1, Bool>>,
    experts: &impl ExpertBank<B>,
    precision: RoutedExpertPrecision,
    hooks: Option<&mut MoeHooks<'_, '_, B>>,
) -> Result<RoutedExpertDispatch<B>> {
    let budget = flat_input.dims()[0].max(MIN_DISPATCH_BLOCK_ASSIGNMENTS);
    dispatch_routed_experts_in_blocks(
        flat_input,
        batch_rows,
        flat_weights,
        selected_experts,
        non_finite_tokens,
        experts,
        precision,
        hooks,
        budget,
    )
}

/// [`dispatch_routed_experts`] with an explicit routed-row budget per block.
///
/// The plan is uploaded once as an expert-major permutation of flattened
/// assignments; token rows follow on the device as `assignment / K`. Each
/// block of whole experts (see [`assignment::dispatch_blocks`]) narrows
/// that permutation, gathers its input rows and weights, evaluates its
/// experts on contiguous slices, and scatter-adds the concatenated
/// contributions. Blocks run in expert order, so every token still receives
/// its contributions in the per-expert loop's order for any budget.
#[allow(clippy::too_many_arguments)]
fn dispatch_routed_experts_in_blocks<B: Backend>(
    flat_input: Tensor<B, 2>,
    batch_rows: Option<&RowMap<B>>,
    flat_weights: Tensor<B, 2>,
    selected_experts: Tensor<B, 2, Int>,
    non_finite_tokens: Option<Tensor<B, 1, Bool>>,
    experts: &impl ExpertBank<B>,
    precision: RoutedExpertPrecision,
    hooks: Option<&mut MoeHooks<'_, '_, B>>,
    budget: usize,
) -> Result<RoutedExpertDispatch<B>> {
    precision.validate()?;
    let tokens = flat_input.dims()[0];
    let device = flat_input.device();
    let rows = RoutedRows::new(
        flat_input,
        batch_rows.cloned(),
        flat_weights,
        selected_experts,
        non_finite_tokens,
        experts.count(),
        precision,
        budget,
    )?;
    let observed = match hooks {
        Some(hooks) => hooks.contributions(experts, &rows)?,
        None => None,
    };
    let mut hidden_state: Option<Tensor<B, 2>> = None;
    let mut add = |token_rows: Tensor<B, 1, Int>, contributions: Tensor<B, 2>| {
        let accumulator = hidden_state.take().unwrap_or_else(|| {
            Tensor::zeros(
                [tokens, contributions.dims()[1]],
                (&device, precision.accumulation_dtype),
            )
        });
        hidden_state =
            Some(accumulator.select_assign(0, token_rows, contributions, IndexingUpdateOp::Add));
    };
    for block in rows.blocks() {
        if let Some(contributions) = &observed {
            let own = contributions
                .clone()
                .narrow(0, block.rows.start, block.rows.len());
            add(block.tokens, own);
            continue;
        }
        let inputs = rows.gather_inputs(&block);
        let weights = rows.weights.clone().select(0, block.assignments.clone());
        let weights = layout::insert_axis::<_, 1, 2, _>(weights, 1);
        let compute = |expert, input, batch_rows: Option<&RowMap<B>>, local: Range<usize>| {
            let output = experts.run(expert, input, batch_rows)?;
            let weights = weights.clone().narrow(0, local.start, local.len());
            Ok(weighted_expert_contribution(output, weights, precision))
        };
        let contributions = rows.evaluate_block(experts, &block, &inputs, compute)?;
        // The gathered rows live until the sum has its memory. Freed earlier, they leave a
        // hole that the sum takes, and the next block needs new pages: 9% of the time of a
        // dispatch in two blocks on Flex.
        add(block.tokens, contributions);
    }
    // `read_assignment_plan` rejects empty routing, so some block had rows.
    let hidden_state = hidden_state.ok_or_else(|| {
        Error::shape(
            "moe.selected_experts",
            "at least one routed assignment",
            "no assignments",
        )
    })?;
    let expert_token_counts = assignment::range_lengths(&rows.plan.offsets);
    Ok(RoutedExpertDispatch {
        hidden_state,
        evaluated_experts: expert_token_counts
            .iter()
            .filter(|&&count| count > 0)
            .count(),
        expert_token_counts,
    })
}

impl<B: Backend> SparseMoeOutput<B> {
    /// Computes Qwen-style differentiable switch-transformer load balancing.
    ///
    /// For routing probabilities `p[t,e]` and top-k assignment indicators
    /// `a[t,j,e]`, the loss is
    /// `E * sum(j,e, mean_t(a[t,j,e]) * mean_t(p[t,e]))`.
    /// An optional semantic mask excludes padding from both means. The selected
    /// expert IDs are treated as discrete decisions while gradients continue
    /// through the full FP32 router probabilities.
    pub fn load_balancing_loss(&self, token_mask: Option<&TokenMask<B>>) -> Result<Tensor<B, 1>> {
        load_balancing_loss(
            self.router_logits.clone(),
            self.selected_experts.clone(),
            token_mask,
        )
    }
}

/// Computes load balancing from router logits and discrete top-k assignments.
///
/// This free form is useful to architecture runtimes that compact ragged rows
/// independently, then reconstruct rectangular diagnostic tensors afterward.
pub fn load_balancing_loss<B: Backend>(
    router_logits: Tensor<B, 3>,
    selected_experts: Tensor<B, 3, Int>,
    token_mask: Option<&TokenMask<B>>,
) -> Result<Tensor<B, 1>> {
    let [batch, sequence, experts] = router_logits.dims();
    let selected = selected_experts.dims()[2];
    if batch == 0 || sequence == 0 || experts == 0 || selected == 0 {
        return Err(Error::shape(
            "moe.router_diagnostics",
            "non-empty [batch, sequence, experts] logits and top-k assignments",
            format!(
                "logits={:?}, selected={:?}",
                router_logits.dims(),
                selected_experts.dims()
            ),
        ));
    }
    if selected_experts.dims()[..2] != [batch, sequence] {
        return Err(Error::shape(
            "moe.selected_experts",
            format!("[{batch}, {sequence}, top_k]"),
            format!("{:?}", selected_experts.dims()),
        ));
    }
    if let Some(mask) = token_mask
        && mask.as_tensor().dims() != [batch, sequence]
    {
        return Err(Error::shape(
            "moe.token_mask",
            format!("[{batch}, {sequence}]"),
            format!("{:?}", mask.as_tensor().dims()),
        ));
    }
    let (minimum, maximum) = expert_id_range(selected_experts.clone())?;
    if !expert_ids_within(minimum, maximum, experts) {
        return Err(Error::shape(
            "moe.selected_experts",
            format!("expert IDs in 0..{experts}"),
            format!("observed range {minimum}..={maximum}"),
        ));
    }
    let tokens = batch.checked_mul(sequence).ok_or_else(|| {
        Error::shape(
            "moe.router_diagnostics",
            "a batch * sequence product representable by usize",
            format!("{batch} * {sequence}"),
        )
    })?;
    // Indicators and masks are built directly in F32 so a reduced-precision
    // device default cannot introduce a mixed-dtype product.
    let assignments = if experts == 1 {
        // Burn's one-hot needs two classes; with one expert every slot selects it.
        Tensor::<B, 4>::ones(
            [batch, sequence, selected, 1],
            (&router_logits.device(), DType::F32),
        )
    } else {
        selected_experts.one_hot::<4>(experts).cast(FloatDType::F32)
    };
    let probabilities = activation::softmax(router_logits.cast(DType::F32), 2);
    let (assignment_mean, probability_mean) = match token_mask {
        Some(mask) => {
            let valid = mask.as_tensor().clone().cast(FloatDType::F32);
            let denominator = valid.clone().sum().clamp_min(1.0);
            let assignment_mean = (assignments
                * layout::reshape(valid.clone(), [batch, sequence, 1, 1])
                    .expand([batch, sequence, selected, experts]))
            .reshape([tokens, selected, experts])
            .sum_dim(0)
                / denominator.clone().reshape([1, 1, 1]);
            let probability_mean = (probabilities
                * layout::reshape(valid, [batch, sequence, 1]).expand([batch, sequence, experts]))
            .reshape([tokens, experts])
            .sum_dim(0)
                / denominator.reshape([1, 1]);
            (assignment_mean, probability_mean)
        }
        None => (
            assignments.reshape([tokens, selected, experts]).mean_dim(0),
            probabilities.reshape([tokens, experts]).mean_dim(0),
        ),
    };
    Ok((assignment_mean * probability_mean.unsqueeze::<3>()).sum() * experts as f64)
}

/// Reads the smallest and largest expert ID with one device-to-host transfer.
///
/// Concatenating both reductions before the read halves the synchronizations
/// of two separate scalar reads.
fn expert_id_range<B: Backend>(selected_experts: Tensor<B, 3, Int>) -> Result<(i64, i64)> {
    let failure = |error: &dyn core::fmt::Display| {
        Error::BackendCapability(format!("failed to validate routed expert IDs: {error}"))
    };
    let range = Tensor::cat(
        vec![selected_experts.clone().min(), selected_experts.max()],
        0,
    )
    .try_into_data()
    .map_err(|error| failure(&error))?
    .to_vec::<B::IntElem>()
    .map_err(|error| failure(&format!("{error:?}")))?;
    match range.as_slice() {
        [minimum, maximum] => Ok((minimum.elem::<i64>(), maximum.elem::<i64>())),
        other => Err(Error::BackendCapability(format!(
            "expected two expert-ID bounds, read {} values",
            other.len()
        ))),
    }
}

/// Trainable sparse MoE with independent routed and shared expert weights.
#[derive(Module, Debug)]
pub struct SparseMoe<B: Backend> {
    /// Token-to-expert router projection `[hidden, experts]`, biased only when
    /// the routing policy enables `router_bias`.
    pub router: Projection<B>,
    /// Experts invoked only when selected by top-k routing.
    pub routed: Vec<GatedFeedForward<B>>,
    /// Experts evaluated and added for every token.
    pub shared: Vec<GatedFeedForward<B>>,
    /// Number of selected routed experts per token.
    pub experts_per_token: usize,
    /// Whether top-k weights are renormalized.
    pub renormalize_selected: bool,
    /// Multiplicative routed-output scale.
    pub routed_scale: f64,
    /// Explicit route-weight/expert-output rounding policy.
    #[module(skip)]
    pub weighting_precision: RoutedWeightingPrecision,
    /// Residual-stream width used when flattening tokens.
    pub hidden_size: usize,
    /// Scoring, ordering, eligibility, bias, and precision policy of the router.
    #[module(skip)]
    pub routing: RoutingPolicy,
    /// Frozen FP32 `[experts]` bias added to scores for selection only.
    pub correction_bias: Option<Param<Tensor<B, 1>>>,
    /// Optional `[hidden, 1]` projection whose sigmoid scales the shared-expert sum.
    pub shared_expert_gate: Option<Projection<B>>,
}

impl<B: Backend> SparseMoe<B> {
    /// Returns the routing specification of this instantiated module.
    #[must_use]
    pub fn router_config(&self) -> RouterConfig {
        RouterConfig {
            experts: self.routed.len(),
            experts_per_token: self.experts_per_token,
            policy: self.routing,
            renormalize_selected: self.renormalize_selected,
            routed_scale: self.routed_scale,
        }
    }

    /// Test shorthand for [`Self::dispatch_with_unit`] with ordinary (unclamped) experts.
    ///
    /// `precision` fixes the multiplication and accumulation dtypes
    /// independently of expert execution, so DeepSeek can sum
    /// reduced-precision experts in FP32 while Qwen keeps its residual-stream
    /// convention; tests drive both conventions through it directly.
    ///
    /// # Errors
    ///
    /// As [`Self::dispatch_with_unit`].
    #[cfg(test)]
    fn dispatch_selected_experts_with_precision(
        &self,
        flat_input: Tensor<B, 2>,
        flat_weights: Tensor<B, 2>,
        selected_experts: Tensor<B, 2, Int>,
        non_finite_tokens: Option<Tensor<B, 1, Bool>>,
        precision: RoutedExpertPrecision,
    ) -> Result<RoutedExpertDispatch<B>> {
        self.dispatch_with_unit(
            flat_input,
            flat_weights,
            selected_experts,
            non_finite_tokens,
            precision,
            None,
            None,
            None,
        )
    }

    /// Returns the batch row of every token of a flattened `[batch, sequence]` input,
    /// if some adapter of an expert or of the shared branch weighs rows differently.
    fn token_rows(&self, shape: [usize; 2], device: &B::Device) -> Option<RowMap<B>> {
        flattened_rows(self.routed.iter().chain(&self.shared), shape, device).or_else(|| {
            self.shared_expert_gate
                .has_row_weights()
                .then(|| RowMap::flattened(shape, device))
        })
    }

    /// Validates dispatch shapes, then evaluates only the experts named by
    /// top-k assignments, each through [`GatedFeedForward::forward_clamped`]
    /// with `unit` when it is given, and through its ordinary gated
    /// activation otherwise.
    ///
    /// Discrete IDs (and the optional per-token non-finite flags) are read to
    /// the host once and grouped by expert; input rows and mixture weights
    /// stay device tensors gathered with the uploaded permutation, so
    /// gradients still flow through expert parameters, selected router
    /// probabilities, and the residual input. `precision` fixes the
    /// multiplication and accumulation dtypes independently of expert
    /// execution. `rows` is the result of [`Self::token_rows`], and `hooks` see the
    /// experts as [`dispatch_routed_experts`] says.
    /// [`Self::forward_with_unit`] is the production caller; the test-only
    /// `dispatch_selected_experts_with_precision` calls it without a unit.
    ///
    /// # Errors
    ///
    /// Returns a shape error for an empty or wrongly sized input or route
    /// tensors, a configuration error for an invalid expert cardinality or
    /// precision, a backend-capability error for operands on different
    /// devices, and the expert-ID errors of [`dispatch_routed_experts`].
    #[allow(clippy::too_many_arguments)]
    fn dispatch_with_unit(
        &self,
        flat_input: Tensor<B, 2>,
        flat_weights: Tensor<B, 2>,
        selected_experts: Tensor<B, 2, Int>,
        non_finite_tokens: Option<Tensor<B, 1, Bool>>,
        precision: RoutedExpertPrecision,
        unit: Option<&ClampedSwiGlu>,
        rows: Option<&RowMap<B>>,
        hooks: Option<&mut MoeHooks<'_, '_, B>>,
    ) -> Result<RoutedExpertDispatch<B>> {
        let [tokens, hidden] = flat_input.dims();
        let [weight_tokens, weight_slots] = flat_weights.dims();
        let [selected_tokens, selected_slots] = selected_experts.dims();
        if tokens == 0 || hidden != self.hidden_size {
            return Err(Error::shape(
                "moe.dispatch.input",
                format!("[tokens>0, {}]", self.hidden_size),
                format!("[{tokens}, {hidden}]"),
            ));
        }
        if weight_tokens != tokens
            || selected_tokens != tokens
            || weight_slots != self.experts_per_token
            || selected_slots != self.experts_per_token
        {
            return Err(Error::shape(
                "moe.dispatch.routes",
                format!(
                    "weights and expert IDs [{tokens}, {}]",
                    self.experts_per_token
                ),
                format!(
                    "weights=[{weight_tokens}, {weight_slots}], expert_ids=[{selected_tokens}, {selected_slots}]"
                ),
            ));
        }
        // The verified check rejects exactly an empty expert set or `K` outside `1..=E`.
        if check_router_cardinality(self.routed.len(), self.experts_per_token).is_err() {
            return Err(Error::configuration(
                "moe.dispatch.experts_per_token",
                format!(
                    "must be in 1..={} for the instantiated expert set",
                    self.routed.len()
                ),
            ));
        }
        precision.validate()?;
        let device = flat_input.device();
        if flat_weights.device() != device || selected_experts.device() != device {
            return Err(Error::BackendCapability(
                "MoE input, selected weights, and selected expert IDs must reside on the same device"
                    .into(),
            ));
        }
        dispatch_routed_experts(
            flat_input,
            rows,
            flat_weights,
            selected_experts,
            non_finite_tokens,
            &GatedExperts {
                experts: &self.routed,
                unit,
            },
            precision,
            hooks,
        )
    }

    /// Routes and dispatches `[batch, sequence, hidden]` states sparsely.
    ///
    /// # Errors
    ///
    /// Returns a contextual configuration or shape error before top-k/indexing
    /// kernels run when a manually assembled module violates its routing
    /// invariants or the input is empty or has the wrong hidden width, and a
    /// shape error naming the token when router scores contain NaN.
    pub fn forward(&self, input: Tensor<B, 3>) -> Result<SparseMoeOutput<B>> {
        self.forward_with_unit(input, None, None)
    }

    /// Lists the points of [`Self::forward_with_hooks`] for `layer`, in emission order.
    ///
    /// They are [`Layer::router_logits`], [`Layer::expert_ids`],
    /// [`Layer::router_weights`], [`Layer::expert_neurons`], and
    /// [`Layer::expert_outputs`]. A layer with shared experts adds
    /// [`Layer::routed_output`] and [`Layer::shared_output`]. Each entry states the
    /// extents that the layer fixes: its experts, how many of them run for a token,
    /// their neurons, and the width of what they write.
    #[must_use]
    pub fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        let experts = GatedExperts {
            experts: &self.routed,
            unit: None,
        };
        hooks::sized_sparse_points(
            layer,
            !self.shared.is_empty(),
            &experts,
            self.experts_per_token,
            self.hidden_size,
        )
    }

    /// Routes and dispatches like [`Self::forward`] while emitting the points of `layer`.
    ///
    /// Call it inside the caller's [`Hooks::run`] scope. `token_mask` marks the tokens of
    /// `input` with `true`. The others are padding: they are computed like any token, but
    /// [`Layer::expert_ids`], [`Layer::expert_neurons`], and [`Layer::expert_outputs`] read
    /// zero there and take no edit.
    ///
    /// Captures leave every bit of the result as it is. The other points show at padding what
    /// is computed there, unless the caller declares it as padding with
    /// [`Hooks::run_with_validity`]. The declared points read zero there, and the layer goes on
    /// with these zeros. Padding may then go to other experts, so its own results change, and
    /// those of tokens may round differently.
    ///
    /// ```
    /// use burn::{backend::Flex, tensor::{Distribution, Tensor}};
    /// use transformers::{intervention::{Hooks, Layer}, moe::SparseMoeConfig};
    ///
    /// // Six experts, of which two run for each token.
    /// let device = Default::default();
    /// let moe = SparseMoeConfig::new(8, 16, 6, 2).init::<Flex>(&device)?;
    /// let input = Tensor::random([1, 5, 8], Distribution::Default, &device);
    ///
    /// let layer = Layer::decoder(0);
    /// let mut hooks = Hooks::new();
    /// let experts = hooks.capture(layer.expert_ids());
    /// let outputs = hooks.capture(layer.expert_outputs());
    /// let output = hooks.run(moe.activation_points(layer), |hooks| {
    ///     moe.forward_with_hooks(input, None, layer, hooks)
    /// })?;
    /// assert_eq!(hooks.get(&experts)?.dims(), [1, 5, 2]);
    /// // The layer's output is the sum over the slots.
    /// let sum = hooks.get(&outputs)?.sum_dim(2).squeeze_dim::<3>(2);
    /// let error = (sum - output.hidden_state).abs().max().into_scalar();
    /// assert!(error < 1e-6);
    /// # Ok::<(), transformers::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::forward`] and of [`Hooks::apply`], and a shape
    /// error for a mask of another shape than `[batch, sequence]`.
    pub fn forward_with_hooks(
        &self,
        input: Tensor<B, 3>,
        token_mask: Option<&TokenMask<B>>,
        layer: Layer,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<SparseMoeOutput<B>> {
        let [batch, sequence, _] = input.dims();
        let mut hooks = MoeHooks::new(hooks, layer, [batch, sequence], token_mask)?;
        self.forward_with_unit(input, None, Some(&mut hooks))
    }

    /// [`Self::forward`] with every routed and shared expert evaluating
    /// `unit`, the clamped SwiGLU of gpt-oss-style experts, when it is given.
    ///
    /// Routing, weighting, dispatch, and the shared-expert gate are exactly
    /// those of [`Self::forward`]; only each expert's activation changes.
    /// `hooks` see the points of [`Self::activation_points`].
    ///
    /// # Errors
    ///
    /// As [`Self::forward_with_hooks`].
    pub(crate) fn forward_with_unit(
        &self,
        input: Tensor<B, 3>,
        unit: Option<&ClampedSwiGlu>,
        mut hooks: Option<&mut MoeHooks<'_, '_, B>>,
    ) -> Result<SparseMoeOutput<B>> {
        let [batch, sequence, hidden] = input.dims();
        if batch == 0 || sequence == 0 || hidden != self.hidden_size {
            return Err(Error::shape(
                "moe.input",
                format!("[batch>0, sequence>0, {}]", self.hidden_size),
                format!("[{batch}, {sequence}, {hidden}]"),
            ));
        }
        // The verified check rejects exactly `K` outside `1..=E`; with no
        // experts that range is empty, so every `K` is rejected, as before.
        if check_router_cardinality(self.routed.len(), self.experts_per_token).is_err() {
            return Err(Error::configuration(
                "moe.experts_per_token",
                format!(
                    "must be in 1..={} for the instantiated expert set",
                    self.routed.len()
                ),
            ));
        }
        let tokens = batch.checked_mul(sequence).ok_or_else(|| {
            Error::shape(
                "moe.input",
                "a batch * sequence product representable by usize",
                format!("{batch} * {sequence}"),
            )
        })?;
        let residual_dtype = input.dtype();
        let rows = self.token_rows([batch, sequence], &input.device());
        let flat_input = input.clone().reshape([tokens, hidden]);
        let logits = router_logits(input, &self.router, self.routing.projection)?;
        // Routing ranks and normalizes in FP32: casting before top-k could
        // collapse nearby scores in F16/BF16 and silently select a different
        // expert. The weighting policy below controls the later rounding point.
        let experts = self.routed.len();
        let (logits, decision) = hooks::route(
            hooks.as_deref_mut(),
            &self.router_config(),
            logits.reshape([tokens, experts]),
            self.correction_bias.as_ref().map(Param::val),
        )?;
        let (flat_weights, precision) = match self.weighting_precision {
            RoutedWeightingPrecision::Residual => (
                decision.weights.cast(residual_dtype),
                RoutedExpertPrecision::uniform(residual_dtype),
            ),
            RoutedWeightingPrecision::Fp32ThenResidual => (
                decision.weights,
                RoutedExpertPrecision::fp32_weights_round_each(residual_dtype),
            ),
        };
        let dispatch = self.dispatch_with_unit(
            flat_input.clone(),
            flat_weights.clone(),
            decision.experts.clone(),
            Some(decision.non_finite_tokens),
            precision,
            unit,
            rows.as_ref(),
            hooks.as_deref_mut(),
        )?;
        let hidden_state = match self.shared_output(flat_input, unit, rows.as_ref())? {
            Some(shared) => {
                let [routed, shared] = hooks::branches(hooks, dispatch.hidden_state, shared)?;
                routed + shared
            }
            None => dispatch.hidden_state,
        };
        let k = self.experts_per_token;
        Ok(SparseMoeOutput {
            hidden_state: layout::reshape(hidden_state, [batch, sequence, hidden]),
            router_logits: layout::reshape(logits, [batch, sequence, experts]),
            selected_experts: layout::reshape(decision.experts, [batch, sequence, k]),
            selected_weights: layout::reshape(flat_weights, [batch, sequence, k]),
            expert_token_counts: dispatch.expert_token_counts,
            evaluated_experts: dispatch.evaluated_experts,
        })
    }

    /// Sums the always-active shared experts and applies the optional sigmoid gate.
    ///
    /// Each shared expert evaluates `unit` when it is given, as the routed
    /// experts do. `rows` is the result of [`Self::token_rows`]. Returns `None`
    /// without allocating when there are no shared experts.
    pub(crate) fn shared_output(
        &self,
        flat_input: Tensor<B, 2>,
        unit: Option<&ClampedSwiGlu>,
        rows: Option<&RowMap<B>>,
    ) -> Result<Option<Tensor<B, 2>>> {
        let evaluate = |expert: &GatedFeedForward<B>| {
            let expert = row_view(expert, rows)?;
            match unit {
                Some(glu) => expert.forward_clamped(flat_input.clone(), glu),
                None => expert.forward(flat_input.clone()),
            }
        };
        let mut experts = self.shared.iter();
        let Some(first) = experts.next() else {
            return Ok(None);
        };
        let mut sum = evaluate(first)?;
        for expert in experts {
            sum = sum + evaluate(expert)?;
        }
        Ok(Some(match &self.shared_expert_gate {
            Some(gate) => {
                let gate = row_view(gate, rows)?;
                sum * activation::sigmoid(operations::linear(flat_input, gate.as_ref())?)
            }
            None => sum,
        }))
    }
}

#[cfg(test)]
#[path = "moe_tests.rs"]
mod tests;
