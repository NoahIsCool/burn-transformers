//! Every activation of DeepSeek, and an edit of every kind, against the official code.
//!
//! `tests/tiny_goldens_deepseek.rs` compares what the tiny DeepSeek checkpoints return. This
//! suite compares what their activation points show, what an edit of each does, and what
//! becomes of edited activations in the cache. `scripts/generate_deepseek_activations.py` ran
//! one small program of cached calls on three of the checkpoints with Transformers 5.2.0 and
//! PyTorch 2.10.0. Forward hooks read every activation there and made the program's edits in
//! the official graph.
//!
//! The program works on two rows of unequal length, with padding before and between their
//! tokens:
//!
//! 1. a prompt, which the crate evaluates with the reference equations;
//! 2. one token per row, for which it uses the absorbed equations;
//! 3. one token per row, with nine edits at the points of attention, of which one is a latent;
//! 4. two columns, with an edit of every other kind of activation;
//! 5. one token per row;
//! 6. a truncation that removes the edited tokens of the first row, and one token per row;
//! 7. a new order of the rows, and one token per row.
//!
//! So each later call shows whether the cache kept an edit, dropped it with its token, and
//! moved it with its row. The first five calls are also evaluated as one complete pass.
//!
//! | Case | Queries | RoPE | Experts |
//! | --- | --- | --- | --- |
//! | `deepseek-v2` | latent | plain | the best 3 of 8, softmax scores |
//! | `deepseek-v3` | latent | YaRN with a softmax scale | 3 of 8, from 2 of 4 groups |
//! | `moonlight` | direct | plain | 6 of 8 in one group, two shared experts |
//!
//! # Fingerprints and tolerance
//!
//! The file `tests/fixtures/deepseek_activations.json` holds one number per call, point, and
//! row: a fixed linear functional `Σ w_i x_i` of the activation's numbers `x` at the row's
//! tokens ([`Shown::fingerprint`]). A wrong or misplaced number changes it, unless several
//! such changes happen to cancel. The 4,690 fingerprints stand for 333,980 numbers.
//!
//! A deviation is judged against `Σ |w_i x_i|`, relative above one, with the tolerance `1e-5`
//! of the golden suites. Both sides run F32 with different orders of products and sums; the
//! largest deviations are `6.7e-7` on Apple silicon and `1.1e-6` on x86-64, both in
//! Moonlight's cached passes. If any one of the edits were lost, a fingerprint of its call
//! would miss the official one by at least 268 times the tolerance.
//!
//! The same checks run, ignored, on Metal and CUDA with the bound that their matrix products
//! deserve (`tests/support/tiny_goldens.rs`). The largest deviation is `6.0e-7` on an Apple M3
//! Max, and `2.3e-3` on an RTX 3090, which rounds the factors to TF32 and has the bound `1e-2`.
//! Under that bound, the three activations that list a token's experts by falling score
//! ([`BY_RANK`]) are left out.
//!
//! ```text
//! cargo test --locked --features metal --test deepseek_activations -- --ignored --nocapture
//! cargo test --locked --features cuda --test deepseek_activations -- --ignored --nocapture
//! ```

#![cfg(feature = "flex")]

#[path = "support/backend_numerics.rs"]
mod backend_numerics;
#[path = "support/tiny_goldens.rs"]
mod tiny_goldens;

use backend_numerics::Bound;
use burn::{
    backend::Flex,
    tensor::{Bool, DType, Tensor, TensorData, backend::Backend},
};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};
#[cfg(any(all(feature = "metal", target_os = "macos"), feature = "cuda"))]
use tiny_goldens::golden_bound;
use tiny_goldens::{ACCELERATOR_F32_TOLERANCE, all_logits, fixture, ints, load};
use transformers::{
    AutoCausalLm, CausalLanguageModel, CausalLmInput, CausalLmOutput, DecodeInput, DecodeState,
    ForwardOptions, TokenMask,
    architecture::{HookedCausalLanguageModel, HookedModel},
    cache::CacheConfig,
    intervention::{Axis, Hooks, Point, PointInfo, Selection},
};

/// Numbers of one token in the index of a fingerprint (`TOKEN_STRIDE` of the generator).
const TOKEN_STRIDE: usize = 256;

/// Keys of one head in that index (`KEY_STRIDE` of the generator), and the capacity of the cache.
const KEY_STRIDE: usize = 16;

/// Activations whose slots are the experts of a token, by falling score.
///
/// Rounding can exchange two chosen experts with nearly equal scores. The closest pair of the
/// program (in Moonlight's prompt) differs by `2.3e-5`, more than F32 deviates, but devices that
/// round the factors of a product to TF32 move scores by about `1e-3`. The weights of the slots
/// and the sum of the experts hardly change then, so these are compared on every device.
const BY_RANK: [&str; 3] = [".expert_ids", ".expert_neurons", ".expert_outputs"];

/// The committed file.
#[derive(Deserialize)]
struct Reference {
    /// What happens to the cache, in order.
    program: Vec<Step>,
    /// The official activations of every checkpoint.
    cases: BTreeMap<String, Case>,
}

/// One step of the program.
#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "lowercase")]
enum Step {
    /// A call that appends tokens.
    Append(
        /// Its input and edits.
        Call,
    ),
    /// Shortens the rows.
    Truncate {
        /// Tokens that each row keeps.
        lengths: Vec<usize>,
    },
    /// Gives the rows a new order.
    Reorder {
        /// The old row of every new one.
        rows: Vec<usize>,
    },
}

/// The input of a call and what is edited in it.
#[derive(Clone, Deserialize)]
struct Call {
    /// Token IDs, `[row, column]`.
    tokens: Vec<Vec<i64>>,
    /// Columns that hold a token, `[row, column]`.
    valid: Vec<Vec<bool>>,
    /// The edits, each at another point.
    edits: Vec<Edit>,
}

/// Replaces the numbers `x` of a point at one token by `scale x + shift`.
#[derive(Clone, Deserialize)]
struct Edit {
    /// Name of the point.
    point: String,
    /// Row of the token.
    row: usize,
    /// Column of the token.
    column: usize,
    /// The only head that is edited, or all of them.
    head: Option<usize>,
    /// Factor of the old numbers.
    scale: f32,
    /// What is added to them.
    shift: f32,
}

/// The official activations of one checkpoint.
#[derive(Deserialize)]
struct Case {
    /// Names of the points, and `logits`.
    points: Vec<String>,
    /// One fingerprint per call, point, and row.
    calls: Vec<Vec<[f64; 2]>>,
}

/// An activation of one pass on the host.
struct Shown {
    /// Meaning of every axis.
    axes: Vec<Axis>,
    /// Extent of every axis.
    shape: Vec<usize>,
    /// The numbers in row-major order.
    numbers: Vec<f32>,
}

/// Where the tokens and keys of one row belong that a pass shows.
struct Places {
    /// Column in the compared call and position in the row's text of every token of the call.
    tokens: Vec<Option<[usize; 2]>>,
    /// Position in the row's text of every key.
    keys: Vec<Option<usize>>,
}

/// Numbers the tokens of a row from `first` on. Padding has no position.
fn positions(valid: &[bool], first: usize) -> Vec<Option<usize>> {
    let number = |next: &mut usize, &is_token: &bool| {
        let position = *next;
        *next += usize::from(is_token);
        Some(is_token.then_some(position))
    };
    valid.iter().scan(first, number).collect()
}

impl Places {
    /// A cached call shows its own columns, and the keys of the cache by their position.
    ///
    /// `length` is the number of tokens in the cache before the call.
    fn cached(valid: &[bool], length: usize) -> Self {
        let tokens = positions(valid, length).into_iter().enumerate();
        Self {
            tokens: tokens
                .map(|(column, position)| Some([column, position?]))
                .collect(),
            keys: (0..KEY_STRIDE).map(Some).collect(),
        }
    }

    /// A complete pass shows the columns of all calls, and the keys by their column.
    ///
    /// The compared call has read `columns`.
    fn complete(valid: &[bool], columns: &Range<usize>) -> Self {
        let keys = positions(valid, 0);
        let tokens = keys.iter().enumerate().map(|(column, &position)| {
            let own = columns.contains(&column);
            own.then(|| Some([column - columns.start, position?]))?
        });
        Self {
            tokens: tokens.collect(),
            keys,
        }
    }
}

/// Returns coefficient `index` of a fingerprint; the generator has the same function.
fn weight(index: usize) -> f64 {
    let code = (7919 * index + 13) % 10_007;
    (2.0 * code as f64 - 10_007.0) / 10_007.0
}

impl Shown {
    /// Combines the numbers of `row` at the tokens of a call: `Σ w_i x_i` and `Σ |w_i x_i|`.
    ///
    /// Number `i` of the token in column `c` of the call has the coefficient
    /// `w(TOKEN_STRIDE c + i)`. A token's numbers are counted over the other axes in their
    /// order, and the keys of a head by position, as if it had `KEY_STRIDE` of them.
    /// `is_causal` leaves out the keys after the token, which scores have before the exclusions.
    fn fingerprint(&self, row: usize, places: &Places, is_causal: bool) -> [f64; 2] {
        let find = |axis: &Axis| self.axes.iter().position(|own| own == axis);
        let token = find(&Axis::Token).or(find(&Axis::Query)).unwrap();
        let key = find(&Axis::Key);
        let cells = self.numbers.len() / self.shape[0];
        let numbers = &self.numbers[row * cells..(row + 1) * cells];
        let (mut sum, mut magnitude) = (0.0, 0.0);
        for (index, &number) in numbers.iter().enumerate() {
            let mut rest = index;
            let mut place = vec![0; self.shape.len()];
            for axis in (1..self.shape.len()).rev() {
                (place[axis], rest) = (rest % self.shape[axis], rest / self.shape[axis]);
            }
            let Some([column, position]) = places.tokens[place[token]] else {
                continue;
            };
            if let Some(axis) = key {
                match places.keys[place[axis]] {
                    Some(key) if !is_causal || key <= position => place[axis] = key,
                    _ => continue,
                }
            }
            let own = (1..self.shape.len()).filter(|&axis| axis != token);
            let own = own.fold(0, |own, axis| {
                let extent = if key == Some(axis) {
                    KEY_STRIDE
                } else {
                    self.shape[axis]
                };
                own * extent + place[axis]
            });
            let term = weight(TOKEN_STRIDE * column + own) * f64::from(number);
            sum += term;
            magnitude += term.abs();
        }
        [sum, magnitude]
    }
}

impl Edit {
    /// Registers the edit at a point of rank `D`.
    fn register<B: Backend, const D: usize>(&self, hooks: &mut Hooks<'_, B>, point: PointInfo) {
        let point = Selection::from(Point::<D>::try_from(point).unwrap());
        let mut place = point.batch(self.row).tokens(self.column..=self.column);
        if let Some(head) = self.head {
            place = place.head(head);
        }
        let (scale, shift) = (self.scale, self.shift);
        hooks.edit(place, move |numbers| numbers * scale + shift);
    }
}

impl Call {
    /// Returns one call with the columns and edits of all `calls`.
    fn join(calls: &[&Self]) -> Self {
        let mut joined = calls[0].clone();
        for call in &calls[1..] {
            let first = joined.valid[0].len();
            for (row, tokens) in joined.tokens.iter_mut().enumerate() {
                tokens.extend(&call.tokens[row]);
                joined.valid[row].extend(&call.valid[row]);
            }
            joined.edits.extend(call.edits.iter().map(|edit| Edit {
                column: first + edit.column,
                ..edit.clone()
            }));
        }
        joined
    }

    /// Returns the tokens and their mask; the positions follow from the cache.
    fn input<B: Backend>(&self, device: &B::Device) -> CausalLmInput<B> {
        let shape = [self.valid.len(), self.valid[0].len()];
        let valid = TensorData::new(self.valid.concat(), shape);
        let valid = Tensor::<B, 2, Bool>::from_data(valid, device);
        CausalLmInput::new(ints(&self.tokens, device)).with_mask(TokenMask::new(valid))
    }

    /// Registers the edits, except one of a query latent if the model has none.
    fn register<B: Backend>(&self, hooks: &mut Hooks<'_, B>, points: &[PointInfo]) {
        for edit in &self.edits {
            let Some(point) = points.iter().find(|point| point.name == edit.point) else {
                assert!(edit.point.ends_with(".query_latent"), "no {}", edit.point);
                continue;
            };
            match point.rank() {
                3 => edit.register::<B, 3>(hooks, point.clone()),
                4 => edit.register::<B, 4>(hooks, point.clone()),
                rank => panic!("{} has rank {rank}", point.name),
            }
        }
    }
}

/// The largest deviations of a run, for its log.
#[derive(Default)]
struct Largest {
    /// Relative to the magnitude of the sum, where that is above one.
    relative: f64,
    /// Absolute, elsewhere.
    absolute: f64,
}

impl Case {
    /// Compares the activations that a pass showed for call `index`, by name.
    ///
    /// `rows` say where the numbers of both rows belong.
    fn compare(
        &self,
        index: usize,
        shown: &[(String, Shown)],
        rows: &[Places; 2],
        bound: Bound,
        largest: &mut Largest,
        context: &str,
    ) {
        let names = shown.iter().map(|(name, _)| name).collect::<BTreeSet<_>>();
        assert_eq!(names.len(), self.points.len(), "{context}: other points");
        let is_coarse = bound.relative > ACCELERATOR_F32_TOLERANCE.relative;
        for (point, activation) in shown {
            if is_coarse && BY_RANK.iter().any(|name| point.ends_with(name)) {
                continue;
            }
            let place = self.points.iter().position(|own| own == point);
            let expected = &self.calls[index][place.expect("a point of the official code")];
            for (row, (&expected, places)) in expected.iter().zip(rows).enumerate() {
                let is_causal = point.ends_with(".scores");
                let [actual, magnitude] = activation.fingerprint(row, places, is_causal);
                let deviation = (actual - expected).abs();
                assert!(
                    deviation <= f64::from(bound.allowed(magnitude as f32)),
                    "call {index} in {context}, {point}, row {row}: {actual} instead of {expected}"
                );
                if magnitude > 1.0 {
                    largest.relative = largest.relative.max(deviation / magnitude);
                } else {
                    largest.absolute = largest.absolute.max(deviation);
                }
            }
        }
    }
}

/// Requests everything that a call can return for the points of a model.
fn everything() -> ForwardOptions {
    ForwardOptions {
        hidden_states: true,
        router_logits: true,
        ..all_logits()
    }
}

/// Runs `pass` with the edits of `call` and a capture of every point.
///
/// Returns every activation by name, first as the points show it. The logits and the states
/// and router scores that the call returns follow, under the name of the point that shows them.
fn show<B: Backend>(
    model: &AutoCausalLm<B>,
    call: &Call,
    pass: impl FnOnce(&mut Hooks<'_, B>) -> transformers::Result<CausalLmOutput<B>>,
) -> Vec<(String, Shown)> {
    let points = model.cached_activation_points().unwrap();
    let mut hooks = Hooks::new();
    call.register(&mut hooks, &points);
    let captures = points.iter().cloned();
    let captures: Vec<_> = captures.map(|point| hooks.capture_dynamic(point)).collect();
    let output = pass(&mut hooks).unwrap();
    let host = |data: TensorData| data.convert_dtype(DType::F32).to_vec::<f32>().unwrap();
    let captured = captures.iter().map(|capture| {
        let activation = hooks.get_dynamic(capture).unwrap();
        let shown = Shown {
            axes: capture.point().axes.clone(),
            shape: activation.shape.to_vec(),
            numbers: host(activation.values.into_data()),
        };
        (capture.point().name.clone(), shown)
    });

    let named = |suffix: &str| {
        let names = points.iter().map(|point| point.name.clone());
        let names = names.filter(|name| name.ends_with(suffix));
        names.collect::<Vec<_>>()
    };
    let last = || vec!["decoder.final_norm".to_string()];
    let states = [
        vec!["decoder.embedding".into()],
        named(".residual.post"),
        last(),
    ];
    let routers = output
        .routers
        .into_iter()
        .map(|router| router.logits.unwrap());
    let returned = [
        (vec!["logits".into()], vec![output.logits]),
        (states.concat(), output.hidden_states),
        (last(), Vec::from_iter(output.final_hidden_state)),
        (named(".router_logits"), routers.collect()),
    ];
    let returned = returned.into_iter().flat_map(|(names, tensors)| {
        assert_eq!(names.len(), tensors.len(), "{names:?}");
        names.into_iter().zip(tensors)
    });
    let returned = returned.map(|(name, tensor)| {
        let shown = Shown {
            axes: vec![Axis::Batch, Axis::Token, Axis::Channel],
            shape: tensor.dims().to_vec(),
            numbers: host(tensor.into_data()),
        };
        (name, shown)
    });
    captured.chain(returned).collect()
}

/// Runs the calls before the first change of the cache as one pass, and compares each of them.
fn compare_complete_pass<B: Backend>(
    model: &AutoCausalLm<B>,
    program: &[Step],
    case: &Case,
    bound: Bound,
    device: &B::Device,
) -> Largest {
    let calls = program.iter().map_while(|step| match step {
        Step::Append(call) => Some(call),
        _ => None,
    });
    let calls = calls.collect::<Vec<_>>();
    let text = Call::join(&calls);
    let shown = show(model, &text, |hooks| {
        HookedModel::forward_with_hooks(model, text.input(device), &everything(), hooks)
    });
    let mut largest = Largest::default();
    let mut columns = 0..0;
    for (index, call) in calls.iter().enumerate() {
        columns = columns.end..columns.end + call.valid[0].len();
        let rows = [0, 1].map(|row| Places::complete(&text.valid[row], &columns));
        let context = "a complete pass";
        case.compare(index, &shown, &rows, bound, &mut largest, context);
    }
    largest
}

/// Runs the program on a cache and compares every call.
fn compare_cached_passes<B: Backend>(
    model: &AutoCausalLm<B>,
    program: &[Step],
    case: &Case,
    bound: Bound,
    device: &B::Device,
) -> Largest {
    let config = CacheConfig::new(2, KEY_STRIDE).unwrap();
    let mut state = model.new_decode_state_for(config, device).unwrap();
    let mut largest = Largest::default();
    let mut calls = 0;
    for step in program {
        let call = match step {
            Step::Append(call) => call,
            Step::Truncate { lengths } => {
                state.truncate(lengths).unwrap();
                continue;
            }
            Step::Reorder { rows } => {
                state.reorder(rows).unwrap();
                continue;
            }
        };
        let rows = [0, 1].map(|row| Places::cached(&call.valid[row], state.lengths()[row]));
        let shown = show(model, call, |hooks| {
            let input = call.input(device);
            if calls == 0 {
                return model.prefill_with_hooks(input, &mut state, &everything(), hooks);
            }
            let step = DecodeInput {
                token_ids: input.token_ids,
                token_mask: input.token_mask,
                position_ids: None,
            };
            model.decode_with_hooks(step, &mut state, &everything(), hooks)
        });
        let context = "a cached pass";
        case.compare(calls, &shown, &rows, bound, &mut largest, context);
        calls += 1;
    }
    assert_eq!(calls, case.calls.len());
    largest
}

/// Compares every activation of every call and checkpoint.
fn activations_match_the_official_code<B: Backend>(device: &B::Device, bound: Bound) {
    let text = include_str!("fixtures/deepseek_activations.json");
    let reference: Reference = serde_json::from_str(text).unwrap();
    assert_eq!(reference.cases.len(), 3);
    for (name, case) in &reference.cases {
        eprintln!("{name}");
        let model = load::<B>(&fixture(name), device);
        let program = &reference.program;
        for (passes, largest) in [
            (
                "complete pass",
                compare_complete_pass(&model, program, case, bound, device),
            ),
            (
                "cached passes",
                compare_cached_passes(&model, program, case, bound, device),
            ),
        ] {
            eprintln!(
                "{passes}: largest deviation {:.1e} of a sum above one, {:.1e} elsewhere",
                largest.relative, largest.absolute
            );
        }
    }
}

/// Flex shows the activations of the official code, in complete and in cached passes.
#[test]
fn flex_activations_match_the_official_code() {
    activations_match_the_official_code::<Flex<f32, i32>>(
        &Default::default(),
        ACCELERATOR_F32_TOLERANCE,
    );
}

/// Metal shows the activations of the official code.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "needs a Metal GPU"]
fn metal_activations_match_the_official_code() {
    let device = Default::default();
    let bound = golden_bound::<burn::backend::Metal>(&device);
    activations_match_the_official_code::<burn::backend::Metal>(&device, bound);
}

/// CUDA shows the activations of the official code.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a CUDA GPU"]
fn cuda_activations_match_the_official_code() {
    let device = Default::default();
    let bound = golden_bound::<burn::backend::Cuda>(&device);
    activations_match_the_official_code::<burn::backend::Cuda>(&device, bound);
}
