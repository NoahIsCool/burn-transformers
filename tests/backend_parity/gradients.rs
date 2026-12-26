//! Gradients of every causal family, on an accelerator against Flex.
//!
//! [`gradients_match_flex`] differentiates `L = Σ_i w_i z_i`, a sum of the logits `z` with
//! fixed weights `w`, and compares `∂L/∂x` for every activation point `x` that takes edits
//! and for every parameter. Attribution methods read the first kind, optimizers the second.
//!
//! Backward passes need a test of their own. Burn derives them from other primitives than
//! the forward pass uses: the gradient of an operation that removes a unit axis adds one,
//! which Burn's CubeCL reshape can misread (see `src/layout.rs`), and a derivative may be
//! written for another function than the one computed (`docs/upstream/21`). Neither shows in
//! any logit.
//!
//! Each family runs three kinds of pass:
//!
//! 1. a complete pass over the ragged batch;
//! 2. a complete pass over a single column, because an unit token axis is what a backward
//!    pass misreads most easily;
//! 3. the cached runs of [`cached_runs`], if the family takes hooks in cached passes. A
//!    gradient then reaches earlier tokens through the cached keys, values, or states.
//!
//! The registry's families, GPT-2, GPT-NeoX, and the modular decoders take part.
//!
//! # Gradients on TF32 devices
//!
//! [`TF32_BOUND`] follows from what rounded factors do to logits. A gradient can amplify the
//! same roundings much more: where a norm divides by a small number, its derivative carries
//! that number's square. In the single column of Qwen3.5 the gradient of the first layer's
//! query, key, and value weights reaches `0.38`, and moving every weight by at most one TF32
//! rounding moves it by up to `0.07` on Flex, five times the bound.
//!
//! [`Judge`] therefore measures this sensitivity wherever a TF32 device exceeds the bound,
//! and accepts twice the measured move: the device rounds activations as well as weights,
//! which is a comparable change. A device with F32 products gets no such allowance.

use burn::{
    backend::Autodiff,
    module::{Module, ModuleMapper, ModuleVisitor, Param},
    tensor::{
        Tensor,
        backend::{AutodiffBackend, Backend},
    },
};
use transformers::{
    AutoCausalLm, CausalLmInput, CausalLmOutput, HookedCausalLanguageModel, HookedModel,
    intervention::{Hooks, Point, PointInfo},
};

use super::{
    Batch, Bound, COLUMNS, CachedRun, Gap, Gpt2ForCausalLm, GptNeoXForCausalLm, ModularCausalLm,
    PADDING, Reference, TF32_BOUND, all_positions, cached_runs, copy_parameters, gpt_neox,
    gpt_neox_pair, gpt2, gpt2_pair,
    hooks::{Reading, compare, feed, worse},
    host, identity,
    low_rank::{upload, wave},
    modular_causal_cases, modular_causal_pair, registry_cases, registry_pair, round_to_tf32,
    seeded,
};

/// Reads the gradient at one point, as host values.
type Reader<B> = Box<dyn Fn(&Hooks<'_, B>, &<B as AutodiffBackend>::Gradients) -> Vec<f32>>;

/// Captures every point of `catalog` that takes edits, with its gradient.
fn track<B: AutodiffBackend>(
    hooks: &mut Hooks<'_, B>,
    catalog: &[PointInfo],
) -> Vec<(String, Reader<B>)> {
    /// Captures a point of rank `D`.
    fn typed<B: AutodiffBackend, const D: usize>(
        hooks: &mut Hooks<'_, B>,
        point: &PointInfo,
    ) -> Reader<B> {
        let capture = hooks.capture_with_grad(Point::<D>::try_from(point.clone()).unwrap());
        Box::new(move |hooks, gradients| host(hooks.gradient(&capture, gradients).unwrap()))
    }
    let points = catalog.iter().filter(|point| !point.is_read_only());
    points
        .map(|point| {
            let reader = match point.rank() {
                2 => typed::<B, 2>(hooks, point),
                3 => typed::<B, 3>(hooks, point),
                4 => typed::<B, 4>(hooks, point),
                5 => typed::<B, 5>(hooks, point),
                rank => panic!("{} has rank {rank}", point.name),
            };
            (point.name.clone(), reader)
        })
        .collect()
}

/// Makes every floating parameter a leaf that keeps its gradient.
struct Leaves;

impl<B: AutodiffBackend> ModuleMapper<B> for Leaves {
    /// Switches the gradient of one parameter on.
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        param.set_require_grad(true)
    }
}

/// Puts one seeded model on the autodiff backends of Flex and of the accelerator.
///
/// `pair` holds the plain Flex model and its copy on the accelerator. `reference` builds
/// the same architecture on Flex with autodiff, and gets the first model's parameters: a
/// second seeded pair could differ, because building it draws other random numbers.
fn trainable<A, M, N, O>(pair: (M, O), reference: impl FnOnce() -> N) -> (N, O)
where
    A: Backend,
    M: Module<Reference>,
    N: Module<Autodiff<Reference>>,
    O: Module<Autodiff<A>>,
{
    let (original, accelerated) = pair;
    let reference = seeded(|| copy_parameters(&original, reference(), identity));
    (reference.map(&mut Leaves), accelerated.map(&mut Leaves))
}

/// Random roundings of the weights that [`Judge`] tries.
const ROUNDINGS: u64 = 8;

/// Moves every parameter by a random part of one TF32 rounding.
///
/// A weight `w` becomes `w (1 + 2⁻¹¹ u)` with `u` uniform in `[-1, 1)`. Rounding to TF32's
/// 11 significant bits changes a number by at most `2⁻¹¹` of itself.
struct Rounding {
    /// State of the SplitMix64 stream that `u` comes from.
    state: u64,
}

impl Rounding {
    /// The next `u`.
    fn unit(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let bits = (self.state ^ (self.state >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let bits = (bits ^ (bits >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        // The top 24 bits are exact in F32.
        ((bits ^ (bits >> 31)) >> 40) as f32 / (1 << 23) as f32 - 1.0
    }
}

impl<B: AutodiffBackend> ModuleMapper<B> for Rounding {
    /// Moves one parameter, which stays a leaf that keeps its gradient.
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        param.map(|weight| {
            let shape = weight.dims();
            let factors = (0..shape.iter().product()).map(|_: usize| 1.0 + self.unit() / 2048.0);
            let factors = upload(factors.collect(), shape, &weight.device());
            (weight.detach() * factors).detach().require_grad()
        })
    }
}

/// Decides how far a device's gradients may lie from Flex's; see the module documentation.
struct Judge<'a, M> {
    /// The model on Flex.
    reference: &'a M,
    /// The bound that logits have on the device.
    bound: Bound,
}

impl<M: Module<Autodiff<Reference>>> Judge<'_, M> {
    /// Compares the gradients of one pass, which `read` evaluates for a model on Flex.
    fn compare(&self, case: &str, actual: &[Reading], read: impl Fn(&M) -> Vec<Reading>) -> Gap {
        let expected = read(self.reference);
        let mut moves = None;
        compare(case, actual, &expected, |index, gap| {
            let allowed = self.bound.allowed(gap.scale);
            if self.bound != TF32_BOUND || self.bound.admits(gap) {
                return allowed;
            }
            let largest = moves.get_or_insert_with(|| self.moves(&expected, &read))[index];
            eprintln!(
                "{case}: {} deviates by {:.2e}, beyond {allowed:.2e}, and roundings of the \
                 weights alone move it by up to {largest:.2e}",
                expected[index].name, gap.deviation,
            );
            allowed.max(2.0 * largest)
        })
    }

    /// How far each reading moves at most when the weights move by [`Rounding`]s.
    fn moves(&self, expected: &[Reading], read: impl Fn(&M) -> Vec<Reading>) -> Vec<f32> {
        let mut largest = vec![0.0_f32; expected.len()];
        for state in 0..ROUNDINGS {
            let moved = read(&self.reference.clone().map(&mut Rounding { state }));
            for (largest, (moved, expected)) in largest.iter_mut().zip(moved.iter().zip(expected)) {
                assert_eq!(moved.name, expected.name);
                let gap = Gap::measure(&moved.values, &expected.values);
                assert!(gap.deviation.is_finite(), "{}", expected.name);
                *largest = largest.max(gap.deviation);
            }
        }
        largest
    }
}

/// Collects the gradient of every parameter, in the order of the module's fields.
struct ParameterGradients<'g, B: AutodiffBackend> {
    /// The result of the backward pass.
    gradients: &'g B::Gradients,
    /// Names of the fields that lead to the current parameter.
    path: Vec<String>,
    /// One entry per parameter, without values where no gradient arrived.
    readings: Vec<Reading>,
}

impl<B: AutodiffBackend> ModuleVisitor<B> for ParameterGradients<'_, B> {
    /// Adds a field to the path.
    fn enter_module(&mut self, name: &str, _container: &str) {
        self.path.push(name.to_string());
    }

    /// Takes the field off the path.
    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
    }

    /// Reads one parameter's gradient.
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        let gradient = param.val().grad(self.gradients);
        self.readings.push(Reading {
            name: self.path.join("."),
            values: gradient.map(host).unwrap_or_default(),
        });
    }
}

/// `Σ_i w_i z_i` over the logits of real tokens, with weights that depend on `phase`.
///
/// `valid` tells for every row and column whether it holds a token.
fn weighted_sum<B: Backend>(logits: Tensor<B, 3>, valid: &[Vec<bool>], phase: f32) -> Tensor<B, 1> {
    let [rows, columns, vocabulary] = logits.dims();
    let mut weights = wave(rows * columns * vocabulary, phase);
    let tokens = valid.iter().flatten();
    for (weights, valid) in weights.chunks_exact_mut(vocabulary).zip(tokens) {
        if !valid {
            weights.fill(0.0);
        }
    }
    let weights = upload(weights, [rows, columns, vocabulary], &logits.device());
    (logits * weights).sum()
}

/// Differentiates `loss` and reads the gradients of all tracked points and parameters.
///
/// The points come first and in backward order, so that the first wrong gradient is the one
/// nearest to the operation that caused it.
fn differentiate<B: AutodiffBackend>(
    loss: Tensor<B, 1>,
    model: &impl Module<B>,
    hooks: &Hooks<'_, B>,
    points: Vec<(String, Reader<B>)>,
) -> Vec<Reading> {
    let gradients = loss.backward();
    let mut parameters = ParameterGradients {
        gradients: &gradients,
        path: Vec::new(),
        readings: Vec::new(),
    };
    model.visit(&mut parameters);
    points
        .into_iter()
        .rev()
        .map(|(name, read)| Reading {
            name,
            values: read(hooks, &gradients),
        })
        .chain(parameters.readings)
        .collect()
}

/// The gradients of one complete pass over `batch`.
fn complete<B, M>(model: &M, batch: &Batch, device: &B::Device) -> Vec<Reading>
where
    B: AutodiffBackend,
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>> + Module<B>,
{
    let mut hooks = Hooks::new();
    let points = track(&mut hooks, &model.activation_points().unwrap());
    let input = batch.input(0..batch.columns(), device);
    let output = model.forward_with_hooks(input, &all_positions(), &mut hooks);
    let loss = weighted_sum(output.unwrap().logits, &batch.valid, 0.5);
    differentiate(loss, model, &hooks, points)
}

/// The gradients of a text that the model reads through its cache.
fn cached<B: AutodiffBackend>(
    model: &AutoCausalLm<B>,
    run: &CachedRun,
    device: &B::Device,
) -> Vec<Reading> {
    let mut hooks = Hooks::new();
    let points = track(&mut hooks, &model.cached_activation_points().unwrap());
    let mut passes = feed(model, run, &mut hooks, device).into_iter();
    let prompt = passes.next().expect("the prompt's logits");
    let mut loss = weighted_sum(prompt, &run.prompt.valid, 0.5);
    for (column, logits) in (run.prompt.columns()..).zip(passes) {
        let valid = run.batch.valid.iter().map(|row| vec![row[column]]);
        loss = loss + weighted_sum(logits, &valid.collect::<Vec<_>>(), column as f32);
    }
    differentiate(loss, model, &hooks, points)
}

/// Compares the complete passes of a model on Flex and on the accelerator: the ragged batch, and a
/// single column.
fn complete_gap<A, M, N>(
    name: &str,
    (reference, accelerated): (&M, &N),
    vocabulary: usize,
    device: &A::Device,
    bound: Bound,
) -> Gap
where
    A: Backend,
    M: HookedModel<
            Autodiff<Reference>,
            Input = CausalLmInput<Autodiff<Reference>>,
            Output = CausalLmOutput<Autodiff<Reference>>,
        > + Module<Autodiff<Reference>>,
    N: HookedModel<
            Autodiff<A>,
            Input = CausalLmInput<Autodiff<A>>,
            Output = CausalLmOutput<Autodiff<A>>,
        > + Module<Autodiff<A>>,
{
    let batches = [
        ("ragged", Batch::new(COLUMNS, PADDING, vocabulary)),
        ("one column", Batch::new(1, 0, vocabulary)),
    ];
    let judge = Judge { reference, bound };
    batches
        .iter()
        .fold(Gap::default(), |largest, (kind, batch)| {
            let actual = complete(accelerated, batch, device);
            let case = format!("{name}, gradients, {kind}");
            let read = |model: &M| complete(model, batch, &Default::default());
            worse(largest, judge.compare(&case, &actual, read))
        })
}

/// Compares the gradients of every causal family.
///
/// `through_cache` picks the registry cases that also run through their cache. A debug
/// build spends minutes on Burn's records of those long graphs, on any backend.
pub(super) fn gradients_match_flex<A: Backend>(
    device: &A::Device,
    bound: Bound,
    through_cache: impl Fn(&str) -> bool,
) -> Gap {
    let flex = Default::default();
    let mut largest = Gap::default();
    for (name, config) in registry_cases() {
        let pair = registry_pair::<Autodiff<A>>(&config, device);
        let vocabulary = pair.0.config().vocabulary_size();
        let (reference, accelerated) = trainable::<A, _, _, _>(pair, || config.build(&flex));
        let models = (&reference, &accelerated);
        largest = worse(
            largest,
            complete_gap::<A, _, _>(name, models, vocabulary, device, bound),
        );
        if !reference.family().supports_cached_hooks() || !through_cache(name) {
            continue;
        }
        let judge = Judge {
            reference: &reference,
            bound,
        };
        for (index, run) in cached_runs(vocabulary).iter().enumerate() {
            let actual = cached(&accelerated, run, device);
            let case = format!("{name}, gradients, cached run {}", index + 1);
            let read = |model: &_| cached(model, run, &flex);
            largest = worse(largest, judge.compare(&case, &actual, read));
        }
    }

    let (reference, accelerated) = trainable::<A, _, _, _>(gpt2_pair(device), || {
        Gpt2ForCausalLm::init(gpt2(), &flex).unwrap()
    });
    let models = (&reference, &accelerated);
    largest = worse(
        largest,
        complete_gap::<A, _, _>("GPT-2", models, 32, device, bound),
    );

    let (reference, accelerated) = trainable::<A, _, _, _>(gpt_neox_pair(device), || {
        GptNeoXForCausalLm::init(gpt_neox(), &flex).unwrap()
    });
    let models = (&reference, &accelerated);
    largest = worse(
        largest,
        complete_gap::<A, _, _>("GPT-NeoX", models, 32, device, bound),
    );

    for (name, spec) in modular_causal_cases() {
        let pair = modular_causal_pair(&spec, device);
        let (reference, accelerated) =
            trainable::<A, _, _, _>(pair, || ModularCausalLm::init(spec.clone(), &flex).unwrap());
        let models = (&reference, &accelerated);
        largest = worse(
            largest,
            complete_gap::<A, _, _>(name, models, 32, device, bound),
        );
    }
    largest
}

/// Flex against a parameter copy of itself: every family runs, and the copy is exact.
///
/// One family runs through its cache, which suffices to exercise the comparison.
#[test]
fn gradients_of_every_family_match_themselves_on_flex() {
    let device = Default::default();
    let through_cache = |name: &str| name == "Llama 3";
    let largest = gradients_match_flex::<Reference>(&device, super::F32_BOUND, through_cache);
    assert_eq!(largest.deviation, 0.0, "the copy is exact");
}

/// A gradient may leave the TF32 bound only as far as roundings of the weights take it.
#[test]
fn only_sensitive_gradients_may_exceed_the_tf32_bound() {
    /// The weight behind both readings.
    type Weight = Param<Tensor<Autodiff<Reference>, 1>>;
    /// Two readings of magnitude one; the second amplifies the weight's changes a hundredfold.
    fn read(weight: &Weight) -> Vec<Reading> {
        let weight = host(weight.val())[0];
        readings(1.0, 1.0 + 100.0 * (weight - 1.0))
    }
    /// Names the two values.
    fn readings(stable: f32, sensitive: f32) -> Vec<Reading> {
        [("stable", stable), ("sensitive", sensitive)]
            .map(|(name, value)| Reading {
                name: name.to_string(),
                values: vec![value],
            })
            .into()
    }
    let reference = Weight::from_tensor(Tensor::ones([1], &Default::default()));
    let passes = |bound, stable, sensitive| {
        let judge = Judge {
            reference: &reference,
            bound,
        };
        let compare = || judge.compare("two values", &readings(stable, sensitive), read);
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(compare)).is_ok()
    };
    // The bound allows 0.02 at this magnitude, and one rounding moves the second value by
    // at most 100 / 2048 < 0.05.
    assert!(passes(TF32_BOUND, 1.015, 1.0));
    assert!(passes(TF32_BOUND, 1.0, 1.06));
    assert!(!passes(TF32_BOUND, 1.03, 1.0));
    assert!(!passes(TF32_BOUND, 1.0, 1.1));
    assert!(!passes(TF32_BOUND, 1.0, f32::NAN));
    assert!(!passes(super::F32_BOUND, 1.0, 1.001));
}

/// Every family passes when weights rounded to TF32 stand in for such a device.
///
/// Rounded weights are half of what the device does. Some gradients of Qwen3.5 and Muse
/// Glimmer leave the bound of the logits already then, so the [`Judge`] must accept them.
#[test]
fn gradients_of_rounded_weights_pass_as_a_tf32_device() {
    let flex = Default::default();
    for (name, config) in registry_cases() {
        let (exact, rounded) = seeded(|| {
            let exact = config.build(&Default::default());
            let rounded = config.build::<Autodiff<Reference>>(&flex);
            let rounded = copy_parameters(&exact, rounded, round_to_tf32);
            (exact, rounded)
        });
        let vocabulary = exact.config().vocabulary_size();
        let pair = (exact, rounded);
        let (reference, rounded) =
            trainable::<Reference, _, _, _>(pair, || config.build::<Autodiff<Reference>>(&flex));
        let models = (&reference, &rounded);
        complete_gap::<Reference, _, _>(name, models, vocabulary, &flex, TF32_BOUND);
    }
}
