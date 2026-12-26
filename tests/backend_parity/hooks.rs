//! Hooked passes of every family, on an accelerator against Flex.
//!
//! The other cases of this suite compare logits. A hooked pass also reads, edits, and joins
//! activations, evaluates single heads, and forms attention matrices that a plain pass
//! never forms. Much of that adds or removes dimensions of strided views, which Burn's
//! CubeCL reshape can misread (see `src/layout.rs`), so only a device can show that it is
//! right.
//!
//! # Method
//!
//! [`hooked_families_match_flex`] takes every registry case with hooks in cached passes. It
//! captures the points of the catalog in one complete pass over the ragged batch, and in
//! the cached runs of [`cached_runs`], and compares each capture with Flex's. A [`Study`]
//! says whether an edit precedes the captures, and whether it touches the attention
//! matrices. Without them a model keeps its fused attention kernel, with them it evaluates
//! the eager graph, so both are needed.
//!
//! The edit continues with `3/4 x + 1/8` at every point that takes edits, all in the same
//! pass. At points of single heads it selects the last head alone: a kernel that changes one
//! head's input or output is another one than the kernel for all. The first deviating point
//! in emission order is reported. Those after it only inherit its error.
//!
//! A captured activation reads zero at padding in all these families, so whole tensors are
//! compared. Attention scores count only where the pattern is positive: the score of an
//! excluded link has no defined value.

use burn::tensor::{Tensor, backend::Backend};
use transformers::{
    AutoCausalConfig, AutoCausalLm, CausalLanguageModel, HookedCausalLanguageModel,
    cache::CacheConfig,
    intervention::{Axis, DynamicCapture, Hooks, Point, PointInfo, Selection, SequencePlan},
};

use super::{
    Batch, Bound, CAPACITY, COLUMNS, CachedRun, Gap, PADDING, Reference, all_positions,
    cached_runs, host, registry_cases, registry_pair,
};

/// What the hooks of one run do.
#[derive(Clone, Copy, Debug)]
struct Study {
    /// Whether every point that takes an edit gets one before it is captured.
    edits: bool,
    /// Whether the scores, patterns, and sink probabilities of attention take part.
    matrices: bool,
}

/// Every combination of edits and attention matrices.
const STUDIES: [Study; 4] = [
    Study {
        edits: false,
        matrices: true,
    },
    Study {
        edits: false,
        matrices: false,
    },
    Study {
        edits: true,
        matrices: true,
    },
    Study {
        edits: true,
        matrices: false,
    },
];

impl Study {
    /// Whether this study acts at `point`.
    fn includes(self, point: &PointInfo) -> bool {
        let matrices = [".scores", ".pattern", ".sink_probability"];
        self.matrices || !matrices.iter().any(|name| point.name.ends_with(name))
    }

    /// Registers this study's actions at the points of `catalog`.
    fn register<B: Backend>(
        self,
        hooks: &mut Hooks<'_, B>,
        catalog: &[PointInfo],
    ) -> Vec<DynamicCapture> {
        let points = catalog.iter().filter(|point| self.includes(point));
        points
            .map(|point| {
                if self.edits && !point.is_read_only() {
                    match point.rank() {
                        2 => bend::<B, 2>(hooks, point),
                        3 => bend::<B, 3>(hooks, point),
                        4 => bend::<B, 4>(hooks, point),
                        5 => bend::<B, 5>(hooks, point),
                        rank => panic!("{} has rank {rank}", point.name),
                    }
                }
                hooks.capture_dynamic(point.clone())
            })
            .collect()
    }
}

/// Edits a point of rank `D`, at points of single heads only the last head.
fn bend<B: Backend, const D: usize>(hooks: &mut Hooks<'_, B>, point: &PointInfo) {
    let mut selection = Selection::from(Point::<D>::try_from(point.clone()).unwrap());
    if point.axes.contains(&Axis::Head) {
        let heads = point.size(Axis::Head);
        let heads = heads.unwrap_or_else(|| panic!("{} states no heads", point.name));
        selection = selection.slice(Axis::Head, heads - 1..heads);
    }
    hooks.edit(selection, |x| x * 0.75 + 0.125);
}

/// The host values of one activation or gradient.
pub(super) struct Reading {
    /// The point or the parameter's path.
    pub(super) name: String,
    /// Row-major values, none for a parameter that no gradient reached.
    pub(super) values: Vec<f32>,
}

/// Reads the captures of a finished run, in the order of the catalog.
///
/// Scores read zero where the pattern of the same attention does.
fn read<B: Backend>(hooks: &Hooks<'_, B>, captures: &[DynamicCapture]) -> Vec<Reading> {
    let mut readings: Vec<Reading> = Vec::new();
    for capture in captures {
        let activation = hooks.get_dynamic(capture).unwrap();
        let name = capture.point().name.clone();
        let values = host(activation.values);
        if let Some(attention) = name.strip_suffix(".pattern") {
            let scores = readings.last_mut().expect("scores precede their pattern");
            assert_eq!(scores.name, format!("{attention}.scores"));
            for (score, link) in scores.values.iter_mut().zip(&values) {
                if *link <= 0.0 {
                    *score = 0.0;
                }
            }
        }
        readings.push(Reading { name, values });
    }
    readings
}

/// Runs a study over a whole batch in one pass.
fn complete<B: Backend>(
    model: &AutoCausalLm<B>,
    batch: &Batch,
    study: Study,
    device: &B::Device,
) -> Vec<Reading> {
    let mut hooks = Hooks::new();
    let captures = study.register(&mut hooks, &model.activation_points().unwrap());
    let input = batch.input(0..batch.columns(), device);
    model
        .forward_with_hooks(input, &all_positions(), &mut hooks)
        .unwrap();
    read(&hooks, &captures)
}

/// Feeds a text through the cache as one sequence of hooked passes; returns each pass's logits.
pub(super) fn feed<B: Backend>(
    model: &AutoCausalLm<B>,
    run: &CachedRun,
    hooks: &mut Hooks<'_, B>,
    device: &B::Device,
) -> Vec<Tensor<B, 3>> {
    let columns = run.batch.columns();
    let prompt = run.prompt.columns();
    let config = CacheConfig::new(run.batch.rows(), CAPACITY).unwrap();
    let mut state = model.new_decode_state_for(config, device).unwrap();
    let points = model.cached_activation_points().unwrap();
    let options = all_positions();
    hooks
        .run_passes(points, SequencePlan::new(columns), |hooks| {
            let input = run.prompt.input(0..prompt, device);
            let output = model.prefill_with_hooks(input, &mut state, &options, hooks)?;
            let mut logits = vec![output.logits];
            for column in prompt..columns {
                let input = run.batch.step(column, run.masked(), device);
                let output = model.decode_with_hooks(input, &mut state, &options, hooks)?;
                logits.push(output.logits);
            }
            Ok(logits)
        })
        .unwrap()
}

/// Runs a study over a text that the model reads through its cache.
fn cached<B: Backend>(
    model: &AutoCausalLm<B>,
    run: &CachedRun,
    study: Study,
    device: &B::Device,
) -> Vec<Reading> {
    let mut hooks = Hooks::new();
    let captures = study.register(&mut hooks, &model.cached_activation_points().unwrap());
    feed(model, run, &mut hooks, device);
    read(&hooks, &captures)
}

/// Compares two lists of readings and returns the largest gap relative to its own scale.
///
/// Fails by name at the first reading that is not finite or deviates by more than
/// `allowed(index, gap)`.
#[track_caller]
pub(super) fn compare(
    case: &str,
    actual: &[Reading],
    expected: &[Reading],
    mut allowed: impl FnMut(usize, Gap) -> f32,
) -> Gap {
    assert!(!expected.is_empty(), "{case}: nothing was read");
    assert_eq!(actual.len(), expected.len(), "{case}: number of readings");
    let (mut largest, mut place) = (Gap::default(), "");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.name, expected.name, "{case}");
        let gap = Gap::measure(&actual.values, &expected.values);
        // Without a relative part this is the limit itself, whatever the scale.
        let limit = Bound {
            absolute: allowed(index, gap),
            relative: 0.0,
        };
        limit.check(gap, &format!("{case}: {}", expected.name));
        if gap.relative() >= largest.relative() {
            (largest, place) = (gap, &expected.name);
        }
    }
    eprintln!(
        "{case}: {} readings, largest deviation {:.2e} at {place} (scale {:.2})",
        expected.len(),
        largest.deviation,
        largest.scale,
    );
    largest
}

/// The larger of two gaps, each judged by its own scale.
pub(super) fn worse(first: Gap, second: Gap) -> Gap {
    if second.relative() > first.relative() {
        second
    } else {
        first
    }
}

/// Compares every activation of every family with hooks in cached passes.
pub(super) fn hooked_families_match_flex<A: Backend>(device: &A::Device, bound: Bound) -> Gap {
    let flex = Default::default();
    let allowed = |_, gap: Gap| bound.allowed(gap.scale);
    let mut largest = Gap::default();
    let mut families = Vec::new();
    for (name, config) in registry_cases() {
        let (reference, accelerated) = registry_pair::<A>(&config, device);
        let family = reference.family();
        if !family.supports_cached_hooks() {
            continue;
        }
        families.push(family);
        let vocabulary = reference.config().vocabulary_size();
        let ragged = Batch::new(COLUMNS, PADDING, vocabulary);
        let runs = cached_runs(vocabulary);
        for study in STUDIES {
            let expected = complete(&reference, &ragged, study, &flex);
            let actual = complete(&accelerated, &ragged, study, device);
            let case = format!("{name}, complete, {study:?}");
            largest = worse(largest, compare(&case, &actual, &expected, allowed));
            for (index, run) in runs.iter().enumerate() {
                let expected = cached(&reference, run, study, &flex);
                let actual = cached(&accelerated, run, study, device);
                let case = format!("{name}, cached run {}, {study:?}", index + 1);
                largest = worse(largest, compare(&case, &actual, &expected, allowed));
            }
        }
    }
    for family in AutoCausalConfig::ALL {
        let covered = !family.supports_cached_hooks() || families.contains(family);
        assert!(covered, "{family:?} has no hooked case");
    }
    largest
}

/// Flex against a parameter copy of itself: every case runs, and the copy is exact.
#[test]
fn every_hooked_family_matches_itself_on_flex() {
    let largest = hooked_families_match_flex::<Reference>(&Default::default(), super::F32_BOUND);
    assert_eq!(largest.deviation, 0.0, "the copy is exact");
}
