//! Activations, and what edits of them do, in two models that compute the same.
//!
//! A composed model that is configured like a published family and holds its weights returns
//! the same logits. But its blocks show their activations, and use what an edit makes of them,
//! in code of their own. Logits without an action would be right even if a block showed one
//! activation under the name of another, or an edit that it then does not use. In
//! [`assert_twins_conform`] the family is the reference for both.

use burn::tensor::Tensor;

use super::{Captured, TestHooks, all_outputs, capture_all, host, read_all};
use crate::{
    architecture::HookedModel,
    intervention::{Hooks, Point, PointInfo},
    models::shared::test_support::TestBackend,
};

/// Largest accepted [gap](gap).
///
/// Two such models add numbers up in another order. The largest gap is `4.7e-5` on x86-64 and
/// `1.9e-5` on AArch64, both in Gemma 2. It is rounding: on x86-64, the same activation of the
/// family itself moves by `1.0e-4` when the numbers of the embedding change in their last bit.
const TOLERANCE: f32 = 2e-4;

/// Smallest gap that an edit must cause in something behind its point.
///
/// A block that loses an edit then differs by fifty times [`TOLERANCE`]. The weakest edit moves
/// an activation by `2.0e-2`. The logits show less: some edits move them by only `1.8e-3`.
const EFFECT: f32 = 50.0 * TOLERANCE;

/// What a pass returns and shows.
struct Pass {
    /// Its logits.
    logits: Vec<f32>,
    /// The activation at every compared point, in emission order.
    shown: Vec<Captured>,
}

/// Compares complete passes of a family and of its composed twin over `input`.
///
/// The twin lists every point of the family, in the same order and with the same description,
/// and may list more. Without an edit, and with one of any point, both show the same at each
/// of them and return the same `logits`. The text should have no padding, because only the
/// families show zeros at it.
pub(crate) fn assert_twins_conform<F, T>(
    family: &F,
    twin: &T,
    input: &F::Input,
    logits: fn(F::Output) -> Tensor<TestBackend, 3>,
) where
    F: HookedModel<TestBackend, Input: Clone>,
    T: HookedModel<TestBackend, Input = F::Input, Output = F::Output>,
{
    let points = family.activation_points().unwrap();
    let mut listed = twin.activation_points().unwrap();
    listed.retain(|own| points.iter().any(|point| point.name == own.name));
    assert_eq!(listed, points, "points of the family in its twin");

    let untouched = run(family, input, logits, &points, None);
    let actual = run(twin, input, logits, &points, None);
    assert_passes_agree("without an edit", &actual, &untouched);
    for (index, point) in points.iter().enumerate() {
        if point.is_read_only() {
            continue;
        }
        let context = format!("with an edit of {}", point.name);
        let expected = run(family, input, logits, &points, Some(point));
        let actual = run(twin, input, logits, &points, Some(point));
        assert_passes_agree(&context, &actual, &expected);
        let effect = effect_behind(index, &expected, &untouched);
        assert!(effect > EFFECT, "{context}: an effect of {effect:e}");
    }
}

/// Asserts that two passes return and show the same.
fn assert_passes_agree(context: &str, actual: &Pass, expected: &Pass) {
    let logits = gap(&actual.logits, &expected.logits, |_| true);
    assert!(
        logits <= TOLERANCE,
        "{context}: logits differ by {logits:e}"
    );
    for (actual, reference) in actual.shown.iter().zip(&expected.shown) {
        let name = &reference.point.name;
        assert_eq!(actual.shape, reference.shape, "{context}: shape of {name}");
        // A link that the causal mask hides has no score.
        let links = name.strip_suffix(".scores").map(|attention| {
            let pattern = format!("{attention}.pattern");
            let mut shown = expected.shown.iter();
            let links = shown.find(|captured| captured.point.name == pattern);
            links.expect("scores have a pattern")
        });
        let gap = gap(&actual.values, &reference.values, |link| {
            links.is_none_or(|links| links.values[link] > 0.0)
        });
        assert!(gap <= TOLERANCE, "{context}: {name} differs by {gap:e}");
    }
}

/// Returns how far an edit moved the logits, or an activation that is shown after point `index`.
fn effect_behind(index: usize, edited: &Pass, untouched: &Pass) -> f32 {
    let behind = edited.shown.iter().zip(&untouched.shown).skip(index + 1);
    behind
        .map(|(edited, untouched)| gap(&edited.values, &untouched.values, |_| true))
        .fold(gap(&edited.logits, &untouched.logits, |_| true), f32::max)
}

/// Returns the largest difference of two activations, relative to the largest expected number.
///
/// Only entries that are `judged` count. The unit is the activation itself, because those of
/// a tiny model can be far below one, and then a lost edit changes them by far less than one.
fn gap(actual: &[f32], expected: &[f32], judged: impl Fn(usize) -> bool) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let (mut gap, mut largest) = (0.0_f32, 0.0_f32);
    for index in (0..expected.len()).filter(|&index| judged(index)) {
        let difference = (actual[index] - expected[index]).abs();
        assert!(difference.is_finite(), "entry {index} is no number");
        gap = gap.max(difference);
        largest = largest.max(expected[index].abs());
    }
    if gap > 0.0 { gap / largest } else { 0.0 }
}

/// Runs `model` with an edit of all numbers at `edited`, if any, and reads `shown`.
fn run<M: HookedModel<TestBackend, Input: Clone>>(
    model: &M,
    input: &M::Input,
    logits: fn(M::Output) -> Tensor<TestBackend, 3>,
    shown: &[PointInfo],
    edited: Option<&PointInfo>,
) -> Pass {
    let mut hooks = Hooks::new();
    if let Some(point) = edited {
        match point.rank() {
            2 => bend::<2>(&mut hooks, point),
            3 => bend::<3>(&mut hooks, point),
            4 => bend::<4>(&mut hooks, point),
            5 => bend::<5>(&mut hooks, point),
            rank => panic!("no point has rank {rank}: {}", point.name),
        }
    }
    let captures = capture_all(&mut hooks, shown);
    let output = model.forward_with_hooks(input.clone(), &all_outputs(), &mut hooks);
    Pass {
        logits: host(logits(output.unwrap())),
        shown: read_all(&hooks, &captures),
    }
}

/// Registers the edit `-(x / 2 + x² / 4)` of all numbers at `point`.
///
/// It keeps the zeros of hidden links, and no scaling could undo it, as a norm does. It
/// reverses the order of small numbers, so that a router chooses other experts. No positive
/// number becomes zero, because a divisor close to zero would multiply rounding.
fn bend<const D: usize>(hooks: &mut TestHooks<'_>, point: &PointInfo) {
    let point = Point::<D>::try_from(point.clone()).expect("catalog point has this rank");
    hooks.edit(point, |x| x.clone() * -0.5 - x.clone() * x * 0.25);
}
