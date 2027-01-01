//! Hooks of F16 and BF16 models, up to the rounding of the case.
//!
//! In F32, cached passes and a complete pass agree to a few units in the last place, so one small
//! tolerance serves every model. In half precision, later blocks magnify what earlier ones round,
//! and the weights decide by how much: some tiny models stay a few units away from F32, others
//! are off by 5% in F16 and by 30% in BF16. A fixed limit fails for some models or notices nothing
//! in the others. [`assert_half_precision_hooks_conform`] therefore derives a limit for every
//! point of every run, and says what its numbers rest on.

use burn::tensor::{DType, Tensor, TensorData};

use super::{
    Captured, Cast, HookCase, Relevant, TestHooks, assert_agrees, assert_captures_agree_within,
    assert_captures_keep_every_number, assert_columns_without_a_token_conform, bend, capture_all,
    follows_tokens, host, in_passes, magnitude, one_of_each_kind, read_all, returned,
    returned_in_passes, stateless, without_matrices,
};
use crate::{
    architecture::HookedCausalLanguageModel,
    intervention::{Hooks, Point, PointInfo},
    models::shared::test_support::TestBackend,
};

/// Rounding units that passes may differ by if they form the products of the complete pass.
///
/// A unit is the distance from one to the next number of the dtype. See
/// [`assert_half_precision_hooks_conform`].
const SAME_ROUNDING: f32 = 8.0;

/// Rounding units that passes may differ by if they round in another way than the complete pass.
///
/// Twice the distance of the complete pass from F32 comes on top.
const OTHER_ROUNDING: f32 = 24.0;

/// A half-precision copy of a model, whose passes only rounding may tell from one complete pass.
struct Narrow<'a, M> {
    /// The copy.
    model: M,
    /// The dtype of its parameters.
    dtype: DType,
    /// The text and its passes.
    case: &'a HookCase,
    /// Every point of the model.
    catalog: Vec<PointInfo>,
    /// The points whose capture leaves the fused attention kernel in use.
    fused: Vec<PointInfo>,
    /// Whether passes round every number as the complete pass does.
    is_exact: bool,
}

/// Asserts the contract for F16 and BF16 copies of the model, up to rounding.
///
/// Every activation must keep the dtype that it has in the stateless pass, also
/// where the hook engine fills in zeros for tokens and keys that a pass lacks, and
/// where a kernel that leaves an activation out has to tell its dtype.
///
/// # What rounding explains
///
/// *The same products.* In BF16, Flex forms a product as an F32 sum that it rounds once, however
/// many rows there are. Passes that form the products of the complete pass then agree with it bit
/// for bit. Where passes without hooks do so, the limit is eight units.
///
/// *Other products.* Recurrent mixers round their state between passes, and latent attention
/// multiplies in another order for a single token. In F16 on x86-64, Flex rounds a product of
/// several rows once, but that of a single row after every term
/// (`flex_f16_matmul_keeps_f16_partial_sums`). Passes with one token have such products, and so
/// do experts with one token.
///
/// Later blocks magnify these errors. By how much, the complete pass shows by its distance from
/// the same numbers in F32. The limit at a point is 24 units and twice the largest distance up to
/// there, one for either side. The units also cover chance, because the complete pass may come
/// much nearer to F32 than the passes do.
///
/// In 36,000 runs of 23 tiny models in F16 and 52,000 in BF16, most of them with an edit, no gap
/// was above 0.52 of this limit. DeepSeek with one token per pass came that near in both dtypes.
/// The largest distance was 5% of the largest value in F16 and 30% in BF16.
///
/// Rounding may also decide which of two experts runs, and then outputs differ by any amount.
/// Passes that chose other experts than the complete pass run again with its router scores,
/// while the captures still read the scores that the passes compute.
pub(crate) fn assert_half_precision_hooks_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
) {
    for dtype in [DType::F16, DType::BF16] {
        let narrow = Narrow::new(model, dtype, case);
        narrow.assert_captures_conform();
        let columns = case.prompt / 2..case.columns();
        for point in one_of_each_kind(&narrow.catalog) {
            if follows_tokens(&point) && !point.is_read_only() {
                let context = format!("bent {}", point.name);
                narrow.assert_only_rounding_differs(&context, &narrow.fused, |hooks| {
                    bend(hooks, &point, columns.clone());
                });
            }
        }
    }
}

/// Asserts what [`assert_half_precision_hooks_conform`] does, except for edits.
///
/// Editing one point of every kind in turn is most of that check's time. A model with added
/// layers can do without it once the model itself has passed: such layers have no code that
/// treats an edited point differently, and
/// [`assert_cached_hooks_conform`](super::assert_cached_hooks_conform) edits the same points in F32.
pub(crate) fn assert_half_precision_captures_conform<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    case: &HookCase,
) {
    for dtype in [DType::F16, DType::BF16] {
        Narrow::new(model, dtype, case).assert_captures_conform();
    }
}

impl<'a, M: HookedCausalLanguageModel<TestBackend>> Narrow<'a, M> {
    /// Converts a copy of `model` to `dtype`, whose captures must change no number.
    fn new(model: &M, dtype: DType, case: &'a HookCase) -> Self {
        let model = model.clone().map(&mut Cast(dtype));
        let catalog = model.cached_activation_points().unwrap();
        // In F16, an edit may add products of a single row, such as those of one head.
        let is_exact =
            assert_captures_keep_every_number(&format!("{dtype:?}"), &model, case, &catalog)
                && dtype == DType::BF16;
        Self {
            fused: without_matrices(&catalog),
            model,
            dtype,
            case,
            catalog,
            is_exact,
        }
    }

    /// Compares captures of every point, first without and then with materialized attention, and
    /// captures of a column without a token.
    fn assert_captures_conform(&self) {
        self.assert_only_rounding_differs("fused", &self.fused, |_| {});
        self.assert_only_rounding_differs("materialized", &self.catalog, |_| {});
        assert_columns_without_a_token_conform(&self.model, self.case, &self.catalog);
    }

    /// Returns the limit at a point, for the largest `distance` from F32 up to there.
    ///
    /// Both are relative to the largest value of a tensor, or to one if that is more.
    /// [`assert_half_precision_hooks_conform`] explains the numbers.
    fn limit(&self, distance: f32) -> f32 {
        let unit = self.dtype.finfo().unwrap().epsilon as f32;
        if self.is_exact {
            SAME_ROUNDING * unit
        } else {
            OTHER_ROUNDING * unit + 2.0 * distance
        }
    }

    /// Runs `register`ed actions statelessly and in passes, and compares captures and outputs.
    fn assert_only_rounding_differs(
        &self,
        context: &str,
        points: &[PointInfo],
        register: impl Fn(&mut TestHooks<'_>),
    ) {
        let context = &format!("{:?}, {context}", self.dtype);
        let prepare = |hooks: &mut TestHooks<'_>| {
            register(hooks);
            capture_all(hooks, points)
        };
        let mut hooks = Hooks::new();
        let captures = prepare(&mut hooks);
        let complete = stateless(&self.model, self.case, &mut hooks).unwrap();
        let expected = read_all(&hooks, &captures);

        let passes = |chosen: &[Captured]| {
            let mut hooks = Hooks::new();
            let captures = prepare(&mut hooks);
            repeat_routing(&mut hooks, chosen, None);
            let outputs = in_passes(&self.model, self.case, &mut hooks).unwrap();
            (read_all(&hooks, &captures), outputs)
        };
        let (mut actual, mut outputs) = passes(&[]);
        let mut experts = actual.iter().zip(&expected);
        if experts.any(|(actual, expected)| {
            expected.point.name.ends_with(".expert_ids") && actual.values != expected.values
        }) {
            (actual, outputs) = passes(&expected);
        }

        let wide = self.model.clone().map(&mut Cast(DType::F32));
        let mut hooks = Hooks::new();
        let captures = prepare(&mut hooks);
        repeat_routing(&mut hooks, &expected, Some(DType::F32));
        let output_in_f32 = stateless(&wide, self.case, &mut hooks).unwrap();
        let in_f32 = read_all(&hooks, &captures);

        let mut distance = 0.0_f32;
        let mut limit_at = |name: &str, rounded: &[f32], exact: &[f32], relevant: &Relevant<'_>| {
            let gaps = (0..rounded.len()).filter(|&element| relevant(element));
            let gaps = gaps.map(|element| {
                let gap = (rounded[element] - exact[element]).abs();
                assert!(gap.is_finite(), "{context}: {name}, element {element}");
                gap
            });
            distance = distance.max(gaps.fold(0.0, f32::max) / magnitude(rounded, relevant));
            let limit = self.limit(distance);
            assert!(limit < 1.0, "{context}: {name} is {distance} from F32");
            limit
        };
        assert_captures_agree_within(context, &actual, &expected, |index, relevant| {
            let (rounded, exact) = (&expected[index], &in_f32[index]);
            limit_at(
                &rounded.point.name,
                &rounded.values,
                &exact.values,
                relevant,
            )
        });

        // The outputs come after every point. Like a capture, they are judged as one text.
        let valid = self.case.valid(0..self.case.columns()).concat();
        let (outputs, complete) = (returned_in_passes(&outputs), returned(&complete));
        assert_eq!(outputs.len(), complete.len(), "{context}: returned states");
        let in_f32 = returned(&output_in_f32);
        for (((name, actual), (_, rounded)), (_, exact)) in
            outputs.into_iter().zip(complete).zip(in_f32)
        {
            assert_eq!(actual.dtype(), rounded.dtype(), "{context}: {name}");
            let channels = rounded.dims()[2];
            let relevant = |element: usize| valid[element / channels];
            let (actual, rounded) = (host(actual), host(rounded));
            let limit = limit_at(&name, &rounded, &host(exact), &relevant);
            let context = format!("{context}: {name}");
            assert_agrees(&context, &actual, &rounded, limit, relevant);
        }
    }
}

/// Makes a pass run the experts that an earlier one with the captures `chosen` ran.
///
/// The router scores of that pass replace those of this one, converted to `dtype` if given.
/// Captures that are already registered read what the pass itself computes.
fn repeat_routing(hooks: &mut TestHooks<'_>, chosen: &[Captured], dtype: Option<DType>) {
    let scores = chosen.iter();
    for scores in scores.filter(|captured| captured.point.name.ends_with(".router_logits")) {
        let point = Point::<3>::try_from(scores.point.clone()).expect("scores of every token");
        let data = TensorData::new(scores.values.clone(), scores.shape.clone());
        let device = Default::default();
        let tensor = Tensor::<TestBackend, 3>::from_data(data, (&device, DType::F32));
        hooks.replace(&point, tensor.cast(dtype.unwrap_or(scores.dtype)));
    }
}
