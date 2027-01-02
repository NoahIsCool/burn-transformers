//! Activations, and what edits of them do, compared with the official code.
//!
//! The other checks compare cached with complete passes of one model. Those agree just as well
//! if a point shows another quantity than its name says, or if both paths make the same
//! mistake. `tests/fixtures/hook_goldens` therefore holds what
//! `scripts/generate_hook_goldens.py` recorded in the official modules while they decoded a
//! text with their own caches:
//!
//! | Golden | Checked by |
//! |---|---|
//! | every point at every token | captures of a prompt with single tokens, of short passes, of single tokens alone, and of a complete pass |
//! | the logits after an edit of three tokens at each point | the same edit in the passes of the official run, and in a complete pass |
//!
//! Goldens hold no weights: both sides compute them from the names of the tensors. They hold
//! one checksum for each token of an activation, a sum with a different weight for each head
//! and channel, so that two exchanged heads are noticed as well as a wrong number.

use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    path::Path,
};

use serde::Deserialize;

use super::{HookCase, TestHooks, capture_all, in_passes, read_all, returned, sessions, stateless};
use crate::{
    architecture::HookedCausalLanguageModel,
    intervention::Hooks,
    models::shared::{
        test_support::TestBackend,
        tiny_checkpoints::{TinyCheckpoint, seeded_checkpoint},
    },
};

/// Largest accepted difference between two checksums, relative above one.
///
/// The largest one of both families was 1.3e-5 (Apple M3 Max, Flex, against PyTorch 2.10.0 on the
/// same processor). The edit with the smallest effect moves the logits by 1.4e-2.
const TOLERANCE: f64 = 1e-4;

/// Checksums `[row][column]` of one quantity; `None` stands for a column without a token.
type Checksums = Vec<Vec<Option<f64>>>;

/// What the official code computed for one tiny model.
#[derive(Deserialize)]
pub(crate) struct OfficialRuns {
    /// The configuration in the format of the checkpoint.
    config: serde_json::Value,
    /// Scales and shifts of the seeded weights by the ending of their name. The first counts.
    weights: Vec<(String, f64, f64)>,
    /// Token IDs of every row.
    rows: Vec<Vec<i64>>,
    /// Columns of padding in front of the first row.
    padding: usize,
    /// Columns of the first pass, which the others follow one by one.
    prompt: usize,
    /// Row, column, and factor of the tokens that an edit changes.
    bends: Vec<(usize, usize, f32)>,
    /// Logits without an edit.
    logits: Checksums,
    /// Every activation without an edit.
    points: BTreeMap<String, Checksums>,
    /// Logits after an edit at each point.
    edits: BTreeMap<String, Checksums>,
}

impl OfficialRuns {
    /// Reads a committed golden.
    pub(crate) fn read(case: &str) -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/hook_goldens")
            .join(format!("{case}.json"));
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    /// Returns the text of the configuration.
    pub(crate) fn config(&self) -> String {
        self.config.to_string()
    }

    /// Writes a checkpoint with the weights of the official model for `tensors`.
    pub(crate) fn checkpoint(&self, tensors: &[(String, Vec<usize>)]) -> TinyCheckpoint {
        seeded_checkpoint(&self.config(), tensors, |name, value| {
            let mut adjustments = self.weights.iter();
            let (_, scale, shift) = adjustments
                .find(|(ending, ..)| name.ends_with(ending))
                .unwrap();
            // The script rounds after each of the two operations.
            (f64::from((f64::from(value) * scale) as f32) + shift) as f32
        })
    }

    /// Returns the text of the official runs, split into its passes.
    fn text(&self) -> HookCase {
        let rows = self.rows.iter().enumerate().map(|(row, tokens)| {
            let padding = if row == 0 { self.padding } else { 0 };
            let tokens = tokens.iter().enumerate();
            let tokens = tokens.map(|(column, &token)| (column >= padding).then_some(token));
            tokens.collect::<Vec<_>>()
        });
        let rows = rows.collect::<Vec<_>>();
        HookCase::new(
            &rows.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            self.prompt,
        )
    }

    /// Compares all points of `model` and the effects of their edits with the official ones.
    pub(crate) fn assert_reproduced_by<M: HookedCausalLanguageModel<TestBackend>>(
        &self,
        model: &M,
    ) {
        let catalog = model.cached_activation_points().unwrap();
        let names = catalog.iter().map(|point| &point.name);
        let recorded = self.points.keys().collect::<BTreeSet<_>>();
        assert_eq!(names.collect::<BTreeSet<_>>(), recorded, "recorded points");
        let editable = catalog.iter().filter(|point| !point.is_read_only());
        let names = editable.map(|point| &point.name);
        let edited = self.edits.keys().collect::<BTreeSet<_>>();
        assert_eq!(names.collect::<BTreeSet<_>>(), edited, "edited points");

        let columns = self.rows[0].len();
        let single = HookCase {
            ends: Some((1..=columns).collect()),
            ..self.text()
        };
        for (split, case) in [
            ("steps", Some(self.text())),
            ("short passes", Some(self.text().chunked(3).stepped(2))),
            ("single tokens", Some(single)),
            ("complete pass", None),
        ] {
            let mut hooks = Hooks::new();
            let captures = capture_all(&mut hooks, &catalog);
            let logits = self.logits(model, case.as_ref(), &mut hooks);
            assert_checksums(&format!("{split}: logits"), &logits, &self.logits);
            let captured = read_all(&hooks, &captures);
            let captured = captured.iter().map(|part| (part.point.name.as_str(), part));
            let captured = captured.collect::<BTreeMap<_, _>>();
            for (name, activation) in &captured {
                let pattern = name.strip_suffix(".scores");
                let pattern = pattern.map(|layer| captured[format!("{layer}.pattern").as_str()]);
                let actual = self.tokens(|row, column| {
                    let of_token = |captured| sessions::of_token(captured, row, column, usize::MAX);
                    let mut values = of_token(activation);
                    // Keys that a pass does not see yet have no score in the official runs.
                    for (score, probability) in
                        values.iter_mut().zip(pattern.map_or(vec![], of_token))
                    {
                        if probability == 0.0 {
                            *score = 0.0;
                        }
                    }
                    values
                });
                assert_checksums(&format!("{split}: {name}"), &actual, &self.points[*name]);
            }
        }
        for (name, expected) in &self.edits {
            let point = catalog.iter().find(|point| point.name == *name).unwrap();
            for (split, case) in [("steps", Some(self.text())), ("complete pass", None)] {
                let mut hooks = Hooks::new();
                for &(row, column, factor) in &self.bends {
                    sessions::bend_token(&mut hooks, point, [row, column], factor);
                }
                let logits = self.logits(model, case.as_ref(), &mut hooks);
                assert_checksums(&format!("{split}: logits after {name}"), &logits, expected);
            }
        }
    }

    /// Runs the text in the passes of `case`, or in a single one, and returns its logits.
    fn logits<M: HookedCausalLanguageModel<TestBackend>>(
        &self,
        model: &M,
        case: Option<&HookCase>,
        hooks: &mut TestHooks<'_>,
    ) -> Checksums {
        let passes = match case {
            Some(case) => in_passes(model, case, hooks).unwrap(),
            None => vec![(
                0..self.rows[0].len(),
                stateless(model, &self.text(), hooks).unwrap(),
            )],
        };
        let logits = passes.iter().map(|(columns, output)| {
            let (_, logits) = returned(output).swap_remove(0);
            (columns.clone(), logits)
        });
        let logits = logits.collect::<Vec<(Range<usize>, _)>>();
        self.tokens(|row, column| {
            let pass = logits.iter().find(|(columns, _)| columns.contains(&column));
            let (columns, logits) = pass.unwrap();
            sessions::one(logits, row, column - columns.start)
        })
    }

    /// Computes a checksum for every token from the numbers that `values` returns for it.
    fn tokens(&self, values: impl Fn(usize, usize) -> Vec<f32>) -> Checksums {
        let text = self.text().rows;
        let rows = text.iter().enumerate().map(|(row, tokens)| {
            let columns = tokens.iter().enumerate();
            let checksums = columns
                .map(|(column, token)| token.is_some().then(|| checksum(&values(row, column))));
            checksums.collect()
        });
        rows.collect()
    }
}

/// Sums `values` with weights in `[-0.5, 0.5)` that differ between positions.
///
/// The weight at the flat index `i` is the fractional part of `(i + 1) (√5 − 1) / 2`, less one
/// half. These points are spread evenly and never repeat.
fn checksum(values: &[f32]) -> f64 {
    /// Fractional part of the golden ratio, rounded as in the script.
    const GOLDEN_RATIO: f64 = 0.618_033_988_749_894_9;
    let terms = values.iter().enumerate().map(|(index, &value)| {
        let weight = ((index + 1) as f64 * GOLDEN_RATIO).fract() - 0.5;
        weight * f64::from(value)
    });
    terms.sum()
}

/// Compares checksums token by token.
fn assert_checksums(context: &str, actual: &Checksums, expected: &Checksums) {
    assert_eq!(actual.len(), expected.len(), "{context}: rows");
    for (row, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.len(), expected.len(), "{context}: columns");
        for (column, pair) in actual.iter().zip(expected).enumerate() {
            let agree = match pair {
                (Some(actual), Some(expected)) => {
                    (actual - expected).abs() <= TOLERANCE * expected.abs().max(1.0)
                }
                (None, None) => true,
                _ => false,
            };
            let (actual, expected) = pair;
            assert!(
                agree,
                "{context}, row {row}, column {column}: checksum {actual:?}, official {expected:?}"
            );
        }
    }
}
