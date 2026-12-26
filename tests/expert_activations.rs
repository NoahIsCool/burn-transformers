//! Activations of cached passes, with and without edits, against the official code.
//!
//! The unit tests of cached hooks compare them with complete passes of the same model. That
//! cannot show that a point holds what its name says, or that an edit has the effect that it has
//! in the official model. `tests/fixtures/expert_activations.json` contains what tiny Qwen3-MoE
//! and gpt-oss models compute in Transformers at every point, once without an edit and once with
//! an edit at each kind of point. `scripts/generate_expert_activations.py` recorded it with
//! forward hooks of PyTorch.
//!
//! The fixture has no large tensors. Both sides compute the weights from a formula and reduce
//! each activation to one number, a sum with a different factor for each element:
//!
//! ```text
//! digest(x) = sum_k x_k sin(0.37 (k + 1))        k = 0, 1, ... in row-major order
//! ```
//!
//! The weights reach the crate as a checkpoint that it loads like any other. The text has two
//! rows, one of them padded on the left, and is longer than the sliding windows. It runs once as a
//! whole and once as a prompt and three single tokens, and all digests of both must agree with the
//! official ones.

#![cfg(feature = "flex")]

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

use burn::{
    backend::Flex,
    tensor::{Int, Tensor, TensorData, backend::BackendTypes},
};
use safetensors::{Dtype, tensor::TensorView};
use serde::Deserialize;
use tempfile::TempDir;
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalLmInput, CausalLmOutput, DecodeInput, ForwardOptions,
    LogitsSelection, Result, TokenMask,
    architecture::{CausalLanguageModel, HookedCausalLanguageModel, HookedModel},
    cache::CacheConfig,
    intervention::{Hooks, Point, SequencePlan},
};

/// Deterministic CPU backend.
type Cpu = Flex<f32, i32>;

/// The only device of [`Cpu`].
fn device() -> <Cpu as BackendTypes>::Device {
    Default::default()
}

/// Largest accepted difference of two digests, relative to `sum_k |x_k|`, which is at least one.
///
/// Both sides compute in F32, whose unit is `6e-8`. The largest of the 8,916 differences is
/// `1.5e-7` on x86-64 and `1.6e-7` on an Apple M3 Max.
const TOLERANCE: f64 = 1e-6;

/// Parsed `expert_activations.json`.
#[derive(Deserialize)]
struct Fixture {
    /// Token IDs of every row.
    tokens: Vec<Vec<i32>>,
    /// One for tokens and zero for padding.
    valid: Vec<Vec<u8>>,
    /// First and last column of each cached pass, the last one excluded.
    passes: Vec<[usize; 2]>,
    /// One entry per model.
    models: Vec<Model>,
}

/// One model and its runs.
#[derive(Deserialize)]
struct Model {
    /// The model type.
    name: String,
    /// Contents of `config.json`.
    config: serde_json::Value,
    /// Name and shape of every checkpoint tensor.
    tensors: BTreeMap<String, Vec<usize>>,
    /// Names of the digests: every hook point, and the logits.
    points: Vec<String>,
    /// All runs, the one without an edit first.
    runs: Vec<Run>,
}

/// The official results for the text, with at most one edit.
#[derive(Deserialize)]
struct Run {
    /// What the edit is about.
    name: String,
    /// The edit.
    edit: Option<Edit>,
    /// One digest per name in [`Model::points`].
    digests: Vec<f64>,
}

/// One edit.
#[derive(Deserialize)]
struct Edit {
    /// Name of the edited point.
    point: String,
    /// First and last edited token, the last one excluded.
    columns: [usize; 2],
    /// Axis and index of the only edited entry, or `None` for all.
    entry: Option<[usize; 2]>,
    /// What happens to the selected numbers.
    change: Change,
}

/// What an edit does.
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Change {
    /// `x / 2 + x^2 / 4`.
    Bend,
    /// Zero.
    Zero,
    /// `x - 4`.
    Lower,
}

impl Change {
    /// Changes a selection.
    fn apply<const D: usize>(self, x: Tensor<Cpu, D>) -> Tensor<Cpu, D> {
        match self {
            Self::Bend => x.clone() * 0.5 + x.clone() * x * 0.25,
            Self::Zero => x.zeros_like(),
            Self::Lower => x - 4.0,
        }
    }
}

impl Edit {
    /// Registers the edit for a point of rank `D`.
    fn register<const D: usize>(&self, hooks: &mut Hooks<'_, Cpu>, point: Point<D>) {
        let mut selection = point.tokens(self.columns[0]..self.columns[1]);
        if let Some([axis, index]) = self.entry {
            selection = selection.slice(point.info().axes[axis], index..index + 1);
        }
        let change = self.change;
        hooks.edit(selection, move |selected| change.apply(selected));
    }
}

/// Reads the committed fixture.
fn fixture() -> Fixture {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/expert_activations.json");
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

/// The elements of checkpoint tensor `name`, as `formula` in the generator defines them.
fn formula(name: &str, count: usize) -> Vec<f32> {
    let seed = name.bytes().map(f64::from).sum::<f64>();
    let waves = (0..count).map(|k| (0.7 * (k + 1) as f64 + 0.5 * seed).sin());
    if name.ends_with("norm.weight") {
        waves.map(|wave| (1.0 + 0.1 * wave) as f32).collect()
    } else {
        waves.map(|wave| (0.5 * wave) as f32).collect()
    }
}

/// Reduces an activation to one number, and returns the sum of its magnitudes as well.
fn digest(values: &[f32]) -> (f64, f64) {
    let weighted = |(k, &x): (usize, &f32)| f64::from(x) * (0.37 * (k + 1) as f64).sin();
    let magnitude = values.iter().map(|&x| f64::from(x).abs()).sum();
    (values.iter().enumerate().map(weighted).sum(), magnitude)
}

/// Writes the model as a checkpoint and loads it.
fn load(model: &Model) -> AutoCausalLm<Cpu> {
    let folder = TempDir::new().unwrap();
    let config = model.config.to_string();
    fs::write(folder.path().join("config.json"), config).unwrap();
    let tensors: Vec<(&String, &Vec<usize>, Vec<u8>)> = model
        .tensors
        .iter()
        .map(|(name, shape)| {
            let values = formula(name, shape.iter().product());
            let bytes = values.into_iter().flat_map(f32::to_le_bytes).collect();
            (name, shape, bytes)
        })
        .collect();
    let views = tensors.iter().map(|(name, shape, bytes)| {
        let view = TensorView::new(Dtype::F32, shape.to_vec(), bytes).unwrap();
        (name, view)
    });
    let bytes = safetensors::serialize(views, None).unwrap();
    fs::write(folder.path().join("model.safetensors"), bytes).unwrap();
    let options = AutoLoadOptions {
        load_tokenizer: false,
        ..AutoLoadOptions::default()
    };
    AutoCausalLm::load_local(folder.path(), &options, &device())
        .unwrap_or_else(|error| panic!("{}: {error}", model.name))
        .into_model()
}

/// Columns `start..end` of every row.
fn columns(tokens: &[Vec<i32>], [start, end]: [usize; 2]) -> Tensor<Cpu, 2, Int> {
    let rows: Vec<i32> = tokens
        .iter()
        .flat_map(|row| row[start..end].to_vec())
        .collect();
    Tensor::from_data(
        TensorData::new(rows, [tokens.len(), end - start]),
        &device(),
    )
}

/// The validity of columns `start..end`.
fn mask(valid: &[Vec<u8>], [start, end]: [usize; 2]) -> TokenMask<Cpu> {
    let rows: Vec<bool> = valid
        .iter()
        .flat_map(|row| row[start..end].iter().map(|&valid| valid == 1))
        .collect();
    let data = TensorData::new(rows, [valid.len(), end - start]);
    TokenMask::new(Tensor::from_data(data, &device()))
}

/// Computes all logits, prompt and tokens one after the other, or everything at once.
fn forward(
    model: &AutoCausalLm<Cpu>,
    fixture: &Fixture,
    cached: bool,
    hooks: &mut Hooks<'_, Cpu>,
) -> Result<Vec<f32>> {
    let options = ForwardOptions {
        logits: LogitsSelection::All,
        ..ForwardOptions::default()
    };
    let (batch, count) = (fixture.tokens.len(), fixture.tokens[0].len());
    let input = |range: [usize; 2]| {
        CausalLmInput::new(columns(&fixture.tokens, range)).with_mask(mask(&fixture.valid, range))
    };
    let outputs: Vec<CausalLmOutput<Cpu>> = if cached {
        let cache = CacheConfig::new(batch, count)?;
        let mut state = model.new_decode_state_for(cache, &device())?;
        let points = model.cached_activation_points()?;
        hooks.run_passes(points, SequencePlan::new(count), |hooks| {
            let prompt = input(fixture.passes[0]);
            let mut outputs = vec![model.prefill_with_hooks(prompt, &mut state, &options, hooks)?];
            for &range in &fixture.passes[1..] {
                let token = DecodeInput::new(columns(&fixture.tokens, range));
                outputs.push(model.decode_with_hooks(token, &mut state, &options, hooks)?);
            }
            Ok(outputs)
        })?
    } else {
        vec![HookedModel::forward_with_hooks(
            model,
            input([0, count]),
            &options,
            hooks,
        )?]
    };
    let logits = outputs.into_iter().map(|output| output.logits).collect();
    let logits = Tensor::cat(logits, 1);
    // The logits of padding have no meaning.
    let valid = mask(&fixture.valid, [0, count]).into_tensor();
    let valid = valid.float().reshape([batch, count, 1]);
    Ok((logits * valid).into_data().to_vec().unwrap())
}

/// Every activation of a run, and the logits.
fn activations(
    model: &AutoCausalLm<Cpu>,
    fixture: &Fixture,
    cached: bool,
    edit: Option<&Edit>,
) -> Result<BTreeMap<String, Vec<f32>>> {
    let mut hooks = Hooks::new();
    let mut captures = Vec::new();
    for point in HookedModel::activation_points(model)? {
        if let Some(edit) = edit
            && edit.point == point.name
        {
            match point.rank() {
                3 => edit.register(&mut hooks, Point::<3>::try_from(point.clone())?),
                rank => {
                    assert_eq!(rank, 4);
                    edit.register(&mut hooks, Point::<4>::try_from(point.clone())?);
                }
            }
        }
        captures.push(hooks.capture_dynamic(point));
    }
    let logits = forward(model, fixture, cached, &mut hooks)?;
    let mut activations = BTreeMap::from([("logits".to_owned(), logits)]);
    for capture in captures {
        let name = capture.point().name.clone();
        let activation = hooks.get_dynamic(&capture)?;
        let values = if capture.point().rank() == 3 {
            activation.into_tensor::<3>()?.into_data()
        } else {
            activation.into_tensor::<4>()?.into_data()
        };
        activations.insert(name, values.convert::<f32>().to_vec().unwrap());
    }
    hide_unused_scores(&mut activations);
    Ok(activations)
}

/// Zeroes the scores of links that have no probability, as the fixture does.
///
/// What a score holds there depends on the implementation: a key may not even be stored.
fn hide_unused_scores(activations: &mut BTreeMap<String, Vec<f32>>) {
    let patterns = activations.iter().filter_map(|(name, links)| {
        let attention = name.strip_suffix(".pattern")?;
        Some((format!("{attention}.scores"), links.clone()))
    });
    for (name, links) in patterns.collect::<Vec<_>>() {
        let scores = activations.get_mut(&name).expect("scores of a pattern");
        for (score, link) in scores.iter_mut().zip(links) {
            if link <= 0.0 {
                *score = 0.0;
            }
        }
    }
}

/// Compares every run of model `name`, as one pass and with a cache, and prints the largest gap.
fn assert_official(name: &str) {
    let fixture = fixture();
    let model = fixture.models.iter().find(|model| model.name == name);
    let model = model.expect("a recorded model");
    let loaded = load(model);
    let recorded = model.points.iter().collect::<BTreeSet<_>>();
    let (mut largest, mut compared) = (0.0_f64, 0);
    for run in &model.runs {
        for cached in [false, true] {
            let context = format!("{name}, {}, cached {cached}", run.name);
            let activations = activations(&loaded, &fixture, cached, run.edit.as_ref())
                .unwrap_or_else(|error| panic!("{context}: {error}"));
            let found = activations.keys().collect::<BTreeSet<_>>();
            let unmatched = recorded.symmetric_difference(&found).collect::<Vec<_>>();
            assert!(
                unmatched.is_empty(),
                "{context}: on one side only: {unmatched:?}"
            );
            for (point, expected) in model.points.iter().zip(&run.digests) {
                let (actual, magnitude) = digest(&activations[point]);
                let gap = (actual - expected).abs() / magnitude.max(1.0);
                assert!(
                    gap <= TOLERANCE,
                    "{context}, {point}: {actual} instead of {expected}, sum of magnitudes {magnitude}"
                );
                largest = largest.max(gap);
                compared += 1;
            }
        }
    }
    println!("{name}: {compared} digests differ by {largest:.2e} at most");
}

/// Qwen3-MoE: experts around a dense layer, and a sliding window of three tokens in every layer.
#[test]
fn qwen3_moe_activations_and_edits_match_transformers() {
    assert_official("qwen3_moe");
}

/// gpt-oss: attention sinks, YaRN beyond the original context, sliding and complete attention.
#[test]
fn gpt_oss_activations_and_edits_match_transformers() {
    assert_official("gpt_oss");
}
