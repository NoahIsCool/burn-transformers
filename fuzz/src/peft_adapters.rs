//! PEFT adapter folders against an independent reading of their options and tensors.
//!
//! [`PeftAdapter::load`] turns `adapter_config.json` and `adapter_model.safetensors` into
//! factors and scales. This harness writes both files from a description, breaks some of
//! them in one known way, and predicts the result:
//!
//! - A sound folder is accepted and has exactly the described modules. Ordinary factors
//!   are transposed, `D[i][k] = A[k][i]` and `U[k][o] = B[o][k]`. Those of expert `e` of
//!   `E` stacked ones are `F[i][k] = A[e r + k][i]` and `S[k][o] = B[o][k E + e]`. Rank and
//!   numerator come from the first pattern that matches the name, and the scale is
//!   `alpha / r` or `alpha / √r`.
//! - A broken folder is refused: a factor without its partner, another rank than the
//!   options say, a tensor of another kind, an infinite entry, integers, a refused
//!   option, rank zero, two adapters in one file, or a matrix without entries.
//! - [`save_peft`] writes every accepted set so that it loads again with the same tensors
//!   and with scales that differ by at most one unit in the last place.
//! - The coverage report lists what the options select but the file lacks, and what the
//!   file has but the options do not select, by the rule "the whole name or its end
//!   behind a dot".
//!
//! # Byte layout
//!
//! The first byte selects the mode. Mode 0 reads the rest as `adapter_config.json`, mode 1
//! as the middle of two tensor names; both only require the absence of panics and that an
//! accepted set survives [`save_peft`]. All others decode [`Options`], the modules in the
//! file and a [`Fault`].

use std::{collections::BTreeMap, fs, path::Path};

use burn::{
    backend::Flex,
    tensor::{Tensor, bf16, f16},
};
use safetensors::{Dtype, tensor::TensorView};
use serde_json::{Value, json};
use transformers::adapter::{
    AdapterFactors, AdapterLayout, AdapterModule, AdapterSet, ExpertStack, ModulePart,
    ModuleTarget, OutputColumns, PeftAdapter, PeftOrigin, StackAxes, save_peft,
};

use crate::Bytes;

/// Host backend that holds the factors.
type B = Flex<f32, i32>;

/// Ordinary modules; the last one is also the end of two others.
const MODULES: [&str; 6] = [
    "lm_head",
    "model.layers.0.self_attn.q_proj",
    "model.layers.1.mlp.down_proj",
    GATE,
    "model.layers.1.self_attn.q_proj",
    "q_proj",
];
/// A router, which `target_modules` or `target_parameters` can select.
const GATE: &str = "model.layers.1.mlp.gate";
/// Owner of the stacked experts.
const EXPERTS: &str = "model.layers.0.mlp.experts";
/// Its parameters, the one that is wrapped innermost first.
const STACKED: [&str; 2] = ["gate_up_proj", "down_proj"];
/// Entries of `target_modules`; one matches nothing because it is no whole step of a name.
const TARGETS: [&str; 7] = [
    "q_proj",
    "self_attn.q_proj",
    "down_proj",
    "gate",
    "lm_head",
    "proj",
    GATE,
];
/// Numerators of scales, including extreme and unusual ones.
const ALPHAS: [f64; 10] = [
    1.0,
    2.0,
    16.0,
    0.0,
    -1.0,
    0.5,
    0.1,
    1e300,
    1e-300,
    1.0 / 3.0,
];
/// Decides whether a name belongs to an exception.
type Rule = fn(&str) -> bool;
/// Keys of `rank_pattern` and `alpha_pattern`, each with its rule written out.
const PATTERNS: [(&str, Rule); 7] = [
    ("q_proj", |name| ends_with_step(name, "q_proj")),
    ("self_attn.q_proj", |name| {
        ends_with_step(name, "self_attn.q_proj")
    }),
    (r"layers\.1\..*", |name| name.contains(".layers.1.")),
    ("^lm_head", |name| name == "lm_head"),
    ("(gate_up|down)_proj", |name| {
        ends_with_step(name, "gate_up_proj") || ends_with_step(name, "down_proj")
    }),
    ("proj", |_| false),
    (".*", |_| true),
];
/// Names of tensors that are no factors, or no factors of matrices.
const STRANGERS: [&str; 5] = [
    "base_model.model.model.embed_tokens.lora_embedding_A",
    "base_model.model.lm_head.lora_magnitude_vector",
    "base_model.model.lm_head.lora_B.bias",
    "base_model.model.lm_head.weight",
    "lora_A.weight",
];
/// Dtypes of factors.
const DTYPES: [Dtype; 4] = [Dtype::F32, Dtype::F16, Dtype::BF16, Dtype::F64];

/// Whether `name` is `end` or ends with a dot and `end`.
fn ends_with_step(name: &str, end: &str) -> bool {
    name.strip_suffix(end)
        .is_some_and(|start| start.is_empty() || start.ends_with('.'))
}

/// One way to break a folder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    /// The last factor is missing.
    Partner,
    /// Ordinary factors have one rank more than the options say.
    Rank,
    /// A tensor of another kind is present.
    Stranger,
    /// One entry is infinite.
    Infinite,
    /// One factor holds integers.
    Integer,
    /// An option gives the file another meaning.
    Option,
    /// The default rank is zero.
    ZeroRank,
    /// The last factor belongs to an adapter of another name.
    TwoNames,
    /// One factor has no inputs or no outputs.
    Empty,
}

/// Every fault.
const FAULTS: [Fault; 9] = [
    Fault::Partner,
    Fault::Rank,
    Fault::Stranger,
    Fault::Infinite,
    Fault::Integer,
    Fault::Option,
    Fault::ZeroRank,
    Fault::TwoNames,
    Fault::Empty,
];

/// The options of a described folder.
#[derive(Debug)]
struct Options {
    /// Default rank, one to three.
    rank: usize,
    /// Default numerator.
    alpha: f64,
    /// Whether the scale is divided by the root of the rank.
    stabilized: bool,
    /// Exceptions from the rank: position in [`PATTERNS`] and value.
    ranks: Vec<(usize, usize)>,
    /// Exceptions from the numerator, likewise.
    alphas: Vec<(usize, f64)>,
    /// Entries of `target_modules`.
    targets: Vec<&'static str>,
    /// Adapted layers; `None` for all.
    layers: Option<Vec<usize>>,
    /// Entries of `target_parameters`.
    parameters: Vec<String>,
}

impl Options {
    /// Decodes the options.
    fn decode(bytes: &mut Bytes<'_>) -> Self {
        let rank = 1 + bytes.below(3);
        let alpha = bytes.pick(&ALPHAS);
        let stabilized = bytes.flag();
        // JSON objects cannot repeat a key, so a pattern occurs once.
        let mut ranks: Vec<(usize, usize)> = Vec::new();
        let mut alphas: Vec<(usize, f64)> = Vec::new();
        for _ in 0..bytes.below(3) {
            let entry = (bytes.below(PATTERNS.len()), 1 + bytes.below(3));
            if ranks.iter().all(|known| known.0 != entry.0) {
                ranks.push(entry);
            }
        }
        for _ in 0..bytes.below(3) {
            let entry = (bytes.below(PATTERNS.len()), bytes.pick(&ALPHAS));
            if alphas.iter().all(|known| known.0 != entry.0) {
                alphas.push(entry);
            }
        }
        let chosen = bytes.byte();
        let targets = (0..TARGETS.len())
            .filter(|index| (chosen >> index) & 1 == 1)
            .map(|index| TARGETS[index])
            .collect();
        let layers = bytes.pick(&[None, None, Some(vec![0]), Some(vec![1]), Some(vec![0, 1])]);
        let chosen = bytes.byte();
        let names = [
            format!("{GATE}.weight"),
            format!("{EXPERTS}.{}", STACKED[0]),
            format!("{EXPERTS}.{}", STACKED[1]),
        ];
        let parameters = names
            .into_iter()
            .enumerate()
            .filter(|(index, _)| (chosen >> index) & 1 == 1)
            .map(|(_, name)| name)
            .collect();
        Self {
            rank,
            alpha,
            stabilized,
            ranks,
            alphas,
            targets,
            layers,
            parameters,
        }
    }

    /// Writes the options as PEFT does.
    ///
    /// The patterns are written by hand, because their order matters and a JSON map of
    /// this package sorts its keys.
    fn json(&self) -> String {
        let patterns = |entries: Vec<(usize, Value)>| {
            let entries = entries
                .into_iter()
                .map(|(index, value)| format!("{}:{value}", json!(PATTERNS[index].0)));
            format!("{{{}}}", entries.collect::<Vec<_>>().join(","))
        };
        let ranks = self.ranks.iter().map(|&(index, rank)| (index, json!(rank)));
        let alphas = self
            .alphas
            .iter()
            .map(|&(index, alpha)| (index, json!(alpha)));
        format!(
            r#""peft_type":"LORA","r":{},"lora_alpha":{},"use_rslora":{},"rank_pattern":{},"alpha_pattern":{},"target_modules":{},"layers_to_transform":{},"target_parameters":{}"#,
            self.rank,
            json!(self.alpha),
            self.stabilized,
            patterns(ranks.collect()),
            patterns(alphas.collect()),
            json!(self.targets),
            json!(self.layers),
            json!(self.parameters),
        )
    }

    /// Whether `target_modules` selects a module.
    ///
    /// The adapted layers restrict the ends of names, but not whole names.
    fn selects(&self, module: &str) -> bool {
        let layer = || -> Option<usize> {
            let (number, _) = module.strip_prefix("model.layers.")?.split_once('.')?;
            number.parse().ok()
        };
        let adapted = self
            .layers
            .as_ref()
            .is_none_or(|layers| layer().is_some_and(|layer| layers.contains(&layer)));
        self.targets
            .iter()
            .any(|target| *target == module || (adapted && ends_with_step(module, target)))
    }

    /// Whether `target_parameters` selects the matrix of a module.
    fn selects_parameter(&self, module: &str) -> bool {
        self.parameters
            .iter()
            .any(|entry| entry == module || *entry == format!("{module}.weight"))
    }

    /// Predicts rank and scale for the name that the patterns see.
    fn rank_and_scale(&self, name: &str) -> (usize, f64) {
        /// Returns the value of the first exception for `name`.
        fn exception<V: Copy>(entries: &[(usize, V)], name: &str) -> Option<V> {
            let mut entries = entries.iter();
            entries
                .find(|(index, _)| PATTERNS[*index].1(name))
                .map(|(_, value)| *value)
        }
        let rank = exception(&self.ranks, name).unwrap_or(self.rank);
        let alpha = exception(&self.alphas, name).unwrap_or(self.alpha);
        let divisor = if self.stabilized {
            (rank as f64).sqrt()
        } else {
            rank as f64
        };
        (rank, alpha / divisor)
    }
}

/// One matrix of the file.
#[derive(Clone, Debug)]
struct Stored {
    /// Name of the tensor.
    name: String,
    /// Dtype in the file.
    dtype: Dtype,
    /// Rows and columns.
    shape: [usize; 2],
    /// Row-major entries, exact in every dtype.
    values: Vec<f64>,
}

impl Stored {
    /// Fills a matrix with entries that depend on `salt` and the position.
    fn new(name: String, dtype: Dtype, shape: [usize; 2], salt: usize) -> Self {
        let values = (0..shape[0] * shape[1])
            .map(|index| ((salt * 17 + index) % 61) as f64 * 0.25 - 7.0)
            .collect();
        Self {
            name,
            dtype,
            shape,
            values,
        }
    }

    /// Returns one entry.
    fn at(&self, row: usize, column: usize) -> f64 {
        self.values[row * self.shape[1] + column]
    }

    /// Encodes the entries.
    fn bytes(&self) -> Vec<u8> {
        let values = self.values.iter().copied();
        match self.dtype {
            Dtype::F16 => values
                .flat_map(|value| f16::from_f64(value).to_le_bytes())
                .collect(),
            Dtype::BF16 => values
                .flat_map(|value| bf16::from_f64(value).to_le_bytes())
                .collect(),
            Dtype::F64 => values.flat_map(f64::to_le_bytes).collect(),
            Dtype::I32 => values
                .flat_map(|value| (value as i32).to_le_bytes())
                .collect(),
            _ => values
                .flat_map(|value| (value as f32).to_le_bytes())
                .collect(),
        }
    }
}

/// An adapted module of a described file.
#[derive(Debug)]
struct Module {
    /// Name in the set.
    name: String,
    /// Whether it is a parameter without a linear layer.
    parameter: bool,
    /// Number of stacked experts; `None` for an ordinary matrix.
    experts: Option<usize>,
    /// Scale of the update.
    scale: f64,
    /// The factors `lora_A` and `lora_B`.
    factors: [Stored; 2],
}

impl Module {
    /// Compares a loaded update with the description, entry by entry.
    fn check(&self, update: &AdapterModule<B>) {
        let [a, b] = &self.factors;
        let ([rows, input], [output, _]) = (a.shape, b.shape);
        assert_eq!(update.scale.to_bits(), self.scale.to_bits(), "{self:?}");
        assert_eq!(update.parameter, self.parameter, "{self:?}");
        match (&update.factors, self.experts) {
            (AdapterFactors::Matrix { down, up }, None) => {
                assert_eq!(down.dims(), [input, rows]);
                assert_eq!(up.dims(), [rows, output]);
                let (down, up) = (entries(down), entries(up));
                for k in 0..rows {
                    for i in 0..input {
                        assert_eq!(down[i * rows + k], a.at(k, i), "{self:?}");
                    }
                    for o in 0..output {
                        assert_eq!(up[k * output + o], b.at(o, k), "{self:?}");
                    }
                }
            }
            (AdapterFactors::Stacked { first, second }, Some(experts)) => {
                let rank = rows / experts;
                assert_eq!(first.dims(), [experts, input, rank]);
                assert_eq!(second.dims(), [experts, rank, output]);
                let (first, second) = (entries(first), entries(second));
                for e in 0..experts {
                    for k in 0..rank {
                        for i in 0..input {
                            let entry = first[(e * input + i) * rank + k];
                            assert_eq!(entry, a.at(e * rank + k, i), "{self:?}");
                        }
                        for o in 0..output {
                            let entry = second[(e * rank + k) * output + o];
                            assert_eq!(entry, b.at(o, k * experts + e), "{self:?}");
                        }
                    }
                }
            }
            (factors, _) => panic!("{self:?} was read as {factors:?}"),
        }
    }
}

/// Reads a tensor back as F64.
fn entries<const D: usize>(tensor: &Tensor<B, D>) -> Vec<f64> {
    tensor.to_data().iter::<f64>().collect()
}

/// How all tensors of a file are stored and named.
struct Style {
    /// Dtype of every factor.
    dtype: Dtype,
    /// Beginning of every name.
    prefix: &'static str,
    /// Name of the adapter, which PEFT leaves out.
    adapter: &'static str,
}

impl Style {
    /// Makes `lora_A: [rows, input]` and `lora_B: [output, rows]` of the wrapper `owner`.
    fn factors(&self, owner: &str, [output, rows, input]: [usize; 3], salt: usize) -> [Stored; 2] {
        let stored = |factor: &str, shape, salt| {
            let Self {
                dtype,
                prefix,
                adapter,
            } = self;
            let name = format!("{prefix}{owner}.{factor}{adapter}.weight");
            Stored::new(name, *dtype, shape, salt)
        };
        [
            stored("lora_A", [rows, input], salt),
            stored("lora_B", [output, rows], salt + 1),
        ]
    }
}

/// Decodes which modules a file has, with the ranks that its options demand.
fn modules(bytes: &mut Bytes<'_>, options: &Options, fault: Option<Fault>) -> Vec<Module> {
    let chosen = bytes.byte();
    let style = Style {
        dtype: bytes.pick(&DTYPES),
        prefix: bytes.pick(&["base_model.model.", ""]),
        adapter: bytes.pick(&["", ".default"]),
    };
    let mut modules: Vec<Module> = Vec::new();
    for (index, name) in MODULES.into_iter().enumerate() {
        if (chosen >> index) & 1 == 1 {
            // A layer that `target_modules` selects is not adapted through its parameter.
            let parameter = options.selects_parameter(name) && !options.selects(name);
            let suffix = if parameter { ".weight" } else { "" };
            let (rank, scale) = options.rank_and_scale(&format!("{name}{suffix}"));
            let rows = rank + usize::from(fault == Some(Fault::Rank));
            let shape = [1 + bytes.below(4), rows, 1 + bytes.below(4)];
            modules.push(Module {
                name: name.to_owned(),
                parameter,
                experts: None,
                scale,
                factors: style.factors(name, shape, 2 * modules.len()),
            });
        }
    }
    if (chosen >> 6) & 1 == 1 {
        let experts = 2 + bytes.below(2);
        let names: Vec<String> = STACKED
            .into_iter()
            .map(|parameter| format!("{EXPERTS}.{parameter}"))
            .filter(|name| options.selects_parameter(name))
            .collect();
        let count = names.len();
        for (position, name) in names.into_iter().enumerate() {
            let (rank, scale) = options.rank_and_scale(&name);
            // Every wrapper further out adds one step to the path.
            let wrappers = ".base_layer".repeat(count - 1 - position);
            let shape = [1 + bytes.below(4), rank * experts, 1 + bytes.below(4)];
            modules.push(Module {
                name,
                parameter: true,
                experts: Some(experts),
                scale,
                factors: style.factors(&format!("{EXPERTS}{wrappers}"), shape, 2 * modules.len()),
            });
        }
    }
    modules
}

/// Writes an adapter folder.
fn write(folder: &Path, config: &[u8], tensors: &[Stored]) {
    let payloads: Vec<Vec<u8>> = tensors.iter().map(Stored::bytes).collect();
    let views: BTreeMap<&str, TensorView<'_>> = tensors
        .iter()
        .zip(&payloads)
        .map(|(tensor, bytes)| {
            let view = TensorView::new(tensor.dtype, tensor.shape.to_vec(), bytes);
            (tensor.name.as_str(), view.expect("a consistent tensor"))
        })
        .collect();
    let file = safetensors::serialize(views, None).expect("a writable file");
    fs::write(folder.join("adapter_config.json"), config).expect("write the options");
    fs::write(folder.join("adapter_model.safetensors"), file).expect("write the tensors");
}

/// Writes a folder and loads it; `None` if it is refused.
fn load(config: &[u8], tensors: &[Stored]) -> Option<PeftAdapter<B>> {
    let folder = tempfile::tempdir().expect("create an isolated adapter folder");
    write(folder.path(), config, tensors);
    PeftAdapter::load(folder.path(), "fuzz", &Default::default()).ok()
}

/// Saves a set, loads it again, and compares both. Returns whether it could be saved.
fn survives(set: &AdapterSet<B>) -> bool {
    let folder = tempfile::tempdir().expect("create an isolated adapter folder");
    if save_peft(set, folder.path(), &PeftOrigin::default()).is_err() {
        return false;
    }
    let loaded = PeftAdapter::<B>::load(folder.path(), "fuzz", &Default::default())
        .unwrap_or_else(|error| panic!("a saved adapter is refused: {error}"));
    assert_eq!(loaded.set().len(), set.len());
    for ((name, saved), (other, found)) in set.modules().zip(loaded.set().modules()) {
        assert_eq!(name, other);
        assert_eq!(saved.parameter, found.parameter, "{name}");
        let (scale, again) = (saved.scale, found.scale);
        assert!(
            again == scale || again == scale.next_up() || again == scale.next_down(),
            "{name}: {again} instead of {scale}"
        );
        let same = match (&saved.factors, &found.factors) {
            (
                AdapterFactors::Matrix { down, up },
                AdapterFactors::Matrix {
                    down: other_down,
                    up: other_up,
                },
            ) => down.to_data() == other_down.to_data() && up.to_data() == other_up.to_data(),
            (
                AdapterFactors::Stacked { first, second },
                AdapterFactors::Stacked {
                    first: other_first,
                    second: other_second,
                },
            ) => {
                first.to_data() == other_first.to_data()
                    && second.to_data() == other_second.to_data()
            }
            _ => false,
        };
        assert!(same, "{name}: other factors after saving");
    }
    true
}

/// Describes a model that has every module of the harness.
fn layout() -> AdapterLayout {
    let whole = MODULES
        .into_iter()
        .fold(AdapterLayout::default(), |layout, module| {
            layout.with_module(module, ModuleTarget::whole(module, [2, 3]))
        });
    STACKED.into_iter().fold(whole, |layout, parameter| {
        let name = format!("{EXPERTS}.{parameter}");
        let parts = (0..2).map(|expert| ModulePart {
            projection: format!("{EXPERTS}.{expert}.{parameter}"),
            expert,
            outputs: OutputColumns::contiguous(0, 3),
        });
        let stack = ExpertStack {
            experts: 2,
            axes: StackAxes::OutputInput,
        };
        let target = ModuleTarget::stacked(stack, 2, 3, parts.collect());
        layout.with_module(name, target.expect("a complete stack"))
    })
}

/// Compares the coverage report with the rules of [`Options`].
fn check_coverage(adapter: &PeftAdapter<B>, options: &Options, modules: &[Module]) {
    let present = |name: &str| modules.iter().any(|module| module.name == name);
    let layout = layout();
    let missing: Vec<&str> = layout
        .modules()
        .filter(|(name, target)| {
            let layer = target.stack().is_none();
            options.selects_parameter(name) || (layer && options.selects(name))
        })
        .map(|(name, _)| name)
        .filter(|name| !present(name))
        .collect();
    let unused_module = |target: &&&str| {
        let mut layers = modules.iter().filter(|module| !module.parameter);
        !layers.any(|module| ends_with_step(&module.name, target))
    };
    let unused_parameter =
        |entry: &&String| !present(entry) && !present(entry.trim_end_matches(".weight"));
    let unused: Vec<&str> = options
        .targets
        .iter()
        .filter(unused_module)
        .copied()
        .chain(
            options
                .parameters
                .iter()
                .filter(unused_parameter)
                .map(String::as_str),
        )
        .collect();
    let unselected: Vec<&str> = modules
        .iter()
        .filter(|module| !module.parameter && !options.selects(&module.name))
        .map(|module| module.name.as_str())
        .collect();
    let coverage = adapter.coverage(&layout);
    assert_eq!(coverage.missing_modules, missing, "{options:?}");
    assert_eq!(coverage.unselected_modules, unselected, "{options:?}");
    assert_eq!(coverage.unused_targets, unused, "{options:?}");
    assert!(coverage.remarks.is_empty(), "{:?}", coverage.remarks);
}

/// Breaks the options or tensors of a folder; returns whether that had an effect.
fn break_folder(
    bytes: &mut Bytes<'_>,
    fault: Fault,
    config: &mut Vec<u8>,
    tensors: &mut Vec<Stored>,
) -> bool {
    let present = !tensors.is_empty();
    match fault {
        Fault::Partner => {
            tensors.pop();
            present
        }
        // The factors were already made with the wrong rank.
        Fault::Rank => tensors.iter().any(|tensor| !tensor.name.contains(EXPERTS)),
        Fault::Stranger => {
            let name = bytes.pick(&STRANGERS).to_owned();
            tensors.push(Stored::new(name, Dtype::F32, [1, 2], 0));
            true
        }
        Fault::Infinite => {
            if let Some(tensor) = tensors.first_mut() {
                tensor.values[0] = f64::INFINITY;
            }
            present
        }
        Fault::Integer => {
            if let Some(tensor) = tensors.first_mut() {
                tensor.dtype = Dtype::I32;
            }
            present
        }
        Fault::Option => {
            let option = bytes.pick(&[
                r#""use_dora":true"#,
                r#""bias":"lora_only""#,
                r#""modules_to_save":["lm_head"]"#,
                r#""init_lora_weights":"pissa""#,
                r#""lora_bias":true"#,
                r#""option_of_tomorrow":{"on":true}"#,
            ]);
            config.extend_from_slice(b",");
            config.extend_from_slice(option.as_bytes());
            true
        }
        // The options were already written with this rank.
        Fault::ZeroRank => true,
        Fault::TwoNames => {
            if let Some(tensor) = tensors.last_mut() {
                let stem = tensor.name.trim_end_matches(".weight");
                tensor.name = format!("{}.other.weight", stem.trim_end_matches(".default"));
            }
            present
        }
        Fault::Empty => {
            let index = bytes.below(tensors.len().max(1));
            if let Some(tensor) = tensors.get_mut(index) {
                // Every module has `lora_A: [rows, input]`, then `lora_B: [output, rows]`.
                tensor.shape[1 - index % 2] = 0;
                tensor.values.clear();
            }
            present
        }
    }
}

/// Loads one folder and checks the result; returns whether it was accepted.
pub fn exercise(input: &[u8]) -> bool {
    let mut bytes = Bytes::new(input);
    let pair = |middle: &str| {
        ["lora_A", "lora_B"].map(|factor| {
            let name = format!("base_model.model.{middle}.{factor}.weight");
            Stored::new(name, Dtype::F32, [2, 2], 0)
        })
    };
    let raw = match bytes.byte() % 8 {
        0 => load(bytes.take(crate::MAX_INPUT_BYTES), &pair("q_proj")),
        1 => {
            let middle = String::from_utf8_lossy(bytes.take(256)).into_owned();
            load(br#"{"peft_type":"LORA","r":2}"#, &pair(&middle))
        }
        _ => return exercise_described(&mut bytes),
    };
    raw.is_some_and(|adapter| {
        assert!(adapter.set().len() <= 1);
        survives(adapter.set());
        let _ = adapter.coverage(&layout());
        true
    })
}

/// Loads a described folder and compares everything with the prediction.
fn exercise_described(bytes: &mut Bytes<'_>) -> bool {
    let mut options = Options::decode(bytes);
    let fault = FAULTS.get(bytes.below(2 * FAULTS.len())).copied();
    let modules = modules(bytes, &options, fault);
    let mut tensors: Vec<Stored> = modules
        .iter()
        .flat_map(|module| module.factors.clone())
        .collect();
    if fault == Some(Fault::ZeroRank) {
        options.rank = 0;
    }
    let mut config = format!("{{{}", options.json()).into_bytes();
    let broken = fault.is_some_and(|fault| break_folder(bytes, fault, &mut config, &mut tensors));
    config.push(b'}');

    let adapter = load(&config, &tensors);
    assert_eq!(
        adapter.is_none(),
        broken,
        "{fault:?} {} {tensors:?}",
        String::from_utf8_lossy(&config)
    );
    let Some(adapter) = adapter else {
        return false;
    };
    let expected: BTreeMap<&str, &Module> = modules
        .iter()
        .map(|module| (module.name.as_str(), module))
        .collect();
    let found = adapter.set().modules();
    assert!(found.map(|(name, _)| name).eq(expected.keys().copied()));
    for (name, update) in adapter.set().modules() {
        expected[name].check(update);
    }
    check_coverage(&adapter, &options, &modules);
    // An adapter without modules cannot be saved.
    assert_eq!(survives(adapter.set()), !modules.is_empty());
    true
}

#[cfg(test)]
#[path = "peft_adapters_tests.rs"]
mod tests;
