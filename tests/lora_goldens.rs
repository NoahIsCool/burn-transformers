//! Parity of low-rank adapters with PEFT 0.18.1 on tiny random-weight models.
//!
//! Every fixture under `tests/fixtures/lora_goldens/<case>` holds two adapters that PEFT
//! wrote, the F32 logits that it computes with them on Transformers 5.2.0 and PyTorch
//! 2.10.0 (eager attention, CPU, deterministic), and how far the other official
//! evaluations are from those. Nemotron-H and Muse Glimmer, which that release lacks, use
//! Transformers at commit `cfa309cfa34b` instead. `scripts/generate_lora_goldens.py` made
//! the fixtures, and its `CASES` say what each one covers. Five cases use base models of
//! `tests/fixtures/tiny_goldens`; the others bring their own.
//!
//! Base models and adapters pass through the crate's strict loaders. At every token of
//! both rows, a case compares
//!
//! 1. the model without adapters, so that no error of its own is taken for one of theirs;
//! 2. the first adapter, for automatic causal models also with a cache;
//! 3. both adapters at once, and a batch whose rows use different ones;
//! 4. the first adapter merged into the weights;
//! 5. for sparse experts, an adapter with one module per expert, as the checkpoints of
//!    these models and Transformers 4 name them.
//!
//! Strength zero and an undone merge must give the base model bit for bit.
//!
//! # Tolerances
//!
//! F32 logits must be within `1e-5` of the reference, the tolerance of the other tiny
//! goldens (`tests/support/tiny_goldens.rs`). The official eager graphs on CPU and MPS
//! agree four times better than that, or else the generator refuses the case.
//!
//! Half-precision runs follow the rule of `tests/support/half_precision_calibration.rs`:
//! for every row, the largest and the mean absolute deviation from the F32 reference may
//! exceed those of the official graphs in the same dtype by the slack of that dtype only.
//! The slacks come from official evaluations of real checkpoints. A test checks that they
//! also admit the official graphs of these tiny models beside each other, as often as that
//! rule expects. A merged adapter is compared with graphs of the same weights: PEFT adds an
//! update in F32 by default, and every merged weight is rounded once, there as here.
//!
//! Three cases have fewer tests. The crate refuses Gemma 3 in F16. The rule does not hold
//! for Nemotron-H, where `NEMOTRON_H_ACCEPTANCE.md` does not adopt it, nor for the tiny Muse
//! Glimmer model, whose official graphs do not admit each other: in BF16 one of them
//! deviates 1.58 times as much as the others. These two are compared in F32 only.
//!
//! The rule expects four graphs. Transformers has only eager attention for gpt-oss and
//! T5, and on MPS also for DeepSeek-V2. The graphs that remain round almost alike, so
//! their spread says little about one row. These cases follow the gate of gpt-oss
//! (`tests/gpt_oss_artifacts.rs`), which holds every prompt to the largest official
//! deviation of all prompts: their envelope spans both rows.
//!
//! In the official graphs a half-precision matrix product is an F32 sum that is rounded
//! once. Flex computes BF16 products like that on every CPU. Its F16 products keep F16
//! partial sums on AArch64 CPUs with FP16 arithmetic, such as Apple's
//! (`docs/upstream/06-gemm-layout-dependent-accumulation.md`), and the models without
//! adapters already leave the F16 envelope there. No rule of this repository describes
//! such sums, so on such a CPU the F16 deviations are printed but not judged; every other
//! CPU judges them. What does not depend on the sums is checked everywhere: the BF16 runs
//! of the same cases, and in `src/projection_tests.rs` every rounding of an adapter's own
//! F16 arithmetic, exactly.
//!
//! # The other direction
//!
//! Saved adapters must have the tensors that PEFT wrote. That PEFT also accepts the
//! written options is checked by hand:
//!
//! ```text
//! TRANSFORMERS_LORA_EXPORT=FOLDER cargo test --locked --test lora_goldens export -- --ignored
//! python3 -I scripts/generate_lora_goldens.py --verify FOLDER
//! ```

#![cfg(feature = "flex")]

#[path = "support/backend_numerics.rs"]
mod backend_numerics;
#[path = "support/half_precision_calibration.rs"]
#[allow(
    dead_code,
    reason = "this suite uses the deviations and slacks, not the reference bundles"
)]
mod half_precision_calibration;
#[path = "support/tiny_goldens.rs"]
mod tiny_goldens;

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use backend_numerics::{flex_products_round_once, host};
use burn::backend::Flex;
use half_precision_calibration::{Deviation, Statistic, max_slack, mean_slack};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use tiny_goldens::{
    F32_TOLERANCE, Golden, all_logits, check_all_logits, check_cached, ints, load_options, mask,
};
use transformers::{
    AutoCausalLm, AutoLoadOptions, AutoSeq2SeqLm, CausalLmInput, Seq2SeqInput,
    adapter::{
        AdapterFactors, AdapterTargets, BaseWeights, PeftAdapter, PeftOrigin, RowScales, save_peft,
    },
    checkpoint::{DTypePolicy, LoadOptions, TensorDType},
    models::{
        gpt_neox::{GptNeoXConfig, GptNeoXForCausalLm},
        gpt2::{Gpt2Config, Gpt2ForCausalLm},
    },
};

/// Deterministic CPU backend; a model computes in the dtype of its weights.
type B = Flex<f32, i32>;

/// Tokens per row of every case.
const COLUMNS: usize = 12;

/// Capacity of the caches: more than the tokens, so that nothing depends on a full one.
const CAPACITY: usize = 16;

/// Inputs and reference results of one fixture.
struct Case {
    /// Name of the fixture.
    name: String,
    /// Folder with the adapters.
    folder: PathBuf,
    /// Folder with the base checkpoint.
    base: PathBuf,
    /// Contents of `golden.json`.
    golden: Value,
    /// F32 logits `[2, 12, vocabulary]` by condition.
    logits: BTreeMap<String, Vec<f32>>,
}

impl Case {
    /// Reads the fixture `name`.
    fn read(name: &str) -> Self {
        let folder = fixtures().join(name);
        let text = fs::read_to_string(folder.join("golden.json")).expect("golden.json");
        let golden: Value = serde_json::from_str(&text).expect("valid golden.json");
        let base = match golden["base"].as_str() {
            Some(base) => tiny_goldens::fixture(base),
            None => folder.clone(),
        };
        let logits = tensors(&folder.join("golden.safetensors"))
            .into_iter()
            .map(|(condition, (dtype, shape, bytes))| {
                assert_eq!((dtype, &shape[..2]), (Dtype::F32, &[2, COLUMNS][..]));
                let values = bytes
                    .as_chunks()
                    .0
                    .iter()
                    .map(|bytes| f32::from_le_bytes(*bytes))
                    .collect();
                (condition, values)
            })
            .collect();
        Self {
            name: name.into(),
            folder,
            base,
            golden,
            logits,
        }
    }

    /// Returns one of the integer inputs, `[2, 12]`.
    fn rows(&self, key: &str) -> Vec<Vec<i64>> {
        serde_json::from_value(self.golden[key].clone()).expect("integer rows")
    }

    /// Returns the Hugging Face `model_type` of the base.
    fn model_type(&self) -> String {
        let text = fs::read_to_string(self.base.join("config.json")).expect("config.json");
        let config: Value = serde_json::from_str(&text).expect("valid config.json");
        config["model_type"].as_str().expect("model_type").into()
    }

    /// Returns the reference of one condition in the form of the other tiny goldens.
    ///
    /// T5's decoder reads the tokens without padding, so all of its logits count.
    fn reference(&self, condition: &str) -> Golden {
        let logits = self.logits[condition].clone();
        let attention_mask = if self.model_type() == "t5" {
            vec![vec![1; COLUMNS]; 2]
        } else {
            self.rows("attention_mask")
        };
        Golden {
            model_type: self.model_type(),
            input_ids: self.rows("input_ids"),
            attention_mask,
            position_ids: self.rows("position_ids"),
            vocabulary: logits.len() / (2 * COLUMNS),
            logits,
            hidden_states: Vec::new(),
            hidden_shape: [0; 3],
            greedy_prompt: Vec::new(),
            greedy_tokens: Vec::new(),
        }
    }

    /// Reads one adapter of the fixture under its folder name.
    fn adapter(&self, which: &str) -> PeftAdapter<B> {
        PeftAdapter::load(self.folder.join(which), which, &Default::default())
            .unwrap_or_else(|error| panic!("{}, {which}: {error}", self.name))
    }

    /// Returns whether the fixture has an adapter with one module per expert.
    fn has_single_experts(&self) -> bool {
        self.logits.contains_key("per-expert")
    }

    /// Returns the deviations of the official graphs in `dtype` for one condition: the name
    /// of each graph with its statistics on both rows.
    fn official(&self, dtype: TensorDType, condition: &str) -> Vec<(String, [Statistic; 2])> {
        let graphs = self.golden["deviations"][dtype.as_str()][condition]
            .as_object()
            .unwrap_or_else(|| panic!("{}: no {dtype} graphs for {condition}", self.name));
        let number = |value: &Value| value.as_f64().expect("a deviation");
        graphs
            .iter()
            .map(|(name, rows)| {
                let statistics = [0, 1].map(|row| Statistic {
                    maximum: number(&rows[row]["max"]),
                    mean: number(&rows[row]["mean"]),
                });
                (name.clone(), statistics)
            })
            .collect()
    }

    /// Returns the envelope of the official graphs for one condition and row, or for both
    /// rows if there are fewer than four graphs.
    ///
    /// The graph named `left_out` does not count.
    fn envelope(
        &self,
        dtype: TensorDType,
        condition: &str,
        row: usize,
        left_out: Option<&str>,
    ) -> Statistic {
        let graphs = self.official(dtype, condition);
        let rows = if graphs.len() < 4 { 0..2 } else { row..row + 1 };
        graphs
            .iter()
            .filter(|(name, _)| left_out != Some(name))
            .flat_map(|(_, statistics)| &statistics[rows.clone()])
            .copied()
            .reduce(Statistic::larger)
            .expect("an official graph")
    }

    /// Checks F32 logits of one condition at every token.
    fn check(&self, condition: &str, model: &Model) {
        let context = format!("{}, {condition}", self.name);
        let gap = check_all_logits(
            &self.reference(condition),
            &model.logits(self),
            F32_TOLERANCE,
            &context,
        );
        eprintln!("{context}: largest F32 gap {:.2e}", gap.deviation);
    }

    /// Checks logits in `dtype` of one condition against the envelope of official graphs.
    ///
    /// On a CPU whose products in `dtype` no envelope describes, it only prints how far
    /// they are apart; see the module documentation.
    fn check_half(&self, condition: &str, dtype: TensorDType, model: &Model) {
        let reference = self.reference(condition);
        let logits = model.logits(self);
        let judged = flex_products_round_once(dtype);
        let width = COLUMNS * reference.vocabulary;
        for row in 0..2 {
            let start = (0..COLUMNS)
                .find(|&column| reference.valid(row, column))
                .expect("a token");
            let tokens = row * width + start * reference.vocabulary..(row + 1) * width;
            let context = format!("{}, {condition}, row {row}", self.name);
            let observed =
                Deviation::measure(&context, &logits[tokens.clone()], &reference.logits[tokens]);
            let envelope = self.envelope(dtype, condition, row, None);
            let maximum = observed.maximum / envelope.maximum;
            let mean = observed.mean / envelope.mean;
            let note = if judged {
                ""
            } else {
                ", not judged: this CPU rounds partial sums"
            };
            eprintln!(
                "{context}: {dtype} deviation {:.2e}, mean {:.2e}; {maximum:.2} and {mean:.2} of the envelope{note}",
                observed.maximum, observed.mean
            );
            assert!(
                !judged || maximum <= max_slack(dtype) && mean <= mean_slack(dtype),
                "{context}: {dtype} deviations are {maximum} and {mean} of the envelope"
            );
        }
    }
}

/// A base model of any case.
enum Model {
    /// A family that loads automatically.
    Causal(
        /// The model of the detected family.
        Box<AutoCausalLm<B>>,
    ),
    /// An encoder-decoder that loads automatically.
    Seq2Seq(
        /// The model of the detected family.
        Box<AutoSeq2SeqLm<B>>,
    ),
    /// GPT-2, which has a stateless graph only.
    Gpt2(
        /// The model.
        Box<Gpt2ForCausalLm<B>>,
    ),
    /// GPT-NeoX, likewise.
    GptNeoX(
        /// The model.
        Box<GptNeoXForCausalLm<B>>,
    ),
}

impl Model {
    /// Loads the base of a case and converts it to `dtype`.
    fn load(case: &Case, dtype: TensorDType) -> Self {
        let device = Default::default();
        let checkpoint = LoadOptions {
            dtype_policy: DTypePolicy::Cast(dtype),
            ..LoadOptions::default()
        };
        let options = AutoLoadOptions {
            checkpoint: checkpoint.clone(),
            ..load_options()
        };
        let config = || fs::read_to_string(case.base.join("config.json")).expect("config.json");
        let failed = |error: &dyn std::fmt::Display| -> ! { panic!("{}: {error}", case.name) };
        match case.model_type().as_str() {
            "gpt2" => {
                let config: Gpt2Config = serde_json::from_str(&config()).expect("GPT-2 config");
                let mut model = Gpt2ForCausalLm::init(config, &device).expect("GPT-2");
                model
                    .load_checkpoint(&case.base, &checkpoint)
                    .unwrap_or_else(|error| failed(&error));
                Self::Gpt2(Box::new(model))
            }
            "gpt_neox" => {
                let config: GptNeoXConfig =
                    serde_json::from_str(&config()).expect("GPT-NeoX config");
                let mut model = GptNeoXForCausalLm::init(config, &device).expect("GPT-NeoX");
                model
                    .load_checkpoint(&case.base, &checkpoint)
                    .unwrap_or_else(|error| failed(&error));
                Self::GptNeoX(Box::new(model))
            }
            "t5" => {
                let loaded = AutoSeq2SeqLm::load_local(&case.base, &options, &device)
                    .unwrap_or_else(|error| failed(&error));
                Self::Seq2Seq(Box::new(loaded.into_model()))
            }
            _ => {
                let loaded = AutoCausalLm::load_local(&case.base, &options, &device)
                    .unwrap_or_else(|error| failed(&error));
                Self::Causal(Box::new(loaded.into_model()))
            }
        }
    }

    /// Returns the model as adapters change it.
    fn targets(&mut self) -> &mut dyn AdapterTargets<B> {
        match self {
            Self::Causal(model) => &mut **model,
            Self::Seq2Seq(model) => &mut **model,
            Self::Gpt2(model) => &mut **model,
            Self::GptNeoX(model) => &mut **model,
        }
    }

    /// Returns the F32 values of all logits, `[2, 12, vocabulary]`.
    fn logits(&self, case: &Case) -> Vec<f32> {
        let device = Default::default();
        let tokens = case.rows("input_ids");
        let input = |positions: bool| CausalLmInput {
            token_ids: ints(&tokens, &device),
            token_mask: Some(mask(&case.rows("attention_mask"), &device)),
            position_ids: positions.then(|| ints(&case.rows("position_ids"), &device)),
        };
        let options = all_logits();
        let output = match self {
            Self::Causal(model) => model.forward(input(true), &options),
            Self::Gpt2(model) => model.forward(input(true), &options),
            Self::GptNeoX(model) => model.forward(input(true), &options),
            Self::Seq2Seq(model) => {
                let reversed: Vec<Vec<i64>> = tokens
                    .iter()
                    .map(|row| row.iter().rev().copied().collect())
                    .collect();
                let decoder = CausalLmInput {
                    token_ids: ints(&reversed, &device),
                    token_mask: None,
                    position_ids: None,
                };
                let input = Seq2SeqInput {
                    encoder: input(false),
                    decoder,
                };
                model.forward(input, &options).map(|output| output.decoder)
            }
        };
        host(
            output
                .unwrap_or_else(|error| panic!("{}: {error}", case.name))
                .logits,
        )
    }
}

/// Returns the folder of all fixtures.
fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/lora_goldens")
}

/// Reads a SafeTensors file: dtype, shape and bytes by name.
fn tensors(path: &Path) -> BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    SafeTensors::deserialize(&bytes)
        .expect("a SafeTensors file")
        .iter()
        .map(|(name, view)| {
            let shape = view.shape().to_vec();
            (name.to_owned(), (view.dtype(), shape, view.data().to_vec()))
        })
        .collect()
}

/// Runs all F32 checks of a case.
fn check_f32(name: &str) {
    let case = Case::read(name);
    let mut model = Model::load(&case, TensorDType::F32);
    case.check("base", &model);
    let base = model.logits(&case);
    let (first, second) = (case.adapter("first"), case.adapter("second"));

    let report = first.attach_to(model.targets()).unwrap();
    assert!(report.coverage.is_complete(), "{name}: {report}");
    assert!(report.attached.converted.is_empty(), "{name}: {report}");
    case.check("attached", &model);
    if let Model::Causal(model) = &model {
        let reference = case.reference("attached");
        let device = Default::default();
        check_cached(model, &reference, CAPACITY, F32_TOLERANCE, &device, name);
    }

    model.targets().set_scale("first", 0.0).unwrap();
    assert_eq!(model.logits(&case), base, "{name}: strength zero");
    model.targets().set_scale("first", 1.0).unwrap();

    let report = second.attach_to(model.targets()).unwrap();
    assert!(report.coverage.is_complete(), "{name}: {report}");
    case.check("both", &model);

    // Row 0 uses the first adapter only, row 1 both.
    let mut rows = RowScales::one_each(&[Some("first"), Some("first")]);
    rows.set(1, "second", 1.0).unwrap();
    model.targets().set_row_scales(&rows).unwrap();
    let mut mixed = case.reference("attached");
    let row = mixed.logits.len() / 2;
    mixed.logits.truncate(row);
    mixed
        .logits
        .extend_from_slice(&case.reference("both").logits[row..]);
    let logits = model.logits(&case);
    check_all_logits(&mixed, &logits, F32_TOLERANCE, &format!("{name}, by row"));
    model.targets().clear_row_scales().unwrap();
    model.targets().detach("second").unwrap();

    let merged = model.targets().merge("first", BaseWeights::Keep).unwrap();
    case.check("merged", &model);
    model.targets().unmerge(&merged).unwrap();
    model.targets().detach("first").unwrap();
    assert_eq!(model.logits(&case), base, "{name}: undone merge");

    if case.has_single_experts() {
        let report = case
            .adapter("per-expert")
            .attach_to(model.targets())
            .unwrap();
        assert!(report.coverage.is_complete(), "{name}: {report}");
        case.check("per-expert", &model);
    }
}

/// Runs all checks of a case in the half-precision `dtype`.
fn check_half(name: &str, dtype: TensorDType) {
    let case = Case::read(name);
    let mut model = Model::load(&case, dtype);
    case.check_half("base", dtype, &model);
    let report = case.adapter("first").attach_to(model.targets()).unwrap();
    // The files are F32, so every factor is converted, and the report says so.
    let attached = &report.attached;
    assert_eq!(attached.converted.len(), attached.modules, "{name}");
    case.check_half("attached", dtype, &model);
    case.adapter("second").attach_to(model.targets()).unwrap();
    case.check_half("both", dtype, &model);
    model.targets().detach("second").unwrap();
    model
        .targets()
        .merge("first", BaseWeights::Discard)
        .unwrap();
    case.check_half("merged", dtype, &model);

    if case.has_single_experts() {
        let mut model = Model::load(&case, dtype);
        let experts = case.adapter("per-expert");
        experts.attach_to(model.targets()).unwrap();
        case.check_half("per-expert", dtype, &model);
    }
}

/// Declares one test per case and dtype, and the list of all cases.
///
/// Every case runs in F32. Those that name BF16, or BF16 and F16, also run in them.
macro_rules! cases {
    ($($test:ident: $name:literal $(, $bf16:ident $(, $f16:ident)?)?;)+) => {
        /// Names of the tested fixtures.
        const CASES: &[&str] = &[$($name),+];

        /// F32 logits against PEFT's.
        mod single {
            $(
                /// The adapters of one fixture give PEFT's logits.
                #[test]
                fn $test() {
                    super::check_f32($name);
                }
            )+
        }

        /// BF16 logits against the envelope of the official evaluations.
        mod brain {
            $($(
                /// The adapters of one fixture round as PEFT's do in BF16.
                #[test]
                fn $test() {
                    super::check_half($name, super::TensorDType::$bf16);
                }
            )?)+
        }

        /// F16 logits against the envelope of the official evaluations.
        mod half {
            $($($(
                /// The adapters of one fixture round as PEFT's do in F16.
                #[test]
                fn $test() {
                    super::check_half($name, super::TensorDType::$f16);
                }
            )?)?)+
        }
    };
}

cases! {
    deepseek_v2: "deepseek-v2", BF16, F16;
    gemma2: "gemma2", BF16, F16;
    gemma3: "gemma3-text", BF16;
    gpt_neox: "gpt-neox", BF16, F16;
    gpt_oss: "gpt-oss", BF16, F16;
    gpt2: "gpt2", BF16, F16;
    llama3: "llama3", BF16, F16;
    muse_glimmer: "muse-glimmer";
    nemotron_h: "nemotron-h";
    qwen3: "qwen3", BF16, F16;
    qwen3_5: "qwen3-5", BF16, F16;
    qwen3_moe: "qwen3-moe", BF16, F16;
    t5: "t5", BF16, F16;
}

/// Every fixture is tested, in half precision if it has official graphs in that dtype.
#[test]
fn every_fixture_is_a_case() {
    let mut folders: Vec<String> = fs::read_dir(fixtures())
        .expect("fixtures")
        .map(|entry| entry.expect("entry").file_name().into_string().unwrap())
        .collect();
    folders.sort();
    assert_eq!(folders, CASES);
    for name in CASES {
        let golden = Case::read(name).golden;
        let dtypes = golden["deviations"].as_object().expect("graphs");
        let dtypes: Vec<&str> = dtypes.keys().map(String::as_str).collect();
        let expected: &[&str] = match *name {
            "gemma3-text" => &["BF16", "F32"],
            "muse-glimmer" | "nemotron-h" => &["F32"],
            _ => &["BF16", "F16", "F32"],
        };
        assert_eq!(dtypes, expected, "{name}");
    }
}

/// The slacks admit the official graphs of these models beside each other.
///
/// Each slack is the largest of about a hundred such ratios on real checkpoints, so about one
/// in a hundred new ratios may exceed it (see "Slack" in
/// `tests/support/half_precision_calibration.rs`). If more do after new goldens were made, the
/// slacks have to be derived again from official graphs, never from results of this crate.
#[test]
fn official_graphs_admit_each_other_leave_one_out() {
    for dtype in [TensorDType::BF16, TensorDType::F16] {
        let mut compared = 0;
        let mut beyond = Vec::new();
        for name in CASES {
            let case = Case::read(name);
            if case.golden["deviations"].get(dtype.as_str()).is_none() {
                continue;
            }
            for condition in case.logits.keys() {
                let graphs = case.official(dtype, condition);
                assert!(graphs.len() >= 2, "{name}: {} graphs", graphs.len());
                for (graph, statistics) in &graphs {
                    for (row, statistic) in statistics.iter().enumerate() {
                        let others = case.envelope(dtype, condition, row, Some(graph));
                        let maximum = statistic.maximum / others.maximum;
                        let mean = statistic.mean / others.mean;
                        compared += 1;
                        if maximum > max_slack(dtype) || mean > mean_slack(dtype) {
                            beyond.push(format!(
                                "{name}, {condition}, row {row}, {graph}: {maximum:.3} and {mean:.3}"
                            ));
                        }
                    }
                }
            }
        }
        eprintln!(
            "{dtype}: {} of {compared} ratios beyond the slacks: {beyond:?}",
            beyond.len()
        );
        assert!(
            100 * beyond.len() <= compared,
            "{dtype}: {beyond:?} of {compared}"
        );
    }
}

/// An adapter that PEFT wrote is saved with the same tensors, byte for byte.
#[test]
fn saved_adapters_have_the_tensors_of_peft() {
    for name in CASES {
        let case = Case::read(name);
        let experts = case.has_single_experts().then_some("per-expert");
        for which in ["first", "second"].into_iter().chain(experts) {
            let folder = tempfile::tempdir().expect("temporary folder");
            let adapter = case.adapter(which);
            save_peft(adapter.set(), folder.path(), &PeftOrigin::default()).unwrap();
            let file = "adapter_model.safetensors";
            assert_eq!(
                tensors(&folder.path().join(file)),
                tensors(&case.folder.join(which).join(file)),
                "{name}, {which}"
            );
        }
    }
}

/// Writes adapters that `scripts/generate_lora_goldens.py --verify` lets PEFT load.
///
/// They come back from a model, so fused modules were split and joined again.
#[test]
#[ignore = "writes adapters to the folder TRANSFORMERS_LORA_EXPORT for a check with PEFT"]
fn export_adapters() {
    let export = std::env::var_os("TRANSFORMERS_LORA_EXPORT").expect("TRANSFORMERS_LORA_EXPORT");
    for name in CASES {
        let case = Case::read(name);
        let mut model = Model::load(&case, TensorDType::F32);
        for which in ["first", "second"] {
            let adapter = case.adapter(which);
            adapter.attach_to(model.targets()).unwrap();
            // A stacked parameter tells the names of Transformers 5 from the checkpoint's.
            let stacked =
                |factors: &AdapterFactors<B>| matches!(factors, AdapterFactors::Stacked { .. });
            let mut modules = adapter.set().modules();
            let (module, _) = modules
                .find(|(_, update)| stacked(&update.factors))
                .or_else(|| adapter.set().modules().next())
                .expect("a module");
            let layout = model.targets().adapter_layout().unwrap();
            let layout = layout.naming(module).unwrap();
            let set = model.targets().adapter_set_named(which, &layout).unwrap();
            let folder = Path::new(&export).join(name).join(which);
            save_peft(&set, folder, &PeftOrigin::default()).unwrap();
        }
    }
}
