//! Tests of loading GGUF models through the automatic loader.

use burn::{
    backend::Flex,
    module::{Module, ModuleVisitor, Param},
    tensor::{DType, Int, Tensor, f16},
};

use super::*;
use crate::{
    AutoCausalLm, AutoSeq2SeqLm, CausalLmInput, ForwardOptions, LoadedModel, SamplingStrategy,
    checkpoint::{
        ArtifactLimits, CheckpointError, DTypePolicy, LoadReport, TensorDType,
        gguf::{
            GgufError, GgufTensorType,
            test_support::{GgufBuilder, tiny_decoder, with_tokens},
        },
    },
    models::{
        auto::{
            AutoCausalConfig, detect_model_type,
            family::{CausalFamily, PlannedCheckpoint},
        },
        config::ModelConfig,
        deepseek_v2::DeepseekV2ForCausalLm,
        gemma::GemmaForCausalLm,
        gpt_oss::GptOssForCausalLm,
        llama::LlamaForCausalLm,
        muse_glimmer::MuseGlimmerForCausalLm,
        nemotron_h::NemotronHForCausalLm,
        qwen3_5::Qwen3_5ForCausalLm,
        qwen3_moe::Qwen3MoeForCausalLm,
    },
};

/// Deterministic CPU backend.
type Cpu = Flex<f32, i32>;

/// A loaded tiny model.
type Loaded = LoadedModel<AutoCausalLm<Cpu>>;

/// The tiny Llama model with its tokens.
fn tiny() -> GgufBuilder {
    with_tokens(tiny_decoder("llama"))
}

/// A folder that contains the given files.
fn folder(files: &[(&str, &GgufBuilder)]) -> tempfile::TempDir {
    let folder = tempfile::tempdir().unwrap();
    for (name, builder) in files {
        fs::write(folder.path().join(name), builder.build()).unwrap();
    }
    folder
}

/// Loads a model with the given options.
fn load(path: &Path, options: &AutoLoadOptions) -> Result<Loaded> {
    AutoCausalLm::load_local(path, options, &Default::default())
}

/// Returns why a model cannot be loaded.
fn refusal(path: &Path, options: &AutoLoadOptions) -> String {
    match load(path, options) {
        Ok(_) => panic!("{} must be refused", path.display()),
        Err(error) => error.to_string(),
    }
}

/// Returns the report of a model whose tensors do not fit its configuration.
fn unexplained(path: &Path, options: &AutoLoadOptions) -> LoadReport {
    match load(path, options) {
        Err(Error::CheckpointPlan(CheckpointError::StrictValidation { report, .. })) => *report,
        Err(error) => panic!("{}: {error}", path.display()),
        Ok(_) => panic!("{} must be refused", path.display()),
    }
}

/// Computes the logits of a short input.
fn logits(model: &Loaded) -> Vec<f32> {
    let input = CausalLmInput {
        token_ids: Tensor::<Cpu, 2, Int>::from_data([[1, 7, 6, 8]], &Default::default()),
        token_mask: None,
        position_ids: None,
    };
    let output = model
        .model()
        .forward(input, &ForwardOptions::default())
        .unwrap();
    output.logits.into_data().to_vec().unwrap()
}

/// A file, its folder, and an explicit selection name the same model.
#[test]
fn a_model_is_found_by_file_folder_and_selection() {
    let folder = folder(&[("tiny.gguf", &tiny())]);
    // These would describe another model, and are ignored.
    fs::write(folder.path().join("config.json"), r#"{"model_type": "t5"}"#).unwrap();
    fs::write(
        folder.path().join("generation_config.json"),
        r#"{"max_new_tokens": 3}"#,
    )
    .unwrap();
    let mut selected = AutoLoadOptions::default();
    selected.checkpoint.artifact = ArtifactSelection::Gguf("tiny.gguf".into());
    let file = folder.path().join("tiny.gguf");
    let models = [
        load(&file, &AutoLoadOptions::default()).unwrap(),
        load(folder.path(), &AutoLoadOptions::default()).unwrap(),
        load(folder.path(), &selected).unwrap(),
    ];
    let expected = logits(&models[0]);
    assert_eq!(expected.len(), 16);
    assert!(expected.iter().all(|logit| logit.is_finite()));
    for model in &models {
        assert_eq!(logits(model), expected);
        assert_eq!(model.load_report(), models[0].load_report());
        assert!(model.load_report().is_strictly_valid());
        let gguf = model.load_report().gguf.as_ref().unwrap();
        assert_eq!(gguf.architecture, "llama");
        assert_eq!(gguf.files, ["tiny.gguf"]);
        assert_eq!(gguf.storage[0].tensor_type, "f32");
        assert_eq!(model.source().file(), Some("tiny.gguf"));
        assert_eq!(model.source().model_type(), "llama");
        let defaults = model.generation_defaults();
        assert_eq!(defaults.eos_token_ids, [2]);
        assert_eq!(defaults.pad_token_id, Some(0));
        assert_ne!(defaults.max_new_tokens, 3);
        assert_eq!(model.tokenizer().is_some(), cfg!(feature = "tokenizers"));
    }
}

/// Any part loads a split model, and a cast applies to it.
#[test]
fn a_split_model_loads_from_any_part() {
    let whole = tiny();
    let part = |index: u16, tensors: std::ops::Range<usize>| {
        let mut builder = GgufBuilder::new();
        if index == 0 {
            builder.entries = whole.entries.clone();
        }
        builder.tensors = whole.tensors[tensors].to_vec();
        builder
            .raw("split.no", 2, &index.to_le_bytes())
            .raw("split.count", 2, &2_u16.to_le_bytes())
            .raw("split.tensors.count", 5, &20_i32.to_le_bytes())
    };
    let names = ["t-00001-of-00002.gguf", "t-00002-of-00002.gguf"];
    let folder = folder(&[(names[0], &part(0, 0..11)), (names[1], &part(1, 11..20))]);
    let single = self::folder(&[("t.gguf", &whole)]);
    let expected = logits(&load(single.path(), &AutoLoadOptions::default()).unwrap());
    for name in names {
        let model = load(&folder.path().join(name), &AutoLoadOptions::default()).unwrap();
        assert_eq!(logits(&model), expected);
        assert_eq!(model.load_report().gguf.as_ref().unwrap().files, names);
        assert_eq!(model.source().file(), Some(name));
    }

    let mut half = AutoLoadOptions::default();
    half.checkpoint.dtype_policy = DTypePolicy::Cast(TensorDType::F16);
    let model = load(folder.path(), &half).unwrap();
    assert_eq!(model.load_report().dtype_converted.len(), 20);
}

/// Collects the dtype of every floating-point parameter.
#[derive(Default)]
struct DTypes(
    /// One dtype per parameter, in the order in which they are visited.
    Vec<DType>,
);

impl ModuleVisitor<Cpu> for DTypes {
    /// Records the dtype of one parameter.
    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<Cpu, D>>) {
        self.0.push(parameter.val().dtype());
    }
}

/// Stores the matrices of a model in F16 and leaves the norms in F32, as the
/// converter does.
fn with_half_matrices(mut builder: GgufBuilder) -> GgufBuilder {
    for tensor in &mut builder.tensors {
        if tensor.shape.len() == 2 {
            let (values, []) = tensor.payload.as_chunks() else {
                panic!("{} is not F32", tensor.name);
            };
            let halves = values
                .iter()
                .map(|bytes| f16::from_f32(f32::from_le_bytes(*bytes)));
            tensor.payload = halves.flat_map(f16::to_le_bytes).collect();
            tensor.type_id = GgufTensorType::F16.id();
        }
    }
    builder
}

/// All parameters get the dtype in which most weights are stored, although the
/// file stores the norms in another one, unless the caller wants a dtype.
#[test]
fn stored_types_become_one_parameter_dtype() {
    let mixed = folder(&[("tiny.gguf", &with_half_matrices(tiny()))]);
    let plain = folder(&[("tiny.gguf", &tiny())]);
    let cast = |dtype_policy| {
        let mut options = AutoLoadOptions::default();
        options.checkpoint.dtype_policy = dtype_policy;
        options
    };
    let full = cast(DTypePolicy::Cast(TensorDType::F32));
    for (folder, options, stored, expected) in [
        (
            &mixed,
            cast(DTypePolicy::Auto),
            TensorDType::F16,
            DType::F16,
        ),
        (
            &plain,
            cast(DTypePolicy::Auto),
            TensorDType::F32,
            DType::F32,
        ),
        (&mixed, full, TensorDType::F16, DType::F32),
    ] {
        let model = load(folder.path(), &options).unwrap();
        let record = model.load_report().gguf.as_ref().unwrap();
        assert_eq!(record.weight_dtype, stored);
        let mut found = DTypes::default();
        model.model().visit(&mut found);
        assert_eq!(found.0, [expected; 20]);
    }
}

/// SafeTensors files take precedence, and several GGUF models need a choice.
#[test]
fn folders_with_several_models_are_not_guessed() {
    let options = AutoLoadOptions::default();
    let mixed = folder(&[("tiny.gguf", &tiny())]);
    fs::write(mixed.path().join("model.safetensors"), b"").unwrap();
    assert!(
        GgufSelection::find(mixed.path(), &options)
            .unwrap()
            .is_none()
    );

    let several = folder(&[("a.gguf", &tiny()), ("b.gguf", &tiny())]);
    let reason = refusal(several.path(), &options);
    assert!(
        reason.contains("ambiguous") && reason.contains("b.gguf"),
        "{reason}"
    );
    assert!(load(&several.path().join("b.gguf"), &options).is_ok());

    let empty = tempfile::tempdir().unwrap();
    assert!(
        GgufSelection::find(empty.path(), &options)
            .unwrap()
            .is_none()
    );
    let absent = refusal(&empty.path().join("absent.gguf"), &options);
    assert!(absent.contains("absent.gguf"), "{absent}");
}

/// Models of other kinds and with additional tensors are refused.
#[test]
fn unsuitable_files_are_refused() {
    let options = AutoLoadOptions::default();
    let new = "blk.0.new.weight";
    let extra = folder(&[("extra.gguf", &tiny().tensor_f32(new, &[2], &[1.0, 2.0]))]);
    let report = unexplained(extra.path(), &options);
    assert_eq!(report.unexpected, [new]);
    assert!(report.missing.is_empty());

    let missing = folder(&[("missing.gguf", &tiny().without("blk.1.ffn_up.weight"))]);
    let reason = refusal(missing.path(), &options);
    let original = "`model.layers.1.mlp.up_proj.weight` does not exist";
    assert!(reason.contains(original), "{reason}");

    let file = missing.path().join("missing.gguf");
    let error = AutoSeq2SeqLm::<Cpu>::load_local(&file, &options, &Default::default())
        .map(|_| ())
        .unwrap_err();
    assert!(
        error.to_string().contains("cannot be imported from GGUF"),
        "{error}"
    );
}

/// Reads the defaults for sampling through a complete load.
fn defaults(builder: &GgufBuilder) -> (crate::GenerationConfig, BTreeMap<String, Value>) {
    let folder = folder(&[("tiny.gguf", builder)]);
    let model = load(folder.path(), &AutoLoadOptions::default()).unwrap();
    (
        model.generation_defaults().clone(),
        model.unsupported_generation_settings().clone(),
    )
}

/// A file with a temperature or a warper means sampling.
#[test]
fn sampling_settings_become_defaults() {
    let key = |name: &str| format!("{SAMPLING}{name}");
    let (greedy, unsupported) = defaults(&tiny());
    assert_eq!(greedy.strategy, SamplingStrategy::Greedy);
    assert!(unsupported.is_empty());

    let warped = tiny()
        .f32(&key("temp"), 0.6)
        .u32(&key("top_k"), 5)
        .f32(&key("top_p"), 0.95)
        .f32(&key("min_p"), 0.05)
        .f32(&key("penalty_repeat"), 1.05)
        .f32(&key("xtc_probability"), 0.0)
        .u32(&key("mirostat"), 0);
    let (sampled, unsupported) = defaults(&warped);
    assert_eq!(sampled.strategy, SamplingStrategy::Sample);
    assert_eq!(sampled.temperature, 0.6);
    assert_eq!(sampled.top_k, Some(5));
    assert_eq!(sampled.top_p, Some(0.95));
    assert_eq!(sampled.min_p, Some(0.05));
    assert_eq!(sampled.repetition_penalty, 1.05);
    assert!(unsupported.is_empty(), "{unsupported:?}");

    let cold = tiny().f32(&key("temp"), 0.0).u32(&key("top_k"), 5);
    assert_eq!(defaults(&cold).0.strategy, SamplingStrategy::Greedy);
    let penalized = defaults(&tiny().f32(&key("penalty_repeat"), 1.5)).0;
    assert_eq!(penalized.strategy, SamplingStrategy::Greedy);
    assert_eq!(penalized.repetition_penalty, 1.5);

    let off = tiny()
        .raw(&key("top_k"), 5, &(-1_i32).to_le_bytes())
        .f32(&key("min_p"), -0.5);
    let (off, unsupported) = defaults(&off);
    assert_eq!(off.strategy, SamplingStrategy::Sample);
    assert_eq!((off.top_k, off.min_p), (None, Some(0.0)));
    assert!(unsupported.is_empty(), "{unsupported:?}");
}

/// An applied setting without a usable number stops the load.
#[test]
fn sampling_settings_must_be_finite_numbers() {
    let options = AutoLoadOptions::default();
    let temperature = "general.sampling.temp";
    let penalty = "general.sampling.penalty_repeat";
    let limit = "general.sampling.top_k";
    for (key, builder) in [
        (temperature, tiny().f32(temperature, f32::NAN)),
        (penalty, tiny().f32(penalty, f32::INFINITY)),
        (limit, tiny().string(limit, "many")),
    ] {
        let folder = folder(&[("tiny.gguf", &builder)]);
        let reason = refusal(folder.path(), &options);
        assert!(reason.contains(&format!("`{key}`")), "{reason}");
        assert!(reason.contains("needs a finite number"), "{reason}");

        let explicit = AutoLoadOptions {
            generation: Some(crate::GenerationConfig::default()),
            ..options.clone()
        };
        assert!(load(folder.path(), &explicit).is_ok());
    }
}

/// Settings without a counterpart are reported with their values.
#[test]
fn other_settings_are_reported() {
    let builder = tiny()
        .u32("general.sampling.mirostat", 2)
        .string("general.sampling.sequence", "top_k;temperature")
        .f32("general.sampling.xtc_threshold", 0.1)
        .i32s(SUPPRESSED, &[3, 4]);
    let (_, unsupported) = defaults(&builder);
    assert_eq!(
        Value::Object(unsupported.into_iter().collect()),
        json!({
            "general.sampling.mirostat": 2,
            "general.sampling.sequence": "top_k;temperature",
            "general.sampling.xtc_threshold": 0.1,
            "suppress_tokens": [3, 4],
        })
    );
    assert!(defaults(&tiny().i32s(SUPPRESSED, &[])).1.is_empty());
}

/// Metadata of every type has a JSON form.
#[test]
fn metadata_values_become_json() {
    let (_folder, model) = GgufBuilder::new()
        .bool("a", true)
        .raw("b", 10, &u64::MAX.to_le_bytes())
        .raw("c", 5, &(-3_i32).to_le_bytes())
        .f32("d", 0.1)
        .raw("e", 12, &0.1_f64.to_le_bytes())
        .string("f", "text")
        .f32s("g", &[0.5, 0.2])
        .raw("h", 8, &[1, 0, 0, 0, 0, 0, 0, 0, 0xff])
        .f32("i", f32::NAN)
        .raw("j", 12, &f64::NEG_INFINITY.to_le_bytes())
        .open();
    let found: Vec<_> = model
        .metadata()
        .iter()
        .map(|(_, value)| json_value(value))
        .collect();
    let expected = [
        json!(true),
        json!(u64::MAX),
        json!(-3),
        json!(0.1),
        json!(0.1),
        json!("text"),
        json!([0.5, 0.2]),
    ];
    assert_eq!(found[..7], expected);
    assert!(found[7].is_string());
    assert_eq!(found[8..], ["F32(NaN)", "F64(-inf)"]);
}

/// A tokenizer that cannot be rebuilt stops a load that wants one.
#[cfg(feature = "tokenizers")]
#[test]
fn unusable_tokenizers_stop_the_load() {
    let builder = tiny()
        .without("tokenizer.ggml.pre")
        .string("tokenizer.ggml.pre", "unheard-of");
    let folder = folder(&[("tiny.gguf", &builder)]);
    let mut options = AutoLoadOptions::default();
    let reason = refusal(folder.path(), &options);
    assert!(reason.contains("`unheard-of`"), "{reason}");
    assert!(reason.contains("tokenizer.json"), "{reason}");
    options.load_tokenizer = false;
    assert!(load(folder.path(), &options).unwrap().tokenizer().is_none());

    let without = self::folder(&[("tiny.gguf", &tiny_decoder("llama"))]);
    let model = load(without.path(), &AutoLoadOptions::default()).unwrap();
    assert!(model.tokenizer().is_none());
}

/// Links of a cache snapshot lead to the file, and name its origin.
#[cfg(unix)]
#[test]
fn a_file_loads_from_the_hugging_face_cache() {
    let hub = tempfile::tempdir().unwrap();
    let repository = hub.path().join("models--org--tiny");
    let commit = "0123456789abcdef0123456789abcdef01234567";
    let snapshot = repository.join("snapshots").join(commit);
    fs::create_dir_all(&snapshot).unwrap();
    fs::create_dir_all(repository.join("blobs")).unwrap();
    fs::write(repository.join("blobs/0a"), tiny().build()).unwrap();
    let link = snapshot.join("tiny.gguf");
    std::os::unix::fs::symlink("../../blobs/0a", &link).unwrap();
    for path in [&link, &snapshot] {
        let model = load(path, &AutoLoadOptions::default()).unwrap();
        assert_eq!(model.source().repository(), Some("org/tiny"));
        assert_eq!(model.source().revision(), Some(commit));
        assert_eq!(model.source().file(), Some("tiny.gguf"));
    }

    let elsewhere = tempfile::tempdir().unwrap();
    let escape = elsewhere.path().join("tiny.gguf");
    std::os::unix::fs::symlink(repository.join("blobs/0a"), &escape).unwrap();
    assert!(load(&escape, &AutoLoadOptions::default()).is_err());
}

/// Limits of the caller apply to the header.
#[test]
fn limits_apply_to_the_header() {
    let folder = folder(&[("tiny.gguf", &tiny())]);
    let mut options = AutoLoadOptions::default();
    options.checkpoint.limits = ArtifactLimits {
        max_tensors: 19,
        ..ArtifactLimits::default()
    };
    let error = load(folder.path(), &options).map(|_| ()).unwrap_err();
    assert!(
        matches!(&error, Error::CheckpointPlan(CheckpointError::Gguf { .. })),
        "{error}"
    );
}

/// Plans the load of a model without reading its weights.
fn plan<F: CausalFamily<Cpu>>(model: &GgufSelection) -> Result<PlannedCheckpoint> {
    let config = F::Config::from_json_str(&model.config)?;
    F::plan_checkpoint(&config, &model.root, &model.options)
}

/// Imports everything except the weights, up to the strict load plan.
fn import(path: &Path) -> Result<PlannedCheckpoint> {
    let options = AutoLoadOptions::default();
    let selection = GgufSelection::find(path, &options)?.expect("a GGUF file");
    let model = selected_model(&selection.root, &selection.options)?.expect("the same file");
    generation_defaults(&model)?;
    load_tokenizer(&model, true)?;
    let model_type = detect_model_type(&selection.config)?;
    match AutoCausalConfig::from_model_type(&model_type).expect("a registered family") {
        AutoCausalConfig::DeepseekV2 => plan::<DeepseekV2ForCausalLm<Cpu>>(&selection),
        AutoCausalConfig::Gemma => plan::<GemmaForCausalLm<Cpu>>(&selection),
        AutoCausalConfig::GptOss => plan::<GptOssForCausalLm<Cpu>>(&selection),
        AutoCausalConfig::Llama => plan::<LlamaForCausalLm<Cpu>>(&selection),
        AutoCausalConfig::MuseGlimmer => plan::<MuseGlimmerForCausalLm<Cpu>>(&selection),
        AutoCausalConfig::NemotronH => plan::<NemotronHForCausalLm<Cpu>>(&selection),
        AutoCausalConfig::Qwen3Moe => plan::<Qwen3MoeForCausalLm<Cpu>>(&selection),
        AutoCausalConfig::Qwen3_5 => plan::<Qwen3_5ForCausalLm<Cpu>>(&selection),
    }
}

/// Lists the GGUF files in a folder and its subfolders.
fn gguf_files(folder: PathBuf) -> Vec<PathBuf> {
    let mut folders = vec![folder];
    let mut files = Vec::new();
    while let Some(folder) = folders.pop() {
        for entry in fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else if is_gguf_file(&path) {
                files.push(path);
            }
        }
    }
    files.sort();
    files
}

/// Real files are imported completely, up to their weights.
///
/// A file may be cut off behind its header if `truncate` restores its length,
/// so that a few megabytes of a published file suffice. Files of architectures
/// that cannot be imported only have to say so.
#[test]
#[ignore = "requires TRANSFORMERS_GGUF_FOLDER"]
fn real_files_are_accounted_for() {
    let folder = std::env::var_os("TRANSFORMERS_GGUF_FOLDER").expect("TRANSFORMERS_GGUF_FOLDER");
    let files = gguf_files(folder.into());
    let mut failures = 0;
    for path in &files {
        println!("{}", path.display());
        match import(path) {
            Ok(PlannedCheckpoint { manifest, plan }) => {
                let parameters = plan.parameter_count();
                let record = plan.report.gguf.expect("GGUF record");
                let stored: u64 = record.storage.iter().map(|kind| kind.tensors).sum();
                println!(
                    "  {}: {stored} tensors hold {} original ones with {parameters} parameters",
                    record.architecture,
                    manifest.tensors.len()
                );
                println!("  assumed {}", json!(record.assumed));
                println!("  unused {:?}", record.unused_metadata);
            }
            Err(error) => {
                println!("  {error}");
                let foreign = matches!(
                    &error,
                    Error::CheckpointPlan(CheckpointError::Gguf { source, .. })
                        if matches!(**source, GgufError::UnsupportedArchitecture { .. })
                );
                failures += usize::from(!foreign);
            }
        }
    }
    assert!(!files.is_empty(), "no GGUF files");
    assert_eq!(failures, 0, "files with errors");
}
