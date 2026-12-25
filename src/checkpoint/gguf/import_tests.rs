//! Tests of the translation from a GGUF file to an original checkpoint.

use proptest::prelude::*;
use serde_json::json;

use super::*;
use crate::checkpoint::{
    ArtifactSelection, LoadOptions,
    gguf::{
        architecture::Rule,
        test_support::{GgufBuilder, counting, tiny_decoder, with_tokens},
    },
};

/// Translates a file with the default limits.
fn import(builder: &GgufBuilder) -> std::result::Result<GgufImport, String> {
    let (_folder, model) = builder.open();
    GgufImport::new(&model, &ArtifactLimits::default()).map_err(|error| error.to_string())
}

/// Returns why a file cannot be translated.
fn refusal(builder: &GgufBuilder) -> String {
    import(builder).expect_err("the import must fail")
}

/// Parses the configuration of an import.
fn config(import: &GgufImport) -> Value {
    serde_json::from_str(import.config_json()).unwrap()
}

/// The tiny model without the named tensor, which the caller stores otherwise.
fn without(tensor: &str) -> GgufBuilder {
    tiny_decoder("llama").without(tensor)
}

/// Stores multiples of 1/1024 in F16.
fn half(builder: GgufBuilder, name: &str, shape: &[u64]) -> GgufBuilder {
    let values = counting(5, shape.iter().product::<u64>() as usize);
    let payload = values
        .iter()
        .flat_map(|&value| burn::tensor::f16::from_f32(value).to_le_bytes());
    builder.tensor(name, shape, GgufTensorType::F16, payload.collect())
}

/// The translation lists original names, the configuration, and the storage.
#[test]
fn a_model_is_described_like_its_original() {
    let import = import(&with_tokens(tiny_decoder("llama"))).unwrap();
    let names: Vec<_> = import.recipes.keys().map(String::as_str).collect();
    assert_eq!(names.len(), 20);
    assert_eq!(names[0], "model.embed_tokens.weight");
    assert!(names.contains(&"model.layers.1.self_attn.q_proj.weight"));
    assert!(!names.iter().any(|name| name.starts_with("blk.")));
    assert_eq!(
        import.stored_tensors("model.layers.1.self_attn.q_proj.weight"),
        [("blk.1.attn_q.weight", GgufTensorType::F32)]
    );
    assert!(import.stored_tensors("blk.1.attn_q.weight").is_empty());

    let config = config(&import);
    assert_eq!(config["model_type"], "llama");
    assert_eq!(config["bos_token_id"], 1);
    assert_eq!(config["eos_token_id"], 2);
    assert_eq!(config["pad_token_id"], 0);
    let record = import.record();
    assert_eq!(record.files, ["model.gguf"]);
    assert_eq!((record.version, &record.architecture[..]), (3, "llama"));
    assert_eq!(record.weight_dtype, TensorDType::F32);
    assert_eq!(
        record.storage,
        [GgufStorageRecord {
            tensor_type: "f32".into(),
            tensors: 20,
            bytes: 4 * (16 * 8 + 8 + 2 * (8 + 64 + 32 + 32 + 64 + 8 + 3 * 96)),
        }]
    );
    let debug = format!("{import:?}");
    assert!(
        debug.contains("tensors: 20") && !debug.contains("q_proj"),
        "{debug}"
    );
}

/// Tokens that the file does not name are stated as absent.
#[test]
fn absent_token_numbers_become_null() {
    let without_tokens = config(&import(&tiny_decoder("llama")).unwrap());
    for key in ["bos_token_id", "eos_token_id", "pad_token_id"] {
        assert_eq!(without_tokens[key], Value::Null, "{key}");
        assert!(without_tokens.as_object().unwrap().contains_key(key));
    }
    let several = with_tokens(tiny_decoder("llama")).u32("tokenizer.ggml.eot_token_id", 5);
    assert_eq!(
        config(&import(&several).unwrap())["eos_token_id"],
        json!([2, 5])
    );

    let short = tiny_decoder("llama")
        .string("tokenizer.ggml.model", "gpt2")
        .strings("tokenizer.ggml.tokens", &["a"]);
    let short = refusal(&short);
    assert!(
        short.contains("it lists 1 tokens, but the token embedding has 16 rows"),
        "{short}"
    );
}

/// The record names what the file leaves open, with the values in use.
#[test]
fn assumed_settings_have_the_values_of_the_configuration() {
    let import = import(&tiny_decoder("llama")).unwrap();
    let configuration = config(&import);
    let rope = &configuration["rope_parameters"];
    assert_eq!(
        json!(import.record().assumed),
        json!({
            "hidden_act": configuration["hidden_act"],
            "rope_parameters.rope_type": rope["rope_type"],
            "sliding_window": null,
        })
    );
    assert_eq!(configuration["hidden_act"], "silu");
    assert_eq!(rope["rope_type"], "default");

    // A path can end at an object, and one beside the configuration is unset.
    let paths = ["rope_parameters", "rope_parameters.mscale", "hidden_act.x"];
    let found = with_values(paths.map(String::from).into(), &configuration);
    assert_eq!(
        json!(found),
        json!({
            "rope_parameters": rope,
            "rope_parameters.mscale": null,
            "hidden_act.x": null,
        })
    );
}

/// The architecture must be named and known.
#[test]
fn unknown_architectures_are_refused() {
    for (builder, expected) in [
        (
            without("general.architecture"),
            "`general.architecture` is missing",
        ),
        (
            without("general.architecture").u32("general.architecture", 1),
            "expected a UTF-8 string",
        ),
        (
            GgufBuilder::new().string("general.architecture", "mamba"),
            "architecture `mamba` cannot be imported (supported: llama, qwen2,",
        ),
    ] {
        let reason = refusal(&builder);
        assert!(reason.contains(expected), "{expected}: {reason}");
    }
}

/// Global entries that change the model are refused, others reported.
#[test]
fn global_entries_are_used_reported_or_refused() {
    let described = tiny_decoder("llama")
        .string("general.type", "model")
        .string("general.name", "Tiny")
        .u32("general.file_type", 0)
        .u32("general.alignment", 32)
        .f32("general.sampling.temp", 0.5)
        .u32("general.quantization_version", 7)
        .bool("llama.rope.scaling.finetuned", true)
        .string("quantize.imatrix.file", "x");
    assert_eq!(
        import(&described).unwrap().record().unused_metadata,
        [
            "general.file_type",
            "general.name",
            "llama.rope.scaling.finetuned",
            "quantize.imatrix.file",
        ]
    );
    let blocks = without("output_norm.weight").tensor(
        "output_norm.weight",
        &[8],
        GgufTensorType::F16,
        vec![0; 16],
    );
    assert!(import(&blocks.u32("general.quantization_version", 7)).is_ok());

    let quantized = without("token_embd.weight").tensor(
        "token_embd.weight",
        &[4, 32],
        GgufTensorType::Q8_0,
        vec![0; 4 * 34],
    );
    for (builder, expected) in [
        (
            tiny_decoder("llama").string("general.type", "adapter"),
            "does not contain a complete model",
        ),
        (
            tiny_decoder("llama").string("adapter.type", "lora"),
            "an adapter instead of a complete model",
        ),
        (
            tiny_decoder("llama").u32("xielu.k", 1),
            "the xIELU activation",
        ),
        (
            quantized.u32("general.quantization_version", 1),
            "decodes the blocks of version 2",
        ),
        (
            tiny_decoder("llama").u32("llama.new_feature", 1),
            "no counterpart for the metadata `llama.new_feature`",
        ),
    ] {
        let reason = refusal(&builder);
        assert!(reason.contains(expected), "{expected}: {reason}");
    }
}

/// Entries about the tokenizer or the parts that nothing reads are reported.
#[test]
fn unread_tokenizer_entries_are_reported() {
    let reported = [
        "split.unheard_of",
        "tokenizer.chat_templates",
        "tokenizer.chat_template_of_another_kind",
        "tokenizer.ggml.add_sep_token",
        "tokenizer.ggml.clean_spaces",
        "tokenizer.ggml.scores",
        "tokenizer.ggml.token_type_count",
        "tokenizer.ggml.unheard_of",
        "tokenizer.huggingface.json",
        "tokenizer.rwkv.world",
    ];
    let mut builder = with_tokens(tiny_decoder("llama"));
    for key in reported {
        builder = builder.bool(key, false);
    }
    let read = [
        "tokenizer.chat_template",
        "tokenizer.chat_template.tool_use",
        "tokenizer.ggml.add_space_prefix",
        "tokenizer.ggml.dna_auto_tags",
        "tokenizer.ggml.normalizer.nfc",
        "tokenizer.ggml.suppress_tokens",
    ];
    for key in read {
        builder = builder.string(key, "");
    }
    let import = import(&builder).unwrap();
    let mut expected = reported;
    expected.sort_unstable();
    assert_eq!(import.record().unused_metadata, expected);
}

/// A tensor without a rule stays visible under its own name.
#[test]
fn unknown_tensors_keep_their_names() {
    let builder = tiny_decoder("llama")
        .tensor_f32("blk.0.new_part.weight", &[2, 3], &counting(0, 6))
        .tensor_f32("blk.2.attn_q.weight", &[8, 8], &counting(0, 64));
    let import = import(&builder).unwrap();
    for name in ["blk.0.new_part.weight", "blk.2.attn_q.weight"] {
        assert_eq!(
            import.stored_tensors(name),
            [(name, GgufTensorType::F32)],
            "{name}"
        );
    }
    assert_eq!(import.recipes["blk.0.new_part.weight"].shape, [2, 3]);

    let impostor = tiny_decoder("llama").tensor_f32("model.norm.weight", &[8], &[1.0; 8]);
    let reason = refusal(&impostor);
    assert!(reason.contains("under their original names"), "{reason}");
}

/// Two stored tensors cannot provide the same part of an original one.
#[test]
fn original_tensors_have_one_source() {
    let joined =
        tiny_decoder("llama").tensor_f32("blk.0.attn_qkv.weight", &[16, 8], &counting(0, 128));
    let reason = refusal(&joined);
    assert!(
        reason.contains("it contains the same part of `model.layers.0.self_attn.q_proj.weight`"),
        "{reason}"
    );
    assert!(reason.contains("as `blk.0.attn_q.weight`"), "{reason}");
}

/// A gpt-oss model with two experts and the given tensors in F32.
fn mixture(tensors: &[(&str, &[u64])]) -> GgufBuilder {
    let mut builder = tiny_decoder("gpt-oss")
        .u32("gpt-oss.expert_count", 2)
        .u32("gpt-oss.expert_used_count", 1)
        .u32("gpt-oss.expert_feed_forward_length", 12)
        .u32("gpt-oss.attention.sliding_window", 16);
    for (name, shape) in tensors {
        let elements = shape.iter().product::<u64>() as usize;
        builder = builder.tensor_f32(name, shape, &counting(0, elements));
    }
    builder
}

/// The parts of an original tensor must agree and be complete.
#[test]
fn incomplete_originals_are_refused() {
    let gate = ("blk.0.ffn_gate_exps.weight", &[2, 12, 8][..]);
    let up = "blk.0.ffn_up_exps.weight";
    assert!(import(&mixture(&[gate, (up, &[2, 12, 8])])).is_ok());
    let alone = refusal(&mixture(&[gate]));
    assert!(
        alone.contains("contains 192 elements of this [2, 8, 24] tensor"),
        "{alone}"
    );
    let other = refusal(&mixture(&[gate, (up, &[2, 12, 9])]));
    assert!(other.contains("a [2, 9, 24] tensor, but"), "{other}");
}

/// The run of `elements` elements from `begin` on, as an original tensor.
fn run(begin: u64, elements: u64) -> Piece {
    Piece {
        name: format!("from {begin}"),
        shape: vec![elements],
        change: ValueChange::None,
        begin,
        placement: Placement::contiguous(0, elements).unwrap(),
    }
}

/// Rules with mistakes, for a tensor of 64 elements in blocks of 32.
static FAULTY: Architecture = Architecture {
    name: "faulty",
    configure: |_| unreachable!("only the rules are used"),
    rules: &[&[
        Rule {
            stored: "incomplete",
            original: &["from 0"],
            build: |_| Ok(vec![run(0, 32)]),
        },
        Rule {
            stored: "cut",
            original: &["from 0", "from 16"],
            build: |_| Ok(vec![run(0, 16), run(16, 48)]),
        },
        Rule {
            stored: "outside",
            original: &["from 32"],
            build: |_| Ok(vec![run(32, 64)]),
        },
    ]],
    draft_rules: &[],
};

/// What a rule returns is checked, so a mistake in one does not drop, shift,
/// or cut stored values.
#[test]
fn mistakes_in_a_rule_are_noticed() {
    for (name, expected) in [
        ("incomplete", "32 of its 64 elements are used"),
        (
            "cut",
            "its part for `from 0` does not consist of whole q8_0 blocks",
        ),
        (
            "outside",
            "its part for `from 32` does not consist of whole q8_0 blocks",
        ),
    ] {
        let blocks = vec![0; 2 * 34];
        let builder = GgufBuilder::new().tensor(name, &[2, 32], GgufTensorType::Q8_0, blocks);
        let (_folder, model) = builder.open();
        let mut assembly = Assembly {
            model: &model,
            architecture: &FAULTY,
            geometry: Geometry::default(),
            max_tensors: 2,
            stored: Vec::new(),
            recipes: BTreeMap::new(),
            storage: BTreeMap::new(),
        };
        let reason = assembly.add(0, model.tensor(name).unwrap()).unwrap_err();
        assert!(reason.to_string().contains(expected), "{reason}");
    }
}

/// Tensors that are empty, of an unknown type, or cut inside a block are refused.
#[test]
fn unusable_tensors_are_refused() {
    let empty = without("output_norm.weight").tensor_f32("output_norm.weight", &[0], &[]);
    assert!(refusal(&empty).contains("it has no elements"));

    let norm = without("output_norm.weight").tensor(
        "output_norm.weight",
        &[256],
        GgufTensorType::TQ1_0,
        vec![0; 54],
    );
    let norm = refusal(&norm);
    assert!(
        norm.contains("`output_norm.weight` is stored as tq1_0"),
        "{norm}"
    );
    assert!(norm.contains("q4_K"), "{norm}");
}

/// Plain dtypes survive, and everything else is served in F32.
#[test]
fn plain_dtypes_are_kept() {
    let name = "model.norm.weight";
    let dtype = |builder: &GgufBuilder, name: &str| import(builder).unwrap().recipes[name].dtype;
    assert_eq!(dtype(&tiny_decoder("llama"), name), TensorDType::F32);
    let stored = half(without("output_norm.weight"), "output_norm.weight", &[8]);
    assert_eq!(dtype(&stored, name), TensorDType::F16);

    // The converter shifted Gemma's norms, so they are computed again.
    let shifted = tiny_decoder("gemma2").without("output_norm.weight");
    let shifted = half(shifted, "output_norm.weight", &[8]);
    assert_eq!(dtype(&shifted, name), TensorDType::F32);

    // F32 also holds the values of both parts of a joint tensor.
    let (gate, up) = ("blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight");
    let joint = "model.layers.0.mlp.experts.gate_up_proj";
    let shape = [2, 12, 8];
    let first = half(mixture(&[]), gate, &shape);
    let mixed = first.clone().tensor_f32(up, &shape, &counting(0, 192));
    assert_eq!(dtype(&mixed, joint), TensorDType::F32);
    assert_eq!(dtype(&half(first, up, &shape), joint), TensorDType::F16);
}

/// The dtype of most weights decides, unless they are stored in blocks.
#[test]
fn the_weight_dtype_follows_most_elements() {
    let dtype = |builder: &GgufBuilder| import(builder).unwrap().record().weight_dtype;
    assert_eq!(dtype(&tiny_decoder("llama")), TensorDType::F32);
    let mut halves = tiny_decoder("llama");
    for tensor in tiny_decoder("llama").tensors {
        if tensor.shape.len() == 2 {
            halves = half(halves.without(&tensor.name), &tensor.name, &tensor.shape);
        }
    }
    assert_eq!(dtype(&halves), TensorDType::F16);
    let few = half(without("output_norm.weight"), "output_norm.weight", &[8]);
    assert_eq!(dtype(&few), TensorDType::F32);
}

/// One declared count cannot create more original tensors than allowed.
#[test]
fn the_number_of_original_tensors_is_bounded() {
    let builder = tiny_decoder("qwen3moe")
        .u32("qwen3moe.expert_count", 64)
        .u32("qwen3moe.expert_used_count", 2)
        .tensor_f32("blk.0.ffn_up_exps.weight", &[64, 1, 1], &counting(0, 64));
    let (_folder, model) = builder.open();
    let limits = |max_tensors| ArtifactLimits {
        max_tensors,
        ..ArtifactLimits::default()
    };
    // Six of the tiny model's tensors have no name in this architecture's
    // mixture, but count all the same.
    let complete = GgufImport::new(&model, &limits(100)).unwrap();
    let count = complete.recipes.len();
    assert_eq!(count, 20 + 64);
    assert!(GgufImport::new(&model, &limits(count)).is_ok());
    let error = GgufImport::new(&model, &limits(count - 1)).unwrap_err();
    assert!(
        matches!(
            error,
            CheckpointError::LimitExceeded { actual, limit, .. }
                if actual == count as u64 && limit == count as u64 - 1
        ),
        "{error}"
    );
}

/// Experts are counted before they are listed, whatever the caller allows.
#[test]
fn the_number_of_experts_is_bounded_before_they_are_listed() {
    let builder = tiny_decoder("qwen3moe")
        .u32("qwen3moe.expert_count", 262_145)
        .u32("qwen3moe.expert_used_count", 2);
    let (_folder, model) = builder.open();
    let limits = ArtifactLimits {
        max_tensors: usize::MAX,
        ..ArtifactLimits::default()
    };
    let error = GgufImport::new(&model, &limits).unwrap_err();
    assert!(
        matches!(
            error,
            CheckpointError::LimitExceeded {
                actual: 262_145,
                limit: 262_144,
                ..
            }
        ),
        "{error}"
    );
}

/// The inventory lists tensors in file order without gaps.
#[test]
fn the_inventory_describes_a_checkpoint() {
    let builder = half(without("output_norm.weight"), "output_norm.weight", &[8]);
    let (folder, model) = builder.open();
    let options = LoadOptions {
        artifact: ArtifactSelection::Gguf("model.gguf".into()),
        ..LoadOptions::default()
    };
    let root = folder.path().canonicalize().unwrap();
    let manifest = CheckpointManifest::discover(&root, &options).unwrap();
    assert_eq!(
        manifest,
        discover(&root, "model.gguf", &options.limits).unwrap()
    );
    assert_eq!(manifest.root, root);
    assert_eq!(manifest.tensors.len(), 20);
    assert_eq!(manifest.artifact_bytes, builder.build().len() as u64);
    let [shard] = &manifest.shards[..] else {
        panic!("one file expected");
    };
    assert_eq!(shard.relative_path, "model.gguf");
    assert_eq!(shard.header_bytes, model.files()[0].header().header_bytes());
    let mut tensors: Vec<_> = shard.tensors.values().collect();
    tensors.sort_by_key(|tensor| tensor.data_offsets[0]);
    assert_eq!(tensors[0].name, "model.embed_tokens.weight");
    assert_eq!(tensors[19].name, "model.norm.weight");
    assert_eq!(
        (tensors[19].dtype, tensors[19].byte_len),
        (TensorDType::F16, 16)
    );
    let mut end = 0;
    for tensor in tensors {
        assert_eq!(tensor.data_offsets, [end, end + tensor.byte_len]);
        end = tensor.data_offsets[1];
    }
    assert_eq!((shard.data_bytes, manifest.tensor_bytes), (end, end));
    assert_eq!(manifest.indexed_tensor_bytes, end);
    // A decoded tensor has no place in the file.
    for tensor in shard.tensors.values() {
        let reason = shard.tensor_file_offset(tensor).unwrap_err().to_string();
        assert!(reason.contains("GGUF"), "{reason}");
        assert!(reason.contains(&tensor.name), "{reason}");
    }
}

proptest! {
    /// Any subset of a model's tensors translates without a panic, and what is
    /// listed is what is stored.
    #[test]
    fn any_subset_of_tensors_is_translated(keep in proptest::collection::vec(any::<bool>(), 20)) {
        let mut builder = tiny_decoder("llama");
        let mut keep = keep.into_iter();
        builder.tensors.retain(|_| keep.next().unwrap());
        let embedding = builder.tensors.iter().any(|tensor| tensor.name == "token_embd.weight");
        match import(&builder) {
            Ok(import) => {
                prop_assert!(embedding);
                prop_assert_eq!(import.recipes.len(), builder.tensors.len());
            }
            Err(reason) => {
                prop_assert!(!embedding);
                prop_assert!(reason.contains("`token_embd.weight`"));
            }
        }
    }
}
