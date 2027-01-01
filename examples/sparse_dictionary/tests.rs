//! Tests of the example's two routes and of its helpers.

use super::*;
use safetensors::{Dtype, serialize, tensor::TensorView};

/// Arguments as they arrive from the command line.
fn parse(line: &str) -> Result<BTreeMap<String, String>, Failure> {
    arguments(line.split_whitespace().map(str::to_owned))
}

/// Writes named F32 tensors with small numbers that differ between and within them.
fn write_tensors(path: &Path, shapes: &[(String, Vec<usize>)]) {
    let tensors: Vec<Vec<u8>> = shapes
        .iter()
        .enumerate()
        .map(|(seed, (_, shape))| {
            (0..shape.iter().product::<usize>())
                .map(|index| ((index * 37 + index / 101 + seed) % 101) as f32 / 505.0 - 0.1)
                .flat_map(f32::to_le_bytes)
                .collect()
        })
        .collect();
    let views = shapes.iter().zip(&tensors).map(|((name, shape), bytes)| {
        let view = TensorView::new(Dtype::F32, shape.clone(), bytes).unwrap();
        (name.as_str(), view)
    });
    std::fs::write(path, serialize(views, None).unwrap()).unwrap();
}

/// Writes a Llama checkpoint with 32 residual channels, 4 layers, and 96 tokens.
///
/// Its configuration is the one of the committed reference model `llama3`.
fn write_model(folder: &Path) {
    let config = format!(
        "{}/tests/fixtures/tiny_goldens/llama3/config.json",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::copy(config, folder.join("config.json")).unwrap();
    let mut shapes = vec![
        ("model.embed_tokens.weight".to_owned(), vec![96, 32]),
        ("model.norm.weight".to_owned(), vec![32]),
        ("lm_head.weight".to_owned(), vec![96, 32]),
    ];
    for layer in 0..4 {
        for (name, shape) in [
            ("input_layernorm", vec![32]),
            ("self_attn.q_proj", vec![32, 32]),
            ("self_attn.k_proj", vec![16, 32]),
            ("self_attn.v_proj", vec![16, 32]),
            ("self_attn.o_proj", vec![32, 32]),
            ("post_attention_layernorm", vec![32]),
            ("mlp.gate_proj", vec![64, 32]),
            ("mlp.up_proj", vec![64, 32]),
            ("mlp.down_proj", vec![32, 64]),
        ] {
            shapes.push((format!("model.layers.{layer}.{name}.weight"), shape));
        }
    }
    write_tensors(&folder.join("model.safetensors"), &shapes);
}

/// Writes a SAELens dictionary with 64 features for the tiny checkpoint.
fn write_dictionary(folder: &Path) {
    let shapes = [
        ("W_enc", vec![32, 64]),
        ("W_dec", vec![64, 32]),
        ("b_enc", vec![64]),
        ("b_dec", vec![32]),
    ]
    .map(|(name, shape)| (name.to_owned(), shape));
    write_tensors(&folder.join("sae_weights.safetensors"), &shapes);
    let config = serde_json::json!({
        "architecture": "standard",
        "d_in": 32,
        "d_sae": 64,
        "dtype": "float32",
        "device": "cpu",
        "apply_b_dec_to_input": true,
        "normalize_activations": "none",
        "reshape_activations": "none",
        "metadata": {
            "sae_lens_version": "6.59.1",
            "sae_lens_training_version": "6.59.1",
            "hook_name": "blocks.1.hook_resid_post",
            "model_name": "tiny"
        }
    });
    std::fs::write(folder.join("cfg.json"), config.to_string()).unwrap();
}

/// The demonstration requires that its dictionary preserves its model.
#[test]
fn the_demonstration_meets_its_own_requirements() {
    demonstration().unwrap();
}

/// A checkpoint and a dictionary on disk go through the same report.
#[test]
fn local_files_are_loaded_and_reported() {
    let (model, folder) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    write_model(model.path());
    write_dictionary(folder.path());
    let line = format!(
        "--model {} --dictionary {} --tokens 5,9,13,17,21",
        model.path().display(),
        folder.path().display()
    );
    let report = |line: &str| published(&parse(line).unwrap());
    report(&line).unwrap();

    // A file from an old version leaves a question open, which an argument answers.
    let config = folder.path().join("cfg.json");
    let text = std::fs::read_to_string(&config).unwrap();
    let old = r#""sae_lens_training_version":"3.5.0""#;
    let new = r#""sae_lens_training_version":"6.59.1""#;
    assert!(text.contains(new));
    std::fs::write(&config, text.replace(new, old)).unwrap();
    let error = report(&line).unwrap_err().to_string();
    assert!(error.contains("center_channels"), "{error}");
    report(&format!("{line} --center-channels false")).unwrap();

    // A model without the dictionary's activation is refused.
    std::fs::write(&config, text.replace("blocks.1.", "blocks.9.")).unwrap();
    let error = report(&line).unwrap_err().to_string();
    assert!(error.contains("layer 9 does not exist"), "{error}");
}

/// Unknown names, missing values, and missing folders are explained.
#[test]
fn arguments_are_checked() {
    assert!(parse("").unwrap().is_empty());
    let message = |line| match parse(line).and_then(|arguments| published(&arguments)) {
        Ok(()) => panic!("{line:?} must be refused"),
        Err(error) => error.to_string(),
    };
    assert!(message("--modle x").contains("--input-scale"));
    assert!(message("model x").contains("unknown argument"));
    assert!(message("--model").contains("--model needs a value"));
    assert!(message("--dictionary x").contains("--model is missing"));
    assert!(message("--model x").contains("--dictionary is missing"));
}

/// Token IDs are read as given and need no tokenizer; text and IDs exclude each other.
#[test]
fn token_ids_are_parsed() {
    let root = Path::new(".");
    let (ids, name) = tokens(root, Some("5, 9,13"), None).unwrap();
    assert_eq!(ids, [5, 9, 13]);
    assert_eq!(name(9), "9");
    assert!(tokens(root, Some("5,x"), None).is_err());
    assert!(tokens(root, Some("5"), Some("five")).is_err());
    assert!(tokens(root, None, None).is_err());
}

/// The two sets of sentences are disjoint and complete, and every sentence counts by its steps.
#[test]
fn sentences_are_split_and_consistent() {
    let set = |held_out| {
        let tokens = sentences::<Cpu>(held_out).into_data();
        let tokens: Vec<usize> = tokens.iter::<i64>().map(|token| token as usize).collect();
        tokens
            .chunks(LENGTH)
            .map(<[usize]>::to_vec)
            .collect::<std::collections::BTreeSet<_>>()
    };
    let (train, test) = (set(false), set(true));
    assert!(train.is_disjoint(&test));
    assert_eq!(train.len() + test.len(), DIGITS * STEPS.pow(3));
    assert!(test.len() * 5 > train.len(), "{} held out", test.len());
    for sentence in train.union(&test) {
        let mut before: Option<usize> = None;
        for group in sentence.chunks(GROUP) {
            let step = group[0] - DIGITS + 1;
            assert!((1..=STEPS).contains(&step));
            for digit in &group[1..] {
                assert!(before.is_none_or(|before| (before + step) % DIGITS == *digit));
                before = Some(*digit);
            }
        }
    }
}

/// Batches consist of valid row numbers and depend on the state of the generator.
#[test]
fn batches_are_drawn_from_all_rows() {
    let mut random = SplitMix64::new(SEED);
    let mut draw = || -> Vec<i64> {
        let batch = super::draw::<Cpu>(&mut random, 7).into_data();
        batch.iter::<i64>().collect()
    };
    let (first, second) = (draw(), draw());
    assert_ne!(first, second);
    let seen: std::collections::BTreeSet<_> = first.into_iter().chain(second).collect();
    assert_eq!(seen, (0..7).collect());
}

/// Uniform logits cost the logarithm of the vocabulary, whatever the tokens are.
#[test]
fn uniform_predictions_cost_the_logarithm_of_the_vocabulary() {
    let logits = Tensor::<Cpu, 3>::zeros([2, 5, 7], &Default::default());
    let tokens = Tensor::<Cpu, 2, Int>::ones([2, 5], &Default::default());
    let loss = next_token_loss(logits, tokens, 2).unwrap().into_scalar();
    assert!((loss - 7_f32.ln()).abs() < 1e-6, "{loss}");
}

/// The list of a feature starts with its largest value and holds each text once, with at most
/// three tokens before the one on which the feature is active.
#[test]
fn the_places_of_a_feature_are_ranked_and_distinct() {
    let device = Default::default();
    let second = [[0.0_f32, 0.5, 0.0, 0.0, 0.9], [0.0, 0.7, 0.0, 0.0, 0.2]];
    let second = Tensor::<Cpu, 2>::from_data(second, &device).unsqueeze_dim::<3>(2);
    let features = Tensor::cat(vec![second.zeros_like(), second], 2);
    let features = SparseFeatures::from_dense(features, None).unwrap();
    let sample = Sample {
        input: unpadded(Tensor::from_data(
            [[1, 2, 3, 4, 5], [1, 2, 6, 7, 8]],
            &device,
        )),
        first_predicted: 1,
        name: &|token| token.to_string(),
    };
    let expected = [("2 3 4 5", 0.9_f32), ("1 2", 0.7), ("2 6 7 8", 0.2)]
        .map(|(text, value)| (text.to_owned(), f64::from(value)));
    assert_eq!(most_active(&features, 1, &sample), expected);
    assert!(most_active(&features, 0, &sample).is_empty());
}
