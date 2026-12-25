//! Peak memory of loading and evaluating a dictionary of a published size.
//!
//! `transformers::dictionary` promises that parameters are never copied and
//! that only methods which return dense features hold them for a whole batch.
//! An allocation that breaks either promise changes no value, so no other test
//! can notice it. This probe makes it visible from outside the process.
//!
//! The dictionary has the extents of the smallest one that Gemma Scope
//! publishes for every layer of Gemma 2 2B: 16,384 features of 2,304 channels,
//! 302 MB in F32. It is written in SAELens' format with random weights, so
//! nothing is downloaded. The batch has 8,192 tokens:
//!
//! | tensor | size in F32 |
//! | --- | --- |
//! | dictionary | 302 MB |
//! | input, reconstruction | 75 MB each |
//! | dense features of the batch | 537 MB |
//! | dense features of one piece of 2^26 values | 268 MB |
//!
//! Compare the "maximum resident set size" of one fresh process per step:
//!
//! ```text
//! cargo test --release --locked --test sparse_dictionary_memory --no-run
//! TRANSFORMERS_DICTIONARY_STEP=load /usr/bin/time -v <test binary> --ignored --nocapture
//! ```
//!
//! On macOS the option of `time` is `-l`. The steps after `load` peaked up to
//! 540 MB higher there than on Linux, probably because the allocator of macOS
//! does not return large freed blocks at once; compare peaks of one system only.

#![cfg(feature = "flex")]

use std::{fs, io::Write, path::Path, time::Instant};

use burn::{
    backend::Flex,
    tensor::{Tensor, TensorData, backend::BackendTypes},
};
use serde_json::json;
use transformers::{
    SplitMix64,
    dictionary::{
        FeatureEdit,
        load::{self, DictionaryLoadOptions},
    },
};

/// Deterministic CPU backend.
type Cpu = Flex<f32, i32>;

/// The only device of [`Cpu`].
fn device() -> <Cpu as BackendTypes>::Device {
    Default::default()
}

/// Residual channels of Gemma 2 2B.
const CHANNELS: usize = 2_304;
/// Dictionary size.
const FEATURES: usize = 16_384;
/// Tokens of the batch, twice what fits into one piece of dense features.
const TOKENS: usize = 8_192;
/// Starting positions of rows in the pool of random numbers.
const POOL: usize = 1 << 17;

/// Writes a JumpReLU autoencoder in SAELens' format, row by row.
///
/// Weights are windows of one pool of uniform numbers in `[-1, 1)`. With inputs
/// of the same kind a pre-activation has the standard deviation `√2304 / 3 = 16`,
/// so the threshold of 48 leaves about 0.1 % of the features active.
fn write_dictionary(folder: &Path, pool: &[f32]) {
    let shapes: [(&str, &[usize]); 5] = [
        ("W_enc", &[CHANNELS, FEATURES]),
        ("W_dec", &[FEATURES, CHANNELS]),
        ("b_enc", &[FEATURES]),
        ("b_dec", &[CHANNELS]),
        ("threshold", &[FEATURES]),
    ];
    let mut header = serde_json::Map::new();
    let mut end = 0;
    for (name, shape) in shapes {
        let start = end;
        end += 4 * shape.iter().product::<usize>();
        let entry = json!({"dtype": "F32", "shape": shape, "data_offsets": [start, end]});
        header.insert(name.into(), entry);
    }
    let header = serde_json::to_vec(&header).unwrap();
    let bytes = |values: &[f32]| {
        let bytes = values.iter().flat_map(|value| value.to_le_bytes());
        bytes.collect::<Vec<_>>()
    };
    let (pool, thresholds) = (bytes(pool), bytes(&[48.0; FEATURES]));

    let file = fs::File::create(folder.join("sae_weights.safetensors")).unwrap();
    let mut file = std::io::BufWriter::new(file);
    let length = (header.len() as u64).to_le_bytes();
    file.write_all(&length).unwrap();
    file.write_all(&header).unwrap();
    for (name, shape) in shapes {
        let columns = shape[shape.len() - 1];
        for row in 0..shape.iter().product::<usize>() / columns {
            let window = &pool[4 * (row * 7_919 % POOL)..][..4 * columns];
            let random = name != "threshold";
            file.write_all(if random { window } else { &thresholds })
                .unwrap();
        }
    }
    file.flush().unwrap();
    let config = json!({
        "architecture": "jumprelu",
        "d_in": CHANNELS,
        "d_sae": FEATURES,
        "hook_name": "blocks.12.hook_resid_post",
    });
    fs::write(folder.join("cfg.json"), config.to_string()).unwrap();
}

/// Sum of all elements, which also keeps the work from being skipped.
fn sum(tensor: Tensor<Cpu, 3>) -> f64 {
    f64::from(tensor.sum().into_scalar())
}

/// Runs one step: `none`, `load`, `input`, `reconstruct`, `sparse`, `edit`, or `dense`.
///
/// `none` only writes the files, and `input` stops where the last four begin;
/// they are the levels to subtract.
#[test]
#[ignore = "memory measurement; run explicitly with --release, one fresh process per step"]
fn peak_memory_of_one_step() {
    let step = std::env::var("TRANSFORMERS_DICTIONARY_STEP").unwrap_or_else(|_| "load".into());
    let mut random = SplitMix64::new(20_261_224);
    let pool = (0..POOL + FEATURES)
        .map(|_| (random.next_u64() >> 40) as f32 / 8_388_608.0 - 1.0)
        .collect::<Vec<_>>();
    let root = tempfile::tempdir().unwrap();
    write_dictionary(root.path(), &pool);
    if step == "none" {
        return;
    }
    let started = Instant::now();
    let options = DictionaryLoadOptions {
        center_channels: Some(false),
        ..DictionaryLoadOptions::default()
    };
    let loaded = load::saelens::<Cpu>(root.path(), &options, &device());
    let dictionary = loaded.unwrap().dictionary.into_autoencoder().unwrap();
    println!("load: {:.2?}", started.elapsed());
    if step == "load" {
        return;
    }
    let rows = (0..TOKENS).flat_map(|row| &pool[row * 104_729 % POOL..][..CHANNELS]);
    let rows = TensorData::new(rows.copied().collect::<Vec<_>>(), [1, TOKENS, CHANNELS]);
    let input = Tensor::<Cpu, 3>::from_data(rows, &device());
    let started = Instant::now();
    let result = match step.as_str() {
        "input" => sum(input),
        "reconstruct" => sum(dictionary.reconstruct(input).unwrap()),
        "sparse" => dictionary.encode_sparse(input, None).unwrap().mean_active(),
        "edit" => {
            let edits = [FeatureEdit::ablate(4_021)];
            sum(dictionary.edit_effect(input, &edits).unwrap())
        }
        "dense" => sum(dictionary.encode(input).unwrap()),
        other => panic!("unknown step `{other}`"),
    };
    println!("{step}: {:.2?}, result {result}", started.elapsed());
}
