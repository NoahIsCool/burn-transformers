//! Opt-in dump of a causal checkpoint's CUDA logits and residual stream for given token rows.
//!
//! `RELEASE_GATES.md` treats a half-precision exceedance as a finding to
//! diagnose with per-block dumps, not as a verdict. A gate compares three short
//! prompts, and one position often decides its maximum. This test evaluates any
//! number of token rows instead, so that a comparison with the official graphs
//! has a population behind it. `scripts/cuda/half_precision_population.py`
//! chooses the rows, runs the official graphs on the same GPU, and compares.
//!
//! The environment selects the work:
//!
//! | Variable | Meaning |
//! | --- | --- |
//! | `TRANSFORMERS_DUMP_DIR` | checkpoint folder |
//! | `TRANSFORMERS_DUMP_DTYPE` | `f32`, `bf16` or `f16` |
//! | `TRANSFORMERS_DUMP_TOKENS` | JSON file `{"rows": [[id, ...], ...]}`; rows may differ in length |
//! | `TRANSFORMERS_DUMP_OUT` | existing folder that receives the files |
//! | `TRANSFORMERS_DUMP_ATTENTION` | `default` (unset), or `eager` for the F32-softmax graph of the Llama family |
//! | `TRANSFORMERS_DUMP_PREFILL` | tokens prefilled before cached decoding; `0` or unset skips decoding |
//! | `TRANSFORMERS_DUMP_RESIDUALS` | `1` also writes the residual stream of every row |
//!
//! Every file holds raw little-endian F32 values. `stateless.f32le` holds the
//! `[tokens, vocabulary]` logits of one row after the other, `cached.f32le` the
//! `[tokens - prefill, vocabulary]` logits of the decoded steps, and
//! `residual-<row>-<index>.f32le` one `[tokens, hidden]` stream, where index 0
//! is the embedding output and index `l` the stream after block `l`.
//!
//! ```text
//! cargo test --release --features cuda --test cuda_logits \
//!   dump_cuda_logits_of_a_token_file -- --ignored --exact --nocapture
//! ```

#![cfg(feature = "cuda")]

use std::{
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

use burn::{
    backend::Cuda,
    tensor::{DType, Int, Tensor, TensorData, backend::BackendTypes},
};
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalLmInput, DecodeInput, ForwardOptions, LogitsSelection,
    attention::AttentionPrecisionMode,
    cache::CacheConfig,
    checkpoint::{DTypePolicy, LoadOptions, TensorDType},
};

/// Device type of Burn's CUDA backend.
type Device = <Cuda as BackendTypes>::Device;

/// Reads a required environment variable as a path.
fn required_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")))
}

/// Appends a tensor to `file` as raw little-endian F32 values in row-major order.
fn append<const D: usize>(file: &mut BufWriter<File>, tensor: Tensor<Cuda, D>) {
    let values = tensor
        .cast(DType::F32)
        .into_data()
        .to_vec::<f32>()
        .expect("a tensor cast to F32 is readable as F32");
    for value in values {
        file.write_all(&value.to_le_bytes())
            .expect("the dump folder accepts data");
    }
    // A buffered writer drops the error of its last write, so ask for it here.
    file.flush().expect("the dump folder accepts data");
}

/// Creates one buffered output file that must not exist yet.
fn create(folder: &Path, name: &str) -> BufWriter<File> {
    BufWriter::new(File::create_new(folder.join(name)).expect("a new dump file"))
}

/// Parses `{"rows": [[id, ...], ...]}` and refuses a file without rows or with an empty one.
fn token_rows(json: &str) -> Vec<Vec<i64>> {
    let document: serde_json::Value = serde_json::from_str(json).expect("a JSON token file");
    let rows = document["rows"]
        .as_array()
        .expect("the token file has a `rows` list")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("each row is a list")
                .iter()
                .map(|id| id.as_i64().expect("token ids are integers"))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    assert!(!rows.is_empty(), "the token file holds no rows");
    assert!(
        rows.iter().all(|row| !row.is_empty()),
        "every token row must hold a token"
    );
    rows
}

/// Uploads one unpadded token row.
fn upload(tokens: &[i64], device: &Device) -> Tensor<Cuda, 2, Int> {
    Tensor::from_data(TensorData::new(tokens.to_vec(), [1, tokens.len()]), device)
}

/// Selects the F32-softmax attention graph on a Llama-family model.
fn with_eager_attention(model: AutoCausalLm<Cuda>) -> AutoCausalLm<Cuda> {
    match model {
        AutoCausalLm::Llama(model) => AutoCausalLm::Llama(
            model.with_attention_precision(AttentionPrecisionMode::EagerFp32Softmax),
        ),
        _ => panic!("TRANSFORMERS_DUMP_ATTENTION=eager is wired for the Llama family only"),
    }
}

/// Writes the logits, and optionally the residual stream, of every token row.
#[test]
#[ignore = "requires a local checkpoint, a token file, and a CUDA GPU"]
fn dump_cuda_logits_of_a_token_file() {
    let out = required_path("TRANSFORMERS_DUMP_OUT");
    let rows = token_rows(
        &std::fs::read_to_string(required_path("TRANSFORMERS_DUMP_TOKENS"))
            .expect("the token file is readable"),
    );
    let dtype = match std::env::var("TRANSFORMERS_DUMP_DTYPE").as_deref() {
        Ok("f32") => TensorDType::F32,
        Ok("bf16") => TensorDType::BF16,
        Ok("f16") => TensorDType::F16,
        other => panic!("TRANSFORMERS_DUMP_DTYPE must be f32, bf16 or f16, not {other:?}"),
    };
    let prefill = std::env::var("TRANSFORMERS_DUMP_PREFILL").map_or(0, |value| {
        value
            .parse::<usize>()
            .expect("TRANSFORMERS_DUMP_PREFILL is a number")
    });
    let residuals = std::env::var("TRANSFORMERS_DUMP_RESIDUALS").is_ok_and(|value| value == "1");
    let device = Device::default();
    let mut model = AutoCausalLm::<Cuda>::load_local(
        required_path("TRANSFORMERS_DUMP_DIR"),
        &AutoLoadOptions {
            checkpoint: LoadOptions {
                dtype_policy: DTypePolicy::Cast(dtype),
                ..LoadOptions::default()
            },
            load_tokenizer: false,
            ..AutoLoadOptions::default()
        },
        &device,
    )
    .expect("the checkpoint loads")
    .into_model();
    match std::env::var("TRANSFORMERS_DUMP_ATTENTION").as_deref() {
        Err(_) | Ok("default") => {}
        Ok("eager") => model = with_eager_attention(model),
        Ok(other) => panic!("TRANSFORMERS_DUMP_ATTENTION must be default or eager, not {other}"),
    }

    assert!(
        rows.iter().all(|row| prefill < row.len()),
        "a row has nothing left to decode after the prefill"
    );
    let mut stateless = create(&out, "stateless.f32le");
    let mut cached = (prefill > 0).then(|| create(&out, "cached.f32le"));
    for (index, row) in rows.iter().enumerate() {
        let input = |tokens: &[i64]| CausalLmInput {
            token_ids: upload(tokens, &device),
            token_mask: None,
            position_ids: None,
        };
        let every = ForwardOptions {
            logits: LogitsSelection::All,
            hidden_states: residuals,
            ..ForwardOptions::default()
        };
        let output = model.forward(input(row), &every).expect("stateless pass");
        append(&mut stateless, output.logits);
        for (layer, state) in output.hidden_states.into_iter().enumerate() {
            append(
                &mut create(&out, &format!("residual-{index}-{layer}.f32le")),
                state,
            );
        }
        let Some(cached) = &mut cached else { continue };
        let options = ForwardOptions::default();
        let mut state = model
            .new_decode_state(
                CacheConfig::new(1, row.len()).expect("cache capacity"),
                1,
                &device,
            )
            .expect("decode state");
        model
            .prefill(input(&row[..prefill]), &mut state, &options)
            .expect("cached prefill");
        for token in &row[prefill..] {
            let step = DecodeInput {
                token_ids: upload(&[*token], &device),
                token_mask: None,
                position_ids: None,
            };
            append(
                cached,
                model
                    .decode(step, &mut state, &options)
                    .expect("cached step")
                    .logits,
            );
        }
    }
    println!(
        "dumped {} rows, prefill {prefill}, to {}",
        rows.len(),
        out.display()
    );
}

/// Token rows may differ in length; files without rows or with an empty row are refused.
#[test]
fn token_files_must_hold_non_empty_rows() {
    assert_eq!(
        token_rows(r#"{"rows": [[1, 2], [3]]}"#),
        [vec![1, 2], vec![3]]
    );
    for bad in [r#"{"rows": [[1, 2], []]}"#, r#"{"rows": []}"#, r#"{}"#] {
        assert!(std::panic::catch_unwind(|| token_rows(bad)).is_err());
    }
}
