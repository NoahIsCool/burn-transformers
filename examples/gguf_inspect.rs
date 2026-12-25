//! List the metadata and tensors of a GGUF model without loading it.
//!
//! ```sh
//! cargo run --release --locked --example gguf_inspect -- MODEL.gguf
//! ```
//!
//! `MODEL.gguf` may be any part of a split model, or a folder that contains one
//! model. Only headers are read, so the listing is quick for files of any size.
//! Each metadata line shows the entry's key, type, and value (arrays of more than
//! 256 elements are cut), and each tensor line its name, row-major shape, storage
//! type, byte length, and, for a split model, its part.
//!
//! The last section says whether this crate can load the model, and which
//! settings of the original configuration it assumes because the file does not
//! tell them.

use std::{collections::BTreeMap, env, error::Error, process::ExitCode};

use transformers::checkpoint::{
    ArtifactLimits,
    gguf::{GgufImport, GgufModel, GgufValue},
};

/// Longest array that is printed in full, such as one entry per layer.
const FULL_ARRAY: usize = 256;

/// Elements printed of a longer array, such as a tokenizer's vocabulary.
const CUT_ARRAY: usize = 8;

/// Result type shared by the example's functions.
type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Prints the listing, or a usage line when the path is missing.
fn main() -> Result<ExitCode> {
    let mut arguments = env::args().skip(1);
    let (Some(path), None) = (arguments.next(), arguments.next()) else {
        eprintln!("usage: gguf_inspect MODEL.gguf");
        return Ok(ExitCode::from(2));
    };
    let limits = ArtifactLimits::default();
    let model = GgufModel::open(&path, &limits)?;
    print_files(&model);
    print_metadata(&model);
    print_tensors(&model);
    print_import(&model, &limits);
    Ok(ExitCode::SUCCESS)
}

/// Prints one line per file.
fn print_files(model: &GgufModel) {
    println!("# Files");
    for file in model.files() {
        let header = file.header();
        println!(
            "{}\tGGUF version {}\t{} bytes\t{} metadata entries\t{} tensors",
            file.relative_path(),
            header.version(),
            header.file_bytes(),
            header.metadata().len(),
            header.tensors().len()
        );
    }
}

/// Prints the metadata of the first file, which describes the whole model.
fn print_metadata(model: &GgufModel) {
    println!("\n# Metadata");
    for (key, value) in model.metadata().iter() {
        match value {
            GgufValue::Array(array) => {
                let shown = if array.len() > FULL_ARRAY {
                    CUT_ARRAY
                } else {
                    array.len()
                };
                let elements: Vec<_> = array.iter().take(shown).map(|v| scalar(&v)).collect();
                let rest = if shown < array.len() { ", ..." } else { "" };
                println!(
                    "{key}\t{}[{}]\t{}{rest}",
                    array.element_type(),
                    array.len(),
                    elements.join(", ")
                );
            }
            value => println!("{key}\t{}\t{}", value.value_type(), scalar(value)),
        }
    }
}

/// Formats a value that is not an array; strings are quoted and escaped.
fn scalar(value: &GgufValue) -> String {
    match value {
        GgufValue::String(text) => format!("{text:?}"),
        GgufValue::Bool(value) => value.to_string(),
        GgufValue::F32(value) => value.to_string(),
        value => value
            .as_u64()
            .map(|value| value.to_string())
            .or_else(|| value.as_i64().map(|value| value.to_string()))
            .or_else(|| value.as_f64().map(|value| value.to_string()))
            .unwrap_or_default(),
    }
}

/// Prints every tensor and the totals of each storage type.
fn print_tensors(model: &GgufModel) {
    println!("\n# Tensors");
    let mut totals: BTreeMap<&str, (usize, u64, u64)> = BTreeMap::new();
    for file in model.files() {
        for tensor in file.header().tensors() {
            print!(
                "{}\t{:?}\t{}\t{}",
                tensor.name, tensor.shape, tensor.tensor_type, tensor.byte_len
            );
            if model.files().len() > 1 {
                print!("\t{}", file.relative_path());
            }
            println!();
            let total = totals.entry(tensor.tensor_type.name()).or_default();
            total.0 += 1;
            total.1 += tensor.elements();
            total.2 += tensor.byte_len;
        }
    }
    println!("\n# Storage types");
    for (name, (tensors, scalars, bytes)) in totals {
        println!("{name}\t{tensors} tensors\t{scalars} scalars\t{bytes} bytes");
    }
}

/// Prints what an import assumes, or why the model cannot be imported.
fn print_import(model: &GgufModel, limits: &ArtifactLimits) {
    println!("\n# Import");
    match GgufImport::new(model, limits) {
        Ok(import) => {
            for (setting, value) in &import.record().assumed {
                println!("assumed\t{setting}\t{value}");
            }
        }
        Err(error) => println!("not possible: {error}"),
    }
}
