//! Tests of reading and assembling original tensors.

use std::fs;

use proptest::prelude::*;

use super::*;
use crate::checkpoint::{
    ArtifactLimits,
    gguf::{
        placement::Axis,
        test_support::{GgufBuilder, counting, tiny_decoder},
    },
};

/// Translates a file, which stays in the returned folder.
fn import(builder: &GgufBuilder) -> (tempfile::TempDir, GgufImport) {
    let (folder, model) = builder.open();
    let import = GgufImport::new(&model, &ArtifactLimits::default()).unwrap();
    (folder, import)
}

/// Reads one tensor with a new reader.
fn read(import: &GgufImport, name: &str) -> Result<Vec<u8>> {
    GgufReader::default().read(import, name, |_| {})
}

/// Interprets little-endian F32 values.
fn floats(bytes: &[u8]) -> Vec<f32> {
    let (values, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty());
    values.iter().copied().map(f32::from_le_bytes).collect()
}

/// A recipe with one part, for the functions that only look at sizes.
fn recipe(dtype: TensorDType, tensor_type: GgufTensorType, axes: &[Axis]) -> (Recipe, Part) {
    let part = Part {
        stored: 0,
        file: 0,
        position: 0,
        tensor_type,
        placement: Placement::new(0, axes).unwrap(),
    };
    let recipe = Recipe {
        shape: vec![part.placement.elements()],
        dtype,
        change: ValueChange::None,
        parts: vec![part.clone()],
    };
    (recipe, part)
}

/// A tensor in its original order is returned as it is stored.
#[test]
fn unchanged_tensors_are_copied() {
    let (_folder, import) = import(&tiny_decoder("llama"));
    let found = floats(&read(&import, "model.embed_tokens.weight").unwrap());
    assert_eq!(found, counting(0, 16 * 8));
    assert_eq!(import.scratch_bytes("model.embed_tokens.weight"), 0);
    // The queries of two heads of width four, the rows of each interleaved.
    let query = floats(&read(&import, "model.layers.0.self_attn.q_proj.weight").unwrap());
    let stored = counting(97 * 2, 64);
    for (row, from) in [0, 2, 1, 3, 4, 6, 5, 7].into_iter().enumerate() {
        assert_eq!(query[row * 8..][..8], stored[from * 8..][..8], "row {row}");
    }
    assert_eq!(
        import.scratch_bytes("model.layers.0.self_attn.q_proj.weight"),
        4 * 64
    );
}

/// Stored blocks and shifted norms are computed, plain half precision is not.
#[test]
fn changed_and_quantized_values_are_computed() {
    let mut blocks = Vec::new();
    for scale in [0x3c00_u16, 0xc000] {
        blocks.extend(scale.to_le_bytes());
        blocks.extend((0..32).map(|value: i8| (value - 16) as u8));
    }
    let halves = [1.5_f32, 0.25, -1.0, 2.0, 1.0, 1.0, 1.0, 0.5];
    let builder = tiny_decoder("gemma2")
        .without("blk.0.ffn_down.weight")
        .without("blk.0.attn_output.weight")
        .without("output_norm.weight")
        .tensor(
            "blk.0.attn_output.weight",
            &[2, 32],
            GgufTensorType::Q8_0,
            blocks,
        )
        .tensor(
            "output_norm.weight",
            &[8],
            GgufTensorType::F16,
            halves
                .iter()
                .flat_map(|&value| burn::tensor::f16::from_f32(value).to_le_bytes())
                .collect(),
        );
    let (_folder, import) = import(&builder);
    let name = "model.layers.0.self_attn.o_proj.weight";
    let expected: Vec<f32> = [1.0_f32, -2.0]
        .into_iter()
        .flat_map(|scale| (-16_i8..16).map(move |value| scale * f32::from(value)))
        .collect();
    assert_eq!(floats(&read(&import, name).unwrap()), expected);
    assert_eq!(import.scratch_bytes(name), 2 * 34);
    let norm = floats(&read(&import, "model.norm.weight").unwrap());
    assert_eq!(norm, halves.map(|value| value - 1.0));
    assert_eq!(import.scratch_bytes("model.norm.weight"), 2 * 8);
    assert_eq!(import.scratch_bytes("absent"), 0);
}

/// Half precision that only moves is returned without a conversion.
#[test]
fn reordered_half_precision_keeps_its_bits() {
    let values: Vec<_> = (0..64_u16)
        .flat_map(|bits| (0x3c00 + bits).to_le_bytes())
        .collect();
    let builder = tiny_decoder("llama").without("blk.1.attn_q.weight").tensor(
        "blk.1.attn_q.weight",
        &[8, 8],
        GgufTensorType::F16,
        values.clone(),
    );
    let (_folder, import) = import(&builder);
    let name = "model.layers.1.self_attn.q_proj.weight";
    let found = read(&import, name).unwrap();
    for (row, from) in [0, 2, 1, 3, 4, 6, 5, 7].into_iter().enumerate() {
        assert_eq!(found[row * 16..][..16], values[from * 16..][..16]);
    }
    assert_eq!(import.scratch_bytes(name), 2 * 64);
}

/// One reader keeps its file open, and reports every opening.
#[test]
fn files_are_opened_once_and_checked_again() {
    let (folder, import) = import(&tiny_decoder("llama"));
    let mut reader = GgufReader::default();
    let mut opened = Vec::new();
    for name in ["model.norm.weight", "model.embed_tokens.weight"] {
        reader
            .read(&import, name, |file| opened.push(file.to_owned()))
            .unwrap();
    }
    assert_eq!(opened, ["model.gguf"]);
    reader.close();
    reader
        .read(&import, "model.norm.weight", |file| {
            opened.push(file.to_owned())
        })
        .unwrap();
    assert_eq!(opened.len(), 2);

    let absent = read(&import, "blk.0.attn_q.weight").unwrap_err();
    assert!(absent.to_string().contains("no such tensor"), "{absent}");

    // Another file under the same name is not the one that was translated.
    let path = folder.path().join("model.gguf");
    let other = tiny_decoder("llama").u32("general.file_type", 0).build();
    fs::write(&path, other).unwrap();
    let changed = read(&import, "model.norm.weight").unwrap_err();
    assert!(
        matches!(changed, CheckpointError::ArtifactChanged { .. }),
        "{changed}"
    );
    fs::remove_file(&path).unwrap();
    assert!(read(&import, "model.norm.weight").is_err());
}

/// A type that cannot be decoded is an error when it is read, too.
#[test]
fn undecodable_tensors_are_refused() {
    let builder =
        tiny_decoder("llama").tensor("unknown.weight", &[256], GgufTensorType::TQ2_0, vec![0; 66]);
    let (_folder, import) = import(&builder);
    let error = read(&import, "unknown.weight").unwrap_err().to_string();
    assert!(
        error.contains("`unknown.weight` is stored as tq2_0"),
        "{error}"
    );
}

/// Tensors larger than a chunk are read in several steps.
#[test]
fn large_tensors_are_read_in_chunks() {
    // One chunk holds 4 Mi elements; the tensor has a few rows more.
    let (rows, columns) = (4104_u64, 1024_u64);
    let elements = (rows * columns) as usize;
    assert!(elements as u64 > CHUNK_ELEMENTS);
    let stored: Vec<u8> = (0..elements as u32)
        .flat_map(|index| (index as f32).to_le_bytes())
        .collect();
    let builder = GgufBuilder::new()
        .string("general.architecture", "llama")
        .tensor("a", &[rows, columns], GgufTensorType::F32, stored.clone());
    let (_folder, model) = builder.open();
    let tensor = model.tensor("a").unwrap();
    for (change, axes) in [
        (
            ValueChange::None,
            [Axis::new(rows, columns), Axis::new(columns, 1)],
        ),
        (
            ValueChange::None,
            [Axis::new(rows, 1), Axis::new(columns, rows)],
        ),
        (
            ValueChange::SubtractOne,
            [Axis::new(rows, 1), Axis::new(columns, rows)],
        ),
        (
            ValueChange::SubtractOne,
            [Axis::new(rows, columns), Axis::new(columns, 1)],
        ),
    ] {
        let part = Part {
            stored: 0,
            file: 0,
            position: tensor.file_offset,
            tensor_type: GgufTensorType::F32,
            placement: Placement::new(0, &axes).unwrap(),
        };
        let recipe = Recipe {
            shape: vec![rows, columns],
            dtype: TensorDType::F32,
            change,
            parts: Vec::new(),
        };
        let import = GgufImport::from_parts(&model, recipe.clone(), part.clone());
        let found = floats(&read(&import, "original").unwrap());
        for index in (0..elements).step_by(997).chain([elements - 1]) {
            let expected = change.restore(index as f32);
            let target = part.placement.target(index as u64) as usize;
            assert_eq!(found[target], expected, "{change:?} {index}");
        }
    }
}

/// Memory for scratch buffers is bounded by a chunk.
#[test]
fn scratch_memory_is_bounded() {
    let many = 1 << 30;
    let steps = |axes: &[Axis], kind| {
        let (recipe, part) = recipe(TensorDType::F32, kind, axes);
        let steps = Steps::new(&recipe, &part);
        (steps.decode, steps.chunk)
    };
    assert_eq!(
        steps(&[Axis::new(many, 1)], GgufTensorType::F32),
        (false, CHUNK_ELEMENTS)
    );
    assert_eq!(
        steps(&[Axis::new(many, 1)], GgufTensorType::Q4_K),
        (true, CHUNK_ELEMENTS)
    );
    // Whole experts of three million elements, one at a time: the transposed
    // gate matrices of eight experts in every second column of the joint ones.
    let (width, inputs) = (1 << 10, 3 << 10);
    let expert = width * inputs;
    let gates = [
        Axis::new(8, 2 * expert),
        Axis::new(width, 2),
        Axis::new(inputs, 2 * width),
    ];
    assert_eq!(steps(&gates, GgufTensorType::Q4_0), (true, expert));
}

/// Impossible allocations are errors.
#[test]
fn impossible_allocations_are_errors() {
    assert_eq!(zeros(3, "test").unwrap(), [0; 3]);
    assert!(matches!(
        zeros(u64::MAX, "test"),
        Err(CheckpointError::AllocationFailed { .. })
    ));
    let mut buffer = vec![1; 4];
    resize(&mut buffer, 2).unwrap();
    assert_eq!(buffer, [1; 2]);
    assert!(resize(&mut buffer, usize::MAX).is_err());
}

/// Worker threads change the same values as one thread.
#[test]
fn many_values_are_restored_in_parallel() {
    let values: Vec<f32> = (0..3 * PARALLEL_MIN_ELEMENTS + 5)
        .map(|index| 1.0 + index as f32 / 1024.0)
        .collect();
    let mut bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let before = bytes.clone();
    restore(ValueChange::None, &mut bytes);
    assert_eq!(bytes, before);
    restore(ValueChange::SubtractOne, &mut bytes);
    let expected: Vec<_> = values.iter().map(|value| value - 1.0).collect();
    assert_eq!(floats(&bytes), expected);
}

proptest! {
    /// A chunk consists of whole blocks and, if they fit, of whole outer parts.
    #[test]
    fn chunks_consist_of_whole_blocks(
        per_outer in prop_oneof![0_u64..5000, any::<u64>()],
        kind in 0_usize..64,
    ) {
        let kinds: Vec<_> = GgufTensorType::all().collect();
        let block = kinds[kind % kinds.len()].block_elements();
        let chunk = chunk_elements(per_outer, block);
        prop_assert!(chunk > 0 && chunk <= MAX_CHUNK_ELEMENTS);
        prop_assert!(chunk.is_multiple_of(block));
        let fits = (1..=MAX_CHUNK_ELEMENTS).contains(&per_outer) && per_outer.is_multiple_of(block);
        prop_assert!(!fits || chunk.is_multiple_of(per_outer));
    }
}
