//! Reading and assembling the original tensors of an import.
//!
//! Each part of a tensor is read by position in chunks of whole blocks. A
//! chunk is decoded by all processors and its elements are written to their
//! places, so that besides the finished tensor only one chunk of stored bytes
//! and, for parts that are out of order, one chunk of decoded values are in
//! memory. Parts that need neither step are read directly into the tensor.

use super::{
    GgufError, GgufImport, GgufTensorType,
    architecture::ValueChange,
    decode::decode_blocks,
    import::{Part, Recipe},
    model::{PayloadReader, gguf_error},
    placement::{Placement, scatter},
};
use crate::checkpoint::{CheckpointError, Result, TensorDType};

/// Elements that are normally handled at a time: 16 MiB of F32.
const CHUNK_ELEMENTS: u64 = 1 << 22;

/// Largest chunk that is chosen so that it ends with a value of the slowest
/// digit of a placement, which lets worker threads share it.
const MAX_CHUNK_ELEMENTS: u64 = 4 * CHUNK_ELEMENTS;

/// Fewest elements worth a second worker thread when values are changed.
const PARALLEL_MIN_ELEMENTS: usize = 1 << 16;

/// Reads original tensors, keeping one file open and its buffers allocated.
#[derive(Default)]
pub(crate) struct GgufReader {
    /// Access to the files.
    files: PayloadReader,
    /// Stored bytes of the current chunk.
    raw: Vec<u8>,
    /// Decoded values of the current chunk.
    decoded: Vec<u8>,
}

impl GgufReader {
    /// Returns the little-endian values of one original tensor.
    ///
    /// Calls `opened` with the name of every file that had to be opened.
    pub(crate) fn read(
        &mut self,
        import: &GgufImport,
        name: &str,
        mut opened: impl FnMut(&str),
    ) -> Result<Vec<u8>> {
        let recipe = import
            .recipe(name)
            .ok_or_else(|| CheckpointError::PlanManifestMismatch {
                tensor: name.to_owned(),
                reason: "the GGUF import has no such tensor".into(),
            })?;
        let bytes = recipe.dtype.tensor_storage_bytes(&recipe.shape)?;
        let mut output = zeros(bytes, "allocating one imported tensor")?;
        for part in &recipe.parts {
            self.read_part(import, recipe, part, &mut output, &mut opened)?;
        }
        Ok(output)
    }

    /// Closes the open file and frees the buffers.
    pub(crate) fn close(&mut self) {
        *self = Self::default();
    }

    /// Writes the elements of one part to their places.
    fn read_part(
        &mut self,
        import: &GgufImport,
        recipe: &Recipe,
        part: &Part,
        output: &mut [u8],
        opened: &mut impl FnMut(&str),
    ) -> Result<()> {
        let file = &import.files()[part.file];
        let kind = part.tensor_type;
        if !kind.decodes() {
            return Err(gguf_error(
                &file.path,
                GgufError::UnsupportedTensorType {
                    tensor: import.stored_name(part).to_owned(),
                    tensor_type: kind,
                    supported: GgufTensorType::decodable_names(),
                },
            ));
        }
        let width = scalar_bytes(recipe.dtype);
        let steps = Steps::new(recipe, part);
        let contiguous = part.placement.contiguous_offset();
        let elements = part.placement.elements();
        let (mut first, mut position) = (0, part.position);
        while first < elements {
            let count = steps.chunk.min(elements - first);
            let stored = (count / kind.block_elements() * kind.block_bytes()) as usize;
            // The target of the chunk if it stays in order.
            let target = contiguous.map(|offset| {
                let start = (offset + first) as usize * width;
                start..start + count as usize * width
            });
            let mut read = |target: &mut [u8]| -> Result<()> {
                if self.files.read(import.root(), file, position, target)? {
                    opened(&file.relative_path);
                }
                Ok(())
            };
            match target {
                Some(target) if !steps.decode => read(&mut output[target])?,
                Some(target) => {
                    resize(&mut self.raw, stored)?;
                    read(&mut self.raw)?;
                    decode_blocks(kind, &self.raw, &mut output[target.clone()]);
                    restore(recipe.change, &mut output[target]);
                }
                None if !steps.decode => {
                    resize(&mut self.raw, stored)?;
                    read(&mut self.raw)?;
                    place(&part.placement, first, &self.raw, output, width);
                }
                None => {
                    resize(&mut self.raw, stored)?;
                    resize(&mut self.decoded, count as usize * width)?;
                    read(&mut self.raw)?;
                    decode_blocks(kind, &self.raw, &mut self.decoded);
                    restore(recipe.change, &mut self.decoded);
                    place(&part.placement, first, &self.decoded, output, width);
                }
            }
            first += count;
            position += stored as u64;
        }
        Ok(())
    }
}

impl GgufImport {
    /// Returns the bytes that reading a tensor needs besides its result.
    pub(crate) fn scratch_bytes(&self, name: &str) -> u64 {
        let Some(recipe) = self.recipe(name) else {
            return 0;
        };
        let part_bytes = |part: &Part| {
            let steps = Steps::new(recipe, part);
            let count = steps.chunk.min(part.placement.elements());
            let kind = part.tensor_type;
            let ordered = part.placement.contiguous_offset().is_some();
            let raw = count / kind.block_elements() * kind.block_bytes();
            let decoded = count * scalar_bytes(recipe.dtype) as u64;
            match (steps.decode, ordered) {
                (false, true) => 0,
                (true, true) | (false, false) => raw,
                (true, false) => raw + decoded,
            }
        };
        recipe.parts.iter().map(part_bytes).max().unwrap_or(0)
    }
}

/// How a part is processed.
struct Steps {
    /// Whether the stored bytes differ from the values to be served.
    decode: bool,
    /// Elements handled at a time.
    chunk: u64,
}

impl Steps {
    /// Chooses the steps for one part of a tensor.
    fn new(recipe: &Recipe, part: &Part) -> Self {
        let served = match recipe.dtype {
            TensorDType::F16 => GgufTensorType::F16,
            TensorDType::BF16 => GgufTensorType::BF16,
            TensorDType::F64 => GgufTensorType::F64,
            _ => GgufTensorType::F32,
        };
        Self {
            decode: part.tensor_type != served || recipe.change != ValueChange::None,
            chunk: chunk_elements(
                part.placement.elements_per_outer(),
                part.tensor_type.block_elements(),
            ),
        }
    }
}

/// Returns how many elements are read at a time.
///
/// The number is a multiple of the block length. If the elements of one value
/// of the slowest digit are not too many, it is also a multiple of those.
fn chunk_elements(per_outer: u64, block_elements: u64) -> u64 {
    let divisible = per_outer != 0 && per_outer.is_multiple_of(block_elements);
    if !divisible || per_outer > MAX_CHUNK_ELEMENTS {
        return CHUNK_ELEMENTS;
    }
    (CHUNK_ELEMENTS / per_outer).max(1) * per_outer
}

/// Bytes of one value of a dtype that an import serves.
const fn scalar_bytes(dtype: TensorDType) -> usize {
    match dtype {
        TensorDType::F16 | TensorDType::BF16 => 2,
        TensorDType::F64 => 8,
        _ => 4,
    }
}

/// Allocates zeroed bytes, reporting failure as an error.
fn zeros(bytes: u64, context: &'static str) -> Result<Vec<u8>> {
    let mut buffer = Vec::new();
    usize::try_from(bytes)
        .ok()
        .filter(|&length| buffer.try_reserve_exact(length).is_ok())
        .map(|length| buffer.resize(length, 0))
        .ok_or(CheckpointError::AllocationFailed { bytes, context })?;
    Ok(buffer)
}

/// Sets the length of a buffer, reporting failure to allocate as an error.
fn resize(buffer: &mut Vec<u8>, length: usize) -> Result<()> {
    let additional = length.saturating_sub(buffer.len());
    buffer
        .try_reserve_exact(additional)
        .map_err(|_| CheckpointError::AllocationFailed {
            bytes: length as u64,
            context: "allocating a buffer for GGUF blocks",
        })?;
    buffer.resize(length, 0);
    Ok(())
}

/// Undoes a change of F32 values in place.
fn restore(change: ValueChange, values: &mut [u8]) {
    if change == ValueChange::None {
        return;
    }
    let (values, _) = values.as_chunks_mut::<4>();
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let per_thread = values.len().div_ceil(threads).max(PARALLEL_MIN_ELEMENTS);
    let restore = |values: &mut [[u8; 4]]| {
        for value in values {
            *value = change.restore(f32::from_le_bytes(*value)).to_le_bytes();
        }
    };
    if values.len() <= per_thread {
        return restore(values);
    }
    std::thread::scope(|scope| {
        for values in values.chunks_mut(per_thread) {
            scope.spawn(move || restore(values));
        }
    });
}

/// Writes elements `first..` of a run to their places in the tensor.
fn place(placement: &Placement, first: u64, source: &[u8], target: &mut [u8], width: usize) {
    match width {
        2 => scatter(
            placement,
            first,
            source.as_chunks::<2>().0,
            target.as_chunks_mut::<2>().0,
        ),
        8 => scatter(
            placement,
            first,
            source.as_chunks::<8>().0,
            target.as_chunks_mut::<8>().0,
        ),
        _ => scatter(
            placement,
            first,
            source.as_chunks::<4>().0,
            target.as_chunks_mut::<4>().0,
        ),
    }
}

#[cfg(test)]
#[path = "source_tests.rs"]
mod tests;
