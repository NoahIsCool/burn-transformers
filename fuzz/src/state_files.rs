//! Damaged decode-state files against the loading contract.
//!
//! [`TensorDecodeState::load`] reads files it does not trust. The harness
//! saves a small state, damages the bytes, and offers them to a receiving
//! state that already holds other tokens. Whatever the damage:
//!
//! - loading never panics and never allocates beyond the two states;
//! - a rejected file leaves the receiver byte for byte as it was;
//! - an accepted file is valid for the official `safetensors` 0.7 parser too,
//!   gives lengths within the capacity, and saves to a file that loads again;
//! - an undamaged file loads into the same geometry and nowhere else.
//!
//! # Byte layout
//!
//! Two geometries (six bytes each, see [`Geometry::decode`]) for the saved and
//! the receiving state, where a flag byte below 192 makes the second equal to
//! the first; one length byte per row and state; one mode byte. Mode 0 uses
//! the remaining input as the whole file. Every other mode applies up to eight
//! edits of four bytes (kind, two position bytes, value) to the valid file and
//! then, for odd modes, rewrites the header-length prefix to match the header,
//! so that damage inside the JSON reaches the checks behind the framing.

use std::{io::Cursor, num::NonZeroUsize};

use burn::backend::Flex;
use burn::tensor::{DType, Tensor};
use safetensors::SafeTensors;
use transformers::cache::{
    CacheConfig, KvCacheStorage, NativeKvCacheSpec, RecurrentStateSpec, TensorDecodeState,
};

use crate::Bytes;

/// Host backend of both states.
type Backend = Flex<f32, i32>;

/// Model identity of every file.
const MODEL: &str = "fuzz@0";

/// Bytes that JSON edits prefer: structure, digits, and escapes.
const JSON_BYTES: [u8; 16] = *b"{}[]\",:\\0195-e x";

/// Allocation of one state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Geometry {
    /// Batch rows, one to three.
    rows: usize,
    /// Tokens per row, one to eight.
    capacity: usize,
    /// Storage mode of the only attention group.
    storage: KvCacheStorage,
    /// Ring width, at most the capacity; meaningless for full storage.
    window: usize,
    /// Whether the group stores latents instead of keys and values.
    latent: bool,
    /// Whether there is a recurrent group.
    recurrent: bool,
}

impl Geometry {
    /// Reads rows, capacity, storage, window, and two flags, one byte each.
    fn decode(bytes: &mut Bytes<'_>) -> Self {
        let rows = bytes.below(3) + 1;
        let capacity = bytes.below(8) + 1;
        let storage = bytes.pick(&[
            KvCacheStorage::Full,
            KvCacheStorage::SlidingRing,
            KvCacheStorage::MirroredSlidingRing,
        ]);
        let window = match (bytes.below(capacity) + 1, storage) {
            // Full storage has no width, so equal geometries compare equal.
            (_, KvCacheStorage::Full) => capacity,
            (window, _) => window,
        };
        Self {
            rows,
            capacity,
            storage,
            window,
            latent: bytes.flag(),
            recurrent: bytes.flag(),
        }
    }

    /// Allocates an empty state.
    fn allocate(self) -> TensorDecodeState<Backend> {
        let config = CacheConfig::new(self.rows, self.capacity).expect("nonzero");
        let mut state = TensorDecodeState::with_config(config, &Default::default());
        let mut spec = if self.latent {
            NativeKvCacheSpec::latent(1, 2, self.storage, DType::F32)
        } else {
            NativeKvCacheSpec::new(1, 1, 2, self.storage, DType::F32)
        }
        .expect("geometry");
        if self.storage != KvCacheStorage::Full {
            spec = spec.with_sliding_window(NonZeroUsize::new(self.window).expect("nonzero"));
        }
        state.main_mut().add_native_kv(spec).expect("group");
        if self.recurrent {
            let spec = RecurrentStateSpec::new(1, 1, 1, 1, 1, 1, DType::F32).expect("geometry");
            state.main_mut().add_recurrent(spec).expect("group");
        }
        state
    }

    /// Allocates a state whose rows hold up to `capacity` tokens of distinct values.
    fn filled(self, bytes: &mut Bytes<'_>) -> TensorDecodeState<Backend> {
        let mut state = self.allocate();
        let counts: Vec<usize> = (0..self.rows)
            .map(|_| bytes.below(self.capacity + 1))
            .collect();
        let block = counts.iter().copied().max().unwrap_or(0).max(1);
        let values = |shape: [usize; 4]| {
            let elements = shape.iter().product::<usize>() as i64;
            Tensor::<Backend, 1, burn::tensor::Int>::arange(1..elements + 1, &Default::default())
                .float()
                .reshape(shape)
        };
        let mut step = state.step(&counts).expect("counts");
        if self.latent {
            let latents = values([self.rows, 1, block, 2]).squeeze_dim::<3>(1);
            step.push_latent_batch(0, 0, latents);
        } else {
            let keys = values([self.rows, 1, block, 2]);
            step.push_kv_batch(0, 0, keys.clone(), keys.neg());
        }
        if self.recurrent {
            let matrix = values([self.rows, 1, 1, 1]);
            step.push_recurrent_batch(0, 0, matrix.clone(), matrix.squeeze_dim::<3>(3));
        }
        state.publish_step(step).expect("fits the capacity");
        state
    }
}

/// Saves a state to memory.
fn saved(state: &TensorDecodeState<Backend>) -> Vec<u8> {
    let mut bytes = Vec::new();
    state.write_to(&mut bytes, MODEL).expect("a settled state");
    bytes
}

/// Applies one edit of four input bytes.
fn damage(file: &mut Vec<u8>, bytes: &mut Bytes<'_>) {
    let kind = bytes.byte();
    let position = usize::from(bytes.byte()) << 8 | usize::from(bytes.byte());
    let value = bytes.byte();
    let position = position % (file.len() + 1);
    match kind % 6 {
        0 if position < file.len() => file[position] = value,
        1 if position < file.len() => {
            file[position] = JSON_BYTES[usize::from(value) % JSON_BYTES.len()];
        }
        2 => file.insert(position, value),
        3 => file.insert(position, JSON_BYTES[usize::from(value) % JSON_BYTES.len()]),
        4 if position < file.len() => {
            file.remove(position);
        }
        5 => file.truncate(position),
        _ => {}
    }
}

/// Makes the length prefix cover the bytes up to the last `}` before the data.
fn repair_prefix(file: &mut [u8], data_bytes: usize) {
    if let Some(header) = file.len().checked_sub(8 + data_bytes) {
        file[..8].copy_from_slice(&(header as u64).to_le_bytes());
    }
}

/// Runs one case; returns whether the receiver accepted the file.
pub fn exercise(input: &[u8]) -> bool {
    let mut bytes = Bytes::new(input);
    let source = Geometry::decode(&mut bytes);
    let other = Geometry::decode(&mut bytes);
    let target = if bytes.byte() < 192 { source } else { other };
    let original = saved(&source.filled(&mut bytes));
    let mut receiver = target.filled(&mut bytes);
    let before = saved(&receiver);

    let mode = bytes.byte();
    let mut file = original.clone();
    if mode == 0 {
        file = bytes.take(crate::MAX_INPUT_BYTES).to_vec();
    } else {
        let header = u64::from_le_bytes(original[..8].try_into().expect("prefix")) as usize;
        for _ in 0..mode.div_ceil(2) % 9 {
            damage(&mut file, &mut bytes);
        }
        if mode % 2 == 1 {
            repair_prefix(&mut file, original.len() - 8 - header);
        }
    }

    let accepted = receiver.read_from(Cursor::new(&file), MODEL).is_ok();
    let after = saved(&receiver);
    if accepted {
        assert!(SafeTensors::deserialize(&file).is_ok());
        assert_eq!(source, target, "a file loaded into another geometry");
        assert!(receiver.lengths().iter().all(|&n| n <= target.capacity));
        let mut again = target.allocate();
        again
            .read_from(Cursor::new(&after), MODEL)
            .expect("a saved state loads");
        assert_eq!(saved(&again), after);
    } else {
        assert_eq!(after, before, "a rejected file changed the state");
    }
    if file == original {
        assert_eq!(accepted, source == target);
        assert!(!accepted || after == original);
    }
    accepted
}

#[cfg(test)]
#[path = "state_files_tests.rs"]
mod tests;
