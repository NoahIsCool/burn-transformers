//! What a saved state contains, what a loading state refuses, and exact continuation.
//!
//! Random histories are saved and loaded in `state_model_tests.rs`; the byte
//! format itself is tested in `cache/state_file_tests.rs`.

use std::io::Cursor;

use burn::backend::Flex;
use burn::tensor::{DType, Tensor, TensorData};
use core::num::NonZeroUsize;
use safetensors::SafeTensors;

use super::*;
use crate::cache::{CacheConfig, NativeKvCacheSpec, RecurrentStateSpec};

/// Deterministic host backend for exact comparisons.
type TestBackend = Flex<f32, i32>;
/// The state under test.
type State = TensorDecodeState<TestBackend>;

/// Model identity of every file here.
const MODEL: &str = "model@revision";

/// A one-layer, two-head group of width one.
fn spec(storage: KvCacheStorage, window: usize) -> NativeKvCacheSpec {
    let spec = NativeKvCacheSpec::new(1, 2, 1, storage, DType::F32).expect("geometry");
    match storage {
        KvCacheStorage::Full => spec,
        _ => spec.with_sliding_window(NonZeroUsize::new(window).expect("window")),
    }
}

/// One recurrent layer with a `1 x 2` matrix and one channel of width one.
fn recurrent() -> RecurrentStateSpec {
    RecurrentStateSpec::new(1, 1, 1, 2, 1, 1, DType::F32).expect("geometry")
}

/// Parts of a state that a test may vary.
#[derive(Clone, Copy)]
struct Parts {
    /// Rows.
    rows: usize,
    /// Tokens per row.
    capacity: usize,
    /// The main bank's first group.
    main: NativeKvCacheSpec,
    /// Whether the main bank has a recurrent group.
    recurrent: bool,
    /// Whether there is an MTP bank with one full group.
    mtp: bool,
    /// Proposal tokens per row in every group; zero disables transactions.
    staging: usize,
}

/// Two rows of eight tokens: a ring of three slots, a recurrent layer, and an MTP bank.
const fn parts(main: NativeKvCacheSpec) -> Parts {
    Parts {
        rows: 2,
        capacity: 8,
        main,
        recurrent: true,
        mtp: true,
        staging: 0,
    }
}

/// Allocates an empty state.
fn state(parts: Parts) -> State {
    let config = CacheConfig::new(parts.rows, parts.capacity).expect("config");
    let mut state = State::with_config(config, &Default::default());
    let main = state.main_mut();
    main.add_native_kv(parts.main.with_staging_capacity(parts.staging))
        .expect("group");
    if parts.recurrent {
        main.add_recurrent(recurrent().with_staging_capacity(parts.staging))
            .expect("group");
    }
    if parts.mtp {
        let mtp = state.enable_mtp().expect("MTP bank");
        mtp.add_native_kv(spec(KvCacheStorage::Full, 0).with_staging_capacity(parts.staging))
            .expect("group");
    }
    state
}

/// A state of the default geometry.
fn ring_state() -> State {
    state(parts(spec(KvCacheStorage::SlidingRing, 3)))
}

/// Appends `counts` tokens whose entries are `100 * row + 10 * head + position`.
fn append(state: &mut State, bank: StepBank, counts: [usize; 2]) {
    let block = counts.into_iter().max().unwrap_or(0).max(1);
    let (lengths, mut step) = match bank {
        StepBank::Main => (state.lengths().to_vec(), state.step(&counts)),
        StepBank::Mtp => (
            state.mtp_lengths().expect("MTP bank").to_vec(),
            state.mtp_step(&counts),
        ),
    };
    let step = step.as_mut().expect("step");
    let entries = |sign: f32| {
        let mut data = Vec::new();
        for (row, length) in lengths.iter().enumerate() {
            for head in 0..2 {
                for column in 0..block {
                    data.push(sign * (100 * row + 10 * head + length + column) as f32);
                }
            }
        }
        Tensor::from_data(TensorData::new(data, [2, 2, block, 1]), &Default::default())
    };
    step.push_kv_batch(0, 0, entries(1.0), entries(-1.0));
    if bank == StepBank::Main && state.main().recurrent_count() == 1 {
        for (row, &count) in counts.iter().enumerate() {
            if count > 0 {
                let last = (100 * row + lengths[row] + count) as f32;
                step.push_recurrent_row(
                    0,
                    0,
                    row,
                    Tensor::from_data([[[[last, -last]]]], &Default::default()),
                    Tensor::from_data([[[last / 2.0]]], &Default::default()),
                );
            }
        }
    }
    let step = match bank {
        StepBank::Main => core::mem::replace(step, state.step(&[0, 0]).expect("step")),
        StepBank::Mtp => core::mem::replace(step, state.mtp_step(&[0, 0]).expect("step")),
    };
    state.publish_step(step).expect("publish");
}

/// The default state after five and zero main tokens, and two and zero MTP tokens.
fn filled() -> State {
    let mut state = ring_state();
    append(&mut state, StepBank::Main, [5, 0]);
    append(&mut state, StepBank::Mtp, [2, 0]);
    state
}

/// Saves a state to memory.
fn saved(state: &State) -> Vec<u8> {
    let mut bytes = Vec::new();
    state.write_to(&mut bytes, MODEL).expect("save");
    bytes
}

/// Loads a state from memory.
fn load(state: &mut State, bytes: &[u8]) -> Result<(), StateFileError> {
    state.read_from(Cursor::new(bytes), MODEL)
}

/// Replaces the first occurrence of `from` in the JSON header by `to` of equal length.
fn edited(bytes: &[u8], from: &str, to: &str) -> Vec<u8> {
    assert_eq!(from.len(), to.len());
    let position = bytes
        .windows(from.len())
        .position(|window| window == from.as_bytes())
        .unwrap_or_else(|| panic!("{from} is not in the file"));
    let mut edited = bytes.to_vec();
    edited[position..position + from.len()].copy_from_slice(to.as_bytes());
    edited
}

/// Only used positions are stored, in chronological order whatever the ring layout.
#[test]
fn files_hold_the_retained_tokens_in_order() {
    for storage in [
        KvCacheStorage::SlidingRing,
        KvCacheStorage::MirroredSlidingRing,
    ] {
        let mut state = state(parts(spec(storage, 3)));
        append(&mut state, StepBank::Main, [5, 0]);
        append(&mut state, StepBank::Mtp, [2, 0]);
        let bytes = saved(&state);
        let file = SafeTensors::deserialize(&bytes).expect("valid SafeTensors");
        let mut names = file.names();
        names.sort_unstable();
        assert_eq!(
            names,
            [
                "main.kv.0.0.keys.0",
                "main.kv.0.0.values.0",
                "main.recurrent.0.0.convolution.0",
                "main.recurrent.0.0.matrix.0",
                "mtp.kv.0.0.keys.0",
                "mtp.kv.0.0.values.0",
            ]
        );
        let values = |name: &str| {
            let tensor = file.tensor(name).expect("tensor");
            let values: Vec<f32> = tensor
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&bytes| f32::from_le_bytes(bytes))
                .collect();
            (tensor.shape().to_vec(), values)
        };
        // Five tokens in a ring of three: positions 2, 3, 4 of both heads.
        assert_eq!(
            values("main.kv.0.0.keys.0"),
            (vec![2, 3, 1], vec![2.0, 3.0, 4.0, 12.0, 13.0, 14.0])
        );
        assert_eq!(
            values("mtp.kv.0.0.values.0"),
            (vec![2, 2, 1], vec![-0.0, -1.0, -10.0, -11.0])
        );
        assert_eq!(
            values("main.recurrent.0.0.matrix.0"),
            (vec![1, 1, 2], vec![5.0, -5.0])
        );
        assert_eq!(
            values("main.recurrent.0.0.convolution.0"),
            (vec![1, 1], vec![2.5])
        );
    }
}

/// A loaded state replaces old contents completely and continues like the saved one.
#[test]
fn a_loaded_state_continues_like_the_saved_one() {
    let mut original = filled();
    let bytes = saved(&original);
    let mut restored = ring_state();
    append(&mut restored, StepBank::Main, [2, 7]);
    append(&mut restored, StepBank::Mtp, [1, 3]);
    load(&mut restored, &bytes).expect("load");
    assert_eq!(restored.lengths(), &[5, 0]);
    assert_eq!(restored.mtp_lengths(), Some([2, 0].as_slice()));
    assert_eq!(saved(&restored), bytes);
    for state in [&mut original, &mut restored] {
        append(state, StepBank::Main, [1, 2]);
        append(state, StepBank::Mtp, [1, 1]);
    }
    assert_eq!(saved(&restored), saved(&original));
    // Loading an empty state empties the rows and unlocks the topology again.
    load(&mut restored, &saved(&ring_state())).expect("load");
    assert_eq!(restored.lengths(), &[0, 0]);
    let group = spec(KvCacheStorage::Full, 0);
    assert!(restored.main_mut().add_native_kv(group).is_ok());
}

/// Half-precision bits survive unchanged, latents included.
#[test]
fn half_precision_latents_keep_their_bits() {
    let latent =
        NativeKvCacheSpec::latent(1, 3, KvCacheStorage::Full, DType::F16).expect("geometry");
    let parts = Parts {
        rows: 1,
        recurrent: false,
        mtp: false,
        ..parts(latent)
    };
    let mut original = state(parts);
    let mut step = original.step(&[2]).expect("step");
    let values =
        [0.1, -1e-7, 65504.0, f32::INFINITY, -0.0, 0.333_33].map(burn::tensor::f16::from_f32);
    let latents = Tensor::<TestBackend, 3>::from_data(
        TensorData::new(values.to_vec(), [1, 2, 3]),
        (&Default::default(), DType::F16),
    );
    step.push_latent_batch(0, 0, latents);
    original.publish_step(step).expect("publish");
    let bytes = saved(&original);
    let mut restored = state(parts);
    load(&mut restored, &bytes).expect("load");
    let read = restored
        .read_kv(StepBank::Main, 0, 0, 0)
        .expect("read")
        .materialize_latent()
        .expect("latents");
    let read = read.into_data().to_vec::<burn::tensor::f16>().expect("F16");
    assert_eq!(read.map_bits(), values.to_vec().map_bits());
}

/// Bit patterns of half-precision values.
trait MapBits {
    /// Returns every element's bits.
    fn map_bits(&self) -> Vec<u16>;
}

impl MapBits for Vec<burn::tensor::f16> {
    /// Returns the bits in order.
    fn map_bits(&self) -> Vec<u16> {
        self.iter().map(|value| value.to_bits()).collect()
    }
}

/// Every geometry difference is refused by name and leaves the state as it was.
#[test]
fn files_of_another_geometry_are_refused_by_field() {
    let bytes = saved(&filled());
    let ring = spec(KvCacheStorage::SlidingRing, 3);
    let default = parts(ring);
    let wide = NativeKvCacheSpec::new(1, 2, 2, KvCacheStorage::SlidingRing, DType::F32)
        .expect("geometry")
        .with_sliding_window(NonZeroUsize::new(3).expect("window"));
    let half = NativeKvCacheSpec::new(1, 2, 1, KvCacheStorage::SlidingRing, DType::F16)
        .expect("geometry")
        .with_sliding_window(NonZeroUsize::new(3).expect("window"));
    for (parts, difference) in [
        (Parts { rows: 3, ..default }, "rows is 2 in the file and 3"),
        (
            Parts {
                capacity: 9,
                ..default
            },
            "capacity is 8 in the file and 9",
        ),
        (
            Parts {
                main: spec(KvCacheStorage::MirroredSlidingRing, 3),
                ..default
            },
            r#"main.kv[0].storage is "sliding_ring" in the file and "mirrored_sliding_ring""#,
        ),
        (
            Parts {
                main: spec(KvCacheStorage::SlidingRing, 4),
                ..default
            },
            "main.kv[0].window is 3 in the file and 4",
        ),
        (
            Parts {
                main: wide,
                ..default
            },
            "main.kv[0].width is 1 in the file and 2",
        ),
        (
            Parts {
                main: half,
                ..default
            },
            r#"main.kv[0].dtype is "F32" in the file and "F16""#,
        ),
        (
            Parts {
                recurrent: false,
                ..default
            },
            "the length of main.recurrent is 1 in the file and 0",
        ),
        (
            Parts {
                mtp: false,
                ..default
            },
            "and null in the state",
        ),
    ] {
        let mut receiver = state(parts);
        let error = load(&mut receiver, &bytes).expect_err(difference);
        assert!(matches!(error, StateFileError::Geometry { .. }), "{error}");
        assert!(error.to_string().contains(difference), "{error}");
        assert!(receiver.lengths().iter().all(|&length| length == 0));
    }
    // Staging holds nothing between transactions, so it need not agree.
    let staged = Parts {
        staging: 2,
        ..default
    };
    assert!(load(&mut state(staged), &bytes).is_ok());
    let mut receiver = ring_state();
    let foreign = receiver.read_from(Cursor::new(&bytes), "model@other");
    assert!(matches!(foreign, Err(StateFileError::Identity { .. })));
}

/// Lengths decide which tensors must exist, so edited lengths cannot be loaded.
#[test]
fn edited_lengths_are_refused() {
    let original = filled();
    let bytes = saved(&original);
    let mut receiver = filled();
    for (from, to, reason) in [
        (
            r#"\"lengths\":[5,0]"#,
            r#"\"lengths\":[9,0]"#,
            "invalid main lengths",
        ),
        (
            r#"\"lengths\":[5,0]"#,
            r#"\"lengths\":[509]"#,
            "invalid main lengths",
        ),
        (
            r#"\"lengths\":[5,0]"#,
            r#"\"lengths\":[0,5]"#,
            "`main.kv.0.0.keys.1` is missing",
        ),
        (
            r#"\"lengths\":[5,0]"#,
            r#"\"lengths\":[5,1]"#,
            "`main.kv.0.0.keys.1` is missing",
        ),
        (
            r#"\"lengths\":[5,0]"#,
            r#"\"lengths\":[2,0]"#,
            "[2, 3, 1] instead of F32 [2, 2, 1]",
        ),
        (
            r#"\"mtp_lengths\":[2,0]"#,
            r#"\"mtp_lengths\":[0,0]"#,
            "6 tensors, but its description needs 4",
        ),
        (
            r#"\"mtp_lengths\":[2,0]"#,
            r#"\"mtp_lengths\":null "#,
            "MTP lengths must be present",
        ),
        (r#"\"rows\":2"#, r#"\"rows\":x"#, "invalid description"),
        (
            r#"\"lengths\":[5,0]"#,
            r#"\"lengths\":[-,0]"#,
            "invalid description",
        ),
    ] {
        let error = load(&mut receiver, &edited(&bytes, from, to)).expect_err(reason);
        assert!(error.to_string().contains(reason), "{error}");
        assert_eq!(saved(&receiver), bytes, "{reason}");
    }
}

/// A source that breaks off in the middle leaves the state as it was.
#[test]
fn a_failing_reader_changes_nothing() {
    /// Reader that fails when it reaches a position.
    struct Failing<'a> {
        /// Complete file.
        bytes: Cursor<&'a [u8]>,
        /// First unreadable position.
        end: u64,
    }
    impl Read for Failing<'_> {
        /// Reads, or fails if that would reach the unreadable position.
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            if self.bytes.position() + buffer.len() as u64 > self.end {
                return Err(std::io::Error::other("the disk is gone"));
            }
            self.bytes.read(buffer)
        }
    }
    impl Seek for Failing<'_> {
        /// Seeks in the complete file.
        fn seek(&mut self, position: std::io::SeekFrom) -> std::io::Result<u64> {
            self.bytes.seek(position)
        }
    }

    let bytes = saved(&filled());
    let mut receiver = ring_state();
    append(&mut receiver, StepBank::Main, [1, 2]);
    let before = saved(&receiver);
    for end in [0, 8, bytes.len() as u64 - 1] {
        let reader = Failing {
            bytes: Cursor::new(&bytes),
            end,
        };
        let error = receiver.read_from(reader, MODEL).expect_err("failing disk");
        assert!(error.to_string().contains("the disk is gone"), "{error}");
        assert_eq!(saved(&receiver), before);
    }
}

/// Saving and loading need a settled state with every row in view.
#[test]
fn unsettled_states_are_neither_saved_nor_loaded() {
    let bytes = saved(&filled());
    let mut state = state(Parts {
        staging: 2,
        ..parts(spec(KvCacheStorage::SlidingRing, 3))
    });
    load(&mut state, &bytes).expect("load");
    state.focus_rows(0..1).expect("focus");
    for result in [state.write_to(Vec::new(), MODEL), load(&mut state, &bytes)] {
        assert!(matches!(
            result,
            Err(StateFileError::State(TensorCacheError::RowsFocused { .. }))
        ));
    }
    state.focus_all_rows();
    let mark = state.begin_transaction().expect("transaction");
    for result in [state.write_to(Vec::new(), MODEL), load(&mut state, &bytes)] {
        assert!(matches!(
            result,
            Err(StateFileError::State(
                TensorCacheError::TransactionActive { .. }
            ))
        ));
    }
    state.rollback(mark).expect("rollback");
    assert!(load(&mut state, &bytes).is_ok());
}

/// The path-based calls use the same bytes and name the file in their errors.
#[test]
fn paths_are_part_of_errors() {
    let directory = tempfile::tempdir().expect("directory");
    let path = directory.path().join("session.safetensors");
    let original = filled();
    original.save(&path, MODEL).expect("save");
    assert_eq!(std::fs::read(&path).expect("file"), saved(&original));
    let mut restored = ring_state();
    restored.load(&path, MODEL).expect("load");
    assert_eq!(saved(&restored), saved(&original));
    let error = restored.load(&path, "other").expect_err("identity");
    assert!(error.to_string().contains("session.safetensors"), "{error}");
    let error: crate::Error = error.into();
    assert!(error.to_string().starts_with("decode-state file error: "));
}

/// A step opened before a load must not be published after it.
#[test]
fn outstanding_steps_do_not_survive_a_load() {
    let bytes = saved(&filled());
    let mut state = filled();
    let steps = [
        state.step(&[1, 0]).expect("step"),
        state.mtp_step(&[1, 0]).expect("step"),
    ];
    load(&mut state, &bytes).expect("load");
    for step in steps {
        assert!(matches!(
            state.publish_step(step),
            Err(TensorCacheError::StaleStep { .. })
        ));
    }
}
