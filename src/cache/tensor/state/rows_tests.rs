//! State-level row operations: both banks, contextual errors, atomicity, and focus.
//!
//! Random histories of the main bank are covered by the model test in
//! `state_model_tests.rs`. These tests pin the auxiliary bank, every error,
//! and the interaction with steps, transactions, and explicit layer pairs.

use burn::backend::Flex;
use burn::tensor::{DType, Tensor, TensorData};
use core::num::NonZeroUsize;
use std::path::Path;

use super::*;
use crate::DecodeState;
use crate::cache::{
    CacheConfig, KvCacheStorage, NativeKvCacheSpec, RecurrentStateSpec, StepBank, TokenAlignment,
};

/// Deterministic host backend for exact comparisons.
type TestBackend = Flex<f32, i32>;
/// The state under test.
type State = TensorDecodeState<TestBackend>;

/// A one-layer, one-head, one-channel group of the given storage.
fn spec(storage: KvCacheStorage, window: usize) -> NativeKvCacheSpec {
    let spec = NativeKvCacheSpec::new(1, 1, 1, storage, DType::F32).expect("geometry");
    match storage {
        KvCacheStorage::Full => spec,
        _ => spec.with_sliding_window(NonZeroUsize::new(window).expect("window")),
    }
}

/// Allocates a state with one KV group and, optionally, an MTP bank with one full group.
fn state(rows: usize, capacity: usize, main: NativeKvCacheSpec, mtp: bool) -> State {
    let config = CacheConfig::new(rows, capacity).expect("config");
    let mut state = State::with_config(config, &Default::default());
    state.main_mut().add_native_kv(main).expect("main group");
    if mtp {
        state
            .enable_mtp()
            .expect("MTP bank")
            .add_native_kv(spec(KvCacheStorage::Full, 0))
            .expect("MTP group");
    }
    state
}

/// Builds `[rows, 1, block, 1]` data whose row `b` starts with its `tokens[b]`.
fn plane(tokens: &[Vec<f32>], sign: f32) -> Tensor<TestBackend, 4> {
    let block = tokens.iter().map(Vec::len).max().unwrap_or(0).max(1);
    let values = tokens
        .iter()
        .flat_map(|row| (0..block).map(|slot| sign * row.get(slot).copied().unwrap_or(-7.0)))
        .collect::<Vec<_>>();
    Tensor::from_data(
        TensorData::new(values, [tokens.len(), 1, block, 1]),
        &Default::default(),
    )
}

/// Appends token values to every focused row of one bank.
fn append(state: &mut State, bank: StepBank, tokens: &[&[f32]]) {
    let tokens: Vec<Vec<f32>> = tokens.iter().map(|row| row.to_vec()).collect();
    let counts: Vec<usize> = tokens.iter().map(Vec::len).collect();
    let mut step = match bank {
        StepBank::Main => state.step(&counts),
        StepBank::Mtp => state.mtp_step(&counts),
    }
    .expect("step");
    let groups = match bank {
        StepBank::Main => state.main().native_kv_count(),
        StepBank::Mtp => 1,
    };
    for group in 0..groups {
        step.push_kv_batch(group, 0, plane(&tokens, 1.0), plane(&tokens, -1.0));
    }
    state.publish_step(step).expect("publish");
}

/// Reads one row's visible keys of the first group of a bank, checking the values.
fn row(state: &State, bank: StepBank, row: usize) -> Vec<f32> {
    let Some((keys, values)) = state.read_kv(bank, 0, 0, row).expect("read").materialize() else {
        return Vec::new();
    };
    let keys: Vec<f32> = keys.into_data().to_vec().expect("F32 keys");
    let values: Vec<f32> = values.into_data().to_vec().expect("F32 values");
    assert_eq!(values, keys.iter().map(|key| -key).collect::<Vec<_>>());
    keys
}

/// Reads every focused row of both banks.
fn rows(state: &State) -> Vec<(Vec<f32>, Vec<f32>)> {
    (0..state.batch_size())
        .map(|index| {
            (
                row(state, StepBank::Main, index),
                row(state, StepBank::Mtp, index),
            )
        })
        .collect()
}

/// Two rows whose auxiliary streams lag behind and differ in length.
fn shifted() -> State {
    let mut state = state(2, 8, spec(KvCacheStorage::Full, 0), true);
    append(&mut state, StepBank::Main, &[&[1.0, 2.0, 3.0], &[4.0]]);
    append(&mut state, StepBank::Mtp, &[&[2.0, 3.0], &[]]);
    state
}

/// Whole rows take their auxiliary rows along, in both kinds of copies.
#[test]
fn whole_rows_travel_with_their_mtp_rows() {
    let source = shifted();
    let mut target = state(3, 5, spec(KvCacheStorage::SlidingRing, 2), true);
    append(&mut target, StepBank::Main, &[&[9.0, 9.0], &[9.0], &[7.0]]);
    append(&mut target, StepBank::Mtp, &[&[8.0; 4], &[8.0], &[6.0]]);
    target
        .copy_rows(&source, &[(0, 1).into(), (1, 0).into()])
        .expect("copy");
    assert_eq!(target.lengths(), &[1, 3, 1]);
    assert_eq!(target.mtp_lengths(), Some([0, 2, 1].as_slice()));
    assert_eq!(
        rows(&target),
        [
            (vec![4.0], vec![]),
            (vec![2.0, 3.0], vec![2.0, 3.0]),
            (vec![7.0], vec![6.0]),
        ]
    );
    // The rows go on from where they were copied.
    append(&mut target, StepBank::Main, &[&[5.0], &[5.0], &[]]);
    append(&mut target, StepBank::Mtp, &[&[5.0], &[5.0], &[]]);
    assert_eq!(row(&target, StepBank::Main, 1), [3.0, 5.0]);
    assert_eq!(row(&target, StepBank::Mtp, 1), [2.0, 3.0, 5.0]);
    assert_eq!(row(&target, StepBank::Mtp, 0), [5.0]);

    let mut state = shifted();
    state
        .copy_rows_within(&[(0, 1).into(), (1, 0).into()])
        .expect("swap");
    assert_eq!(state.lengths(), &[1, 3]);
    assert_eq!(state.mtp_lengths(), Some([0, 2].as_slice()));
    assert_eq!(
        rows(&state),
        [(vec![4.0], vec![]), (vec![1.0, 2.0, 3.0], vec![2.0, 3.0]),]
    );
}

/// A main prefix cannot say which auxiliary prefix belongs to it.
#[test]
fn partial_rows_need_an_empty_mtp_row() {
    let source = shifted();
    let mut target = shifted();
    let before = rows(&target);
    for error in [
        target.copy_rows(&source, &[RowCopy::prefix(0, 1, 2)]),
        target.copy_rows_within(&[RowCopy::whole(1, 1), RowCopy::prefix(0, 0, 2)]),
    ] {
        assert!(matches!(
            error,
            Err(TensorCacheError::MtpRowPrefix {
                row: 0,
                requested: 2,
                length: 3,
            })
        ));
    }
    assert_eq!(rows(&target), before);
    // Row 1 has no auxiliary tokens, and an empty prefix needs none.
    let mut longer = shifted();
    append(&mut longer, StepBank::Main, &[&[], &[5.0, 6.0]]);
    target
        .copy_rows(
            &longer,
            &[RowCopy::prefix(1, 0, 2), RowCopy::prefix(0, 1, 0)],
        )
        .expect("copies without auxiliary tokens");
    assert_eq!(rows(&target), [(vec![4.0, 5.0], vec![]), (vec![], vec![])]);
    assert_eq!(target.reusable_prefix(0, 1).expect("row"), 1);
    assert_eq!(longer.reusable_prefix(0, 2).expect("row"), 0);
    assert_eq!(longer.reusable_prefix(0, 3).expect("row"), 3);
    assert_eq!(longer.reusable_prefix(1, 2).expect("row"), 2);
}

/// Only full storage without an auxiliary bank keeps every prefix, however long a row becomes.
#[test]
fn states_say_whether_their_rows_forget() {
    for (storage, mtp, keeps) in [
        (KvCacheStorage::Full, false, true),
        (KvCacheStorage::Full, true, false),
        (KvCacheStorage::SlidingRing, false, false),
        (KvCacheStorage::MirroredSlidingRing, false, false),
    ] {
        let mut state = state(1, 6, spec(storage, 3), mtp);
        for tokens in [&[1.0, 2.0][..], &[3.0, 4.0, 5.0]] {
            // The answer is about later, so it does not change with the rows.
            assert_eq!(state.keeps_every_prefix(), keeps, "{storage:?}, {mtp}");
            append(&mut state, StepBank::Main, &[tokens]);
        }
        let prefix = state.reusable_prefix(0, 4).expect("row");
        assert!(!keeps || prefix == 4, "{storage:?}, {mtp}");
    }
    let mut hybrid = state(1, 6, spec(KvCacheStorage::Full, 0), false);
    let recurrent = RecurrentStateSpec::new(1, 1, 1, 1, 1, 1, DType::F32).expect("geometry");
    hybrid.main_mut().add_recurrent(recurrent).expect("group");
    assert!(!hybrid.keeps_every_prefix());
}

/// Both states need an auxiliary bank, or neither, and it must have room.
#[test]
fn mtp_banks_must_match() {
    let source = shifted();
    let mut without = state(2, 8, spec(KvCacheStorage::Full, 0), false);
    let error = without
        .copy_rows(&source, &[(0, 0).into()])
        .expect_err("missing MTP bank");
    assert!(error.to_string().contains("only one of the states"));
    // The auxiliary stream may be longer than the main one.
    let mut long = state(1, 8, spec(KvCacheStorage::Full, 0), true);
    append(&mut long, StepBank::Main, &[&[1.0]]);
    append(&mut long, StepBank::Mtp, &[&[1.0; 5]]);
    let mut short = state(1, 4, spec(KvCacheStorage::Full, 0), true);
    assert!(matches!(
        short.copy_rows(&long, &[(0, 0).into()]),
        Err(TensorCacheError::RowCopyExceedsCapacity {
            copy: 0,
            tokens: 5,
            capacity: 4,
        })
    ));
    assert_eq!(short.lengths(), &[0]);
}

/// Every rejected request names its entry and leaves the state as it was.
#[test]
fn rejected_copies_name_the_offending_entry() {
    let source = shifted();
    let mut target = state(2, 2, spec(KvCacheStorage::Full, 0), true);
    append(&mut target, StepBank::Main, &[&[9.0], &[8.0, 7.0]]);
    let before = rows(&target);
    let mut message = |copies: &[RowCopy]| {
        target
            .copy_rows(&source, copies)
            .expect_err("invalid copy")
            .to_string()
    };
    let fine = RowCopy::whole(1, 0);
    assert_eq!(
        message(&[fine, RowCopy::whole(2, 1)]),
        "row copy 1 names source row 2, but that state has 2 rows"
    );
    assert_eq!(
        message(&[RowCopy::whole(0, 5)]),
        "row copy 0 names destination row 5, but that state has 2 rows"
    );
    assert_eq!(
        message(&[fine, fine]),
        "row copy 1 replaces row 0, which an earlier copy already replaces"
    );
    assert_eq!(
        message(&[RowCopy::prefix(1, 1, 4)]),
        "row copy 0 asks for 4 tokens of a source row that holds 1"
    );
    assert_eq!(
        message(&[fine, RowCopy::whole(0, 1)]),
        "row copy 1 brings 3 tokens into a state of logical capacity 2"
    );
    assert_eq!(rows(&target), before);
    assert!(matches!(
        target.clear_rows(&[0, 2]),
        Err(TensorCacheError::SequenceOutOfBounds {
            sequence: 2,
            batch_size: 2,
        })
    ));
    assert_eq!(rows(&target), before);
    assert!(target.reusable_prefix(2, 1).is_err());
}

/// Clearing rows empties them in both banks and leaves the others alone.
#[test]
fn cleared_rows_are_empty_in_both_banks() {
    let mut state = shifted();
    state.clear_rows(&[0, 0]).expect("clear");
    assert_eq!(state.lengths(), &[0, 1]);
    assert_eq!(state.mtp_lengths(), Some([0, 0].as_slice()));
    assert_eq!(rows(&state), [(vec![], vec![]), (vec![4.0], vec![])]);
    let keys = state.mtp().expect("bank").native_kv(0).expect("group");
    let bytes: Vec<f32> = keys.keys(0).expect("keys").to_data().to_vec().expect("F32");
    assert!(bytes.iter().all(|&value| value == 0.0));
    // A state that holds no token at all accepts new groups again.
    state.clear_rows(&[1]).expect("clear");
    assert!(
        state
            .main_mut()
            .add_native_kv(spec(KvCacheStorage::Full, 0))
            .is_ok()
    );
}

/// States that group their layers differently are refused by bank, kind, and group.
#[test]
fn states_of_different_models_do_not_exchange_rows() {
    let full = spec(KvCacheStorage::Full, 0);
    let recurrent = RecurrentStateSpec::new(1, 1, 1, 1, 1, 1, DType::F32).expect("geometry");
    let mut target = state(1, 4, full, false);
    let refused = |target: &mut State, source: &State| {
        target
            .copy_rows(source, &[(0, 0).into()])
            .expect_err("different model")
            .to_string()
    };

    let mut two_groups = state(1, 4, full, false);
    two_groups.main_mut().add_native_kv(full).expect("group");
    assert!(refused(&mut target, &two_groups).contains(
        "main bank, native KV group 1: the states group their attention layers differently"
    ));
    let two_layers = NativeKvCacheSpec::new(2, 1, 1, KvCacheStorage::Full, DType::F32);
    let two_layers = state(1, 4, two_layers.expect("geometry"), false);
    assert!(refused(&mut target, &two_layers).contains("native KV group 0"));
    let wide = NativeKvCacheSpec::new(1, 1, 2, KvCacheStorage::Full, DType::F32);
    let wide = state(1, 4, wide.expect("geometry"), false);
    assert!(refused(&mut target, &wide).contains("the head widths differ"));

    let mut hybrid = state(1, 4, full, false);
    hybrid.main_mut().add_recurrent(recurrent).expect("group");
    assert!(refused(&mut target, &hybrid).contains("the numbers of recurrent groups differ"));
    let other = RecurrentStateSpec::new(1, 1, 1, 1, 1, 2, DType::F32).expect("geometry");
    let mut other_hybrid = state(1, 4, full, false);
    other_hybrid.main_mut().add_recurrent(other).expect("group");
    assert!(
        refused(&mut hybrid, &other_hybrid)
            .contains("recurrent group 0: the convolution state shapes differ")
    );
}

/// Explicit layer pairs connect states that store the same model layers in other groups.
#[test]
fn paired_layers_cross_group_and_storage_boundaries() {
    // Two model layers. The source keeps both in one full group; the
    // destination keeps the first in a ring and the second in a full group.
    let two = NativeKvCacheSpec::new(2, 1, 1, KvCacheStorage::Full, DType::F32).expect("geometry");
    let mut source = state(1, 8, two, false);
    let mut step = source.step(&[5]).expect("step");
    for (layer, tag) in [(0, 10.0), (1, 20.0)] {
        let tokens = [(1..=5).map(|token| tag + token as f32).collect::<Vec<_>>()];
        step.push_kv_batch(0, layer, plane(&tokens, 1.0), plane(&tokens, -1.0));
    }
    source.publish_step(step).expect("publish");
    let mut target = state(2, 8, spec(KvCacheStorage::SlidingRing, 3), false);
    target
        .main_mut()
        .add_native_kv(spec(KvCacheStorage::Full, 0))
        .expect("group");
    let pair = |source, destination| KvLayerPair {
        source,
        destination,
    };
    let layers = [pair((0, 0), (0, 0)), pair((0, 1), (1, 0))];
    target
        .copy_rows_paired(&source, &layers, &[(0, 1).into()])
        .expect("paired copy");
    assert_eq!(target.lengths(), &[0, 5]);
    let read = |group| {
        let read = target.read_kv(StepBank::Main, group, 0, 1).expect("read");
        let (keys, _) = read.materialize().expect("tokens");
        keys.into_data().to_vec::<f32>().expect("F32 keys")
    };
    assert_eq!(read(0), [13.0, 14.0, 15.0]);
    assert_eq!(read(1), [21.0, 22.0, 23.0, 24.0, 25.0]);

    let mut refused = |layers: &[KvLayerPair]| {
        target
            .copy_rows_paired(&source, layers, &[(0, 0).into()])
            .expect_err("bad pairing")
    };
    assert!(
        refused(&layers[..1])
            .to_string()
            .contains("native KV group 1: a destination layer has no source layer")
    );
    assert!(
        refused(&[layers[0], layers[1], pair((0, 1), (0, 0))])
            .to_string()
            .contains("native KV group 0: two source layers feed one destination layer")
    );
    for outside in [pair((1, 0), (0, 0)), pair((0, 0), (2, 0))] {
        assert!(matches!(
            refused(&[outside]),
            TensorCacheError::CacheOutOfBounds { .. }
        ));
    }
    for outside in [pair((0, 2), (0, 0)), pair((0, 0), (0, 1))] {
        assert!(matches!(
            refused(&[outside]),
            TensorCacheError::LayerOutOfBounds { .. }
        ));
    }
    assert_eq!(target.lengths(), &[0, 5]);
}

/// Forks never share steps or staged proposals, and both sides can speculate.
#[test]
fn forks_speculate_independently() {
    let staged = spec(KvCacheStorage::SlidingRing, 2).with_staging_capacity(2);
    let mut original = state(1, 8, staged, false);
    append(&mut original, StepBank::Main, &[&[1.0, 2.0, 3.0]]);
    let foreign = original.step(&[1]).expect("step");
    let mut fork = original.fork().expect("fork");
    assert!(matches!(
        fork.publish_step(foreign),
        Err(TensorCacheError::StaleStep { .. })
    ));
    let marks = [
        original.begin_transaction().expect("transaction"),
        fork.begin_transaction().expect("transaction"),
    ];
    assert!(matches!(
        fork.fork(),
        Err(TensorCacheError::TransactionActive { .. })
    ));
    append(&mut original, StepBank::Main, &[&[4.0]]);
    append(&mut fork, StepBank::Main, &[&[5.0, 6.0]]);
    assert_eq!(row(&original, StepBank::Main, 0), [3.0, 4.0]);
    assert_eq!(row(&fork, StepBank::Main, 0), [5.0, 6.0]);
    let [mark, fork_mark] = marks;
    assert!(matches!(
        original.commit_prefix(fork_mark.clone(), &[1]),
        Err(TensorCacheError::StaleTransactionMark)
    ));
    original.commit_prefix(mark, &[1]).expect("commit");
    fork.rollback(fork_mark).expect("rollback");
    assert_eq!(row(&original, StepBank::Main, 0), [3.0, 4.0]);
    assert_eq!(row(&fork, StepBank::Main, 0), [2.0, 3.0]);
}

/// A step that was opened before rows moved must not be published after it.
#[test]
fn outstanding_steps_do_not_survive_row_operations() {
    /// A row operation applied to a state with the help of its fork.
    type Operation = fn(&mut State, &State);
    let operations: [Operation; 3] = [
        |state, source| state.copy_rows(source, &[(0, 1).into()]).expect("copy"),
        |state, _| state.copy_rows_within(&[(0, 1).into()]).expect("copy"),
        |state, _| state.clear_rows(&[1]).expect("clear"),
    ];
    for operation in operations {
        let mut state = shifted();
        let source = state.fork().expect("fork");
        let steps = [
            state.step(&[1, 0]).expect("step"),
            state.mtp_step(&[1, 0]).expect("step"),
        ];
        operation(&mut state, &source);
        for step in steps {
            assert!(matches!(
                state.publish_step(step),
                Err(TensorCacheError::StaleStep { .. })
            ));
        }
        // The source of a copy is only read, so its own steps stay valid.
        let mut source = source;
        append(&mut source, StepBank::Main, &[&[5.0], &[]]);
        assert_eq!(source.lengths(), &[4, 1]);
    }
}

/// Row operations wait for the end of a transaction.
#[test]
fn row_operations_are_refused_during_a_transaction() {
    let staged = spec(KvCacheStorage::Full, 0).with_staging_capacity(1);
    let mut state = state(2, 4, staged, false);
    let idle = state.fork().expect("fork");
    let mark = state.begin_transaction().expect("transaction");
    let copy = [RowCopy::whole(0, 1)];
    let mut destination = idle.fork().expect("fork");
    for (operation, result) in [
        ("copy rows into the state", state.copy_rows(&idle, &copy)),
        (
            "copy rows out of the state",
            destination.copy_rows(&state, &copy),
        ),
        ("copy rows within the state", state.copy_rows_within(&copy)),
        ("clear rows", state.clear_rows(&[0])),
        ("focus rows", state.focus_rows(0..1)),
    ] {
        assert!(
            matches!(result, Err(TensorCacheError::TransactionActive { operation: name })
                if name == operation),
            "{operation}"
        );
    }
    state.rollback(mark).expect("rollback");
}

/// A focused state counts, reads, and reports rows from zero, in both banks.
#[test]
fn a_focused_state_numbers_its_rows_from_zero() {
    let mut state = state(4, 4, spec(KvCacheStorage::Full, 0), true);
    append(
        &mut state,
        StepBank::Main,
        &[&[1.0], &[2.0, 3.0], &[4.0, 5.0, 6.0], &[]],
    );
    append(&mut state, StepBank::Mtp, &[&[], &[3.0], &[5.0, 6.0], &[]]);
    for (rows, valid) in [(1..1, false), (3..5, false), (1..3, true)] {
        assert_eq!(state.focus_rows(rows).is_ok(), valid);
    }
    assert_eq!((state.batch_size(), state.allocated_rows()), (2, 4));
    assert_eq!(state.focused_rows(), 1..3);
    assert_eq!(state.lengths(), &[2, 3]);
    assert_eq!(state.working_lengths(), &[2, 3]);
    assert_eq!(state.mtp_lengths(), Some([1, 2].as_slice()));
    assert_eq!(state.mtp_working_lengths(), Some([1, 2].as_slice()));
    assert_eq!(state.metadata().lengths(), &[1, 2, 3, 0]);
    assert_eq!(state.reusable_prefix(1, 9).expect("row"), 3);
    assert_eq!(row(&state, StepBank::Main, 1), [4.0, 5.0, 6.0]);
    assert!(state.read_kv(StepBank::Main, 0, 0, 2).is_err());
    assert!(state.enable_mtp().is_err());

    // The count vector has one entry per focused row, and errors name them.
    assert!(state.step(&[1, 1, 1, 1]).is_err());
    assert!(state.advance(&[1]).is_err());
    let mut step = state.step(&[0, 2]).expect("step");
    let tokens = [vec![], vec![7.0, 8.0]];
    step.push_kv_batch(0, 0, plane(&tokens, 1.0), plane(&tokens, -1.0));
    let error = state.publish_step(step).expect_err("beyond capacity");
    assert!(error.to_string().contains("sequence 1"), "{error}");

    append(&mut state, StepBank::Main, &[&[7.0], &[8.0]]);
    append(&mut state, StepBank::Mtp, &[&[7.0], &[]]);
    state.focus_rows(0..1).expect("another focus");
    append(&mut state, StepBank::Main, &[&[9.0, 9.5]]);
    state.focus_all_rows();
    assert_eq!(state.lengths(), &[3, 3, 4, 0]);
    assert_eq!(state.mtp_lengths(), Some([0, 2, 2, 0].as_slice()));
    assert_eq!(
        rows(&state),
        [
            (vec![1.0, 9.0, 9.5], vec![]),
            (vec![2.0, 3.0, 7.0], vec![3.0, 7.0]),
            (vec![4.0, 5.0, 6.0, 8.0], vec![5.0, 6.0]),
            (vec![], vec![]),
        ]
    );
    // Advancing the cursors by hand moves only the focused rows.
    state.focus_rows(3..4).expect("focus");
    state.advance(&[2]).expect("advance");
    state.advance_mtp(&[1]).expect("advance");
    state.focus_all_rows();
    assert_eq!(state.lengths(), &[3, 3, 4, 2]);
    assert_eq!(state.mtp_lengths(), Some([0, 2, 2, 1].as_slice()));
}

/// Tokens written ahead of attention land in the focused rows.
#[test]
fn a_focused_state_writes_ahead_into_its_own_rows() {
    let mut state = state(3, 6, spec(KvCacheStorage::Full, 0), false);
    append(&mut state, StepBank::Main, &[&[1.0], &[2.0, 3.0], &[4.0]]);
    state.focus_rows(1..3).expect("focus");
    let mut step = state
        .step(&[1, 2])
        .expect("step")
        .with_alignment(TokenAlignment::LeftPadded);
    let plan = state.kv_read_plan_through(&step, 0).expect("plan");
    let padded = [vec![-7.0, 5.0], vec![6.0, 7.0]];
    state
        .write_kv_ahead(&mut step, 0, 0, plane(&padded, 1.0), plane(&padded, -1.0))
        .expect("write ahead");
    let read = state.read_kv_through(&step, 0, 0, &plan).expect("read");
    assert_eq!(read.retained_positions(), &[0..3, 0..3]);
    let keys: Vec<f32> = read.segments()[0].keys().to_data().to_vec().expect("F32");
    assert_eq!(keys, [2.0, 3.0, 5.0, 4.0, 6.0, 7.0]);
    state.publish_step(step).expect("publish");
    state.focus_all_rows();
    assert_eq!(row(&state, StepBank::Main, 0), [1.0]);
    assert_eq!(row(&state, StepBank::Main, 1), [2.0, 3.0, 5.0]);
    assert_eq!(row(&state, StepBank::Main, 2), [4.0, 6.0, 7.0]);
}

/// Focusing the rows that are already focused keeps outstanding steps valid.
#[test]
fn an_unchanged_focus_invalidates_nothing() {
    let mut state = state(2, 4, spec(KvCacheStorage::Full, 0), false);
    let mut step = state.step(&[1, 1]).expect("step");
    state.focus_rows(0..2).expect("focus");
    state.focus_all_rows();
    let tokens = [vec![1.0], vec![2.0]];
    step.push_kv_batch(0, 0, plane(&tokens, 1.0), plane(&tokens, -1.0));
    state.publish_step(step).expect("still valid");
}

/// Code that knows only the `DecodeState` trait reaches every operation of this state.
///
/// The trait's defaults would refuse them, or report the focused rows as all rows.
#[test]
fn every_operation_is_reachable_through_the_trait() {
    /// Uses each operation once and returns a fork that later changes must not reach.
    fn operate<S: DecodeState<TestBackend>>(
        state: &mut S,
        other: &S,
        file: &Path,
    ) -> crate::Result<S> {
        assert_eq!(state.reusable_prefix(1, 9)?, 1);
        state.copy_rows(other, &[RowCopy::whole(0, 2)])?;
        state.copy_rows_within(&[RowCopy::whole(2, 1)])?;
        let fork = state.fork()?;
        state.save(file, "model")?;
        state.clear_rows(&[0, 1])?;
        assert_eq!(state.lengths(), [0, 0, 3]);
        state.focus_rows(1..3)?;
        assert_eq!((state.batch_size(), state.allocated_rows()), (2, 3));
        assert_eq!(state.focused_rows(), 1..3);
        state.focus_rows(0..state.allocated_rows())?;
        state.load(file, "model")?;
        Ok(fork)
    }

    let mut state = state(3, 8, spec(KvCacheStorage::Full, 0), true);
    append(&mut state, StepBank::Main, &[&[9.0, 8.0, 7.0], &[6.0], &[]]);
    append(&mut state, StepBank::Mtp, &[&[8.0], &[], &[]]);
    let folder = tempfile::tempdir().expect("temporary folder");
    let file = folder.path().join("state.safetensors");
    let fork = operate(&mut state, &shifted(), &file).expect("every operation");
    let copied = (vec![1.0, 2.0, 3.0], vec![2.0, 3.0]);
    let expected = [(vec![9.0, 8.0, 7.0], vec![8.0]), copied.clone(), copied];
    assert_eq!(rows(&state), expected);
    assert_eq!(rows(&fork), expected);

    // Without an auxiliary bank, this storage gives back every prefix.
    let plain = self::state(1, 8, spec(KvCacheStorage::Full, 0), false);
    assert!(DecodeState::keeps_every_prefix(&plain));
    assert!(!DecodeState::keeps_every_prefix(&state));

    // Errors keep their type.
    let error = DecodeState::clear_rows(&mut state, &[3]).expect_err("no such row");
    assert!(matches!(error, crate::Error::TensorCache(_)), "{error:?}");
    let error = DecodeState::load(&mut state, &file, "other").expect_err("another model");
    assert!(matches!(error, crate::Error::StateFile(_)), "{error:?}");
    assert_eq!(rows(&state), expected);
}
