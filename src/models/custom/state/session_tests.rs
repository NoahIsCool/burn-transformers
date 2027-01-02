//! Bytes and files of modular decode states.
//!
//! That copied, cleared, focused, and restored rows continue like separate
//! runs is checked for every family in `auto/session_tests.rs`. These tests
//! look at the stored histories themselves and at damaged files.

use std::io::Cursor;

use super::*;
use crate::{
    CausalLanguageModel, CausalLmInput, DecodeState, ForwardOptions,
    cache::CacheConfig,
    models::custom::{
        ModularCausalLm,
        test_support::{TestBackend, causal_spec},
    },
};

/// State under test.
type State = ModularDecodeState<TestBackend>;

/// Capacity of every state.
const CAPACITY: usize = 6;

/// Builds a state whose rows hold the given tokens.
fn state(rows: &[&[i64]]) -> State {
    let device = Default::default();
    let model = ModularCausalLm::<TestBackend>::init(causal_spec(), &device).unwrap();
    let config = CacheConfig::new(rows.len(), CAPACITY).unwrap();
    let mut state = model.new_decode_state_for(config, &device).unwrap();
    for (row, tokens) in rows.iter().enumerate() {
        if tokens.is_empty() {
            continue;
        }
        DecodeState::focus_rows(&mut state, row..row + 1).unwrap();
        let tokens = TensorData::new(tokens.to_vec(), [1, tokens.len()]);
        let input = CausalLmInput::new(Tensor::from_data(tokens, &device));
        model
            .prefill(input, &mut state, &ForwardOptions::default())
            .unwrap();
    }
    DecodeState::focus_rows(&mut state, 0..rows.len()).unwrap();
    state
}

/// Reads the token and position histories, unused slots included.
fn histories(state: &State) -> [Vec<Vec<i64>>; 2] {
    [&state.tokens, &state.positions].map(|history| {
        let values: Vec<i64> = history.clone().into_data().iter::<i64>().collect();
        values.chunks(CAPACITY).map(<[i64]>::to_vec).collect()
    })
}

/// Pads tokens with zeros to the capacity.
fn padded(tokens: &[i64]) -> Vec<i64> {
    let mut row = tokens.to_vec();
    row.resize(CAPACITY, 0);
    row
}

/// Row operations leave exactly the histories of fresh rows, unused slots zero.
#[test]
fn row_operations_leave_the_histories_of_fresh_rows() {
    let mut own = state(&[&[1, 2, 3, 4], &[5, 6], &[]]);
    let other = state(&[&[7, 8, 9]]);
    own.copy_rows(&other, &[RowCopy::prefix(0, 0, 2)]).unwrap();
    own.copy_rows_within(&[RowCopy::whole(0, 1), RowCopy::whole(1, 2)])
        .unwrap();
    assert_eq!(own.lengths(), [2, 2, 2]);
    let [tokens, positions] = histories(&own);
    assert_eq!(tokens, [padded(&[7, 8]), padded(&[7, 8]), padded(&[5, 6])]);
    assert_eq!(positions, vec![padded(&[0, 1]); 3]);

    own.clear_rows(&[2, 0, 2]).unwrap();
    assert_eq!(own.lengths(), [0, 2, 0]);
    let [tokens, _] = histories(&own);
    assert_eq!(tokens, [padded(&[]), padded(&[7, 8]), padded(&[])]);
    assert_eq!(own.reusable_prefix(1, 1).unwrap(), 1);
    assert_eq!(own.reusable_prefix(1, 9).unwrap(), 2);
    assert!(own.reusable_prefix(3, 1).is_err());
    assert!(own.keeps_every_prefix());
}

/// Requests that cannot be honored change nothing.
#[test]
fn rejected_row_operations_change_nothing() {
    let mut own = state(&[&[1, 2, 3], &[4]]);
    let before = histories(&own);
    let twice = [RowCopy::whole(0, 1), RowCopy::whole(1, 1)];
    assert!(own.copy_rows_within(&twice).is_err());
    assert!(own.copy_rows_within(&[RowCopy::prefix(1, 0, 2)]).is_err());
    assert!(own.clear_rows(&[2]).is_err());
    let mut foreign = state(&[&[1]]);
    foreign.model_spec.vocabulary_size += 1;
    let error = own
        .copy_rows(&foreign, &[RowCopy::whole(0, 0)])
        .unwrap_err();
    assert!(error.to_string().contains("different model"), "{error}");
    assert!(own.focus_rows(1..3).is_err());

    own.focus_rows(1..2).unwrap();
    assert_eq!((own.batch_size(), own.lengths()), (1, &[1][..]));
    assert_eq!((own.allocated_rows(), own.focused_rows()), (2, 1..2));
    let other = state(&[&[1]]);
    for error in [
        own.fork().map(drop),
        own.copy_rows(&other, &[]),
        own.copy_rows_within(&[]),
        own.clear_rows(&[0]),
        own.reset(),
        own.reorder(&[0]),
        own.truncate(&[0]),
        own.save("unused".as_ref(), "model"),
        own.load("unused".as_ref(), "model"),
    ] {
        let error = error.unwrap_err();
        assert!(error.to_string().contains("focus"), "{error}");
    }
    own.focus_rows(0..2).unwrap();
    assert_eq!(histories(&own), before);
    assert_eq!(own.lengths(), [3, 1]);
}

/// Writes a state file to memory.
fn saved(state: &State) -> Vec<u8> {
    let mut bytes = Vec::new();
    state.write_file(&mut bytes, "model").unwrap();
    bytes
}

/// Saved histories return exactly, and only their used part is stored.
#[test]
fn histories_round_trip_through_files() {
    let source = state(&[&[1, 2, 3], &[], &[4]]);
    let bytes = saved(&source);
    let parsed = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let mut names = parsed.names();
    names.sort_unstable();
    assert_eq!(
        names,
        ["positions.0", "positions.2", "tokens.0", "tokens.2"]
    );
    assert_eq!(parsed.tensor("tokens.0").unwrap().shape(), [3]);

    let mut target = state(&[&[5, 6], &[7], &[8, 9, 10]]);
    target.read_file(Cursor::new(&bytes), "model").unwrap();
    assert_eq!(target.lengths(), source.lengths());
    assert_eq!(histories(&target), histories(&source));

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("state");
    source.save(&path, "model").unwrap();
    let mut target = state(&[&[], &[], &[]]);
    target.load(&path, "model").unwrap();
    assert_eq!(histories(&target), histories(&source));
}

/// Values outside the model's ranges, other geometries, and other lengths are refused.
#[test]
fn damaged_histories_are_refused() {
    let source = state(&[&[1, 2, 3], &[4]]);
    let bytes = saved(&source);
    let mut target = state(&[&[5], &[6, 7]]);
    let before = histories(&target);
    let mut refuse = |bytes: &[u8], reason: &str| {
        let error = target.read_file(Cursor::new(bytes), "model").unwrap_err();
        assert!(error.to_string().contains(reason), "{reason}: {error}");
        assert_eq!(histories(&target), before);
        assert_eq!(target.lengths(), [1, 2]);
    };
    let parsed = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    for name in ["tokens.0", "positions.1"] {
        let data = parsed.tensor(name).unwrap().data();
        let start = data.as_ptr() as usize - bytes.as_ptr() as usize;
        for value in [i64::MAX, -1] {
            let mut damaged = bytes.clone();
            damaged[start..start + 8].copy_from_slice(&value.to_le_bytes());
            refuse(&damaged, name);
        }
    }
    let replace = |from: &str, to: &str| {
        assert_eq!(from.len(), to.len());
        let at = bytes
            .windows(from.len())
            .position(|window| window == from.as_bytes())
            .unwrap();
        let mut damaged = bytes.clone();
        damaged[at..at + to.len()].copy_from_slice(to.as_bytes());
        damaged
    };
    refuse(
        &replace(r#"\"capacity\":6"#, r#"\"capacity\":7"#),
        "capacity",
    );
    refuse(
        &replace(r#"\"lengths\":[3,1]"#, r#"\"lengths\":[9,1]"#),
        "lengths",
    );
    refuse(
        &replace(r#"\"lengths\":[3,1]"#, r#"\"lengths\":[2,1]"#),
        "tokens.0",
    );
    refuse(&bytes[..bytes.len() - 1], "bytes");
}
