//! Row operations and files of T5 decode states, whose rows carry an encoder output.
//!
//! The oracle of a row is its source and target tokens: a fresh one-row state
//! that binds the same source and reads the same targets must give the same
//! next logits as the row after any copy, clear, fork, or file round trip.

use std::fs;

use burn::{
    backend::Flex,
    tensor::{Tensor, TensorData, Tolerance},
};

use super::*;
use crate::{
    CausalLmInput, DecodeInput, DecodeState, ForwardOptions, LogitsSelection, Seq2SeqLanguageModel,
    cache::CacheConfig,
    models::{
        shared::test_support::deterministic_parameters,
        t5::{T5Config, T5ForConditionalGeneration},
    },
};

/// Deterministic CPU backend.
type TestBackend = Flex<f32, i32>;
/// Model under test.
type Model = T5ForConditionalGeneration<TestBackend>;
/// State under test.
type State = T5DecodeState<TestBackend>;

/// Columns of every source batch, padding included.
const SOURCE: usize = 5;

/// Builds a two-layer model with fixed weights.
fn model() -> Model {
    let config = T5Config {
        vocab_size: 24,
        d_model: 8,
        d_kv: 4,
        d_ff: 16,
        num_layers: 2,
        num_decoder_layers: Some(2),
        num_heads: 2,
        relative_attention_num_buckets: 8,
        relative_attention_max_distance: 16,
        dropout_rate: 0.0,
        ..T5Config::default()
    };
    deterministic_parameters(Model::init(config, &Default::default()).unwrap(), 11)
}

/// Packs rows of tokens into a rectangle of `width` columns, with a mask when `masked`.
fn rectangle(rows: &[&[i64]], width: usize, masked: bool) -> CausalLmInput<TestBackend> {
    let device = Default::default();
    let shape = [rows.len(), width];
    let cells = |row: &[i64]| -> Vec<Option<i64>> {
        (0..width).map(|column| row.get(column).copied()).collect()
    };
    let cells: Vec<Option<i64>> = rows.iter().flat_map(|row| cells(row)).collect();
    let ids: Vec<i64> = cells.iter().map(|cell| cell.unwrap_or(0)).collect();
    let valid: Vec<bool> = cells.iter().map(Option::is_some).collect();
    assert!(masked || valid.iter().all(|&valid| valid));
    CausalLmInput {
        token_ids: Tensor::from_data(TensorData::new(ids, shape), &device),
        token_mask: masked.then(|| TokenMask::new(bool_tensor_from_values(valid, shape, &device))),
        position_ids: None,
    }
}

/// A state, the encoder output given to it, and each row's source and target tokens.
struct Session {
    /// State under test.
    state: State,
    /// Encoder output with the shape that decode calls must repeat.
    encoder: EncoderOutput<TestBackend>,
    /// Source and target tokens of each row.
    rows: Vec<(Vec<i64>, Vec<i64>)>,
    /// Whether sources come with a mask.
    masked: bool,
}

/// Requests logits of the last position only.
fn options() -> ForwardOptions {
    ForwardOptions {
        logits: LogitsSelection::Last,
        ..Default::default()
    }
}

impl Session {
    /// Encodes the sources and reads the targets.
    fn new(model: &Model, capacity: usize, rows: &[(&[i64], &[i64])], masked: bool) -> Self {
        let sources: Vec<&[i64]> = rows.iter().map(|(source, _)| *source).collect();
        let targets: Vec<&[i64]> = rows.iter().map(|(_, target)| *target).collect();
        let width = targets.iter().map(|target| target.len()).max().unwrap();
        let encoder = model
            .encode(rectangle(&sources, SOURCE, masked), &options())
            .unwrap();
        let mut state = empty(model, rows.len(), capacity);
        model
            .prefill_decoder(
                &encoder,
                rectangle(&targets, width, true),
                &mut state,
                &options(),
            )
            .unwrap();
        Self {
            state,
            encoder,
            rows: rows
                .iter()
                .map(|(source, target)| (source.to_vec(), target.to_vec()))
                .collect(),
            masked,
        }
    }

    /// Appends one token to every row and compares each row with a run of its own.
    #[track_caller]
    fn check(&mut self, model: &Model, token: i64) {
        let batch = self.rows.len();
        let tokens = TensorData::new(vec![token; batch], [batch, 1]);
        let input = DecodeInput::new(Tensor::from_data(tokens, &Default::default()));
        let output = model
            .decode(&self.encoder, input, &mut self.state, &options())
            .unwrap();
        for (row, (source, target)) in self.rows.iter_mut().enumerate() {
            target.push(token);
            let logits = output.decoder.logits.clone().narrow(0, row, 1);
            logits.into_data().assert_approx_eq::<f32>(
                &alone(model, source, target, self.masked),
                Tolerance::rel_abs(5.0e-4, 5.0e-5),
            );
        }
        let lengths: Vec<usize> = self.rows.iter().map(|(_, target)| target.len()).collect();
        assert_eq!(self.state.lengths(), lengths);
    }
}

/// Allocates a state without an encoder output.
fn empty(model: &Model, rows: usize, capacity: usize) -> State {
    model
        .new_decode_state_for(
            CacheConfig::new(rows, capacity).unwrap(),
            &Default::default(),
        )
        .unwrap()
}

/// Runs one source and its targets in a state of their own.
fn alone(model: &Model, source: &[i64], target: &[i64], masked: bool) -> TensorData {
    let encoder = model
        .encode(rectangle(&[source], SOURCE, masked), &options())
        .unwrap();
    let mut state = empty(model, 1, target.len());
    let output = model
        .prefill_decoder(
            &encoder,
            rectangle(&[target], target.len(), true),
            &mut state,
            &options(),
        )
        .unwrap();
    output.decoder.logits.into_data()
}

/// Two short masked sources with targets of different lengths.
const PAIR: [(&[i64], &[i64]); 2] = [(&[3, 4, 5], &[1, 2, 6]), (&[7, 8, 9, 10, 11], &[2])];
/// Three other rows.
const TRIPLE: [(&[i64], &[i64]); 3] = [
    (&[12, 13], &[5, 5]),
    (&[14, 15, 16, 17], &[6, 7, 8]),
    (&[18], &[9]),
];

/// Two sources that fill every column, so that they need no mask.
const FULL: [(&[i64], &[i64]); 2] = [(&[1, 2, 3, 4, 5], &[1, 2]), (&[6, 7, 8, 9, 10], &[3, 4, 5])];

/// Copied rows attend over the source they came with, in states of any size.
#[test]
fn copied_rows_take_their_source_along() {
    let model = model();
    let source = Session::new(&model, 6, &PAIR, true);
    let mut target = Session::new(&model, 9, &TRIPLE, true);
    target
        .state
        .copy_rows(
            &source.state,
            &[RowCopy::whole(1, 0), RowCopy::prefix(0, 2, 2)],
        )
        .unwrap();
    target.rows[0] = source.rows[1].clone();
    target.rows[2] = (source.rows[0].0.clone(), source.rows[0].1[..2].to_vec());
    target.check(&model, 3);
    target.check(&model, 4);
}

/// Sources that fill every column need no mask, and their rows can be copied as well.
#[test]
fn rows_with_unmasked_sources_are_copied() {
    let model = model();
    let source = Session::new(&model, 6, &FULL, false);
    let mut target = Session::new(&model, 9, &FULL, false);
    let copies = [RowCopy::whole(1, 0), RowCopy::prefix(0, 1, 1)];
    target.state.copy_rows(&source.state, &copies).unwrap();
    target.rows[0] = source.rows[1].clone();
    target.rows[1] = (source.rows[0].0.clone(), source.rows[0].1[..1].to_vec());
    target.check(&model, 3);
}

/// An unbound state takes rows only when each of its rows receives a source.
#[test]
fn copies_into_an_unbound_state_replace_every_row() {
    let model = model();
    let source = Session::new(&model, 6, &PAIR, true);
    let mut state = empty(&model, 3, 8);
    let error = state
        .copy_rows(&source.state, &[RowCopy::whole(0, 0), RowCopy::whole(1, 2)])
        .unwrap_err();
    assert!(error.to_string().contains("every row"), "{error}");
    let invalid = [(0, 0), (1, 1), (2, 2)].map(RowCopy::from);
    assert!(state.copy_rows(&source.state, &invalid).is_err());
    assert!(!state.has_encoder_cache());
    assert_eq!(state.lengths(), [0; 3]);

    let copies = [(1, 0), (0, 1), (1, 2)].map(RowCopy::from);
    state.copy_rows(&source.state, &copies).unwrap();
    let rows = [1, 0, 1].map(|row| source.rows[row].clone()).to_vec();
    let sources: Vec<&[i64]> = rows.iter().map(|(source, _)| source.as_slice()).collect();
    let mut joined = Session {
        encoder: model
            .encode(rectangle(&sources, SOURCE, true), &options())
            .unwrap(),
        state,
        rows,
        masked: true,
    };
    joined.check(&model, 5);
}

/// An unbound state's rows are empty, so copying them empties rows but keeps their source.
#[test]
fn copies_from_an_unbound_state_only_empty_rows() {
    let model = model();
    let mut target = Session::new(&model, 6, &PAIR, true);
    let unbound = empty(&model, 1, 6);
    target
        .state
        .copy_rows(&unbound, &[RowCopy::whole(0, 0)])
        .unwrap();
    target.rows[0].1.clear();
    target.check(&model, 3);
}

/// Bindings of other shapes are refused by name, and both states stay as they were.
#[test]
fn copies_between_unequal_bindings_fail_without_changes() {
    let model = model();
    let full: [(&[i64], &[i64]); 1] = [(&[1, 2, 3, 4, 5], &[1, 2])];
    let mut target = Session::new(&model, 6, &PAIR, true);
    let unmasked = Session::new(&model, 6, &full, false);
    let mut shorter = Session::new(&model, 6, &full, true);
    shorter.state.cross = Some(
        T5CrossAttentionCache::project(
            &model,
            &model
                .encode(rectangle(&[&[1, 2]], 2, true), &options())
                .unwrap(),
        )
        .unwrap(),
    );
    let with_binding = |change: fn(&mut T5CrossAttentionCache<TestBackend>)| {
        let mut session = Session::new(&model, 6, &full, true);
        change(session.state.cross.as_mut().unwrap());
        session
    };
    let precise = with_binding(|cross| {
        cross.encoder.hidden_state = cross.encoder.hidden_state.clone().cast(DType::F64);
    });
    let states = with_binding(|cross| {
        cross.encoder.hidden_states = vec![cross.encoder.hidden_state.clone()];
    });
    let attentions = with_binding(|cross| cross.encoder.attentions = vec![cross.keys[0].clone()]);
    for (other, reason) in [
        (&unmasked, "masks"),
        (&shorter, "source lengths"),
        (&precise, "dtypes"),
        (&states, "diagnostics"),
        (&attentions, "diagnostics"),
    ] {
        let error = target
            .state
            .copy_rows(&other.state, &[RowCopy::whole(0, 1)])
            .unwrap_err();
        assert!(error.to_string().contains(reason), "{error}");
    }
    target.check(&model, 3);
}

/// Encoder diagnostics retained in both bindings move with the rows.
#[test]
fn retained_diagnostics_move_with_their_rows() {
    let model = model();
    let mut source = Session::new(&model, 6, &PAIR, true);
    let mut target = Session::new(&model, 6, &PAIR, true);
    for session in [&mut source, &mut target] {
        let cross = session.state.cross.as_mut().unwrap();
        cross.encoder.hidden_states = vec![cross.encoder.hidden_state.clone()];
        cross.encoder.attentions = vec![cross.keys[0].clone()];
    }
    target
        .state
        .copy_rows(&source.state, &[RowCopy::whole(1, 0)])
        .unwrap();
    let encoder = &target.state.cross.as_ref().unwrap().encoder;
    let row = |index| encoder.hidden_states[0].clone().narrow(0, index, 1);
    row(0).into_data().assert_eq(&row(1).into_data(), true);
    let row = |index| encoder.attentions[0].clone().narrow(0, index, 1);
    row(0).into_data().assert_eq(&row(1).into_data(), true);
}

/// Rows moved inside a state keep their own source, and shortening leaves sources in place.
#[test]
fn rows_copied_within_a_state_move_their_source() {
    let model = model();
    let mut session = Session::new(&model, 8, &TRIPLE, true);
    let swap = [(0, 1), (1, 0)].map(RowCopy::from);
    session.state.copy_rows_within(&swap).unwrap();
    session.rows.swap(0, 1);
    session.check(&model, 2);

    session
        .state
        .copy_rows_within(&[RowCopy::prefix(0, 0, 1)])
        .unwrap();
    session.rows[0].1.truncate(1);
    session.check(&model, 3);

    let missing = [RowCopy::whole(5, 0)];
    assert!(session.state.copy_rows_within(&missing).is_err());
    session.check(&model, 4);
}

/// A cleared row starts its target again from the same source.
#[test]
fn cleared_rows_keep_their_source() {
    let model = model();
    let mut session = Session::new(&model, 8, &PAIR, true);
    session.state.clear_rows(&[0]).unwrap();
    session.rows[0].1.clear();
    session.check(&model, 5);
    assert_eq!(session.state.reusable_prefix(1, 9).unwrap(), 2);
    assert!(session.state.keeps_every_prefix());
    assert!(session.state.clear_rows(&[2]).is_err());
}

/// Forks continue apart, and the encoder binding serves both.
#[test]
fn forks_continue_independently() {
    let model = model();
    let mut original = Session::new(&model, 8, &PAIR, true);
    let mut fork = Session {
        state: original.state.fork().unwrap(),
        encoder: original.encoder.clone(),
        rows: original.rows.clone(),
        masked: true,
    };
    original.check(&model, 3);
    fork.check(&model, 4);
    original.check(&model, 5);
    fork.check(&model, 6);
}

/// Targets decoded token by token give the scores of targets read at once, as the state says.
#[test]
fn decoding_matches_prefilling() {
    let model = model();
    let mut session = Session::new(&model, 8, &PAIR, true);
    assert!(session.state.decode_matches_prefill());
    for token in [3, 9, 4, 1] {
        session.check(&model, token);
    }
}

/// The encoder output belongs to the whole batch, so only a full focus is accepted.
#[test]
fn only_all_rows_can_be_focused() {
    let mut state = empty(&model(), 3, 4);
    state.focus_rows(0..3).unwrap();
    assert_eq!((state.allocated_rows(), state.focused_rows()), (3, 0..3));
    let error = state.focus_rows(0..2).unwrap_err();
    assert!(error.to_string().contains("cannot focus"), "{error}");
}

/// A loaded state continues exactly, with or without a source mask, bound or not.
#[test]
fn saved_states_continue_exactly() {
    let model = model();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("state");
    for (rows, masked) in [(PAIR, true), (FULL, false)] {
        let mut session = Session::new(&model, 8, &rows, masked);
        session.state.save(&path, "t5@1").unwrap();
        let mut restored = Session::new(&model, 8, &PAIR, true);
        assert!(restored.state.load(&path, "t5@2").is_err());
        restored.check(&model, 1);
        restored.state.load(&path, "t5@1").unwrap();
        restored.encoder = session.encoder.clone();
        restored.rows = session.rows.clone();
        restored.masked = masked;
        restored.check(&model, 6);
        session.check(&model, 7);
    }

    empty(&model, 2, 8).save(&path, "t5@1").unwrap();
    let mut bound = Session::new(&model, 8, &PAIR, true).state;
    bound.load(&path, "t5@1").unwrap();
    assert!(!bound.has_encoder_cache());
    assert_eq!(bound.lengths(), [0, 0]);
}

/// Bytes of a saved session after replacing text in the header.
fn altered(session: &Session, from: &str, to: &str) -> Vec<u8> {
    let mut bytes = Vec::new();
    session.state.write_file(&mut bytes, "t5@1").unwrap();
    let header = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let text = String::from_utf8(bytes[8..header].to_vec()).unwrap();
    assert!(text.contains(from), "{text}");
    let text = text.replace(from, to);
    let mut altered = (text.len() as u64).to_le_bytes().to_vec();
    altered.extend_from_slice(text.as_bytes());
    altered.extend_from_slice(&bytes[header..]);
    altered
}

/// Inconsistent encoder data in a file is refused and changes nothing.
#[test]
fn damaged_encoder_data_is_refused() {
    let model = model();
    let session = Session::new(&model, 8, &PAIR, true);
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("state");
    let mut target = Session::new(&model, 8, &PAIR, true);
    let mut refuse = |bytes: Vec<u8>, reason: &str| {
        fs::write(&path, bytes).unwrap();
        let error = target.state.load(&path, "t5@1").unwrap_err();
        assert!(error.to_string().contains(reason), "{reason}: {error}");
        target.check(&model, 2);
    };
    let geometry = r#"\"source\":{\"tokens\":5,\"width\":8,\"masked\":true}"#;
    refuse(
        altered(&session, geometry, r#"\"source\":null"#),
        "without an encoder output",
    );
    for empty in [
        r#"\"source\":{\"tokens\":0,\"width\":8,\"masked\":true}"#,
        r#"\"source\":{\"tokens\":5,\"width\":0,\"masked\":true}"#,
    ] {
        refuse(altered(&session, geometry, empty), "is empty");
    }
    refuse(
        altered(
            &session,
            geometry,
            r#"\"source\":{\"tokens\":5,\"width\":8,\"masked\":false}"#,
        ),
        "tensors",
    );
    // The mask is the only integer tensor and has the narrowest rows; find it by its offsets.
    let mut bytes = Vec::new();
    session.state.write_file(&mut bytes, "t5@1").unwrap();
    let parsed = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let mask = parsed.tensor("source.token_mask").unwrap().data();
    let start = mask.as_ptr() as usize - bytes.as_ptr() as usize;
    bytes[start] = 2;
    refuse(bytes, "other than 0 and 1");
}
