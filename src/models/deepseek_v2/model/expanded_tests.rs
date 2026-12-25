//! What edited keys and values leave in the cache, and when they leave it.
//!
//! The reference of every check is one stateless pass over the text that the rows hold, with
//! the same edits at the same tokens. The texts of the rows are right-padded in it, so a
//! column is a position.

use burn::tensor::{Bool, DType};
use proptest::prelude::*;

use super::super::tests_support::Design;
use super::*;
use crate::{
    CausalLanguageModel, CausalLmInput, DecodeInput, ForwardOptions,
    architecture::{DecodeState, HookedCausalLanguageModel, TokenMask},
    cache::TransactionalCache,
    intervention::{Hooks, Layer, Point, Stack},
    models::{
        deepseek_v2::model::{DeepseekV2DecodeState, DeepseekV2ForCausalLm, MlaExecutionPath},
        llama::model::test_support::{B, host, input, ints, mask, max_gap},
    },
};

/// The tested model.
type Model = DeepseekV2ForCausalLm<B>;

/// Largest accepted difference of two logits, relative above one.
const TOLERANCE: f32 = 2e-5;

/// Tokens that a row can hold.
const CAPACITY: usize = 12;

/// The block whose keys the edits change.
const EDITED: usize = 1;

/// The four activations that no latent expresses after an edit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    /// Keys of single heads.
    Key,
    /// Values of single heads.
    Value,
    /// What single heads read for their keys.
    KeyInput,
    /// What single heads read for their values.
    ValueInput,
}

impl Place {
    /// Every place.
    const ALL: [Self; 4] = [Self::Key, Self::Value, Self::KeyInput, Self::ValueInput];

    /// Returns the point in block [`EDITED`], `[batch, head, token, channel]`.
    fn point(self) -> Point<4> {
        let points = Layer::decoder(EDITED).self_attention();
        match self {
            Self::Key => points.key(),
            Self::Value => points.value(),
            Self::KeyInput => points.key_input(),
            Self::ValueInput => points.value_input(),
        }
    }
}

/// The edit of every check, different for the two heads.
fn bend(shown: Tensor<B, 4>) -> Tensor<B, 4> {
    let factors = Tensor::<B, 4>::from_data([[[[0.25]], [[-1.5]]]], &shown.device());
    shown * factors + 0.375
}

/// One token of a row and the place at which an action edited it.
type Token = (i64, Option<Place>);

/// Returns the logits after the last token of every row, from one stateless pass.
fn stateless(model: &Model, rows: &[Vec<Token>]) -> Vec<f32> {
    let columns = rows.iter().map(Vec::len).max().unwrap();
    let place = |matches: &dyn Fn(Option<&Token>) -> bool| {
        let cells = rows
            .iter()
            .flat_map(|row| (0..columns).map(|column| matches(row.get(column))))
            .collect::<Vec<_>>();
        Tensor::<B, 2, Bool>::from_data(
            TensorData::new(cells, [rows.len(), columns]),
            &Default::default(),
        )
    };
    let tokens = rows
        .iter()
        .flat_map(|row| (0..columns).map(|column| row.get(column).map_or(0, |token| token.0)))
        .collect::<Vec<_>>();
    let text = CausalLmInput {
        token_ids: Tensor::from_data(
            TensorData::new(tokens, [rows.len(), columns]),
            &Default::default(),
        ),
        token_mask: Some(TokenMask::new(place(&|token| token.is_some()))),
        position_ids: None,
    };
    let mut hooks = Hooks::new();
    for edited in Place::ALL {
        let cells = place(&|token| token.is_some_and(|token| token.1 == Some(edited)));
        hooks.edit(edited.point(), move |shown| {
            let cells = cells.clone().reshape([rows.len(), 1, columns, 1]);
            let cells = cells.expand(shown.dims());
            shown.clone().mask_where(cells, bend(shown))
        });
    }
    let output = model.forward_with_hooks(text, &ForwardOptions::default(), &mut hooks);
    host(output.unwrap().logits)
}

/// Appends `columns` of one token per row, with an edit at `edited` for all of them.
///
/// Returns the logits after the last token of every row.
fn append(
    model: &Model,
    state: &mut DeepseekV2DecodeState<B>,
    columns: &[[Option<i64>; 2]],
    edited: Option<Place>,
) -> Result<Vec<f32>> {
    let device = Default::default();
    let cells = |row: usize| columns.iter().map(move |column| column[row]);
    let cells = cells(0).chain(cells(1)).collect::<Vec<_>>();
    let shape = [2, columns.len()];
    let tokens = cells.iter().map(|token| token.unwrap_or(0)).collect();
    let valid = cells.iter().map(Option::is_some).collect();
    let step = DecodeInput::new(Tensor::from_data(TensorData::new(tokens, shape), &device))
        .with_mask(TokenMask::new(Tensor::from_data(
            TensorData::new::<bool, _>(valid, shape),
            &device,
        )));
    let mut hooks = Hooks::new();
    if let Some(place) = edited.filter(|_| cells.iter().any(Option::is_some)) {
        hooks.edit(place.point(), bend);
    }
    let output = model.decode_with_hooks(step, state, &ForwardOptions::default(), &mut hooks)?;
    Ok(host(output.logits))
}

/// Allocates a state for two rows of up to [`CAPACITY`] tokens.
fn empty_state(model: &Model) -> DeepseekV2DecodeState<B> {
    let config = CacheConfig::new(2, CAPACITY).unwrap();
    model
        .new_decode_state_for(config, &Default::default())
        .unwrap()
}

/// Lists the expanded layers of a state.
fn expanded(state: &DeepseekV2DecodeState<B>) -> Vec<usize> {
    state.expanded_layers().collect()
}

/// Something that can happen to a decode state with two rows.
#[derive(Clone, Debug)]
enum Operation {
    /// A call with one token per row and column, none where a column has none.
    Append(
        /// The tokens of both rows, column by column.
        Vec<[Option<i64>; 2]>,
        /// What the call edits.
        Option<Place>,
    ),
    /// The same call, which stores infinite numbers at the place and fails after the last layer.
    Fail(
        /// The tokens of both rows, column by column.
        Vec<[Option<i64>; 2]>,
        /// What the call edits.
        Option<Place>,
    ),
    /// A speculative call, of whose columns the first ones are accepted, or none.
    Speculate(
        /// The tokens of both rows, column by column.
        Vec<[i64; 2]>,
        /// What the call edits.
        Option<Place>,
        /// The number of accepted columns; every column if it is larger.
        usize,
    ),
    /// Keeps at most so many tokens per row.
    Truncate(
        /// The number of tokens that each row keeps.
        [usize; 2],
    ),
    /// Gives each row what the named row holds.
    Reorder(
        /// The row that each row continues.
        [usize; 2],
    ),
    /// Clears every row.
    Reset,
}

/// Draws a sequence of operations.
fn operations() -> impl Strategy<Value = Vec<Operation>> {
    let token = || 0_i64..32;
    let maybe = move || prop::option::weighted(0.8, token());
    let columns = move || prop::collection::vec([maybe(), maybe()], 1..=3);
    let place = || prop::option::of(prop::sample::select(Place::ALL.to_vec()));
    let operation = prop_oneof![
        5 => (columns(), place()).prop_map(|(columns, place)| Operation::Append(columns, place)),
        1 => (columns(), place()).prop_map(|(columns, place)| Operation::Fail(columns, place)),
        2 => (prop::collection::vec([token(), token()], 1..=3), place(), 0_usize..=3)
            .prop_map(|(columns, place, kept)| Operation::Speculate(columns, place, kept)),
        2 => [0..CAPACITY, 0..CAPACITY].prop_map(Operation::Truncate),
        2 => [0_usize..2, 0_usize..2].prop_map(Operation::Reorder),
        1 => Just(Operation::Reset),
    ];
    prop::collection::vec(operation, 1..8)
}

/// Applies `operation` to a state and to the texts that describe it.
fn apply(
    model: &Model,
    state: &mut DeepseekV2DecodeState<B>,
    rows: &mut Vec<Vec<Token>>,
    operation: &Operation,
) {
    // One slot per row stays free for the last call of the test.
    let fits =
        |rows: &[Vec<Token>], columns: usize| rows.iter().all(|row| row.len() + columns < CAPACITY);
    match operation {
        Operation::Append(columns, place) if fits(rows, columns.len()) => {
            append(model, state, columns, *place).unwrap();
            for column in columns {
                for (row, token) in rows.iter_mut().zip(column) {
                    row.extend(token.map(|token| (token, *place)));
                }
            }
        }
        Operation::Fail(columns, place) if fits(rows, columns.len()) => {
            // Its tokens do not exist, so they cannot be a part of any reference.
            let before = expanded(state);
            let failing = |columns: &[[Option<i64>; 2]], state: &mut _| {
                let valid = columns
                    .iter()
                    .any(|column| column.iter().any(Option::is_some));
                if !valid {
                    return;
                }
                let tokens = Tensor::cat(
                    columns
                        .iter()
                        .map(|column| ints(column.map(|token| [token.unwrap_or(0)])))
                        .collect(),
                    1,
                );
                let mut hooks = Hooks::new();
                if let Some(place) = place {
                    hooks.edit(place.point(), |shown| shown.full_like(f32::INFINITY));
                    // The router refuses what attention makes of them.
                    let output = Layer::decoder(EDITED).attention_output();
                    hooks.edit(output, |output| output.zeros_like());
                }
                hooks.try_edit(Stack::Decoder.final_norm(), |_| {
                    Err(crate::Error::Generation("deliberate".into()))
                });
                let step = DecodeInput::new(tokens);
                let options = ForwardOptions::default();
                let error = model
                    .decode_with_hooks(step, state, &options, &mut hooks)
                    .unwrap_err();
                assert!(
                    matches!(error, crate::Error::Intervention { .. }),
                    "{error}"
                );
            };
            failing(columns, state);
            assert_eq!(expanded(state), before, "a failed pass expanded a layer");
        }
        Operation::Speculate(columns, place, kept) if fits(rows, columns.len()) => {
            let mark = state.mark().unwrap();
            let proposals = columns.iter().map(|column| column.map(Some));
            append(model, state, &proposals.collect::<Vec<_>>(), *place).unwrap();
            let kept = (*kept).min(columns.len());
            if kept == 0 {
                state.rollback(mark).unwrap();
            } else {
                state.commit_prefix(mark, kept).unwrap();
            }
            for column in &columns[..kept] {
                for (row, &token) in rows.iter_mut().zip(column) {
                    row.push((token, *place));
                }
            }
        }
        Operation::Truncate(lengths) => {
            for (row, &length) in rows.iter_mut().zip(lengths) {
                row.truncate(length);
            }
            let lengths = rows.iter().map(Vec::len).collect::<Vec<_>>();
            state.truncate(&lengths).unwrap();
        }
        Operation::Reorder(sources) => {
            state.reorder(sources).unwrap();
            *rows = sources.iter().map(|&row| rows[row].clone()).collect();
        }
        Operation::Reset => {
            state.reset().unwrap();
            rows.iter_mut().for_each(Vec::clear);
        }
        // The text would not fit.
        _ => {}
    }
}

/// Asserts that edits stay with their tokens through `operations` on a decode state.
///
/// A call without hooks, which appends `last`, sees what one stateless pass over the text
/// that is left computes with the edits of the tokens that are left. A layer is expanded
/// exactly as long as a row holds an edited token.
fn assert_edits_follow(design: Design, operations: &[Operation], last: [i64; 2]) {
    let model = design.model(71);
    let mut state = empty_state(&model);
    let mut rows = vec![Vec::new(), Vec::new()];
    for operation in operations {
        apply(&model, &mut state, &mut rows, operation);
        let lengths = rows.iter().map(Vec::len).collect::<Vec<_>>();
        assert_eq!(state.lengths(), lengths, "after {operation:?}");
        let is_edited = rows.iter().flatten().any(|(_, place)| place.is_some());
        let layers = if is_edited { vec![EDITED] } else { Vec::new() };
        assert_eq!(expanded(&state), layers, "after {operation:?}");
    }
    let actual = append(&model, &mut state, &[last.map(Some)], None).unwrap();
    for (row, token) in rows.iter_mut().zip(last) {
        row.push((token, None));
    }
    let gap = max_gap(&actual, &stateless(&model, &rows));
    assert!(gap <= TOLERANCE, "{operations:?}, then {rows:?}: {gap:e}");
}

proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(192))]

    /// Edits stay with their tokens through every operation on a decode state.
    #[test]
    fn edits_stay_with_their_tokens(
        design in prop::sample::select(Design::ALL.to_vec()),
        operations in operations(),
        last in [0_i64..32, 0_i64..32],
    ) {
        assert_edits_follow(design, &operations, last);
    }
}

/// Edited tokens move with their row, whichever row a call shortens or drops then.
#[test]
fn edits_move_and_leave_with_their_row() {
    // Only the first row holds an edited token, its third and last one.
    let start = [
        Operation::Append(vec![[Some(3), Some(12)], [Some(8), Some(30)]], None),
        Operation::Append(vec![[Some(17), None]], Some(Place::Key)),
    ];
    let changes = [
        vec![Operation::Truncate([3, 1])],
        vec![Operation::Truncate([2, 2])],
        vec![Operation::Reorder([1, 0]), Operation::Truncate([1, 3])],
        vec![Operation::Reorder([1, 0]), Operation::Truncate([2, 2])],
        vec![Operation::Reorder([0, 0]), Operation::Truncate([2, 3])],
        vec![Operation::Reorder([1, 1])],
        vec![Operation::Reset],
    ];
    for change in changes {
        let operations = [start.to_vec(), change].concat();
        for design in Design::ALL {
            assert_edits_follow(design, &operations, [25, 9]);
        }
    }
}

/// A failed pass expands no layer, and no later pass reads what it wrote.
///
/// The first row is longer than the second, whose slots after its end hold infinite numbers
/// when the last call reads as many slots of both.
#[test]
fn abandoned_keys_leave_no_trace() {
    for place in Place::ALL {
        let operations = [
            Operation::Append(vec![[Some(3), Some(12)]], None),
            Operation::Fail(vec![[Some(5), Some(6)]], Some(place)),
            Operation::Append(vec![[Some(8), Some(30)]], Some(place)),
            Operation::Append(vec![[Some(17), None]], None),
            Operation::Fail(vec![[Some(5), Some(6)], [Some(7), Some(4)]], Some(place)),
        ];
        for design in Design::ALL {
            assert_edits_follow(design, &operations, [25, 9]);
        }
    }
}

/// An edit in a prompt changes what plain calls compute afterwards, at every place.
#[test]
fn plain_calls_read_the_edited_keys() {
    let columns = [[3, 12], [17, 5], [8, 30]].map(|column| column.map(Some));
    for design in Design::ALL {
        let model = design.model(72);
        let continued = |edited| {
            let mut state = empty_state(&model);
            append(&model, &mut state, &columns, edited).unwrap();
            append(&model, &mut state, &[[Some(25), Some(9)]], None).unwrap()
        };
        let untouched = continued(None);
        for place in Place::ALL {
            let mut rows = [0, 1].map(|row| {
                let tokens = columns
                    .iter()
                    .map(|column| (column[row].unwrap(), Some(place)));
                tokens.collect::<Vec<_>>()
            });
            rows[0].push((25, None));
            rows[1].push((9, None));
            let actual = continued(Some(place));
            let gap = max_gap(&actual, &stateless(&model, &rows));
            assert!(gap <= TOLERANCE, "{design:?}, {place:?}: {gap:e}");
            let effect = max_gap(&actual, &untouched);
            assert!(effect > 1e-3, "{design:?}, {place:?}: {effect:e}");
        }
    }
}

/// Only the edited layer takes the memory of ordinary keys and values, and only while it needs it.
#[test]
fn memory_counts_the_expanded_layers() {
    let model = Design::V3.model(73);
    let mut state = empty_state(&model);
    let (total, per_token) = (state.allocated_bytes(), state.bytes_per_token());
    assert_eq!(total, 2 * CAPACITY * per_token);
    append(&model, &mut state, &[[Some(3), Some(12)]], None).unwrap();
    assert_eq!(
        state.last_execution_path(),
        Some(MlaExecutionPath::AbsorbedDecode)
    );
    assert!(expanded(&state).is_empty());

    append(&model, &mut state, &[[Some(17), None]], Some(Place::Key)).unwrap();
    assert_eq!(expanded(&state), [EDITED]);
    let config = model.config();
    let width = config.num_attention_heads * (config.qk_head_dim() + config.v_head_dim);
    let more = width * DType::F32.size();
    assert_eq!(state.bytes_per_token(), per_token + more);
    assert_eq!(state.allocated_bytes(), total + 2 * CAPACITY * more);
    let path = Some(MlaExecutionPath::ReferenceUnabsorbed);
    assert_eq!(state.last_execution_path(), path);
    append(&model, &mut state, &[[Some(8), Some(5)]], None).unwrap();
    assert_eq!(
        state.last_execution_path(),
        path,
        "the edited key is still there"
    );

    // The first row loses its two latest tokens, the second none.
    state.truncate(&[1, 2]).unwrap();
    assert!(expanded(&state).is_empty());
    assert_eq!(state.allocated_bytes(), total);
    append(&model, &mut state, &[[Some(8), Some(5)]], None).unwrap();
    assert_eq!(
        state.last_execution_path(),
        Some(MlaExecutionPath::AbsorbedDecode)
    );
}

/// The cache holds an edited latent itself.
#[test]
fn an_edited_latent_is_stored() {
    let model = Design::Lite.model(74);
    let mut state = empty_state(&model);
    let mut hooks = Hooks::new();
    let point = Layer::decoder(0).self_attention().kv_latent();
    hooks.edit(&point, |latent| latent * -0.5 + 0.25);
    let edited = hooks.capture(&point);
    let prompt = input(ints([[3, 17, 8], [12, 5, 30]]), None, None);
    let options = ForwardOptions::default();
    model
        .prefill_with_hooks(prompt, &mut state, &options, &mut hooks)
        .unwrap();
    let edited = hooks.get(&edited).unwrap();
    let [_, tokens, rank] = edited.dims();
    let stored = state.layer_storage(0).unwrap();
    let stored = stored.slice([0..2, 0..tokens, 0..rank]);
    assert_eq!(host(stored), host(edited));
    assert!(expanded(&state).is_empty());
}

/// A state is refused by a model whose heads have other extents, although the latents agree.
#[test]
fn states_of_other_heads_are_refused() {
    let model = Design::Lite.model(76);
    let mut state = empty_state(&model);
    let mut config = model.config().clone();
    config.v_head_dim += 1;
    let other = DeepseekV2ForCausalLm::<B>::init(config, &Default::default()).unwrap();
    let step = DecodeInput::new(ints([[3], [4]])).with_mask(mask([[true], [true]]));
    let options = ForwardOptions::default();
    let error = other.decode(step, &mut state, &options).unwrap_err();
    assert!(error.to_string().contains("incompatible"), "{error}");
}
