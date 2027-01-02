//! Edited keys and values of rows that are copied, cleared, focused, forked, or saved.
//!
//! As in the tests of the parent module, the reference is one stateless pass over the text
//! that the rows hold, with the same edits at the same tokens. The texts of the rows are
//! right-padded in it, so a column is a position.

use burn::tensor::{Bool, Tensor, TensorData};
use proptest::prelude::*;

use crate::{
    CausalLanguageModel, CausalLmInput, DecodeInput, ForwardOptions,
    architecture::{DecodeState, HookedCausalLanguageModel, TokenMask},
    cache::{CacheConfig, RowCopy},
    intervention::{Hooks, Layer},
    models::{
        deepseek_v2::model::{DeepseekV2DecodeState, DeepseekV2ForCausalLm, tests_support::Design},
        llama::model::test_support::{B, host, max_gap},
    },
};

/// The tested model.
type Model = DeepseekV2ForCausalLm<B>;

/// Largest accepted difference of two logits, relative above one.
const TOLERANCE: f32 = 2e-5;

/// Tokens that a row can hold.
const CAPACITY: usize = 12;

/// The block whose keys and values the edits change.
const EDITED: usize = 1;

/// One token of a row, and whether the call that appended it edited its keys and values.
type Token = (i64, bool);

/// Edits the keys and values of every token, or of those that `marked` `[batch, token]` names.
///
/// The edit is different for the two heads, which no latent expresses.
fn edit(hooks: &mut Hooks<'_, B>, marked: Option<Tensor<B, 2, Bool>>) {
    let points = Layer::decoder(EDITED).self_attention();
    for point in [points.key(), points.value()] {
        let marked = marked.clone();
        hooks.edit(point, move |shown| {
            let factors = Tensor::<B, 4>::from_data([[[[0.25]], [[-1.5]]]], &shown.device());
            let bent = shown.clone() * factors + 0.375;
            let Some(marked) = marked.clone() else {
                return bent;
            };
            let [rows, _, tokens, _] = shown.dims();
            let marked = marked.reshape([rows, 1, tokens, 1]).expand(shown.dims());
            shown.mask_where(marked, bent)
        });
    }
}

/// Returns the logits after the last token of every row, from one stateless pass.
fn stateless(model: &Model, rows: &[Vec<Token>]) -> Vec<f32> {
    let device = Default::default();
    let shape = [rows.len(), rows.iter().map(Vec::len).max().unwrap()];
    let cells = rows
        .iter()
        .flat_map(|row| (0..shape[1]).map(|column| row.get(column).copied()))
        .collect::<Vec<_>>();
    let marks = |matches: fn(Option<Token>) -> bool| {
        let marks = cells.iter().copied().map(matches).collect::<Vec<_>>();
        Tensor::<B, 2, Bool>::from_data(TensorData::new(marks, shape), &device)
    };
    let tokens = cells.iter().map(|token| token.map_or(0, |token| token.0));
    let tokens = TensorData::new(tokens.collect::<Vec<_>>(), shape);
    let text = CausalLmInput {
        token_ids: Tensor::from_data(tokens, &device),
        token_mask: Some(TokenMask::new(marks(|token| token.is_some()))),
        position_ids: None,
    };
    let mut hooks = Hooks::new();
    edit(
        &mut hooks,
        Some(marks(|token| token.is_some_and(|token| token.1))),
    );
    let output = model.forward_with_hooks(text, &ForwardOptions::default(), &mut hooks);
    host(output.unwrap().logits)
}

/// Appends tokens to the rows that `state` shows to a call, none where a cell is empty.
///
/// Returns the logits after the last token of each of these rows.
fn append(
    model: &Model,
    state: &mut DeepseekV2DecodeState<B>,
    rows: &[Vec<Option<i64>>],
    is_edited: bool,
) -> Vec<f32> {
    let device = Default::default();
    let cells = rows.concat();
    let shape = [rows.len(), rows[0].len()];
    let tokens = cells.iter().map(|token| token.unwrap_or(0)).collect();
    let valid = cells.iter().map(Option::is_some).collect();
    let step = DecodeInput::new(Tensor::from_data(TensorData::new(tokens, shape), &device))
        .with_mask(TokenMask::new(Tensor::from_data(
            TensorData::new::<bool, _>(valid, shape),
            &device,
        )));
    let mut hooks = Hooks::new();
    if is_edited && cells.iter().any(Option::is_some) {
        edit(&mut hooks, None);
    }
    let output = model.decode_with_hooks(step, state, &ForwardOptions::default(), &mut hooks);
    host(output.unwrap().logits)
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

/// New tokens of both rows, column by column, none where a cell is empty.
type Columns = Vec<[Option<i64>; 2]>;

/// What each row becomes: a row of the source and how many of its tokens, or nothing new.
///
/// Every token if the source has fewer.
type Copies = [Option<(usize, usize)>; 2];

/// Returns the copies that turn rows into those of `source`.
fn row_copies(copies: &Copies, source: &[Vec<Token>]) -> Vec<RowCopy> {
    let copies = copies.iter().enumerate();
    let copies = copies.filter_map(|(row, copy)| copy.map(|(from, length)| (row, from, length)));
    copies
        .map(|(row, from, length)| RowCopy::prefix(from, row, length.min(source[from].len())))
        .collect()
}

/// Returns `rows` after the copies.
fn copied(copies: &Copies, source: &[Vec<Token>], rows: &[Vec<Token>]) -> Vec<Vec<Token>> {
    let prefix = |(from, length): (usize, usize)| {
        let source = source[from].iter().take(length);
        source.copied().collect()
    };
    let copies = copies.iter().zip(rows);
    copies
        .map(|(copy, row)| copy.map_or_else(|| row.clone(), prefix))
        .collect()
}

/// Something that can happen to a decode state with two rows.
#[derive(Clone, Debug)]
enum Operation {
    /// A call that appends to both rows.
    Append(
        /// The new tokens.
        Columns,
        /// Whether it edits them.
        bool,
    ),
    /// A call that sees one row alone.
    Focused(
        /// The row.
        usize,
        /// Its new tokens.
        Vec<i64>,
        /// Whether it edits them.
        bool,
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
    /// Empties one row.
    Clear(
        /// The row.
        usize,
    ),
    /// Gives both rows the first tokens of rows, at once.
    Copy(
        /// What each row becomes.
        Copies,
    ),
    /// Gives rows the first tokens of rows of another state.
    Exchange {
        /// Whether the other state is a fork of this one, or a new one.
        forked: bool,
        /// What a call appends to the other state before.
        columns: Columns,
        /// Whether that call edits its tokens.
        is_edited: bool,
        /// What each row becomes.
        copies: Copies,
        /// Whether the other state receives the rows of this one, and is the one to go on with.
        reversed: bool,
    },
}

/// Draws a sequence of operations.
fn operations() -> impl Strategy<Value = Vec<Operation>> {
    let token = || 0_i64..32;
    let maybe = move || prop::option::weighted(0.8, token());
    let columns = move || prop::collection::vec([maybe(), maybe()], 1..=3);
    let copy = || prop::option::weighted(0.7, (0_usize..2, 0..CAPACITY));
    let copies = move || [copy(), copy()];
    let operation = prop_oneof![
        4 => (columns(), any::<bool>())
            .prop_map(|(columns, is_edited)| Operation::Append(columns, is_edited)),
        3 => (0_usize..2, prop::collection::vec(token(), 1..=3), any::<bool>())
            .prop_map(|(row, tokens, is_edited)| Operation::Focused(row, tokens, is_edited)),
        1 => [0..CAPACITY, 0..CAPACITY].prop_map(Operation::Truncate),
        1 => [0_usize..2, 0_usize..2].prop_map(Operation::Reorder),
        1 => (0_usize..2).prop_map(Operation::Clear),
        2 => copies().prop_map(Operation::Copy),
        3 => (any::<bool>(), columns(), any::<bool>(), copies(), any::<bool>()).prop_map(
            |(forked, columns, is_edited, copies, reversed)| Operation::Exchange {
                forked,
                columns,
                is_edited,
                copies,
                reversed,
            }
        ),
    ];
    prop::collection::vec(operation, 1..8)
}

/// Applies `operation` to a state and to the texts that describe it.
///
/// A call whose tokens would not fit is left out. One slot per row stays free for the last
/// call of the test.
fn apply(
    model: &Model,
    state: &mut DeepseekV2DecodeState<B>,
    rows: &mut Vec<Vec<Token>>,
    operation: &Operation,
) {
    let fits = |columns: usize| rows.iter().all(|row| row.len() + columns < CAPACITY);
    match operation {
        Operation::Append(columns, is_edited) if fits(columns.len()) => {
            let new = [0, 1].map(|row| columns.iter().map(|column| column[row]).collect());
            append(model, state, &new, *is_edited);
            for (row, new) in rows.iter_mut().zip(new) {
                row.extend(new.into_iter().flatten().map(|token| (token, *is_edited)));
            }
        }
        Operation::Focused(row, tokens, is_edited) if fits(tokens.len()) => {
            state.focus_rows(*row..*row + 1).unwrap();
            let new = tokens.iter().copied().map(Some).collect();
            append(model, state, &[new], *is_edited);
            state.focus_rows(0..2).unwrap();
            rows[*row].extend(tokens.iter().map(|&token| (token, *is_edited)));
        }
        Operation::Append(..) | Operation::Focused(..) => {}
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
        Operation::Clear(row) => {
            state.clear_rows(&[*row]).unwrap();
            rows[*row].clear();
        }
        Operation::Copy(copies) => {
            state.copy_rows_within(&row_copies(copies, rows)).unwrap();
            *rows = copied(copies, rows, rows);
        }
        Operation::Exchange {
            forked,
            columns,
            is_edited,
            copies,
            reversed,
        } => {
            let (mut other, mut texts) = match forked {
                true => (state.fork().unwrap(), rows.clone()),
                false => (empty_state(model), vec![Vec::new(), Vec::new()]),
            };
            let first = Operation::Append(columns.clone(), *is_edited);
            apply(model, &mut other, &mut texts, &first);
            if *reversed {
                core::mem::swap(state, &mut other);
                core::mem::swap(rows, &mut texts);
            }
            state
                .copy_rows(&other, &row_copies(copies, &texts))
                .unwrap();
            *rows = copied(copies, &texts, rows);
            // What happens to the other state afterwards must not show in this one.
            let last = Operation::Append(vec![[Some(1), Some(2)]], true);
            apply(model, &mut other, &mut texts, &last);
        }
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
        let is_edited = rows.iter().flatten().any(|token| token.1);
        let layers = if is_edited { vec![EDITED] } else { Vec::new() };
        assert_eq!(expanded(&state), layers, "after {operation:?}");
    }
    let actual = append(
        &model,
        &mut state,
        &last.map(|token| vec![Some(token)]),
        false,
    );
    for (row, token) in rows.iter_mut().zip(last) {
        row.push((token, false));
    }
    let gap = max_gap(&actual, &stateless(&model, &rows));
    assert!(gap <= TOLERANCE, "{operations:?}, then {rows:?}: {gap:e}");
}

proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(192))]

    /// Edits stay with their tokens wherever their rows go.
    #[test]
    fn edits_go_where_their_rows_go(
        design in prop::sample::select(Design::ALL.to_vec()),
        operations in operations(),
        last in [0_i64..32, 0_i64..32],
    ) {
        assert_edits_follow(design, &operations, last);
    }
}

/// A call that edits one row leaves the other one unexpanded until a call appends to it.
///
/// The latents of a row without a new token are not read, so expanding it then would store
/// keys of tokens that the row does not hold.
#[test]
fn idle_rows_are_expanded_by_their_next_call() {
    let start = [
        Operation::Append(vec![[Some(3), Some(12)], [Some(8), Some(30)]], false),
        Operation::Append(vec![[Some(17), None]], true),
    ];
    for middle in [
        vec![],
        vec![Operation::Focused(1, vec![5, 6], false)],
        vec![Operation::Copy([None, Some((1, 1))])],
    ] {
        let operations = [start.to_vec(), middle].concat();
        for design in Design::ALL {
            assert_edits_follow(design, &operations, [25, 9]);
        }
    }
}

/// Rows that join an expanded layer, or bring the first edited key to a state, keep their text.
#[test]
fn edited_keys_travel_with_copied_rows() {
    let texts = vec![
        [Some(3), Some(12)],
        [Some(8), Some(30)],
        [Some(17), Some(4)],
    ];
    for (own, other) in [(false, true), (true, false), (true, true)] {
        for copies in [
            [None, Some((0, 3))],
            [Some((1, 2)), None],
            [Some((1, 1)), Some((0, 3))],
            [Some((1, 0)), Some((1, 3))],
        ] {
            for reversed in [false, true] {
                let operations = [
                    Operation::Append(texts[..2].to_vec(), own),
                    Operation::Exchange {
                        forked: false,
                        columns: texts.clone(),
                        is_edited: other,
                        copies,
                        reversed,
                    },
                ];
                assert_edits_follow(Design::Lite, &operations, [25, 9]);
            }
        }
    }
}

/// A state file has no place for edited keys, and loading one forgets those of the state.
#[test]
fn states_with_edited_keys_are_not_saved() {
    let model = Design::V3.model(77);
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("state.safetensors");
    let mut state = empty_state(&model);
    append(&model, &mut state, &[vec![Some(3)], vec![Some(12)]], false);
    state.save(&path, "tiny").unwrap();
    append(&model, &mut state, &[vec![Some(17)], vec![None]], true);

    let refused = folder.path().join("refused.safetensors");
    let error = state.save(&refused, "tiny").unwrap_err();
    assert!(error.to_string().contains("layer 1"), "{error}");
    assert!(!refused.exists());

    let error = state.load(&path, "another").unwrap_err();
    assert!(error.to_string().contains("another"), "{error}");
    let layers = expanded(&state);
    assert_eq!(layers, [EDITED], "a failed load changed the state");
    state.load(&path, "tiny").unwrap();
    assert!(expanded(&state).is_empty());
    let actual = append(&model, &mut state, &[vec![Some(8)], vec![Some(5)]], false);
    let rows = [[3, 8], [12, 5]].map(|row| row.map(|token| (token, false)).to_vec());
    assert!(max_gap(&actual, &stateless(&model, &rows)) <= TOLERANCE);
    state.save(&refused, "tiny").unwrap();
}

/// A refused copy changes neither the latents nor the expanded layers.
#[test]
fn refused_copies_change_nothing() {
    let model = Design::Lite.model(78);
    let mut state = empty_state(&model);
    let texts = [[3, 8], [12, 30]];
    let start = texts.map(|row| row.map(Some).to_vec());
    append(&model, &mut state, &start, false);
    let mut edited = state.fork().unwrap();
    append(&model, &mut edited, &[vec![Some(17)], vec![None]], true);

    let whole = [RowCopy::whole(0, 1)];
    for copies in [
        vec![RowCopy::whole(0, 2)],
        vec![RowCopy::whole(2, 0)],
        vec![RowCopy::prefix(0, 1, 4)],
        vec![RowCopy::whole(0, 1), RowCopy::whole(1, 1)],
    ] {
        state.copy_rows(&edited, &copies).unwrap_err();
        edited.copy_rows_within(&copies).unwrap_err();
    }
    edited.focus_rows(0..1).unwrap();
    let error = state.copy_rows(&edited, &whole).unwrap_err();
    assert!(error.to_string().contains("focus"), "{error}");
    edited.focus_rows(1..3).unwrap_err();
    assert_eq!(edited.focused_rows(), 0..1);
    edited.focus_rows(0..2).unwrap();

    let mut config = model.config().clone();
    config.v_head_dim += 1;
    let other = DeepseekV2ForCausalLm::<B>::init(config, &Default::default()).unwrap();
    let error = empty_state(&other).copy_rows(&edited, &whole).unwrap_err();
    assert!(error.to_string().contains("same heads"), "{error}");

    assert_eq!(
        (state.lengths(), edited.lengths()),
        (&[2, 2][..], &[3, 2][..])
    );
    assert_eq!(
        (expanded(&state), expanded(&edited)),
        (vec![], vec![EDITED])
    );
    let plain = texts.map(|row| row.map(|token| (token, false)).to_vec());
    let mut longer = plain.clone();
    longer[0].push((17, true));
    for (mut state, mut rows) in [(state, plain), (edited, longer)] {
        let actual = append(&model, &mut state, &[vec![Some(25)], vec![Some(9)]], false);
        rows[0].push((25, false));
        rows[1].push((9, false));
        assert!(max_gap(&actual, &stateless(&model, &rows)) <= TOLERANCE);
    }
}
