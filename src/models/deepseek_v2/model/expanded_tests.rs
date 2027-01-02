//! What edited latents, keys, and values leave in the cache, and when they leave it.
//!
//! The reference of every check is one stateless pass over the text that the rows hold, with
//! the same edits at the same tokens. The texts of the rows are right-padded in it, so a
//! column is a position.

use core::slice;

use burn::tensor::{Bool, DType};
use proptest::prelude::*;

use super::super::tests_support::Design;
use super::*;
use crate::{
    CausalLanguageModel, CausalLmInput, DecodeInput, ForwardOptions,
    architecture::{DecodeState, HookedCausalLanguageModel, TokenMask},
    cache::TransactionalCache,
    intervention::{Hooks, Layer, Point, Selection, Stack},
    layout::reshape,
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

/// The block that the checks of a single edit change.
const EDITED: usize = 1;

/// The activations whose edits stay in the cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    /// What the cache stores of a token for all heads.
    Latent,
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
    const ALL: [Self; 5] = [
        Self::Latent,
        Self::Key,
        Self::Value,
        Self::KeyInput,
        Self::ValueInput,
    ];

    /// Returns the point in `block` with one state per head, `[batch, head, token, channel]`.
    fn head_point(self, block: usize) -> Option<Point<4>> {
        let points = Layer::decoder(block).self_attention();
        match self {
            Self::Latent => None,
            Self::Key => Some(points.key()),
            Self::Value => Some(points.value()),
            Self::KeyInput => Some(points.key_input()),
            Self::ValueInput => Some(points.value_input()),
        }
    }
}

/// One edit of a call: the numbers that it selects are [bent](bend).
#[derive(Clone, Copy, Debug)]
struct Change {
    /// The edited activation.
    place: Place,
    /// The only row that changes, or all of them.
    row: Option<usize>,
    /// The only column of the call that changes, or all of them.
    column: Option<usize>,
    /// The only head that changes, or all of them. A latent belongs to every head.
    head: Option<usize>,
}

impl Change {
    /// Changes everything that a call shows at `place`.
    fn all(place: Place) -> Self {
        Self {
            place,
            row: None,
            column: None,
            head: None,
        }
    }

    /// Returns the part of `point` that changes.
    fn select<const D: usize>(self, point: Point<D>) -> Selection<D> {
        let mut selection = Selection::from(point);
        if let Some(row) = self.row {
            selection = selection.batch(row);
        }
        if let Some(column) = self.column {
            selection = selection.tokens(column..=column);
        }
        if let Some(head) = self.head {
            selection = selection.head(head);
        }
        selection
    }

    /// Whether the token in row `cell[0]` and column `cell[1]` of the call changes.
    fn reaches(self, cell: [usize; 2]) -> bool {
        self.row.is_none_or(|row| row == cell[0])
            && self.column.is_none_or(|column| column == cell[1])
    }
}

/// The edit of every check.
fn bend<const D: usize>(shown: Tensor<B, D>) -> Tensor<B, D> {
    shown * -0.75 + 0.375
}

/// What a call edits in each of the two blocks.
type Changes = [Option<Change>; 2];

/// One call: a column of tokens for each of its positions, and its edits.
#[derive(Clone, Debug)]
struct Call {
    /// The tokens of both rows, column by column, none where a row has none.
    columns: Vec<[Option<i64>; 2]>,
    /// What it edits.
    changes: Changes,
}

impl Call {
    /// Returns a call without edits.
    fn plain(columns: &[[Option<i64>; 2]]) -> Self {
        Self {
            columns: columns.to_vec(),
            changes: [None; 2],
        }
    }

    /// Returns a call that changes `change` in block [`EDITED`].
    fn edited(columns: &[[Option<i64>; 2]], change: Change) -> Self {
        Self {
            columns: columns.to_vec(),
            changes: [None, Some(change)],
        }
    }

    /// Puts a token into every empty cell.
    fn filled(mut self) -> Self {
        for cell in self.columns.iter_mut().flatten() {
            cell.get_or_insert(6);
        }
        self
    }

    /// Whether a row has a token.
    fn has_tokens(&self) -> bool {
        self.columns.iter().flatten().any(Option::is_some)
    }

    /// Returns the tokens with their mask.
    fn input(&self) -> DecodeInput<B> {
        let device = Default::default();
        let cells = |row: usize| self.columns.iter().map(move |column| column[row]);
        let cells = cells(0).chain(cells(1)).collect::<Vec<_>>();
        let shape = [2, self.columns.len()];
        let tokens = cells.iter().map(|token| token.unwrap_or(0)).collect();
        let valid = cells.iter().map(Option::is_some).collect();
        DecodeInput::new(Tensor::from_data(TensorData::new(tokens, shape), &device)).with_mask(
            TokenMask::new(Tensor::from_data(
                TensorData::new::<bool, _>(valid, shape),
                &device,
            )),
        )
    }

    /// [Bends](bend) what each change selects, or makes it infinite.
    fn register(&self, hooks: &mut Hooks<'_, B>, is_finite: bool) {
        for (block, change) in self.changes.into_iter().enumerate() {
            let Some(change) = change else { continue };
            match change.place.head_point(block) {
                Some(point) => register(hooks, change.select(point), is_finite),
                None => {
                    let latent = Layer::decoder(block).self_attention().kv_latent();
                    register(hooks, change.select(latent), is_finite);
                }
            }
        }
    }

    /// Returns the tokens of the first `columns` columns of `row`.
    fn tokens(&self, row: usize, columns: usize) -> impl Iterator<Item = Token> + '_ {
        let columns = self.columns[..columns].iter().enumerate();
        columns.filter_map(move |(column, tokens)| {
            Some(Token {
                id: tokens[row]?,
                cell: [row, column],
                changes: self.changes,
            })
        })
    }
}

/// [Bends](bend) the numbers of `selection`, or makes them infinite.
fn register<const D: usize>(hooks: &mut Hooks<'_, B>, selection: Selection<D>, is_finite: bool) {
    hooks.edit(selection, move |shown| {
        if is_finite {
            bend(shown)
        } else {
            shown.full_like(f32::INFINITY)
        }
    });
}

/// One token of a row.
#[derive(Clone, Copy, Debug)]
struct Token {
    /// Its ID.
    id: i64,
    /// Its row and column in the call that stored it.
    cell: [usize; 2],
    /// What that call edited.
    changes: Changes,
}

impl Token {
    /// Whether an edit reached what `head` takes from this token at `place` of `block`.
    fn is_edited(&self, block: usize, place: Place, head: usize) -> bool {
        self.changes[block].is_some_and(|change| {
            change.place == place
                && change.reaches(self.cell)
                && change.head.is_none_or(|own| own == head)
        })
    }
}

/// Returns the logits after the last token of every row, from one stateless pass.
fn stateless(model: &Model, rows: &[Vec<Token>]) -> Vec<f32> {
    /// Bends the numbers at `point` that `marks` names, with one entry per channel.
    fn bend_marked<const D: usize>(
        hooks: &mut Hooks<'_, B>,
        point: Point<D>,
        marks: Tensor<B, D, Bool>,
    ) {
        hooks.edit(point, move |shown| {
            let marks = marks.clone().expand(shown.dims());
            shown.clone().mask_where(marks, bend(shown))
        });
    }
    let device = Default::default();
    let columns = rows.iter().map(Vec::len).max().unwrap();
    let marks = |matches: &dyn Fn(&Token) -> bool| {
        let row = |row: &Vec<Token>| {
            let mut cells = row.iter().map(matches).collect::<Vec<_>>();
            cells.resize(columns, false);
            cells
        };
        let cells = rows.iter().flat_map(row).collect::<Vec<_>>();
        Tensor::<B, 2, Bool>::from_data(TensorData::new(cells, [rows.len(), columns]), &device)
    };
    let tokens = rows
        .iter()
        .flat_map(|row| (0..columns).map(|column| row.get(column).map_or(0, |token| token.id)))
        .collect::<Vec<_>>();
    let text = CausalLmInput {
        token_ids: Tensor::from_data(TensorData::new(tokens, [rows.len(), columns]), &device),
        token_mask: Some(TokenMask::new(marks(&|_| true))),
        position_ids: None,
    };
    let mut hooks = Hooks::new();
    for (block, place) in [0, 1]
        .into_iter()
        .flat_map(|block| Place::ALL.map(|place| (block, place)))
    {
        let marks = |head| marks(&|token| token.is_edited(block, place, head));
        match place.head_point(block) {
            Some(point) => {
                let marks = [0, 1].map(|head| reshape(marks(head), [rows.len(), 1, columns, 1]));
                bend_marked(&mut hooks, point, Tensor::cat(marks.to_vec(), 1));
            }
            None => {
                let latent = Layer::decoder(block).self_attention().kv_latent();
                bend_marked(
                    &mut hooks,
                    latent,
                    reshape(marks(0), [rows.len(), columns, 1]),
                );
            }
        }
    }
    let output = model.forward_with_hooks(text, &ForwardOptions::default(), &mut hooks);
    host(output.unwrap().logits)
}

/// Runs `call` and returns the logits after the last token of every row.
fn append(model: &Model, state: &mut DeepseekV2DecodeState<B>, call: &Call) -> Result<Vec<f32>> {
    let mut hooks = Hooks::new();
    if call.has_tokens() {
        call.register(&mut hooks, true);
    }
    let options = ForwardOptions::default();
    let output = model.decode_with_hooks(call.input(), state, &options, &mut hooks)?;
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
    /// A call.
    Append(
        /// Its tokens and edits.
        Call,
    ),
    /// The same call, but its edits store infinite numbers, and it fails after the last layer.
    Fail(
        /// Its tokens and edits.
        Call,
    ),
    /// Speculative calls in one transaction, of whose columns the first ones are accepted.
    Speculate(
        /// Their tokens, one in every cell, and their edits.
        Vec<Call>,
        /// The number of accepted columns, every column if it is larger. Without a number
        /// all calls are rolled back.
        Option<usize>,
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

/// Draws a call of one to three columns.
fn calls() -> impl Strategy<Value = Call> {
    let token = || prop::option::weighted(0.8, 0_i64..32);
    let columns = prop::collection::vec([token(), token()], 1..=3);
    let change = || {
        let place = prop::sample::select(Place::ALL.to_vec());
        let one = |count: usize| prop::option::of(0..count);
        prop::option::of((place, one(2), one(3), one(2)))
    };
    (columns, [change(), change()]).prop_map(|(columns, changes)| Call {
        changes: changes.map(|change| {
            change.map(|(place, row, column, head)| Change {
                place,
                row,
                column: column.map(|column| column % columns.len()),
                head: head.filter(|_| place != Place::Latent),
            })
        }),
        columns,
    })
}

/// Draws a sequence of operations.
fn operations() -> impl Strategy<Value = Vec<Operation>> {
    let operation = prop_oneof![
        5 => calls().prop_map(Operation::Append),
        1 => calls().prop_map(Operation::Fail),
        2 => (prop::collection::vec(calls(), 1..=2), prop::option::of(0_usize..=6))
            .prop_map(|(calls, kept)| {
                Operation::Speculate(calls.into_iter().map(Call::filled).collect(), kept)
            }),
        2 => [0..CAPACITY, 0..CAPACITY].prop_map(Operation::Truncate),
        2 => [0_usize..2, 0_usize..2].prop_map(Operation::Reorder),
        1 => Just(Operation::Reset),
    ];
    prop::collection::vec(operation, 1..8)
}

/// Runs `call` up to its last norm, where it fails.
///
/// Its tokens do not exist afterwards, so they cannot be a part of any reference.
fn fail(model: &Model, state: &mut DeepseekV2DecodeState<B>, call: &Call) {
    let mut hooks = Hooks::new();
    call.register(&mut hooks, false);
    for block in (0..2).filter(|&block| call.changes[block].is_some()) {
        // The router refuses what attention makes of infinite numbers.
        let output = Layer::decoder(block).attention_output();
        hooks.edit(output, |output| output.zeros_like());
    }
    hooks.try_edit(Stack::Decoder.final_norm(), |_| {
        Err(crate::Error::Generation("deliberate".into()))
    });
    let options = ForwardOptions::default();
    let error = model
        .decode_with_hooks(call.input(), state, &options, &mut hooks)
        .unwrap_err();
    assert!(
        matches!(error, crate::Error::Intervention { .. }),
        "{error}"
    );
}

/// Applies `operation` to a state and to the texts that describe it.
fn apply(
    model: &Model,
    state: &mut DeepseekV2DecodeState<B>,
    rows: &mut Vec<Vec<Token>>,
    operation: &Operation,
) {
    let width = |calls: &[Call]| calls.iter().map(|call| call.columns.len()).sum::<usize>();
    // One slot per row stays free for the last call of the test.
    let fits = |rows: &[Vec<Token>], calls: &[Call]| {
        rows.iter().all(|row| row.len() + width(calls) < CAPACITY)
    };
    let extend = |rows: &mut Vec<Vec<Token>>, call: &Call, kept: usize| {
        for (index, row) in rows.iter_mut().enumerate() {
            row.extend(call.tokens(index, kept));
        }
    };
    match operation {
        Operation::Append(call) if fits(rows, slice::from_ref(call)) => {
            append(model, state, call).unwrap();
            extend(rows, call, call.columns.len());
        }
        Operation::Fail(call) if fits(rows, slice::from_ref(call)) && call.has_tokens() => {
            let before = expanded(state);
            fail(model, state, call);
            assert_eq!(expanded(state), before, "a failed pass expanded a layer");
        }
        Operation::Speculate(calls, kept) if fits(rows, calls) => {
            let mark = state.mark().unwrap();
            for call in calls {
                append(model, state, call).unwrap();
            }
            let kept = kept.map(|kept| kept.min(width(calls)));
            match kept {
                Some(kept) => state.commit_prefix(mark, kept).unwrap(),
                None => state.rollback(mark).unwrap(),
            }
            let mut left = kept.unwrap_or(0);
            for call in calls {
                let own = left.min(call.columns.len());
                extend(rows, call, own);
                left -= own;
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
        // The text would not fit, or the call has no token to fail at.
        _ => {}
    }
}

/// Asserts that edits stay with their tokens through `operations` on a decode state.
///
/// A call without hooks, which appends `last`, sees what one stateless pass over the text
/// that is left computes with the edits of the tokens that are left. A layer is expanded
/// exactly as long as a row holds a token of a call that edited its keys or values, whether
/// or not the edit reached that token.
fn assert_edits_follow(design: Design, operations: &[Operation], last: [i64; 2]) {
    let model = design.model(71);
    let mut state = empty_state(&model);
    let mut rows = vec![Vec::new(), Vec::new()];
    for operation in operations {
        apply(&model, &mut state, &mut rows, operation);
        let lengths = rows.iter().map(Vec::len).collect::<Vec<_>>();
        assert_eq!(state.lengths(), lengths, "after {operation:?}");
        let mut layers = vec![0, 1];
        layers.retain(|&block| {
            let mut changes = rows
                .iter()
                .flatten()
                .filter_map(|token| token.changes[block]);
            changes.any(|change| change.place != Place::Latent)
        });
        assert_eq!(expanded(&state), layers, "after {operation:?}");
    }
    let last = Call::plain(&[last.map(Some)]);
    let actual = append(&model, &mut state, &last).unwrap();
    for (index, row) in rows.iter_mut().enumerate() {
        row.extend(last.tokens(index, 1));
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
    let changes = [
        vec![Operation::Truncate([3, 1])],
        vec![Operation::Truncate([2, 2])],
        vec![Operation::Reorder([1, 0]), Operation::Truncate([1, 3])],
        vec![Operation::Reorder([1, 0]), Operation::Truncate([2, 2])],
        vec![Operation::Reorder([0, 0]), Operation::Truncate([2, 3])],
        vec![Operation::Reorder([1, 1])],
        vec![Operation::Reset],
    ];
    for place in [Place::Latent, Place::Key] {
        // Only the first row holds an edited token, its third and last one.
        let start = [
            Operation::Append(Call::plain(&[[Some(3), Some(12)], [Some(8), Some(30)]])),
            Operation::Append(Call::edited(&[[Some(17), None]], Change::all(place))),
        ];
        for change in &changes {
            let operations = [&start, change.as_slice()].concat();
            for design in Design::ALL {
                assert_edits_follow(design, &operations, [25, 9]);
            }
        }
    }
}

/// A layer stays expanded until no token of a call with an edited key is left.
///
/// The edit reaches only the second of three tokens. The state remembers the call, not the
/// token, so the layer returns to its latents only without the first one.
#[test]
fn a_layer_returns_with_the_last_token_of_an_edited_call() {
    let change = Change {
        row: Some(0),
        column: Some(1),
        head: Some(1),
        ..Change::all(Place::Value)
    };
    let columns = [[3, 12], [8, 30], [17, 5]].map(|column| column.map(Some));
    let model = Design::V2.model(75);
    let mut state = empty_state(&model);
    append(&model, &mut state, &Call::edited(&columns, change)).unwrap();
    for (lengths, layers) in [
        ([2, 0], [EDITED].as_slice()),
        ([1, 0], &[EDITED]),
        ([0, 0], &[]),
    ] {
        state.truncate(&lengths).unwrap();
        assert_eq!(expanded(&state), layers, "{lengths:?}");
    }
}

/// A failed pass expands no layer, and no later pass reads what it wrote.
///
/// The first row is longer than the second, whose slots after its end hold infinite numbers
/// when the last call reads as many slots of both.
#[test]
fn abandoned_keys_leave_no_trace() {
    for place in Place::ALL {
        let edited = |columns: &[_]| Call::edited(columns, Change::all(place));
        let operations = [
            Operation::Append(Call::plain(&[[Some(3), Some(12)]])),
            Operation::Fail(edited(&[[Some(5), Some(6)]])),
            Operation::Append(edited(&[[Some(8), Some(30)]])),
            Operation::Append(Call::plain(&[[Some(17), None]])),
            Operation::Fail(edited(&[[Some(5), Some(6)], [Some(7), Some(4)]])),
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
    let last = Call::plain(&[[Some(25), Some(9)]]);
    for design in Design::ALL {
        let model = design.model(72);
        let continued = |prompt: &Call| {
            let mut state = empty_state(&model);
            append(&model, &mut state, prompt).unwrap();
            append(&model, &mut state, &last).unwrap()
        };
        let untouched = continued(&Call::plain(&columns));
        for place in Place::ALL {
            let prompt = Call::edited(&columns, Change::all(place));
            let rows = [0, 1].map(|row| {
                let tokens = prompt.tokens(row, columns.len());
                tokens.chain(last.tokens(row, 1)).collect::<Vec<_>>()
            });
            let actual = continued(&prompt);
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
    append(&model, &mut state, &Call::plain(&[[Some(3), Some(12)]])).unwrap();
    assert_eq!(
        state.last_execution_path(),
        Some(MlaExecutionPath::AbsorbedDecode)
    );
    assert!(expanded(&state).is_empty());

    let edited = Call::edited(&[[Some(17), None]], Change::all(Place::Key));
    append(&model, &mut state, &edited).unwrap();
    assert_eq!(expanded(&state), [EDITED]);
    let config = model.config();
    let width = config.num_attention_heads * (config.qk_head_dim() + config.v_head_dim);
    let more = width * DType::F32.size();
    assert_eq!(state.bytes_per_token(), per_token + more);
    assert_eq!(state.allocated_bytes(), total + 2 * CAPACITY * more);
    let path = Some(MlaExecutionPath::ReferenceUnabsorbed);
    assert_eq!(state.last_execution_path(), path);
    append(&model, &mut state, &Call::plain(&[[Some(8), Some(5)]])).unwrap();
    assert_eq!(
        state.last_execution_path(),
        path,
        "the edited key is still there"
    );

    // The first row loses its two latest tokens, the second none.
    state.truncate(&[1, 2]).unwrap();
    assert!(expanded(&state).is_empty());
    assert_eq!(state.allocated_bytes(), total);
    append(&model, &mut state, &Call::plain(&[[Some(8), Some(5)]])).unwrap();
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
