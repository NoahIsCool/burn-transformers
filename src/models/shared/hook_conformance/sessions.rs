//! What happens to a cache between two hook passes, checked on random sessions.
//!
//! The parent module splits one text into passes. A session does more between them: it takes
//! proposals back or keeps some of them, moves, duplicates, and empties rows, and abandons
//! passes. After each of these the cache has to hold exactly the tokens that remain, together
//! with all that actions did to them, in every mixer: keys and values as well as recurrent
//! matrices and the histories of convolutions.
//!
//! [`assert_session_conforms`] plays the events of a [`Session`] and keeps on the host what
//! each row should hold: its tokens, and the edits that acted on each of them. Whatever a pass
//! returns or shows for a row then has to be what one stateless pass over that row alone
//! gives, without padding, without other rows, and with the same edits. The edits differ
//! between rows, so a row that continues from the state of another one is noticed even if
//! their texts agree.

use burn::tensor::Tensor;
use proptest::{prelude::*, sample::Index};

use super::{
    Captured, HookCase, TestHooks, all_outputs, assert_agrees, capture_all, continuation,
    follows_tokens, host, read_all, returned, stateless,
};
use crate::{
    Error, Result,
    architecture::{DecodeState, HookedCausalLanguageModel},
    cache::{CacheConfig, TensorCacheMark, TensorDecodeState},
    intervention::{Axis, Hooks, Point, PointInfo},
    models::shared::test_support::{TestBackend, register_failing_edit},
};

/// Tokens that one row of a session's cache can hold.
const CAPACITY: usize = 14;

/// Proposals that one row of a session's cache can hold.
const PROPOSALS: usize = 5;

/// Largest accepted difference, relative above one.
///
/// Rounding alone stayed below 2e-6 in 1,500 sessions of each family with recurrences, but not
/// below 1e-6 (Apple M3 Max, Flex). The limit leaves room for the kernels of other processors.
const TOLERANCE: f32 = 2e-5;

/// How a check drives the decode states of a family.
pub(crate) struct SessionStates<M: HookedCausalLanguageModel<TestBackend>> {
    /// Allocates a state with room for a number of proposals in every row.
    pub(crate) allocate: fn(&M, CacheConfig, usize) -> Result<M::State>,
    /// Borrows the tensors of a state, which hold its transaction.
    pub(crate) tensors: fn(&mut M::State) -> &mut TensorDecodeState<TestBackend>,
    /// Whether the states can hold proposals. Without them a session marks nothing.
    pub(crate) proposes: bool,
    /// Whether a row needs a token in the cache before it can propose several at once.
    pub(crate) proposals_extend: bool,
}

// What happens.

/// A batch of rows and what happens to them, in order.
#[derive(Clone, Debug)]
pub(crate) struct Session {
    /// Number of rows.
    batch: usize,
    /// What happens. The first and the last event are passes.
    events: Vec<Event>,
}

/// One event of a session. An event that is impossible when its turn comes does nothing.
#[derive(Clone, Debug)]
enum Event {
    /// A pass over new columns.
    Pass(
        /// The columns and actions.
        Pass,
    ),
    /// A pass over new columns in which an edit fails.
    Abandoned(
        /// The columns and the other actions.
        Pass,
        /// Picks the point of the failing edit.
        Index,
    ),
    /// Proposals follow.
    Mark,
    /// Each row keeps a prefix of its proposals.
    Commit(
        /// Pick how many proposals each row keeps.
        Vec<Index>,
    ),
    /// No row keeps a proposal.
    Rollback,
    /// Each row continues from the state of some row.
    Reorder(
        /// Pick the row whose state each row takes.
        Vec<Index>,
    ),
    /// Some rows start again from nothing.
    Forget(
        /// Whether each row is one of them.
        Vec<bool>,
    ),
}

/// One pass and its actions.
#[derive(Clone, Debug)]
struct Pass {
    /// The new columns of each row; `None` is a column without a token.
    rows: Vec<Vec<Option<i64>>>,
    /// Edits of single tokens.
    edits: Vec<Edit>,
    /// Points that the pass captures.
    captures: Vec<Index>,
    /// Whether the pass is a `prefill` if every row has a token.
    prompt: bool,
}

impl Pass {
    /// Returns the tokens that `row` gets.
    fn tokens(&self, row: usize) -> usize {
        self.rows[row].iter().flatten().count()
    }

    /// Returns the edits that act on one column of `row`, in their order.
    fn edits_of(&self, row: usize, column: usize) -> impl Iterator<Item = &Edit> {
        let (batch, width) = (self.rows.len(), self.rows[row].len());
        self.edits
            .iter()
            .filter(move |edit| edit.row.index(batch) == row && edit.column.index(width) == column)
    }
}

/// The edit `f x + x² / 4` of one token of one row.
#[derive(Clone, Debug)]
struct Edit {
    /// Picks a point that takes edits.
    point: Index,
    /// Picks the row.
    row: Index,
    /// Picks the column.
    column: Index,
    /// The factor `f`.
    factor: f32,
}

/// Draws sessions of up to three rows that begin and end with a pass.
///
/// Proposals come together with what happens to them. Drawn one by one, a mark, a pass, and a
/// rollback rarely followed each other: a pass read what a rollback had left behind in only two
/// of 96 sessions, and a rollback that restored nothing went unnoticed. Now it is one in four.
pub(crate) fn random_sessions(vocabulary: usize) -> impl Strategy<Value = Session> {
    (1_usize..4).prop_flat_map(move |batch| {
        let pass = || random_passes(vocabulary, batch);
        let picks = || prop::collection::vec(any::<Index>(), batch);
        let abandoned =
            || (pass(), any::<Index>()).prop_map(|(pass, at)| Event::Abandoned(pass, at));
        let alone = prop_oneof![
            4 => pass().prop_map(Event::Pass),
            1 => abandoned(),
            3 => picks().prop_map(Event::Reorder),
            2 => prop::collection::vec(any::<bool>(), batch).prop_map(Event::Forget),
        ];
        let proposed = prop_oneof![6 => pass().prop_map(Event::Pass), 1 => abandoned()];
        let end = prop_oneof![2 => picks().prop_map(Event::Commit), 1 => Just(Event::Rollback)];
        let transaction = (prop::collection::vec(proposed, 1..4), end);
        let transaction = transaction
            .prop_map(|(proposed, end)| [vec![Event::Mark], proposed, vec![end]].concat());
        let part = prop_oneof![5 => alone.prop_map(|event| vec![event]), 2 => transaction];
        let parts = prop::collection::vec(part, 2..6);
        (pass(), parts, pass()).prop_map(move |(first, parts, last)| {
            let (first, last) = (vec![Event::Pass(first)], vec![Event::Pass(last)]);
            Session {
                batch,
                events: [first, parts.concat(), last].concat(),
            }
        })
    })
}

/// Draws a pass over one to four columns with padding anywhere.
fn random_passes(vocabulary: usize, batch: usize) -> impl Strategy<Value = Pass> {
    let token = 0..i64::try_from(vocabulary).unwrap();
    let factor = prop::sample::select(vec![0.25_f32, 0.5, 0.75]);
    let edit = (any::<[Index; 3]>(), factor);
    let edit = edit.prop_map(|([point, row, column], factor)| Edit {
        point,
        row,
        column,
        factor,
    });
    (1_usize..5).prop_flat_map(move |width| {
        let column = prop::option::weighted(0.8, token.clone());
        let row = prop::collection::vec(column, width);
        let parts = (
            prop::collection::vec(row, batch),
            prop::collection::vec(edit.clone(), 0..4),
            prop::collection::vec(any::<Index>(), 0..3),
            any::<bool>(),
        );
        parts.prop_map(|(rows, edits, captures, prompt)| Pass {
            rows,
            edits,
            captures,
            prompt,
        })
    })
}

// What the rows should hold.

/// A token that a row holds, with the edits that acted on it in their order.
#[derive(Clone, Debug)]
struct Held {
    /// The token.
    token: i64,
    /// Edited points and the factors of their edits.
    edits: Vec<(PointInfo, f32)>,
}

/// What each row of a session holds, as the host knows it.
struct Expected {
    /// Committed tokens of each row.
    kept: Vec<Vec<Held>>,
    /// Proposals of each row inside a transaction.
    proposed: Option<Vec<Vec<Held>>>,
}

impl Expected {
    /// Returns all tokens that a pass of `row` continues from.
    fn visible(&self, row: usize) -> Vec<Held> {
        let mut held = self.kept[row].clone();
        if let Some(proposed) = &self.proposed {
            held.extend_from_slice(&proposed[row]);
        }
        held
    }

    /// Whether every row can take the tokens of a pass.
    fn has_room_for(&self, pass: &Pass) -> bool {
        (0..pass.rows.len()).all(|row| {
            let added = pass.tokens(row);
            let proposed = self.proposed.as_ref();
            let proposed = proposed.map(|rows| rows[row].len() + added);
            self.visible(row).len() + added <= CAPACITY
                && proposed.is_none_or(|proposed| proposed <= PROPOSALS)
        })
    }

    /// Appends the tokens of a pass, each with the edits that acted on it.
    fn append(&mut self, pass: &Pass, points: &[PointInfo]) {
        let rows = self.proposed.as_mut().unwrap_or(&mut self.kept);
        for (row, (held, columns)) in rows.iter_mut().zip(&pass.rows).enumerate() {
            held.extend(columns.iter().enumerate().filter_map(|(column, token)| {
                let edits = pass.edits_of(row, column);
                Some(Held {
                    token: (*token)?,
                    edits: edits
                        .map(|edit| (edit.point.get(points).clone(), edit.factor))
                        .collect(),
                })
            }));
        }
    }
}

// The check.

/// A session in progress: a decode state, and what it should hold.
struct Player<'a, M: HookedCausalLanguageModel<TestBackend>> {
    /// The tested model.
    model: &'a M,
    /// How to drive its states.
    states: &'a SessionStates<M>,
    /// The tested state.
    state: M::State,
    /// The start of the open transaction.
    mark: Option<TensorCacheMark>,
    /// What the state should hold.
    expected: Expected,
    /// Every point of the model.
    catalog: Vec<PointInfo>,
    /// The points that take edits of single tokens.
    edited: Vec<PointInfo>,
    /// The points that a pass can show like a stateless one.
    captured: Vec<PointInfo>,
}

/// Plays a session and compares every pass with stateless passes over each row's own tokens.
pub(crate) fn assert_session_conforms<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    session: &Session,
    states: &SessionStates<M>,
) {
    let catalog = model.cached_activation_points().unwrap();
    let mut edited = catalog.clone();
    edited.retain(|point| follows_tokens(point) && !point.is_read_only());
    // A stateless pass also scores the keys that its causal mask hides.
    let mut captured = catalog.clone();
    captured.retain(|point| follows_tokens(point) && !point.name.ends_with(".scores"));
    let config = CacheConfig::new(session.batch, CAPACITY).unwrap();
    let mut player = Player {
        model,
        states,
        state: (states.allocate)(model, config, PROPOSALS).unwrap(),
        mark: None,
        expected: Expected {
            kept: vec![Vec::new(); session.batch],
            proposed: None,
        },
        catalog,
        edited,
        captured,
    };
    for (index, event) in session.events.iter().enumerate() {
        player.play(&format!("event {index}"), event);
        let lengths = player.expected.kept.iter().map(Vec::len);
        let lengths = lengths.collect::<Vec<_>>();
        assert_eq!(player.state.lengths(), lengths, "event {index}: tokens");
    }
}

impl<M: HookedCausalLanguageModel<TestBackend>> Player<'_, M> {
    /// Borrows the tensors of the state.
    fn tensors(&mut self) -> &mut TensorDecodeState<TestBackend> {
        (self.states.tensors)(&mut self.state)
    }

    /// Lets one event happen to the state and to what it should hold.
    fn play(&mut self, context: &str, event: &Event) {
        match event {
            Event::Pass(pass) => self.pass(context, pass, None),
            Event::Abandoned(pass, point) => self.pass(context, pass, Some(point)),
            Event::Mark => {
                let empty = self.expected.kept.iter().any(Vec::is_empty);
                if self.states.proposes && !(self.states.proposals_extend && empty) {
                    self.mark = Some(self.tensors().begin_transaction().unwrap());
                    self.expected.proposed = Some(vec![Vec::new(); self.expected.kept.len()]);
                }
            }
            Event::Commit(prefixes) => {
                let open = self.mark.take().zip(self.expected.proposed.take());
                let Some((mark, proposed)) = open else {
                    return;
                };
                let lengths = prefixes.iter().zip(&proposed);
                let lengths = lengths.map(|(prefix, row)| prefix.index(row.len() + 1));
                let lengths = lengths.collect::<Vec<_>>();
                self.tensors()
                    .commit_prefixes(mark, &lengths, None)
                    .unwrap();
                for ((kept, row), length) in
                    self.expected.kept.iter_mut().zip(proposed).zip(lengths)
                {
                    kept.extend(row.into_iter().take(length));
                }
            }
            Event::Rollback => {
                if let Some(mark) = self.mark.take() {
                    self.tensors().rollback(mark).unwrap();
                    self.expected.proposed = None;
                }
            }
            Event::Reorder(parents) => {
                let kept = &mut self.expected.kept;
                let parents = parents.iter().map(|parent| parent.index(kept.len()));
                let parents = parents.collect::<Vec<_>>();
                self.state.reorder(&parents).unwrap();
                *kept = parents.iter().map(|&parent| kept[parent].clone()).collect();
            }
            Event::Forget(rows) => {
                let kept = &mut self.expected.kept;
                let forgotten = kept.iter_mut().zip(rows).filter(|(_, row)| **row);
                forgotten.for_each(|(held, _)| held.clear());
                let lengths = kept.iter().map(Vec::len).collect::<Vec<_>>();
                self.state.truncate(&lengths).unwrap();
            }
        }
    }

    /// Runs a pass and compares it, or lets it fail at the picked point.
    fn pass(&mut self, context: &str, pass: &Pass, failing: Option<&Index>) {
        let batch = pass.rows.len();
        let active = (0..batch).filter(|&row| pass.tokens(row) > 0).count();
        if active == 0 || !self.expected.has_room_for(pass) {
            return;
        }
        let rows = pass.rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let width = rows[0].len();
        let mut hooks = Hooks::new();
        for edit in &pass.edits {
            let token = [edit.row.index(batch), edit.column.index(width)];
            bend_token(&mut hooks, edit.point.get(&self.edited), token, edit.factor);
        }
        if let Some(point) = failing {
            register_failing_edit(&mut hooks, point.get(&self.catalog));
        }
        let watched = pass.captures.iter().map(|point| point.get(&self.captured));
        let watched = watched.cloned().collect::<Vec<_>>();
        let captures = capture_all(&mut hooks, &watched);
        let input = HookCase::new(&rows, width).input(0..width);
        let (model, state, options) = (self.model, &mut self.state, all_outputs());
        let output = if pass.prompt && active == batch {
            model.prefill_with_hooks(input, state, &options, &mut hooks)
        } else {
            model.decode_with_hooks(continuation(input), state, &options, &mut hooks)
        };
        if failing.is_some() {
            let error = output.map(|_| ()).unwrap_err();
            assert!(matches!(error, Error::Intervention { .. }), "{error}");
            return;
        }
        let output = returned(&output.unwrap());
        let captures = read_all(&hooks, &captures);
        self.expected.append(pass, &self.edited);
        for (row, columns) in pass.rows.iter().enumerate() {
            let tokens = pass.tokens(row);
            if tokens == 0 {
                continue;
            }
            let held = self.expected.visible(row);
            let (alone, shown) = run_alone(self.model, &held, &watched).unwrap();
            let columns = (0..width).filter(|&column| columns[column].is_some());
            for (token, column) in (held.len() - tokens..).zip(columns) {
                let context = format!("{context}, row {row}, column {column}");
                let agree = |name: &str, actual: &[f32], expected: &[f32]| {
                    let context = format!("{context}: {name}");
                    assert_agrees(&context, actual, expected, TOLERANCE, |_| true);
                };
                for ((name, actual), (_, expected)) in output.iter().zip(&alone) {
                    agree(name, &one(actual, row, column), &one(expected, 0, token));
                }
                for (actual, expected) in captures.iter().zip(&shown) {
                    let actual_token = of_token(actual, row, column, held.len());
                    let expected_token = of_token(expected, 0, token, held.len());
                    agree(&actual.point.name, &actual_token, &expected_token);
                }
            }
        }
    }
}

/// What a stateless pass returns, by name, and what it captured.
type Alone = (Vec<(String, Tensor<TestBackend, 3>)>, Vec<Captured>);

/// Runs one stateless pass over the tokens of one row, with the edits that acted on them.
fn run_alone<M: HookedCausalLanguageModel<TestBackend>>(
    model: &M,
    held: &[Held],
    watched: &[PointInfo],
) -> Result<Alone> {
    let tokens = held.iter().map(|held| Some(held.token)).collect::<Vec<_>>();
    let case = HookCase::new(&[&tokens], tokens.len());
    let mut hooks = Hooks::new();
    for (token, held) in held.iter().enumerate() {
        for (point, factor) in &held.edits {
            bend_token(&mut hooks, point, [0, token], *factor);
        }
    }
    let captures = capture_all(&mut hooks, watched);
    let output = stateless(model, &case, &mut hooks)?;
    Ok((returned(&output), read_all(&hooks, &captures)))
}

/// Registers the edit `f x + x² / 4` of one `[row, column]` token.
pub(super) fn bend_token(
    hooks: &mut TestHooks<'_>,
    point: &PointInfo,
    token: [usize; 2],
    factor: f32,
) {
    /// Registers it at a point of known rank.
    fn typed<const D: usize>(
        hooks: &mut TestHooks<'_>,
        point: &PointInfo,
        [row, column]: [usize; 2],
        factor: f32,
    ) {
        let point = Point::<D>::try_from(point.clone()).expect("catalog point has this rank");
        let token = point.tokens(column..column + 1);
        hooks.edit(token.slice(Axis::Batch, row..row + 1), move |x| {
            x.clone() * factor + x.clone() * x * 0.25
        });
    }
    match point.rank() {
        2 => typed::<2>(hooks, point, token, factor),
        3 => typed::<3>(hooks, point, token, factor),
        4 => typed::<4>(hooks, point, token, factor),
        5 => typed::<5>(hooks, point, token, factor),
        rank => panic!("no token point has rank {rank}: {}", point.name),
    }
}

/// Returns one token of one row of a `[batch, token, channel]` output.
pub(super) fn one(output: &Tensor<TestBackend, 3>, row: usize, token: usize) -> Vec<f32> {
    host(output.clone().narrow(0, row, 1).narrow(1, token, 1))
}

/// Returns what a capture holds for one token of one row, over all other axes in their order.
///
/// Links are those to the first `keys` cached tokens. A pass in which other rows hold more
/// tokens has further ones, which have to be zero.
pub(super) fn of_token(captured: &Captured, row: usize, token: usize, keys: usize) -> Vec<f32> {
    let axes = &captured.point.axes;
    let mut selected = Vec::new();
    for (element, &value) in captured.values.iter().enumerate() {
        let mut rest = element;
        let (mut wanted, mut cached) = (true, true);
        for (axis, extent) in axes.iter().zip(&captured.shape).rev() {
            let index = rest % extent;
            rest /= extent;
            match axis {
                Axis::Batch => wanted &= index == row,
                axis if axis.follows_tokens() => wanted &= index == token,
                Axis::Key => cached &= index < keys,
                _ => {}
            }
        }
        if wanted && cached {
            selected.push(value);
        } else if wanted {
            let name = &captured.point.name;
            assert_eq!(value, 0.0, "{name}: a link to a token that nobody cached");
        }
    }
    selected
}
