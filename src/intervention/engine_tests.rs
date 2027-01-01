//! Scopes over several passes, compared with one stateless pass over the same text.
//!
//! The toy model computes one attention with exact small integers on the host, so
//! its cached and stateless evaluations agree bit for bit and every difference is
//! the hook engine's. Its cache deliberately stores padding-free tokens, reversed
//! keys, and stale values in unused slots.

use std::{
    cell::RefCell,
    ops::Range,
    panic::{AssertUnwindSafe, catch_unwind},
};

use burn::{
    backend::Flex,
    tensor::{Bool, DType, Tensor, TensorData},
};
use proptest::{prelude::*, sample::Index};

use super::*;
use crate::intervention::{
    Layer,
    random_actions::{Text, random_actions},
};

/// Deterministic F32 CPU backend used to inspect hook values exactly.
type Cpu = Flex<f32, i32>;

/// One batch of tokens; `None` is padding.
type Rows = Vec<Vec<Option<f32>>>;

/// The toy model's residual point, `[batch, token, channel]`.
fn hidden() -> Point<3> {
    Layer::decoder(0).residual_pre()
}

/// The toy model's attention point, `[batch, head, query, key]`.
fn pattern() -> Point<4> {
    Layer::decoder(0).self_attention().pattern()
}

/// A point without a token axis, `[batch, channel]`.
fn summary() -> Point<2> {
    Point::custom("toy.summary", [Axis::Batch, Axis::Channel])
}

/// Everything the toy model emits.
fn catalog() -> Vec<PointInfo> {
    vec![hidden().info(), pattern().info(), summary().info()]
}

/// Builds a tensor from host values.
fn tensor<const D: usize>(values: Vec<f32>, shape: [usize; D]) -> Tensor<Cpu, D> {
    Tensor::from_data(TensorData::new(values, shape), &Default::default())
}

/// Reads a tensor in row-major order.
fn read<const D: usize>(tensor: Tensor<Cpu, D>) -> Vec<f32> {
    tensor.into_data().to_vec().unwrap()
}

/// Evaluates the toy model on complete rows in one stateless scope; returns one value per token.
fn stateless(rows: &Rows, hooks: &mut Hooks<'_, Cpu>) -> Result<Vec<f32>> {
    let (batch, columns) = (rows.len(), rows[0].len());
    let valid = |row: usize, column: usize| rows[row][column].is_some();
    let mask = |shape: [usize; 3], valid: &dyn Fn(usize, usize) -> bool| {
        let flags = (0..batch * columns)
            .map(|index| valid(index / columns, index % columns))
            .collect::<Vec<_>>();
        Tensor::<Cpu, 3, Bool>::from_data(TensorData::new(flags, shape), &Default::default())
    };
    let validity = vec![PointValidity::new(
        hidden(),
        mask([batch, columns, 1], &valid),
    )?];
    hooks.run_with_validity(catalog(), validity, |hooks| {
        let values = rows
            .iter()
            .flatten()
            .flat_map(|token| [token.unwrap_or(55.0), 1.0])
            .collect();
        let states = read(hooks.apply(hidden(), tensor(values, [batch, columns, 2]))?);
        let link = |row: usize, query: usize, key: usize| {
            key <= query && valid(row, query) && valid(row, key)
        };
        let scores = attention(batch, columns, columns, &link, &|row, query, key| {
            states[2 * (row * columns + query)] * states[2 * (row * columns + key)] + 1.0
        });
        let excluded = exclusions(batch, columns, columns, &link);
        let weights = read(emit_pattern(scores, &excluded, hooks)?);
        let output = (0..batch * columns)
            .map(|index| {
                let (row, query) = (index / columns, index % columns);
                (0..columns)
                    .map(|key| {
                        weights[(row * columns + query) * columns + key]
                            * states[2 * (row * columns + key)]
                    })
                    .sum()
            })
            .collect::<Vec<f32>>();
        let totals = tensor(vec![columns as f32; batch], [batch, 1]);
        let _summary = hooks.apply(summary(), totals)?;
        Ok(output)
    })
}

/// Emits the attention pattern, but only if an action asks for it, as the models' kernels do.
fn emit_pattern(
    weights: Tensor<Cpu, 4>,
    excluded: &Tensor<Cpu, 4, Bool>,
    hooks: &mut Hooks<'_, Cpu>,
) -> Result<Tensor<Cpu, 4>> {
    if hooks.needs_point(pattern().info()) {
        hooks.apply_constrained(pattern(), weights, |tensor| {
            Ok(tensor.mask_fill(excluded.clone(), 0.0))
        })
    } else {
        hooks.skip_point(
            pattern(),
            weights.dims(),
            weights.dtype(),
            &weights.device(),
        )?;
        Ok(weights)
    }
}

/// Builds `[batch, 1, queries, keys]` weights, zero where `link` is false.
fn attention(
    batch: usize,
    queries: usize,
    keys: usize,
    link: &dyn Fn(usize, usize, usize) -> bool,
    score: &dyn Fn(usize, usize, usize) -> f32,
) -> Tensor<Cpu, 4> {
    let mut values = Vec::new();
    for row in 0..batch {
        for query in 0..queries {
            for key in 0..keys {
                values.push(if link(row, query, key) {
                    score(row, query, key)
                } else {
                    0.0
                });
            }
        }
    }
    tensor(values, [batch, 1, queries, keys])
}

/// Builds the `[batch, 1, queries, keys]` mask of excluded links.
fn exclusions(
    batch: usize,
    queries: usize,
    keys: usize,
    link: &dyn Fn(usize, usize, usize) -> bool,
) -> Tensor<Cpu, 4, Bool> {
    let mut flags = Vec::new();
    for row in 0..batch {
        for query in 0..queries {
            for key in 0..keys {
                flags.push(!link(row, query, key));
            }
        }
    }
    Tensor::from_data(
        TensorData::new(flags, [batch, 1, queries, keys]),
        &Default::default(),
    )
}

/// Cached values of every row, oldest first.
#[derive(Default)]
struct Cache {
    /// Key/value scalar of every cached token.
    rows: Vec<Vec<f32>>,
}

impl Cache {
    /// Evaluates the next columns in one cached pass; returns one value per input column.
    fn pass(&mut self, rows: &Rows, hooks: &mut Hooks<'_, Cpu>) -> Result<Vec<f32>> {
        self.rows.resize(rows.len(), Vec::new());
        let (batch, columns) = (rows.len(), rows[0].len());
        // Compact the valid columns of every row to the left.
        let slots: Vec<Vec<usize>> = rows
            .iter()
            .map(|row| (0..columns).filter(|&c| row[c].is_some()).collect())
            .collect();
        let width = slots.iter().map(Vec::len).max().unwrap_or(0);
        let past: Vec<usize> = self.rows.iter().map(Vec::len).collect();
        let context = (0..batch)
            .map(|row| past[row] + slots[row].len())
            .max()
            .unwrap_or(0);
        let layout = || {
            let grid = slots.iter();
            let grid = grid.flat_map(|row| (0..width).map(|slot| row.get(slot).copied()));
            PassLayout::compacted(columns, grid.collect(), &past, &Default::default())
        };
        hooks.run_pass(catalog, layout, |hooks| {
            let mut values = Vec::new();
            for (row, columns) in slots.iter().enumerate() {
                for slot in 0..width {
                    let token = columns.get(slot).and_then(|&column| rows[row][column]);
                    values.extend([token.unwrap_or(99.0), 1.0]);
                }
            }
            let states = read(hooks.apply(hidden(), tensor(values, [batch, width, 2]))?);
            for (row, columns) in slots.iter().enumerate() {
                for slot in 0..columns.len() {
                    self.rows[row].push(states[2 * (row * width + slot)]);
                }
            }
            // Key slot `k` holds position `context - 1 - k`, if the row has it.
            let position = |key: usize| context - 1 - key;
            let link = |row: usize, query: usize, key: usize| {
                query < slots[row].len()
                    && position(key) < self.rows[row].len()
                    && position(key) <= past[row] + query
            };
            let scores = attention(batch, width, context, &link, &|row, query, key| {
                states[2 * (row * width + query)] * self.rows[row][position(key)] + 1.0
            });
            let excluded = exclusions(batch, width, context, &link);
            let keys = || {
                let mut positions = Vec::new();
                let mut flags = Vec::new();
                for row in &self.rows {
                    for key in 0..context {
                        positions.push(position(key) as i64);
                        flags.push(position(key) < row.len());
                    }
                }
                Ok(KeyAxis::stored(
                    Tensor::from_data(
                        TensorData::new(positions, [batch, context]),
                        &Default::default(),
                    ),
                    Some(Tensor::from_data(
                        TensorData::new(flags, [batch, context]),
                        &Default::default(),
                    )),
                ))
            };
            let weights =
                read(hooks.with_keys(keys, |hooks| emit_pattern(scores, &excluded, hooks))?);
            let mut output = vec![0.0; batch * columns];
            for (row, columns_of_row) in slots.iter().enumerate() {
                for (slot, &column) in columns_of_row.iter().enumerate() {
                    output[row * columns + column] = (0..context)
                        .filter(|&key| position(key) < self.rows[row].len())
                        .map(|key| {
                            weights[(row * width + slot) * context + key]
                                * self.rows[row][position(key)]
                        })
                        .sum();
                }
            }
            let totals = tensor(vec![(columns + past[0]) as f32; batch], [batch, 1]);
            let _summary = hooks.apply(summary(), totals)?;
            Ok(output)
        })
    }
}

/// Runs `rows` in passes of the given widths and returns outputs in stateless order.
fn in_passes(rows: &Rows, widths: &[usize], hooks: &mut Hooks<'_, Cpu>) -> Result<Vec<f32>> {
    after_plain_passes(rows, 0, widths, hooks)
}

/// Like [`in_passes`], but the first `plain` passes run without hooks, before the sequence.
fn after_plain_passes(
    rows: &Rows,
    plain: usize,
    widths: &[usize],
    hooks: &mut Hooks<'_, Cpu>,
) -> Result<Vec<f32>> {
    let (batch, columns) = (rows.len(), rows[0].len());
    let mut cache = Cache::default();
    let mut output = vec![0.0; batch * columns];
    let mut start = 0;
    let mut pass = |width: usize, hooks: &mut Hooks<'_, Cpu>| {
        let part = rows.iter().map(|row| row[start..start + width].to_vec());
        let part = part.collect::<Rows>();
        if part.iter().flatten().all(Option::is_none) {
            hooks.skip_columns(width)?;
        } else {
            let values = cache.pass(&part, hooks)?;
            for row in 0..batch {
                output[row * columns + start..row * columns + start + width]
                    .copy_from_slice(&values[row * width..(row + 1) * width]);
            }
        }
        start += width;
        Ok(())
    };
    for &width in &widths[..plain] {
        pass(width, &mut Hooks::new())?;
    }
    let cached = widths[..plain].iter().sum::<usize>();
    let mut plan = SequencePlan::new(columns);
    if cached > 0 {
        let valid = rows.iter().flat_map(|row| &row[..cached]);
        plan = plan.after_prompt(&valid.map(Option::is_some).collect::<Vec<_>>(), batch)?;
    }
    hooks.run_passes(catalog(), plan, |hooks| {
        widths[plain..]
            .iter()
            .try_for_each(|&width| pass(width, hooks))
    })?;
    Ok(output)
}

/// Two rows: one left-padded prompt of four columns, then two generated tokens each.
fn fixture() -> Rows {
    let token = |value: f32| Some(value);
    vec![
        vec![None, None, token(2.0), token(3.0), token(1.0), token(4.0)],
        vec![
            token(1.0),
            token(2.0),
            token(3.0),
            token(4.0),
            token(5.0),
            token(6.0),
        ],
    ]
}

/// A capture of a generation equals the capture of one stateless pass over the whole text.
#[test]
fn captures_over_passes_equal_one_stateless_pass() {
    let rows = fixture();
    let mut hooks = Hooks::<Cpu>::new();
    let every_state = hooks.capture(hidden());
    let some_states = hooks.capture(hidden().tokens(3..5));
    let every_link = hooks.capture(pattern());
    let some_links = hooks.capture(pattern().tokens(2..).keys(1..4));
    let expected = stateless(&rows, &mut hooks).unwrap();
    let reference = (
        read(hooks.get(&every_state).unwrap()),
        read(hooks.get(&some_states).unwrap()),
        read(hooks.get(&every_link).unwrap()),
        read(hooks.get(&some_links).unwrap()),
    );
    for widths in [vec![6], vec![4, 1, 1], vec![1; 6], vec![2, 3, 1]] {
        assert_eq!(in_passes(&rows, &widths, &mut hooks).unwrap(), expected);
        assert_eq!(hooks.get(&every_state).unwrap().dims(), [2, 6, 2]);
        assert_eq!(hooks.get(&some_links).unwrap().dims(), [2, 1, 4, 3]);
        let captured = (
            read(hooks.get(&every_state).unwrap()),
            read(hooks.get(&some_states).unwrap()),
            read(hooks.get(&every_link).unwrap()),
            read(hooks.get(&some_links).unwrap()),
        );
        assert_eq!(captured, reference, "passes of {widths:?}");
        assert!(hooks.unreached().is_empty());
    }
}

/// Edits, replacements, and head or key selections act on later tokens through the cache.
#[test]
fn edits_over_passes_equal_edits_of_one_stateless_pass() {
    let rows = fixture();
    let donor = tensor((0..24).map(|value| value as f32).collect(), [2, 6, 2]);
    let links = tensor(vec![2.0; 2 * 2 * 6], [2, 1, 2, 6]);
    let mut hooks = Hooks::<Cpu>::new();
    hooks.edit(hidden().tokens(..3), |states| states + 1.0);
    hooks.replace(hidden().tokens(4..), donor.slice([0..2, 4..6, 0..2]));
    let after = hooks.capture(hidden());
    hooks.replace(pattern().tokens(3..5), links);
    hooks.edit(pattern().key_token(2), |links| links * 3.0);
    let edited = hooks.capture(pattern());
    let expected = stateless(&rows, &mut hooks).unwrap();
    let states = read(hooks.get(&after).unwrap());
    let links = read(hooks.get(&edited).unwrap());
    for widths in [vec![6], vec![4, 1, 1], vec![1; 6], vec![3, 3]] {
        assert_eq!(in_passes(&rows, &widths, &mut hooks).unwrap(), expected);
        assert_eq!(read(hooks.get(&after).unwrap()), states);
        assert_eq!(read(hooks.get(&edited).unwrap()), links);
    }
}

/// Settled actions see what all others leave, and keep their own order among themselves.
#[test]
fn settled_actions_run_after_all_others() {
    let rows = fixture();
    let order = RefCell::new(Vec::new());
    let note = |name: &'static str| {
        let order = &order;
        move |states: Tensor<Cpu, 3>| {
            order.borrow_mut().push(name);
            states
        }
    };
    let settled = || Selection::from(hidden()).settled();
    let mut hooks = Hooks::<Cpu>::new();
    let finished = hooks.capture(settled());
    let some_finished = hooks.capture(hidden().tokens(3..5).settled());
    hooks.edit(settled(), note("settled first"));
    let original = hooks.capture(hidden());
    hooks.edit(hidden(), note("first"));
    hooks.edit(settled(), note("settled second"));
    hooks.edit(hidden(), |states| states * 2.0 + 1.0);
    hooks.edit(hidden(), note("second"));
    let edited = hooks.capture(hidden());
    let expected_order = ["first", "second", "settled first", "settled second"];

    let output = stateless(&rows, &mut hooks).unwrap();
    assert_eq!(order.take(), expected_order);
    let expected = read(hooks.get(&original).unwrap())
        .iter()
        .enumerate()
        // The first two tokens are padding, which stays zero.
        .map(|(index, state)| if index < 4 { 0.0 } else { state * 2.0 + 1.0 })
        .collect::<Vec<_>>();
    for widths in [vec![], vec![6], vec![4, 1, 1], vec![1; 6], vec![2, 3, 1]] {
        if !widths.is_empty() {
            assert_eq!(in_passes(&rows, &widths, &mut hooks).unwrap(), output);
        }
        let all = hooks.get(&finished).unwrap();
        let some = hooks.get(&some_finished).unwrap();
        assert_eq!(read(some), read(all.clone().slice([0..2, 3..5, 0..2])));
        assert_eq!(read(all), expected);
        assert_eq!(read(hooks.get(&edited).unwrap()), expected);
    }
}

/// Callbacks learn which pass and which columns of the sequence they see.
#[test]
fn callbacks_receive_their_place_in_the_sequence() {
    let seen = RefCell::new(Vec::new());
    let note = |action: &'static str, states: &Tensor<Cpu, 3>, site: &Site| {
        let place = (site.pass, site.columns.clone(), states.dims()[1]);
        seen.borrow_mut().push((action, place));
    };
    let mut hooks = Hooks::<Cpu>::new();
    let later = hidden().tokens(3..);
    hooks.observe_at(later.clone(), |states, site| {
        note("observe", &states, site);
    });
    hooks.edit_at(later.clone(), |states, site| {
        note("edit", &states, site);
        states
    });
    hooks.try_edit_at(later, |states, site| {
        note("try", &states, site);
        Ok(states)
    });
    let expected = |places: &[(usize, Range<usize>, usize)]| {
        let actions = ["observe", "edit", "try"];
        let seen = places
            .iter()
            .flat_map(|place| actions.map(|action| (action, place.clone())));
        seen.collect::<Vec<_>>()
    };
    let _output = in_passes(&fixture(), &[2, 2, 1, 1], &mut hooks).unwrap();
    assert_eq!(
        seen.take(),
        expected(&[(1, 3..4, 1), (2, 4..5, 1), (3, 5..6, 1)]),
        "the first pass holds no selected token"
    );
    let _output = stateless(&fixture(), &mut hooks).unwrap();
    assert_eq!(seen.take(), expected(&[(0, 3..6, 3)]));
}

/// Without a token axis a callback gets the columns of its pass, at a source point those of the source.
#[test]
fn callbacks_at_other_points_receive_columns_too() {
    let cross = Layer::decoder(0).cross_attention();
    let seen = RefCell::new(Vec::new());
    let mut hooks = Hooks::<Cpu>::new();
    hooks.observe_at(summary(), |_, site| {
        seen.borrow_mut()
            .push(("summary", site.pass, site.columns.clone()));
    });
    hooks.observe_at(cross.key().tokens(1..), |_, site| {
        seen.borrow_mut()
            .push(("source", site.pass, site.columns.clone()));
    });
    let points = || vec![summary().info(), cross.key().info()];
    let emit = |hooks: &mut Hooks<'_, Cpu>| {
        hooks.apply(summary(), tensor(vec![1.0; 2], [1, 2]))?;
        // Three source tokens, whatever the pass decodes.
        hooks
            .apply(cross.key(), tensor(vec![1.0; 3], [1, 1, 3, 1]))
            .map(drop)
    };
    hooks
        .run_passes(points(), SequencePlan::new(3), |hooks| {
            hooks.run_pass(Vec::new, || Ok(PassLayout::dense(2, &[0])), emit)?;
            hooks.run_pass(Vec::new, || Ok(PassLayout::dense(1, &[2])), emit)
        })
        .unwrap();
    hooks.run(points(), emit).unwrap();
    drop(hooks);
    assert_eq!(
        seen.into_inner(),
        [
            ("summary", 0, 0..2),
            ("source", 0, 1..3),
            ("summary", 1, 2..3),
            ("source", 1, 1..3),
            ("summary", 0, 0..0),
            ("source", 0, 1..3),
        ]
    );
}

/// A partial capture has a buffer of its own: a view would keep the complete activation.
///
/// Flex returns every slice as a view, and flattening copies it, except when it is a
/// contiguous prefix of the buffer. The first batch row is one, so there only the
/// engine's explicit copy separates the capture from the activation.
#[test]
fn partial_captures_do_not_keep_the_activation_in_memory() {
    let states = tensor(vec![1.0; 2 * 64 * 8], [2, 64, 8]);
    let mut hooks = Hooks::<Cpu>::new();
    let whole = hooks.capture(hidden());
    let row = hooks.capture(hidden().batch(0));
    let token = hooks.capture(hidden().token(0));
    hooks
        .run(vec![hidden().info()], |hooks| hooks.apply(hidden(), states))
        .unwrap();
    let bytes = |capture| {
        let captured = hooks.get(capture).unwrap();
        captured.into_primitive().tensor().bytes().len()
    };
    assert_eq!(bytes(&whole), 4 * 2 * 64 * 8);
    assert_eq!(bytes(&row), 4 * 64 * 8);
    assert_eq!(bytes(&token), 4 * 2 * 8);
}

/// One cached pass on its own addresses its input columns and all cache positions.
#[test]
fn a_single_cached_pass_addresses_inputs_and_cache_positions() {
    let rows = fixture();
    let mut cache = Cache::default();
    let prompt: Rows = rows.iter().map(|row| row[..4].to_vec()).collect();
    let next: Rows = rows.iter().map(|row| row[4..5].to_vec()).collect();
    let _prefill = cache.pass(&prompt, &mut Hooks::new()).unwrap();
    let mut hooks = Hooks::<Cpu>::new();
    let state = hooks.capture(hidden().token(0));
    let links = hooks.capture(pattern());
    let first_key = hooks.capture(pattern().key_token(0));
    let _output = cache.pass(&next, &mut hooks).unwrap();
    assert_eq!(read(hooks.get(&state).unwrap()), [1.0, 1.0, 5.0, 1.0]);
    // Row 0 caches 2, 3, 1 and row 1 caches 1, 2, 3, 4, 5.
    assert_eq!(
        read(hooks.get(&links).unwrap()),
        [3.0, 4.0, 2.0, 0.0, 0.0, 6.0, 11.0, 16.0, 21.0, 26.0]
    );
    assert_eq!(read(hooks.get(&first_key).unwrap()), [3.0, 6.0]);
    // Token 1 does not exist in a pass of one column.
    let mut hooks = Hooks::<Cpu>::new();
    hooks.capture(hidden().token(1));
    let error = cache.pass(&next, &mut hooks).unwrap_err().to_string();
    assert!(error.contains("outside extent 1"), "{error}");
}

/// Token and key selections that the sequence never reached are listed, and only they are unavailable.
#[test]
fn a_sequence_may_end_before_a_selection() {
    let rows: Rows = fixture().iter().map(|row| row[..5].to_vec()).collect();
    let mut hooks = Hooks::<Cpu>::new();
    let reached = hooks.capture(hidden().token(4));
    let partly = hooks.capture(hidden().tokens(4..6));
    let open = hooks.capture(hidden().tokens(5..));
    hooks.edit(hidden().token(5), |states| states * 0.0);
    let late_key = hooks.capture(pattern().keys(5..));
    let every_link = hooks.capture(pattern());
    let mut cache = Cache::default();
    let _output = hooks
        .run_passes(catalog(), SequencePlan::new(7), |hooks| {
            cache.pass(&rows, hooks)
        })
        .unwrap();
    assert_eq!(read(hooks.get(&reached).unwrap()), [1.0, 1.0, 5.0, 1.0]);
    assert_eq!(hooks.get(&every_link).unwrap().dims(), [2, 1, 5, 5]);
    let error = hooks.get(&partly).unwrap_err().to_string();
    assert!(error.contains("ended after 5 processed columns"), "{error}");
    assert!(error.contains("Token selection 4..6"), "{error}");
    assert!(hooks.get(&open).is_err());
    let error = hooks.get(&late_key).unwrap_err().to_string();
    assert!(error.contains("Key selection 5.."), "{error}");
    let missed = |unreached: &Unreached| (unreached.axis, unreached.start, unreached.end);
    assert_eq!(
        hooks.unreached().iter().map(missed).collect::<Vec<_>>(),
        [
            (Axis::Token, 4, Some(6)),
            (Axis::Token, 5, None),
            (Axis::Token, 5, Some(6)),
            (Axis::Key, 5, None),
        ]
    );
    assert_eq!(
        hooks.unreached()[1].to_string(),
        format!("{}: Token selection 5..", hidden().info().name)
    );
    // A new scope starts a new list.
    let _output = stateless(&fixture(), &mut hooks).unwrap();
    assert!(hooks.unreached().is_empty());
}

/// A selection that no pass of the plan can hold is refused before any computation.
#[test]
fn selections_beyond_the_plan_are_rejected() {
    let refused = |register: &dyn Fn(&mut Hooks<'_, Cpu>)| {
        let mut hooks = Hooks::<Cpu>::new();
        register(&mut hooks);
        let error = hooks
            .run_passes(catalog(), SequencePlan::new(6), |_| -> Result<()> {
                panic!("the plan is checked before the first pass")
            })
            .unwrap_err();
        assert!(matches!(error, Error::Configuration { .. }), "{error}");
        let error = error.to_string();
        assert!(error.contains("beyond the 6 columns"), "{error}");
    };
    for tokens in [
        hidden().token(6),
        hidden().tokens(5..7),
        hidden().tokens(7..),
    ] {
        refused(&|hooks| {
            let _capture = hooks.capture(tokens.clone());
        });
    }
    refused(&|hooks| {
        let _capture = hooks.capture(pattern().key_token(6));
    });
    refused(&|hooks| hooks.edit(pattern().tokens(..2).keys(3..9), |links| links));
}

/// "Everything after column T" is empty in a sequence of at most T columns, not a mistake.
#[test]
fn an_open_selection_may_start_where_the_plan_ends() {
    let mut hooks = Hooks::<Cpu>::new();
    let after = hooks.capture(hidden().tokens(6..));
    hooks.edit(hidden().tokens(6..), |_| panic!("no token is selected"));
    let steered = in_passes(&fixture(), &[4, 1, 1], &mut hooks).unwrap();
    assert_eq!(steered, stateless(&fixture(), &mut Hooks::new()).unwrap());
    assert!(hooks.get(&after).is_err());
    assert_eq!(hooks.unreached().len(), 2);
}

/// Points without a token axis keep the value of the latest pass.
#[test]
fn points_without_tokens_keep_their_latest_value() {
    let mut hooks = Hooks::<Cpu>::new();
    let totals = hooks.capture(summary());
    let _output = in_passes(&fixture(), &[4, 1, 1], &mut hooks).unwrap();
    // The toy reports row 0's length: two padded columns never entered its cache.
    assert_eq!(read(hooks.get(&totals).unwrap()), [4.0, 4.0]);
}

/// Runs three passes of one column over a source of five, whose keys only the first pass projects.
fn cross_attention(hooks: &mut Hooks<'_, Cpu>) -> Result<Vec<f32>> {
    let points = Layer::decoder(0).cross_attention();
    let catalog = vec![points.key().info(), points.pattern().info()];
    hooks.run_passes(catalog, SequencePlan::new(3), |hooks| {
        let mut keys = tensor(vec![1.0, 2.0, 3.0, 4.0, 5.0], [1, 1, 5, 1]);
        let mut output = Vec::new();
        for pass in 0..3 {
            let weights = hooks.run_pass(
                Vec::new,
                || Ok(PassLayout::dense(1, &[pass])),
                |hooks| {
                    // A kernel may ask before it emits, and must be told in time.
                    if pass == 0 && hooks.needs_point(points.key().info()) {
                        keys = hooks.apply(points.key(), keys.clone())?;
                    }
                    let links = (0..5).map(|key| (10 * pass + key) as f32).collect();
                    hooks.apply(points.pattern(), tensor(links, [1, 1, 1, 5]))
                },
            )?;
            output.push(read(weights * keys.clone().swap_dims(2, 3)).iter().sum());
        }
        Ok(output)
    })
}

/// Keys of a fixed source keep the source's columns, although it is longer than the sequence.
#[test]
fn source_axes_are_not_part_of_the_sequence() {
    let points = Layer::decoder(0).cross_attention();
    let mut hooks = Hooks::<Cpu>::new();
    let source_key = hooks.capture(points.key().token(4));
    let links = hooks.capture(points.pattern().tokens(1..).key_token(4));
    let plain = cross_attention(&mut hooks).unwrap();
    assert_eq!(read(hooks.get(&source_key).unwrap()), [5.0]);
    assert_eq!(read(hooks.get(&links).unwrap()), [14.0, 24.0]);
    assert!(hooks.unreached().is_empty());
    // Hiding one source token from every query changes every output.
    hooks.edit(points.pattern().key_token(4), |links| links * 0.0);
    let hidden = cross_attention(&mut hooks).unwrap();
    let expected = [4.0, 14.0, 24.0].map(|link| 5.0 * link);
    for ((plain, hidden), removed) in plain.iter().zip(&hidden).zip(expected) {
        assert_eq!(plain - hidden, removed);
    }
}

/// A source point that no pass of the sequence emits is an error, not an empty capture.
#[test]
fn unvisited_source_points_are_an_error() {
    let points = Layer::decoder(0).cross_attention();
    let mut hooks = Hooks::<Cpu>::new();
    hooks.capture(points.value());
    let error = hooks
        .run_passes(vec![points.value().info()], SequencePlan::new(2), |hooks| {
            hooks.run_pass(Vec::new, || Ok(PassLayout::dense(1, &[0])), |_| Ok(()))
        })
        .unwrap_err()
        .to_string();
    assert!(error.contains("was not visited"), "{error}");
}

/// Scopes nest only as passes of a sequence, and a failed pass ends the sequence.
#[test]
fn scopes_reject_misuse_and_failed_sequences() {
    let rows = fixture();
    let mut hooks = Hooks::<Cpu>::new();
    let saved = hooks.capture(hidden());
    // A stateless pass inside a sequence, and a cached pass inside a stateless one.
    let nested = hooks.run_passes(catalog(), SequencePlan::new(6), |hooks| {
        stateless(&rows, hooks)
    });
    assert!(nested.unwrap_err().to_string().contains("nested"));
    let nested = hooks.run(catalog(), |hooks| Cache::default().pass(&rows, hooks));
    assert!(nested.unwrap_err().to_string().contains("nested"));
    // More columns than planned.
    let long = hooks.run_passes(catalog(), SequencePlan::new(5), |hooks| {
        Cache::default().pass(&rows, hooks)
    });
    assert!(
        long.unwrap_err()
            .to_string()
            .contains("exceeds the planned 5")
    );
    // Emitting between passes.
    let between = hooks.run_passes(catalog(), SequencePlan::new(6), |hooks| {
        hooks.apply(hidden(), tensor(vec![0.0; 2], [1, 1, 2]))
    });
    assert!(
        between
            .unwrap_err()
            .to_string()
            .contains("inside Hooks::run")
    );
    // Swallowing a pass's error does not hide it.
    let swallowed = hooks.run_passes(catalog(), SequencePlan::new(12), |hooks| {
        let failed = hooks.run_pass(
            Vec::new,
            || Ok(PassLayout::dense(1, &[0])),
            |_| Err::<(), _>(Error::configuration("toy", "broken")),
        );
        assert!(failed.is_err());
        let next = Cache::default().pass(&rows, hooks);
        assert!(next.unwrap_err().to_string().contains("earlier pass"));
        Ok(())
    });
    assert!(swallowed.unwrap_err().to_string().contains("failed"));
    assert!(hooks.get(&saved).is_err(), "failed scopes keep no captures");
    // The collection is reusable afterwards.
    assert!(in_passes(&rows, &[4, 2], &mut hooks).is_ok());
    assert_eq!(hooks.get(&saved).unwrap().dims(), [2, 6, 2]);
}

/// A pass that a caught panic interrupted has not ended, so its sequence has no results.
#[test]
fn a_caught_panic_does_not_end_a_pass() {
    let rows = fixture();
    let mut hooks = Hooks::<Cpu>::new();
    let saved = hooks.capture(hidden());
    let result = hooks.run_passes(catalog(), SequencePlan::new(12), |hooks| {
        let mut cache = Cache::default();
        let _output = cache.pass(&rows, hooks)?;
        let interrupted = catch_unwind(AssertUnwindSafe(|| {
            hooks.run_pass(
                Vec::new,
                || Ok(PassLayout::dense(1, &[4, 6])),
                |_| -> Result<()> { panic!("deliberate") },
            )
        }));
        assert!(interrupted.is_err());
        let next = cache.pass(&rows, hooks);
        assert!(next.unwrap_err().to_string().contains("nested"));
        Ok(())
    });
    assert!(result.unwrap_err().to_string().contains("incomplete"));
    assert!(hooks.get(&saved).is_err());
    // The collection is reusable afterwards.
    assert!(in_passes(&rows, &[6], &mut hooks).is_ok());
    assert_eq!(hooks.get(&saved).unwrap().dims(), [2, 6, 2]);
}

/// A model that cannot describe its pass leaves the collection usable.
#[test]
fn a_failing_layout_closes_its_scope() {
    let failing = || Err(Error::Generation("deliberate".into()));
    let mut hooks = Hooks::<Cpu>::new();
    let states = hooks.capture(hidden());
    let refused = hooks.run_pass(catalog, failing, |_| Ok(()));
    assert!(matches!(refused, Err(Error::Generation(_))));
    let refused = hooks.run_passes(catalog(), SequencePlan::new(6), |hooks| {
        hooks.run_pass(Vec::new, failing, |_| Ok(()))
    });
    assert!(matches!(refused, Err(Error::Generation(_))));
    let _output = in_passes(&fixture(), &[6], &mut hooks).unwrap();
    assert_eq!(hooks.get(&states).unwrap().dims(), [2, 6, 2]);
}

/// Rows with padding can be told apart only at a point that has rows.
#[test]
fn padded_passes_need_a_batch_axis() {
    let point = Point::<2>::custom("toy.tokens", [Axis::Token, Axis::Channel]);
    let run = |valid: &[bool]| {
        let mut hooks = Hooks::<Cpu>::new();
        let captured = hooks.capture(&point);
        hooks.run_pass(
            || vec![point.info()],
            || PassLayout::masked(valid, &[0], &Default::default()),
            |hooks| hooks.apply(point.clone(), tensor(vec![1.0; 4], [2, 2])),
        )?;
        hooks.get(&captured)
    };
    assert_eq!(read(run(&[true, true]).unwrap()), [1.0; 4]);
    let error = run(&[false, true]).unwrap_err().to_string();
    assert!(error.contains("needs a batch axis"), "{error}");
}

/// An encoder's pass adds no column, and its kernel learns that its attention is wanted.
#[test]
fn encoders_run_as_passes_without_columns() {
    let points = Layer::encoder(0).self_attention();
    let mut hooks = Hooks::<Cpu>::new();
    let links = hooks.capture(points.pattern());
    let states = hooks.capture(hidden());
    let catalog = vec![points.pattern().info(), hidden().info()];
    hooks
        .run_passes(catalog, SequencePlan::new(1), |hooks| {
            hooks.run_pass(
                Vec::new,
                || Ok(PassLayout::dense(0, &[0])),
                |hooks| {
                    assert!(hooks.needs_point(points.pattern().info()));
                    assert!(!hooks.needs_point(hidden().info()));
                    let links = tensor(vec![1.0; 9], [1, 1, 3, 3]);
                    hooks.apply(points.pattern(), links).map(drop)
                },
            )?;
            hooks.run_pass(
                Vec::new,
                || Ok(PassLayout::dense(1, &[0])),
                |hooks| {
                    let state = tensor(vec![0.0; 2], [1, 1, 2]);
                    hooks.apply(hidden(), state).map(drop)
                },
            )
        })
        .unwrap();
    assert_eq!(hooks.get(&links).unwrap().dims(), [1, 1, 3, 3]);
    assert_eq!(hooks.get(&states).unwrap().dims(), [1, 1, 2]);
}

/// Dense keys are accepted when every row has a token for each slot, and refused otherwise.
#[test]
fn dense_keys_are_checked_against_the_layout() {
    let run = |layout: PassLayout<Cpu>, links: Tensor<Cpu, 4>, columns: usize| {
        let mut hooks = Hooks::<Cpu>::new();
        let captured = hooks.capture(pattern());
        hooks.run_passes(catalog(), SequencePlan::new(columns), |hooks| {
            hooks.run_pass(
                Vec::new,
                || Ok(layout),
                |hooks| {
                    let emit = |hooks: &mut Hooks<'_, Cpu>| hooks.apply(pattern(), links);
                    hooks.with_keys(|| Ok(KeyAxis::dense()), emit).map(drop)
                },
            )
        })?;
        hooks.get(&captured)
    };
    let device = Default::default();
    // `[a, b, pad, pad]` leaves two keys, at the columns of their tokens.
    let layout = PassLayout::compacted(4, vec![Some(0), Some(1)], &[0], &device).unwrap();
    let links = tensor(vec![0.5, 0.0, 0.25, 0.75], [1, 1, 2, 2]);
    let captured = read(run(layout, links, 4).unwrap());
    assert_eq!(captured[..8], [0.5, 0.0, 0.0, 0.0, 0.25, 0.75, 0.0, 0.0]);
    assert_eq!(captured[8..], [0.0; 8]);
    // Row 0 is `[pad, a]` and keeps the slot of its padding, so slot 0 holds no position.
    let valid = [false, true, true, true];
    let layout = PassLayout::masked(&valid, &[0, 0], &device).unwrap();
    let error = run(layout, tensor(vec![0.5; 8], [2, 1, 2, 2]), 2).unwrap_err();
    assert!(error.to_string().contains("hooks.pass.keys"), "{error}");
}

/// A cached pass that emits an attention matrix must say which keys that attention reads.
#[test]
fn undeclared_keys_are_an_error() {
    for another_call_declared_its_keys in [false, true] {
        let mut hooks = Hooks::<Cpu>::new();
        hooks.capture(pattern());
        let error = hooks
            .run_pass(
                catalog,
                || Ok(PassLayout::dense(1, &[0])),
                |hooks| {
                    if another_call_declared_its_keys {
                        hooks.with_keys(|| Ok(KeyAxis::dense()), |_| Ok(()))?;
                    }
                    hooks.apply(pattern(), tensor(vec![1.0], [1, 1, 1, 1]))
                },
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("did not declare"), "{error}");
    }
}

/// Runs one pass per column; `emit` receives the column and what the pass should emit.
fn one_column_passes(
    columns: usize,
    hooks: &mut Hooks<'_, Cpu>,
    mut emit: impl FnMut(usize, &mut Hooks<'_, Cpu>) -> Result<()>,
) -> Result<()> {
    hooks.run_passes(catalog(), SequencePlan::new(columns), |hooks| {
        (0..columns).try_for_each(|column| {
            hooks.run_pass(
                Vec::new,
                || Ok(PassLayout::dense(1, &[column])),
                |hooks| emit(column, hooks),
            )
        })
    })
}

/// A pass that holds selected tokens must emit their point, even if other passes did.
#[test]
fn every_pass_must_emit_what_it_computes() {
    let state = |column: usize| tensor(vec![column as f32; 2], [1, 1, 2]);
    let all_but_third = |column, hooks: &mut Hooks<'_, Cpu>| {
        if column != 2 {
            let _state = hooks.apply(hidden(), state(column))?;
        }
        Ok(())
    };
    for missing in [hidden().tokens(..), hidden().token(2)] {
        let mut hooks = Hooks::<Cpu>::new();
        let saved = hooks.capture(missing);
        let error = one_column_passes(4, &mut hooks, all_but_third).unwrap_err();
        assert!(error.to_string().contains("was not visited"), "{error}");
        assert!(hooks.get(&saved).is_err());
    }
    let mut hooks = Hooks::<Cpu>::new();
    let others = hooks.capture(hidden().tokens(..2));
    one_column_passes(4, &mut hooks, all_but_third).unwrap();
    assert_eq!(read(hooks.get(&others).unwrap()), [0.0, 0.0, 1.0, 1.0]);
}

/// The parts of a capture must agree in element type, and a dense pass emits its own columns.
#[test]
fn passes_must_agree_about_an_activation() {
    let run = |emitted: &dyn Fn(usize) -> Tensor<Cpu, 3>| {
        let mut hooks = Hooks::<Cpu>::new();
        hooks.capture(hidden());
        one_column_passes(2, &mut hooks, |column, hooks| {
            hooks.apply(hidden(), emitted(column)).map(drop)
        })
    };
    let one = |channels| Tensor::<Cpu, 3>::ones([1, 1, channels], &Default::default());
    let half = burn::tensor::DType::F16;
    for (error, reason) in [
        (
            run(&|column| {
                if column == 1 {
                    one(2).cast(half)
                } else {
                    one(2)
                }
            }),
            "disagree",
        ),
        (run(&|column| one(2 + column)), "disagree"),
        (
            run(&|_| Tensor::ones([1, 2, 2], &Default::default())),
            "emitted 2 tokens",
        ),
    ] {
        let error = error.unwrap_err();
        assert!(matches!(error, Error::Intervention { .. }), "{error}");
        assert!(error.to_string().contains(reason), "{error}");
    }
}

/// A selection outside a fixed axis fails in the first pass, not only once its tokens come.
#[test]
fn mistakes_on_fixed_axes_do_not_wait_for_their_tokens() {
    let passes = RefCell::new(0);
    let mut hooks = Hooks::<Cpu>::new();
    hooks.observe(summary(), |_| *passes.borrow_mut() += 1);
    hooks.edit(hidden().tokens(5..).channels(7..8), |states| states);
    let error = in_passes(&fixture(), &[4, 1, 1], &mut hooks).unwrap_err();
    assert!(error.to_string().contains("outside extent 2"), "{error}");
    drop(hooks);
    assert_eq!(*passes.borrow(), 0);
}

/// Large selections under an unbounded plan cost nothing before their keys exist.
#[test]
fn unbounded_plans_do_not_allocate_unreached_keys() {
    let link = |column: usize| tensor(vec![1.0; column + 1], [1, 1, 1, column + 1]);
    let mut hooks = Hooks::<Cpu>::new();
    let links = hooks.capture(pattern().keys(..usize::MAX - 1));
    hooks
        .run_passes(catalog(), SequencePlan::new(usize::MAX), |hooks| {
            (0..2).try_for_each(|column| {
                hooks.run_pass(
                    Vec::new,
                    || Ok(PassLayout::dense(1, &[column])),
                    |hooks| {
                        hooks.with_keys(
                            || Ok(KeyAxis::dense()),
                            |hooks| hooks.apply(pattern(), link(column)).map(drop),
                        )
                    },
                )
            })
        })
        .unwrap();
    assert!(hooks.get(&links).is_err());
    assert_eq!(hooks.unreached().len(), 1);
}

/// A model may emit one point twice; both emissions are edited and the later one is captured.
#[test]
fn a_point_emitted_twice_keeps_its_later_value() {
    let emit = |columns: Range<usize>, hooks: &mut Hooks<'_, Cpu>| {
        let values = columns
            .clone()
            .flat_map(|column| [column as f32 + 1.0, 1.0]);
        let first = tensor(values.collect(), [1, columns.len(), 2]);
        let first = hooks.apply(hidden(), first)?;
        hooks.apply(hidden(), first * 10.0)
    };
    let register = |hooks: &mut Hooks<'_, Cpu>| {
        hooks.edit(hidden().tokens(1..3), |states| states * 2.0);
        hooks.capture(hidden())
    };
    let mut whole = Hooks::<Cpu>::new();
    let expected = register(&mut whole);
    let output = whole
        .run(vec![hidden().info()], |hooks| emit(0..4, hooks))
        .unwrap();
    assert_eq!(read(output.clone())[2..4], [80.0, 40.0]);
    let mut hooks = Hooks::<Cpu>::new();
    let actual = register(&mut hooks);
    one_column_passes(4, &mut hooks, |column, hooks| {
        emit(column..column + 1, hooks).map(drop)
    })
    .unwrap();
    let (actual, expected) = (hooks.get(&actual), whole.get(&expected));
    assert_eq!(read(actual.unwrap()), read(expected.unwrap()));
}

/// A sequence without any computed token has no captures to offer, and says why.
#[test]
fn sequences_without_a_token_explain_missing_captures() {
    let mut hooks = Hooks::<Cpu>::new();
    let states = hooks.capture(hidden());
    let plan = SequencePlan::new(4);
    hooks
        .run_passes(catalog(), plan.clone(), |_| Ok(()))
        .unwrap();
    assert_eq!(hooks.unreached().len(), 1);
    assert!(hooks.get(&states).is_err());
    let skipped = hooks.run_passes(catalog(), plan, |hooks| hooks.skip_columns(3));
    skipped.unwrap();
    assert!(hooks.unreached().is_empty());
    let error = hooks.get(&states).unwrap_err().to_string();
    assert!(error.contains("no pass emitted or skipped"), "{error}");
}

/// A kernel that leaves its matrix out tells captures the shape of what no pass computes.
#[test]
fn skipped_points_tell_captures_their_shape() {
    let skip = |shape: [usize; 4], hooks: &mut Hooks<'_, Cpu>| {
        hooks.skip_point(pattern(), shape, DType::F32, &Default::default())
    };
    let mut hooks = Hooks::<Cpu>::new();
    let captures = [
        (hooks.capture(pattern().tokens(2..)), [1, 1, 2, 4]),
        (hooks.capture(pattern().tokens(2..4)), [1, 1, 2, 4]),
        (hooks.capture(pattern().keys(3..)), [1, 1, 4, 1]),
        (
            hooks.capture(pattern().tokens(1..2).keys(2..3)),
            [1, 1, 1, 1],
        ),
    ];
    // Two columns hold a token, the other two are padding.
    hooks
        .run_passes(catalog(), SequencePlan::new(4), |hooks| {
            for cached in 0..2 {
                let layout = || Ok(PassLayout::dense(1, &[cached]));
                hooks.run_pass(Vec::new, layout, |hooks| {
                    assert!(!hooks.needs_point(pattern().info()));
                    skip([1, 1, 1, cached + 1], hooks)
                })?;
            }
            hooks.skip_columns(2)
        })
        .unwrap();
    for (capture, shape) in captures {
        let links = hooks.get(&capture).unwrap();
        assert_eq!(links.dims(), shape);
        assert_eq!(read(links), vec![0.0; shape.iter().product()]);
    }

    // The shape must be the one that a later pass computes, and hold the selection.
    let mut hooks = Hooks::<Cpu>::new();
    hooks.capture(pattern().tokens(1..));
    let error = one_column_passes(2, &mut hooks, |column, hooks| {
        if column == 0 {
            return skip([1, 2, 1, 1], hooks);
        }
        let links = tensor(vec![0.5; 2], [1, 1, 1, 2]);
        let keys = || Ok(KeyAxis::dense());
        hooks.with_keys(keys, |hooks| hooks.apply(pattern(), links).map(drop))
    });
    let error = error.unwrap_err().to_string();
    assert!(error.contains("disagree about this activation"), "{error}");
    // No action needs its token to come before it learns that its head does not exist.
    let heads = pattern().slice(Axis::Head, 1..2).tokens(1..);
    let refused = |mut hooks: Hooks<'_, Cpu>| {
        let error = one_column_passes(1, &mut hooks, |_, hooks| skip([1; 4], hooks));
        let error = error.unwrap_err().to_string();
        assert!(error.contains("outside extent 1"), "{error}");
    };
    let mut hooks = Hooks::new();
    let _links = hooks.capture(heads.clone());
    refused(hooks);
    let mut hooks = Hooks::new();
    hooks.edit(heads.clone(), |links| links);
    refused(hooks);
    let mut hooks = Hooks::new();
    hooks.observe(heads, drop);
    refused(hooks);
    let mut hooks = Hooks::<Cpu>::new();
    let _links = hooks.capture(pattern());
    let error = skip([1; 4], &mut hooks).unwrap_err().to_string();
    assert!(error.contains("inside Hooks::run"), "{error}");
}

/// Kernels need not materialize a point in passes that hold none of its selected tokens.
#[test]
fn points_are_requested_only_where_an_action_applies() {
    let mut hooks = Hooks::<Cpu>::new();
    hooks.capture(hidden().token(2));
    assert!(hooks.is_requested(hidden().info()));
    let requested = RefCell::new(Vec::new());
    hooks
        .run_passes(catalog(), SequencePlan::new(4), |hooks| {
            for cached in 0..4 {
                hooks.run_pass(
                    Vec::new,
                    || Ok(PassLayout::dense(1, &[cached])),
                    |hooks| {
                        requested
                            .borrow_mut()
                            .push(hooks.needs_point(hidden().info()));
                        hooks.apply(hidden(), tensor(vec![0.0; 2], [1, 1, 2]))
                    },
                )?;
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(*requested.borrow(), [false, false, true, false]);
}

/// Only actions after which a model must read the point again count as edits.
#[test]
fn looking_at_a_point_does_not_count_as_an_edit() {
    let edited = |register: &dyn Fn(&mut Hooks<'_, Cpu>)| {
        let mut hooks = Hooks::<Cpu>::new();
        register(&mut hooks);
        assert!(!hooks.is_edited(summary().info()), "another point");
        hooks.is_edited(hidden().info())
    };
    assert!(!edited(&|_| {}));
    assert!(!edited(&|hooks| {
        hooks.capture(hidden());
    }));
    assert!(!edited(&|hooks| {
        hooks.capture_dynamic(hidden().info());
    }));
    assert!(!edited(&|hooks| hooks.observe(hidden(), drop)));
    assert!(edited(&|hooks| {
        hooks.capture_with_grad(hidden());
    }));
    assert!(edited(&|hooks| hooks.edit(hidden(), |x| x)));
    assert!(edited(&|hooks| {
        hooks.replace(hidden().token(0), tensor(vec![0.0; 2], [1, 1, 2]));
    }));
}

/// In a sequence an edit counts only in the passes that hold one of its tokens.
#[test]
fn an_edit_counts_only_where_it_applies() {
    let mut hooks = Hooks::<Cpu>::new();
    hooks.capture(hidden());
    hooks.edit(hidden().token(1), |x| x);
    let edited = RefCell::new(Vec::new());
    one_column_passes(3, &mut hooks, |_, hooks| {
        edited.borrow_mut().push(hooks.is_edited(hidden().info()));
        hooks
            .apply(hidden(), tensor(vec![0.0; 2], [1, 1, 2]))
            .map(drop)
    })
    .unwrap();
    assert_eq!(*edited.borrow(), [false, true, false]);
}

/// A derived value can be read like any activation, but nothing can be written to it.
#[test]
fn read_only_points_are_measured_and_never_changed() {
    /// Why the summary takes no edits.
    const REASON: &str = "the summary follows from the hidden states; edit those";
    let run = |hooks: &mut Hooks<'_, Cpu>| {
        hooks.run(catalog(), |hooks| {
            hooks.apply_read_only(summary(), tensor(vec![3.0, 4.0], [1, 2]), REASON)
        })
    };
    let seen = RefCell::new(Vec::new());
    let mut hooks = Hooks::<Cpu>::new();
    let all = hooks.capture(summary());
    let last = hooks.capture(summary().channels(1..));
    hooks.observe(summary(), |x| seen.borrow_mut().extend(read(x)));
    run(&mut hooks).unwrap();
    assert_eq!(read(hooks.get(&all).unwrap()), [3.0, 4.0]);
    assert_eq!(read(hooks.get(&last).unwrap()), [4.0]);
    drop(hooks);
    assert_eq!(seen.into_inner(), [3.0, 4.0]);

    let refused = |register: &dyn Fn(&mut Hooks<'_, Cpu>)| {
        let mut hooks = Hooks::<Cpu>::new();
        register(&mut hooks);
        match run(&mut hooks) {
            Err(Error::Intervention { point, reason, .. }) => {
                assert_eq!((point.as_str(), reason.as_str()), ("toy.summary", REASON));
            }
            other => panic!("expected an intervention error, found {other:?}"),
        }
    };
    refused(&|hooks| hooks.edit(summary(), |_| panic!("no edit may run")));
    refused(&|hooks| hooks.replace(summary(), tensor(vec![0.0; 2], [1, 2])));

    // Without a request nothing happens, so a kernel may call it outside a scope.
    Hooks::<Cpu>::new()
        .apply_read_only(summary(), tensor(vec![0.0; 2], [1, 2]), REASON)
        .unwrap();
}

/// A pass whose tokens nobody reads tells the shape of a derived value all the same.
///
/// The second column is padding that no pass computes. A capture of it reads zero.
#[test]
fn unrequested_read_only_points_tell_their_shape() {
    let norm = || Point::<2>::custom("toy.norm", [Axis::Batch, Axis::Token]);
    let mut hooks = Hooks::<Cpu>::new();
    let padding = hooks.capture(norm().tokens(1..));
    hooks
        .run_passes(vec![norm().info()], SequencePlan::new(2), |hooks| {
            let layout = || Ok(PassLayout::dense(1, &[0]));
            hooks.run_pass(Vec::new, layout, |hooks| {
                hooks.apply_read_only(norm(), tensor(vec![5.0], [1, 1]), "only a measurement")
            })?;
            hooks.skip_columns(1)
        })
        .unwrap();
    let padding = hooks.get(&padding).unwrap();
    assert_eq!(padding.dims(), [1, 1]);
    assert_eq!(read(padding), [0.0]);
}

/// A replacement must cover the tokens that its passes ask for.
#[test]
fn replacements_must_cover_the_selection() {
    let rows = fixture();
    let mut hooks = Hooks::<Cpu>::new();
    hooks.replace(hidden(), tensor(vec![0.0; 2 * 5 * 2], [2, 5, 2]));
    let error = in_passes(&rows, &[4, 1, 1], &mut hooks)
        .unwrap_err()
        .to_string();
    assert!(error.contains("extent 5"), "{error}");
    let mut hooks = Hooks::<Cpu>::new();
    hooks.replace(
        hidden().tokens(1..3),
        tensor(vec![0.0; 2 * 3 * 2], [2, 3, 2]),
    );
    assert!(in_passes(&rows, &[4, 1, 1], &mut hooks).is_err());
}

/// Behind a filled cache, a replacement must say which columns it covers.
#[test]
fn replacements_behind_a_cache_name_their_columns() {
    let rows = fixture();
    let donor = tensor((0..24).map(|value| value as f32).collect(), [2, 6, 2]);
    let mut hooks = Hooks::<Cpu>::new();
    hooks.replace(hidden(), donor.clone());
    let error = after_plain_passes(&rows, 1, &[4, 1, 1], &mut hooks).unwrap_err();
    assert!(matches!(error, Error::Configuration { .. }), "{error}");
    assert!(error.to_string().contains("tokens(4..)"), "{error}");

    let mut hooks = Hooks::<Cpu>::new();
    hooks.replace(
        hidden().tokens(4..),
        donor.clone().slice([0..2, 4..6, 0..2]),
    );
    let states = hooks.capture(hidden());
    let _output = after_plain_passes(&rows, 1, &[4, 1, 1], &mut hooks).unwrap();
    let expected = donor.slice([0..2, 4..6, 0..2]);
    assert_eq!(read(hooks.get(&states).unwrap()), read(expected));
}

/// Columns of nothing but padding read zero, whether a pass held them or they were skipped.
#[test]
fn captures_of_padding_read_zero_in_every_split() {
    // The text ends in two columns of padding, which some splits never process.
    let tail: Rows = fixture()
        .iter()
        .map(|row| [&row[..4], &[None; 2]].concat())
        .collect();
    for selection in [
        pattern().tokens(4..6),
        pattern().tokens(4..),
        pattern().keys(4..6),
        pattern().keys(4..),
    ] {
        let mut hooks = Hooks::<Cpu>::new();
        let links = hooks.capture(selection);
        let _output = stateless(&tail, &mut hooks).unwrap();
        let expected = hooks.get(&links).unwrap();
        assert!(read(expected.clone()).iter().all(|&link| link == 0.0));
        for widths in [vec![6], vec![4, 2], vec![5, 1], vec![1; 6]] {
            let _output = in_passes(&tail, &widths, &mut hooks).unwrap();
            let actual = hooks.get(&links).unwrap();
            assert_eq!(actual.dims(), expected.dims(), "{widths:?}");
            assert_eq!(read(actual), read(expected.clone()), "{widths:?}");
        }
    }

    let mut rows = fixture();
    rows[1][0] = None;
    let mut hooks = Hooks::<Cpu>::new();
    let padding = hooks.capture(hidden().token(0));
    let mixed = hooks.capture(hidden().tokens(..3));
    let links = hooks.capture(pattern().token(0));
    for widths in [vec![1, 3, 2], vec![4, 1, 1], vec![1; 6]] {
        let _output = in_passes(&rows, &widths, &mut hooks).unwrap();
        assert_eq!(read(hooks.get(&padding).unwrap()), [0.0; 4], "{widths:?}");
        assert_eq!(
            read(hooks.get(&mixed).unwrap()),
            [0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 2.0, 1.0, 3.0, 1.0]
        );
        assert_eq!(read(hooks.get(&links).unwrap()), [0.0; 12], "{widths:?}");
        assert!(hooks.unreached().is_empty());
    }
}

/// Draws a batch with padding anywhere, but not everywhere, and a way to split it into passes.
fn split_texts() -> impl Strategy<Value = (Rows, Vec<usize>)> {
    let text = (1_usize..4, 1_usize..8).prop_flat_map(|(batch, columns)| {
        let token = prop::option::weighted(0.7, (1_u8..10).prop_map(f32::from));
        let row = prop::collection::vec(token, columns);
        let cuts = prop::collection::vec(any::<bool>(), columns);
        (prop::collection::vec(row, batch), cuts)
    });
    text.prop_map(|(rows, cuts)| {
        let mut widths = vec![0];
        for (column, cut) in cuts.into_iter().enumerate() {
            if cut && column > 0 {
                widths.push(0);
            }
            *widths.last_mut().unwrap() += 1;
        }
        (rows, widths)
    })
}

proptest! {
    /// Any actions, on any split of any padded batch, act as in one stateless pass.
    ///
    /// That includes a sequence that continues a cache which plain passes filled.
    #[test]
    fn any_actions_on_any_split_equal_the_stateless_pass(
        (rows, widths) in split_texts(),
        plain in any::<Index>(),
        actions in random_actions(),
    ) {
        let plain = plain.index(widths.len());
        let cached = widths[..plain].iter().sum();
        prop_assume!(rows.iter().any(|row| row[cached..].iter().any(Option::is_some)));
        let (batch, columns) = (rows.len(), rows[0].len());
        let points = [
            (hidden().info(), vec![batch, columns, 2]),
            (pattern().info(), vec![batch, 1, columns, columns]),
        ];
        let text = Text { points: &points, cached };
        let register = |hooks: &mut Hooks<'_, Cpu>, whole| {
            let actions = actions.iter();
            actions.map(|action| action.register(hooks, &text, whole)).collect::<Vec<_>>()
        };
        let mut reference = Hooks::<Cpu>::new();
        let expected = register(&mut reference, true);
        let output = stateless(&rows, &mut reference).unwrap();
        let mut hooks = Hooks::<Cpu>::new();
        let actual = register(&mut hooks, false);
        prop_assert_eq!(after_plain_passes(&rows, plain, &widths, &mut hooks).unwrap(), output);
        for (actual, expected) in actual.iter().zip(&expected) {
            prop_assert_eq!(actual(&hooks), expected(&reference));
        }
        prop_assert!(hooks.unreached().is_empty());
    }
}
