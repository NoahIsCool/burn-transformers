//! Scopes over several passes, compared with one stateless pass over the same text.
//!
//! The toy model computes one attention with exact small integers on the host, so
//! its cached and stateless evaluations agree bit for bit and every difference is
//! the hook engine's. Its cache deliberately stores padding-free tokens, reversed
//! keys, and stale values in unused slots.

use std::{cell::RefCell, rc::Rc};

use burn::{
    backend::Flex,
    tensor::{Bool, Int, Tensor, TensorData},
};
use proptest::prelude::*;

use super::*;
use crate::intervention::Layer;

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
        let pattern = hooks.apply_constrained(pattern(), scores, |tensor| {
            Ok(tensor.mask_fill(excluded.clone(), 0.0))
        })?;
        let weights = read(pattern);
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
            let mut coordinates = Vec::new();
            let mut flags = Vec::new();
            for row in &slots {
                for slot in 0..width {
                    coordinates.push(row.get(slot).copied().unwrap_or(7) as i64);
                    flags.push(slot < row.len());
                }
            }
            PassLayout::compacted(
                columns,
                context,
                Tensor::<Cpu, 2, Int>::from_data(
                    TensorData::new(coordinates, [batch, width]),
                    &Default::default(),
                ),
                Some(Tensor::<Cpu, 2, Bool>::from_data(
                    TensorData::new(flags, [batch, width]),
                    &Default::default(),
                )),
            )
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
            let weights = read(hooks.with_keys(keys, |hooks| {
                hooks.apply_constrained(pattern(), scores, |tensor| {
                    Ok(tensor.mask_fill(excluded.clone(), 0.0))
                })
            })?);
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
fn in_passes(
    rows: &Rows,
    prompt: usize,
    widths: &[usize],
    hooks: &mut Hooks<'_, Cpu>,
) -> Result<Vec<f32>> {
    let (batch, columns) = (rows.len(), rows[0].len());
    let valid: Vec<bool> = rows
        .iter()
        .flat_map(|row| row[..prompt].iter().map(Option::is_some))
        .collect();
    let plan = SequencePlan::with_prompt(columns, &valid, batch, prompt, &Default::default())?;
    let mut cache = Cache::default();
    let mut output = vec![0.0; batch * columns];
    hooks.run_passes(catalog(), plan, |hooks| {
        let mut start = 0;
        for &width in widths {
            let part: Rows = rows
                .iter()
                .map(|row| row[start..start + width].to_vec())
                .collect();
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
        }
        Ok(output)
    })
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
        assert_eq!(in_passes(&rows, 4, &widths, &mut hooks).unwrap(), expected);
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
        assert_eq!(in_passes(&rows, 4, &widths, &mut hooks).unwrap(), expected);
        assert_eq!(read(hooks.get(&after).unwrap()), states);
        assert_eq!(read(hooks.get(&edited).unwrap()), links);
    }
}

/// Callbacks learn which pass and which columns of the sequence they see.
#[test]
fn callbacks_receive_their_place_in_the_sequence() {
    let seen = Rc::new(RefCell::new(Vec::new()));
    let log = Rc::clone(&seen);
    let mut hooks = Hooks::<Cpu>::new();
    hooks.observe_at(hidden().tokens(3..), move |states, site| {
        log.borrow_mut()
            .push((site.pass, site.columns.clone(), states.dims()[1]));
    });
    let _output = in_passes(&fixture(), 4, &[2, 2, 1, 1], &mut hooks).unwrap();
    assert_eq!(
        *seen.borrow(),
        [(1, 3..4, 1), (2, 4..5, 1), (3, 5..6, 1)],
        "the first pass holds no selected token"
    );
    seen.borrow_mut().clear();
    let _output = stateless(&fixture(), &mut hooks).unwrap();
    assert_eq!(*seen.borrow(), [(0, 3..6, 3)]);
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

/// Selections the sequence never reached are listed, and only they are unavailable.
#[test]
fn a_sequence_may_end_before_a_selection() {
    let rows: Rows = fixture().iter().map(|row| row[..5].to_vec()).collect();
    let mut hooks = Hooks::<Cpu>::new();
    let reached = hooks.capture(hidden().token(4));
    let partly = hooks.capture(hidden().tokens(4..6));
    let open = hooks.capture(hidden().tokens(5..));
    hooks.edit(hidden().token(5), |states| states * 0.0);
    let valid = [false, false, true, true, true, true, true, true];
    let plan = SequencePlan::with_prompt(7, &valid, 2, 4, &Default::default()).unwrap();
    let mut cache = Cache::default();
    hooks
        .run_passes(catalog(), plan, |hooks| cache.pass(&rows, hooks))
        .unwrap();
    assert_eq!(read(hooks.get(&reached).unwrap()), [1.0, 1.0, 5.0, 1.0]);
    let error = hooks.get(&partly).unwrap_err().to_string();
    assert!(error.contains("ended after 5 processed columns"), "{error}");
    assert!(hooks.get(&open).is_err());
    let columns: Vec<_> = hooks
        .unreached()
        .into_iter()
        .map(|(_, range)| range)
        .collect();
    assert_eq!(columns, [4..6, 5..OPEN_END, 5..6]);
}

/// A selection beyond the planned columns fails in the first pass that emits its point.
#[test]
fn selections_beyond_the_plan_are_rejected() {
    for beyond in [
        hidden().token(6),
        hidden().tokens(5..7),
        hidden().tokens(6..),
    ] {
        let mut hooks = Hooks::<Cpu>::new();
        hooks.capture(beyond);
        let error = in_passes(&fixture(), 4, &[4, 1, 1], &mut hooks).unwrap_err();
        assert!(matches!(error, Error::Intervention { .. }), "{error}");
        assert!(
            error.to_string().contains("beyond the 6 columns"),
            "{error}"
        );
    }
    let mut hooks = Hooks::<Cpu>::new();
    hooks.capture(pattern().key_token(6));
    assert!(in_passes(&fixture(), 4, &[4, 1, 1], &mut hooks).is_err());
}

/// Points without a token axis keep the value of the latest pass.
#[test]
fn points_without_tokens_keep_their_latest_value() {
    let mut hooks = Hooks::<Cpu>::new();
    let totals = hooks.capture(summary());
    let _output = in_passes(&fixture(), 4, &[4, 1, 1], &mut hooks).unwrap();
    // The toy reports row 0's length: two padded columns never entered its cache.
    assert_eq!(read(hooks.get(&totals).unwrap()), [4.0, 4.0]);
}

/// Encoder passes and cross-attention projections keep their own columns in a sequence.
#[test]
fn source_axes_are_not_part_of_the_sequence() {
    let points = Layer::decoder(0).cross_attention();
    let encoder = Layer::encoder(0).residual_post();
    let catalog = vec![encoder.info(), points.key().info(), points.pattern().info()];
    let mut hooks = Hooks::<Cpu>::new();
    let encoded = hooks.capture(encoder.token(2));
    let source_key = hooks.capture(points.key().token(1));
    let links = hooks.capture(points.pattern().tokens(1..).key_token(2));
    hooks
        .run_passes(catalog, SequencePlan::new(3), |hooks| {
            let source = tensor(vec![1.0, 2.0, 3.0], [1, 3, 1]);
            hooks.run_pass(
                Vec::new,
                || Ok(PassLayout::source()),
                |hooks| hooks.apply(encoder.clone(), source),
            )?;
            for pass in 0..3 {
                hooks.run_pass(
                    Vec::new,
                    || Ok(PassLayout::dense(1, pass + 1)),
                    |hooks| {
                        if pass == 0 {
                            let keys = tensor(vec![4.0, 5.0, 6.0], [1, 1, 3, 1]);
                            let _keys = hooks.apply_source(points.key(), keys)?;
                        }
                        let row = (0..3).map(|key| (10 * pass + key) as f32).collect();
                        hooks.with_keys(
                            || Ok(KeyAxis::source()),
                            |hooks| hooks.apply(points.pattern(), tensor(row, [1, 1, 1, 3])),
                        )
                    },
                )?;
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(read(hooks.get(&encoded).unwrap()), [3.0]);
    assert_eq!(read(hooks.get(&source_key).unwrap()), [5.0]);
    assert_eq!(read(hooks.get(&links).unwrap()), [12.0, 22.0]);
    assert!(hooks.unreached().is_empty());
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
            || Ok(PassLayout::dense(1, 1)),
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
    assert!(in_passes(&rows, 4, &[4, 2], &mut hooks).is_ok());
    assert_eq!(hooks.get(&saved).unwrap().dims(), [2, 6, 2]);
}

/// A cached pass that emits an attention matrix must say which keys it holds.
#[test]
fn undeclared_keys_are_an_error() {
    let mut hooks = Hooks::<Cpu>::new();
    hooks.capture(pattern());
    let error = hooks
        .run_pass(
            catalog,
            || Ok(PassLayout::dense(1, 1)),
            |hooks| hooks.apply(pattern(), tensor(vec![1.0], [1, 1, 1, 1])),
        )
        .unwrap_err()
        .to_string();
    assert!(error.contains("did not declare"), "{error}");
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
            for context in 1..=4 {
                hooks.run_pass(
                    Vec::new,
                    || Ok(PassLayout::dense(1, context)),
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

/// A replacement must cover the tokens that its passes ask for.
#[test]
fn replacements_must_cover_the_selection() {
    let rows = fixture();
    let mut hooks = Hooks::<Cpu>::new();
    hooks.replace(hidden(), tensor(vec![0.0; 2 * 5 * 2], [2, 5, 2]));
    let error = in_passes(&rows, 4, &[4, 1, 1], &mut hooks)
        .unwrap_err()
        .to_string();
    assert!(error.contains("extent 5"), "{error}");
    let mut hooks = Hooks::<Cpu>::new();
    hooks.replace(
        hidden().tokens(1..3),
        tensor(vec![0.0; 2 * 3 * 2], [2, 3, 2]),
    );
    assert!(in_passes(&rows, 4, &[4, 1, 1], &mut hooks).is_err());
}

/// Skipped columns that hold a capture's whole selection leave it unavailable, with a reason.
#[test]
fn captures_of_skipped_padding_say_so() {
    let mut rows = fixture();
    rows[1][0] = None;
    let mut hooks = Hooks::<Cpu>::new();
    let padding = hooks.capture(hidden().token(0));
    let mixed = hooks.capture(hidden().tokens(..3));
    let _output = in_passes(&rows, 4, &[1, 3, 2], &mut hooks).unwrap();
    let error = hooks.get(&padding).unwrap_err().to_string();
    assert!(error.contains("only padding"), "{error}");
    assert_eq!(
        read(hooks.get(&mixed).unwrap()),
        [0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 2.0, 1.0, 3.0, 1.0]
    );
}

proptest! {
    /// Any split of any padded batch gives the stateless captures, edits, and outputs.
    #[test]
    fn any_split_of_any_batch_equals_the_stateless_pass(
        batch in 1_usize..4,
        prompt in 1_usize..5,
        generated in 0_usize..3,
        flags in prop::collection::vec(any::<bool>(), 12),
        tokens in prop::collection::vec(1_u8..9, 18),
        cuts in prop::collection::vec(any::<bool>(), 6),
        first in 0_usize..6,
        length in 1_usize..6,
    ) {
        let columns = prompt + generated;
        let rows: Rows = (0..batch)
            .map(|row| {
                (0..columns)
                    .map(|column| {
                        // Every row keeps its last prompt token.
                        let valid = column + 1 >= prompt || flags[row * 4 + column];
                        valid.then(|| f32::from(tokens[row * 6 + column]))
                    })
                    .collect()
            })
            .collect();
        let mut widths = Vec::new();
        let mut width = 0;
        for (column, cut) in cuts.into_iter().enumerate().take(columns) {
            width += 1;
            if cut || column + 1 == columns {
                widths.push(width);
                width = 0;
            }
        }
        let first = first.min(columns - 1);
        let last = (first + length).min(columns);
        let mut hooks = Hooks::<Cpu>::new();
        let before = hooks.capture(hidden().tokens(first..last));
        hooks.edit(hidden().tokens(first..last), |states| states * 2.0 - 1.0);
        let after = hooks.capture(hidden());
        let links = hooks.capture(pattern());
        hooks.edit(pattern().keys(first..last), |links| links + 1.0);
        let window = hooks.capture(pattern().tokens(first..).keys(..last));
        let expected = stateless(&rows, &mut hooks).unwrap();
        // A capture of padding that no pass processed is unavailable; anything else must agree.
        let states = read(hooks.get(&after).unwrap());
        let reference = (
            read(hooks.get(&before).unwrap()),
            read(hooks.get(&links).unwrap()),
            read(hooks.get(&window).unwrap()),
        );
        prop_assert_eq!(in_passes(&rows, prompt, &widths, &mut hooks).unwrap(), expected);
        prop_assert_eq!(read(hooks.get(&after).unwrap()), states);
        if let Ok(before) = hooks.get(&before) {
            prop_assert_eq!(read(before), reference.0);
        } else {
            prop_assert!(reference.0.iter().all(|&value| value == 0.0));
        }
        prop_assert_eq!(read(hooks.get(&links).unwrap()), reference.1);
        prop_assert_eq!(read(hooks.get(&window).unwrap()), reference.2);
    }
}
