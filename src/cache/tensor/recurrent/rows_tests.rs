//! Forks, row copies, and row clearing of one recurrent group.

use burn::backend::Flex;
use burn::tensor::{DType, TensorData};

use super::super::{ChangedRows, PreparedRecurrentBatchWrite};
use super::*;
use crate::cache::{CacheConfig, RecurrentStateSpec};

/// Deterministic host backend whose buffers can be observed.
type TestBackend = Flex<f32, i32>;

/// Two layers with one `2 x 2` matrix and one channel of width three per row.
fn spec() -> RecurrentStateSpec {
    RecurrentStateSpec::new(2, 1, 2, 2, 1, 3, DType::F32).expect("geometry")
}

/// Allocates a group of three rows.
fn group(spec: RecurrentStateSpec) -> RecurrentStateCache<TestBackend> {
    group_of(3, spec)
}

/// Allocates a group of `rows` rows.
fn group_of(rows: usize, spec: RecurrentStateSpec) -> RecurrentStateCache<TestBackend> {
    let config = CacheConfig::new(rows, 8).expect("config");
    RecurrentStateCache::new(config, rows, spec, &Default::default()).expect("allocation")
}

/// Sets one row's state to distinct values derived from `tag`.
fn fill(cache: &mut RecurrentStateCache<TestBackend>, row: usize, tag: f32) {
    for layer in 0..2 {
        let base = tag * 100.0 + 10.0 * layer as f32;
        let matrix = (0..4).map(|index| base + index as f32).collect::<Vec<_>>();
        let convolution = (4..7).map(|index| base + index as f32).collect::<Vec<_>>();
        cache
            .set_sequence_state(
                layer,
                row,
                Tensor::from_data(TensorData::new(matrix, [1, 1, 2, 2]), &Default::default()),
                Tensor::from_data(TensorData::new(convolution, [1, 1, 3]), &Default::default()),
            )
            .expect("state write");
    }
}

/// Returns the CPU backend's own tensor behind a public one.
fn primitive<const D: usize>(tensor: &Tensor<TestBackend, D>) -> burn::backend::flex::FlexTensor {
    match tensor.clone().into_primitive() {
        burn::tensor::TensorPrimitive::Float(primitive) => primitive,
        burn::tensor::TensorPrimitive::QFloat(_) => unreachable!("states are floating"),
    }
}

/// Transfers every committed tensor to the host.
fn contents(cache: &RecurrentStateCache<TestBackend>) -> Vec<Vec<f32>> {
    cache
        .layers
        .iter()
        .flat_map(|layer| [layer.matrix.to_data(), layer.convolution.to_data()])
        .map(|data| data.to_vec().expect("F32 state"))
        .collect()
}

/// Returns the address of the buffer behind every matrix.
fn addresses(cache: &RecurrentStateCache<TestBackend>) -> Vec<usize> {
    cache
        .layers
        .iter()
        .map(|layer| primitive(&layer.matrix).bytes().as_ptr() as usize)
        .collect()
}

/// Describes one copy between rows of the given lengths.
fn copy(
    (source, source_length): (usize, usize),
    (destination, replaced_length): (usize, usize),
    tokens: usize,
) -> ResolvedCopy {
    ResolvedCopy {
        source,
        destination,
        tokens,
        source_length,
        replaced_length,
    }
}

/// Whole rows move, empty prefixes clear, and anything between is refused.
#[test]
fn a_terminal_state_moves_whole_or_not_at_all() {
    let plan =
        |copies: &[ResolvedCopy]| RecurrentStateCache::<TestBackend>::plan_row_copies(copies);
    assert_eq!(
        plan(&[
            copy((0, 4), (1, 2), 4),
            copy((0, 4), (2, 3), 0),
            copy((0, 4), (0, 0), 0),
            copy((1, 0), (1, 0), 0),
        ])
        .expect("representable copies"),
        [
            RecurrentRowPlan::Move {
                source: 0,
                destination: 1,
            },
            RecurrentRowPlan::Clear { destination: 2 },
            RecurrentRowPlan::Keep,
            RecurrentRowPlan::Keep,
        ]
    );
    assert!(matches!(
        plan(&[copy((0, 4), (1, 2), 4), copy((2, 5), (0, 0), 4)]),
        Err(TensorCacheError::RecurrentRowPrefix {
            row: 2,
            requested: 4,
            length: 5,
        })
    ));
}

/// A fork costs no buffer, and writes on one side stay there.
#[test]
fn a_fork_shares_state_until_one_side_writes() {
    let mut original = group(spec());
    fill(&mut original, 0, 1.0);
    let mut fork = original.fork();
    assert_eq!(addresses(&fork), addresses(&original));
    let before = contents(&original);
    fill(&mut fork, 0, 2.0);
    assert_eq!(contents(&original), before);
    let forked = contents(&fork);
    original.clear_row(0);
    assert_eq!(contents(&fork), forked);
    assert_eq!(contents(&original), contents(&group(spec())));
}

/// A rotation inside one group reads every row before it writes any, in place.
#[test]
fn copies_inside_a_group_act_at_once_and_in_place() {
    let mut cache = group(spec());
    for row in 0..3 {
        fill(&mut cache, row, row as f32 + 1.0);
    }
    let before = addresses(&cache);
    let plans = RecurrentStateCache::<TestBackend>::plan_row_copies(&[
        copy((0, 1), (1, 1), 1),
        copy((1, 1), (2, 1), 1),
        copy((2, 1), (0, 1), 1),
    ])
    .expect("plans");
    cache.copy_rows_within(&plans);
    assert_eq!(addresses(&cache), before);
    let mut expected = group(spec());
    fill(&mut expected, 1, 1.0);
    fill(&mut expected, 2, 2.0);
    fill(&mut expected, 0, 3.0);
    assert_eq!(contents(&cache), contents(&expected));
}

/// Rows move only between groups whose states mean the same.
#[test]
fn rows_only_move_between_groups_of_equal_geometry() {
    let own = group(spec());
    let new = |layers, rows, width, dtype| {
        group(RecurrentStateSpec::new(layers, 1, rows, 2, 1, width, dtype).expect("geometry"))
    };
    let (matrix, convolution) = (DType::F32, DType::F16);
    let half_precision_convolution = group(
        RecurrentStateSpec::new_with_dtypes(2, 1, 2, 2, 1, 3, matrix, convolution)
            .expect("geometry"),
    );
    for (source, reason) in [
        (
            new(1, 2, 3, DType::F32),
            "the numbers of recurrent layers differ",
        ),
        (
            new(2, 1, 3, DType::F32),
            "the recurrent matrix shapes differ",
        ),
        (
            new(2, 2, 2, DType::F32),
            "the convolution state shapes differ",
        ),
        (
            new(2, 2, 3, DType::F16),
            "the recurrent state dtypes differ",
        ),
        (
            half_precision_convolution,
            "the recurrent state dtypes differ",
        ),
    ] {
        assert_eq!(own.check_row_source(&source), Err(reason));
    }
    let staged = group(spec().with_staging_capacity(2));
    assert_eq!(own.check_row_source(&staged), Ok(()));
}

/// A read of focused rows starts its own buffer, wherever the rows are.
///
/// Flex combines a tensor with a broadcast factor element by element when the
/// tensor starts inside its buffer, and with vector instructions when it
/// starts at the beginning.
#[test]
fn focused_reads_start_their_own_buffer() {
    let mut cache = group(spec());
    for row in 0..3 {
        fill(&mut cache, row, row as f32 + 1.0);
    }
    for rows in [0..1, 0..2, 1..2, 1..3, 2..3] {
        cache.set_focus(RowFocus::narrow(3, &rows).expect("focus"));
        for layer in 0..2 {
            let read = cache.read_working_batch(layer).expect("read");
            assert_eq!(read.matrix.dims(), [rows.len(), 1, 2, 2]);
            assert_eq!(read.convolution.dims(), [rows.len(), 1, 3]);
            for layout in [
                primitive(&read.matrix).layout().clone(),
                primitive(&read.convolution).layout().clone(),
            ] {
                let elements = layout.num_elements();
                assert_eq!(layout.contiguous_offsets(), Some((0, elements)), "{rows:?}");
            }
            let base = |row: usize| (row as f32 + 1.0) * 100.0 + 10.0 * layer as f32;
            let matrix: Vec<f32> = rows
                .clone()
                .flat_map(|row| (0..4).map(move |index| base(row) + index as f32))
                .collect();
            read.matrix
                .into_data()
                .assert_eq(&TensorData::new(matrix, [rows.len(), 1, 2, 2]), true);
        }
    }
}

/// Rows without new tokens keep their state, however a batched write leaves them out.
#[test]
fn a_batched_write_changes_active_rows_only() {
    let device = Default::default();
    for rows in [0..5, 0..3, 1..5, 2..4] {
        let len = rows.len();
        for pattern in 0..1_usize << len {
            let active: Vec<bool> = (0..len).map(|row| pattern >> row & 1 == 1).collect();
            // One way for backends that assign in place, one for the others.
            for in_place in [true, false] {
                let mut cache = group_of(5, spec());
                for row in 0..5 {
                    fill(&mut cache, row, row as f32 + 1.0);
                }
                let (mut expected, buffers) = (contents(&cache), addresses(&cache));
                let new = |elements: usize| -> Vec<f32> {
                    (0..len * elements)
                        .map(|index| -1.0 - index as f32)
                        .collect()
                };
                let (matrix, convolution) = (new(4), new(3));
                for row in (0..len).filter(|&row| active[row]) {
                    let place = rows.start + row;
                    expected[2][4 * place..][..4].copy_from_slice(&matrix[4 * row..][..4]);
                    expected[3][3 * place..][..3].copy_from_slice(&convolution[3 * row..][..3]);
                }

                cache.set_focus(RowFocus::narrow(5, &rows).expect("focus"));
                cache.apply_batch_state_writes(vec![PreparedRecurrentBatchWrite {
                    layer: 1,
                    matrix: Tensor::from_data(TensorData::new(matrix, [len, 1, 2, 2]), &device),
                    convolution: Tensor::from_data(
                        TensorData::new(convolution, [len, 1, 3]),
                        &device,
                    ),
                    changed: ChangedRows::new(&active, in_place, &device),
                }]);
                let label = format!("{rows:?} {active:?}, in place: {in_place}");
                assert_eq!(contents(&cache), expected, "{label}");
                assert_eq!(addresses(&cache), buffers, "{label}");
            }
        }
    }
}

/// Runs are assigned one by one where that is cheap, and replaced by a selection elsewhere.
#[test]
fn idle_rows_are_left_out_in_the_cheapest_way() {
    let describe = |active: &[bool], in_place: bool| match ChangedRows::<TestBackend>::new(
        active,
        in_place,
        &Default::default(),
    ) {
        ChangedRows::All => "all".to_owned(),
        ChangedRows::Runs(runs) => format!("{runs:?}"),
        ChangedRows::AllBut(kept) => {
            format!(
                "all but {:?}",
                kept.into_data().to_vec::<bool>().expect("Bool")
            )
        }
    };
    for in_place in [true, false] {
        assert_eq!(describe(&[true, true], in_place), "all");
        assert_eq!(describe(&[false, true, true], in_place), "[1..3]");
        assert_eq!(describe(&[false, false], in_place), "[]");
    }
    let split = [true, false, true, true];
    assert_eq!(describe(&split, true), "[0..1, 2..4]");
    assert_eq!(
        describe(&split, false),
        "all but [false, true, false, false]"
    );
}
