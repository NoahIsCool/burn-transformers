//! Forks, row copies, and row clearing of one recurrent group.

use burn::backend::Flex;
use burn::tensor::{DType, TensorData};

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
    let config = CacheConfig::new(3, 8).expect("config");
    RecurrentStateCache::new(config, 3, spec, &Default::default()).expect("allocation")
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
        .map(|layer| match layer.matrix.clone().into_primitive() {
            burn::tensor::TensorPrimitive::Float(primitive) => primitive.bytes().as_ptr() as usize,
            burn::tensor::TensorPrimitive::QFloat(_) => unreachable!("states are floating"),
        })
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
    ] {
        assert_eq!(own.check_row_source(&source), Err(reason));
    }
    let staged = group(spec().with_staging_capacity(2));
    assert_eq!(own.check_row_source(&staged), Ok(()));
}
