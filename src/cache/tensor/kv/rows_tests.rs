//! Forks, row copies, and row clearing of one KV group, including buffer sharing.
//!
//! The decode-state model test covers random histories; these tests pin what
//! it cannot see: which buffers are shared or reused, and which geometry
//! differences are refused.

use burn::backend::Flex;
use burn::tensor::{DType, TensorData};

use super::*;
use crate::cache::{CacheConfig, KvCacheStorage};

/// Deterministic host backend whose buffers can be observed.
type TestBackend = Flex<f32, i32>;

/// Allocates a two-layer group of three rows and eight positions.
fn group(storage: KvCacheStorage) -> NativeKvCache<TestBackend> {
    with_spec(spec(storage))
}

/// Two layers with two heads of width two, and windows of three slots for rings.
fn spec(storage: KvCacheStorage) -> NativeKvCacheSpec {
    let spec = NativeKvCacheSpec::new(2, 2, 2, storage, DType::F32).expect("geometry");
    if storage == KvCacheStorage::Full {
        spec
    } else {
        spec.with_sliding_window(NonZeroUsize::new(3).expect("window"))
    }
}

/// Allocates a group of three rows and eight positions for any specification.
fn with_spec(spec: NativeKvCacheSpec) -> NativeKvCache<TestBackend> {
    let config = CacheConfig::new(3, 8).expect("config");
    NativeKvCache::new(config, 3, spec, &Default::default()).expect("allocation")
}

/// Writes `tokens` tokens of distinct values to one row of both layers.
fn fill(cache: &mut NativeKvCache<TestBackend>, row: usize, tokens: usize, tag: f32) {
    for layer in 0..2 {
        let plane = |sign: f32| {
            let values = (0..4 * tokens)
                .map(|index| sign * (tag * 100.0 + 10.0 * layer as f32 + index as f32 / 64.0))
                .collect::<Vec<_>>();
            Tensor::from_data(
                TensorData::new(values, [1, 2, tokens, 2]),
                &Default::default(),
            )
        };
        cache
            .write_sequence(layer, row, 0, plane(1.0), plane(-1.0))
            .expect("write");
    }
}

/// Returns the address of the buffer behind every plane.
fn addresses(cache: &NativeKvCache<TestBackend>) -> Vec<usize> {
    cache
        .layers
        .iter()
        .flat_map(|layer| &layer.planes)
        .map(|plane| match plane.clone().into_primitive() {
            burn::tensor::TensorPrimitive::Float(primitive) => primitive.bytes().as_ptr() as usize,
            burn::tensor::TensorPrimitive::QFloat(_) => unreachable!("cache planes are floating"),
        })
        .collect()
}

/// Transfers every plane to the host.
fn contents(cache: &NativeKvCache<TestBackend>) -> Vec<Vec<f32>> {
    cache
        .layers
        .iter()
        .flat_map(|layer| &layer.planes)
        .map(|plane| plane.to_data().to_vec().expect("F32 plane"))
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

/// A fork costs no buffer, and the first write on either side copies only what it touches.
#[test]
fn a_fork_shares_every_buffer_until_one_side_writes() {
    let mut original = group(KvCacheStorage::Full);
    fill(&mut original, 0, 4, 1.0);
    let mut fork = original.fork();
    assert_eq!(addresses(&fork), addresses(&original));
    let before = contents(&original);

    // One write to the fork's first layer moves that layer's planes only.
    let ones = Tensor::ones([1, 2, 1, 2], &Default::default());
    fork.write_sequence(0, 1, 0, ones.clone(), ones.clone())
        .expect("write to the fork");
    let shared = addresses(&original);
    let written = addresses(&fork);
    assert_ne!(written[..2], shared[..2]);
    assert_eq!(written[2..], shared[2..]);
    assert_eq!(contents(&original), before);

    // The fork no longer holds the original's first layer, so the original
    // writes it in place again, and the fork does not see it.
    let fork_contents = contents(&fork);
    original
        .write_sequence(0, 2, 0, ones.clone(), ones)
        .expect("write to the original");
    assert_eq!(addresses(&original), shared);
    assert_eq!(contents(&fork), fork_contents);
}

/// Copies and clears inside one group write the existing buffers in place.
#[test]
fn copies_inside_a_group_reuse_every_buffer() {
    for storage in [
        KvCacheStorage::Full,
        KvCacheStorage::SlidingRing,
        KvCacheStorage::MirroredSlidingRing,
    ] {
        let mut cache = group(storage);
        fill(&mut cache, 0, 3, 1.0);
        fill(&mut cache, 1, 2, 2.0);
        fill(&mut cache, 2, 3, 3.0);
        let before = addresses(&cache);
        // A rotation of all rows needs every read to precede every write.
        let copies = [
            copy((0, 3), (1, 2), 3),
            copy((1, 2), (2, 3), 2),
            copy((2, 3), (0, 3), 3),
        ];
        let plans = cache.plan_row_copies(&cache, &copies).expect("plans");
        cache.copy_rows_within(&plans);
        assert_eq!(addresses(&cache), before, "{storage:?}");
        let mut expected = group(storage);
        fill(&mut expected, 1, 3, 1.0);
        fill(&mut expected, 2, 2, 2.0);
        fill(&mut expected, 0, 3, 3.0);
        assert_eq!(contents(&cache), contents(&expected), "{storage:?}");

        cache.clear_row(1, 3);
        assert_eq!(addresses(&cache), before, "{storage:?}");
        let mut expected = group(storage);
        fill(&mut expected, 2, 2, 2.0);
        fill(&mut expected, 0, 3, 3.0);
        assert_eq!(contents(&cache), contents(&expected), "{storage:?}");
    }
}

/// Copies from another group write the destination in place and leave the source alone.
#[test]
fn copies_between_groups_reuse_the_destination_buffers() {
    let mut source = group(KvCacheStorage::Full);
    fill(&mut source, 2, 5, 4.0);
    let source_contents = contents(&source);
    let mut cache = group(KvCacheStorage::MirroredSlidingRing);
    fill(&mut cache, 0, 3, 1.0);
    let before = addresses(&cache);
    let plans = cache
        .plan_row_copies(&source, &[copy((2, 5), (0, 3), 5)])
        .expect("plans");
    for layer in 0..2 {
        cache.copy_layer_rows(layer, &source, layer, &plans);
    }
    assert_eq!(addresses(&cache), before);
    let mut expected = group(KvCacheStorage::MirroredSlidingRing);
    fill(&mut expected, 0, 5, 4.0);
    assert_eq!(contents(&cache), contents(&expected));
    assert_eq!(contents(&source), source_contents);
}

/// A detached view has the view's values in a buffer of its own.
#[test]
fn detached_views_do_not_share_their_buffer() {
    let mut cache = group(KvCacheStorage::Full);
    fill(&mut cache, 1, 2, 1.0);
    let before = addresses(&cache);
    let view = cache.layers[0].planes[0].clone().slice([1..2, 0..2, 0..2]);
    let copied = detached(view.clone());
    assert_eq!(copied.to_data(), view.to_data());
    drop(view);
    fill(&mut cache, 1, 2, 2.0);
    // Only the dropped view shared the plane, so the write stayed in place.
    assert_eq!(addresses(&cache), before);
}

/// Every difference that changes what a token stores is refused by name.
#[test]
fn rows_only_move_between_groups_of_equal_layers() {
    use KvCacheStorage::{Full, SlidingRing};
    let own = group(Full);
    let new = |heads, width, dtype| {
        with_spec(NativeKvCacheSpec::new(2, heads, width, Full, dtype).expect("geometry"))
    };
    for (source, reason) in [
        (
            new(1, 2, DType::F32),
            "the numbers of key/value heads differ",
        ),
        (new(2, 1, DType::F32), "the head widths differ"),
        (new(2, 2, DType::F16), "the dtypes differ"),
        (
            with_spec(NativeKvCacheSpec::latent(2, 2, Full, DType::F32).expect("geometry")),
            "one state stores latents and the other keys and values",
        ),
    ] {
        assert_eq!(own.check_row_source(&source), Err(reason));
    }
    // Storage, width, and staging only decide where tokens are kept.
    let staged = with_spec(spec(SlidingRing).with_staging_capacity(2));
    assert_eq!(own.check_row_source(&staged), Ok(()));
}

/// A source ring that dropped needed positions is an error naming them.
#[test]
fn an_evicted_prefix_names_the_missing_position() {
    let cache = group(KvCacheStorage::SlidingRing);
    let error = cache
        .plan_row_copies(&cache, &[copy((1, 6), (0, 0), 5)])
        .expect_err("evicted prefix");
    assert!(matches!(
        error,
        TensorCacheError::RowPrefixEvicted {
            row: 1,
            requested: 5,
            length: 6,
            needed: 2,
            stored: 3,
        }
    ));
}

/// Read plans belong to one group and one focus.
#[test]
fn read_plans_do_not_survive_a_fork_or_a_new_focus() {
    let mut cache = group(KvCacheStorage::Full);
    fill(&mut cache, 0, 2, 1.0);
    let plan = cache.plan_batch_read(&[2, 0, 0]).expect("plan");
    assert!(cache.read_batch(0, &plan).is_ok());
    let fork = cache.fork();
    assert!(matches!(
        fork.read_batch(0, &plan),
        Err(TensorCacheError::BatchPlanMismatch { .. })
    ));
    cache.set_focus(RowFocus::narrow(3, &(0..2)).expect("focus"));
    assert!(matches!(
        cache.read_batch(0, &plan),
        Err(TensorCacheError::BatchPlanMismatch { .. })
    ));
}
