//! Checks what the proofs assume about Burn against Burn itself.
//!
//! `verus/assumed/burn.rs` states, without a proof, what a few of Burn's tensor operations do;
//! `verus/tensors.rs` proves this crate's own tensor functions from it. A wrong assumption
//! would make those proofs worthless, so every assumed operation has a test here with the name
//! `<operation>_does_what_the_proofs_assume`. It evaluates the contract, clause by clause and
//! for every element, on the real operation: with random arguments that satisfy the
//! precondition, for one to five dimensions, also empty ones where the contract allows them, for
//! floating-point, integer, and Boolean tensors, and for tensors that are views of others.
//!
//! The functions in [`model`] repeat the definitions of that file as ordinary Rust. The value
//! that a proof calls `x.at(index)` is the element that `to_data` returns at the row-major
//! place of `index`. In a proof a tensor never changes, whatever is done with a clone of it, so
//! every check also reads another clone of the operand again after the operation.
//!
//! The proofs speak about every backend for which the contracts hold. The ordinary suite checks
//! Flex; builds with the feature `metal`, `cuda`, or `rocm` check that backend too. How CubeCL's
//! backends reshape a view is decided on the host, so the ordinary suite checks that decision
//! for every small view.
//!
//! CubeCL's CPU backend, which the crate uses for tests only, does not fulfil the contract of
//! `reshape`: where Burn 0.21 decides to copy a view, that backend copies the wrong elements
//! (`docs/upstream/15-cubecl-cpu-reshape-copy.md`).

use std::{any::TypeId, fmt::Debug, fs, ops::Range, path::PathBuf};

use burn::{
    backend::Flex,
    tensor::{
        BasicOps, Bool, Element, Float, Int, Tensor, TensorData, Transaction,
        backend::{Backend, BackendTypes},
    },
};
use burn_std::tensor::{ReshapeAction, reshape_action};
use proptest::{
    array::uniform,
    prelude::*,
    sample::Index,
    test_runner::{Config, TestRng, TestRunner},
};

mod model {
    //! The definitions of `verus/assumed/burn.rs` as ordinary functions.

    use std::ops::Range;

    /// Every index of a tensor with this shape: what `within` accepts.
    pub fn indices(shape: &[usize]) -> Vec<Vec<usize>> {
        shape.iter().fold(vec![Vec::new()], |indices, extent| {
            indices
                .iter()
                .flat_map(|index| (0..*extent).map(|entry| [index.as_slice(), &[entry]].concat()))
                .collect()
        })
    }

    /// Number of elements of a tensor with this shape.
    pub fn elements(shape: &[usize]) -> usize {
        match shape.split_last() {
            None => 1,
            Some((last, rest)) => elements(rest) * last,
        }
    }

    /// Place of an element in row-major order.
    pub fn place(shape: &[usize], index: &[usize]) -> usize {
        match (shape.split_last(), index.split_last()) {
            (Some((extent, shape)), Some((entry, index))) => place(shape, index) * extent + entry,
            _ => 0,
        }
    }

    /// Exchanges two entries.
    pub fn swapped(entries: &[usize], left: usize, right: usize) -> Vec<usize> {
        let mut swapped = entries.to_vec();
        swapped[left] = entries[right];
        swapped[right] = entries[left];
        swapped
    }

    /// Whether `reshape` takes every extent as it is written.
    pub fn taken_literally(to: &[usize]) -> bool {
        to.iter().all(|extent| *extent > 0)
    }

    /// Whether a tensor of this shape has no empty dimension.
    pub fn nonempty(shape: &[usize]) -> bool {
        shape.iter().all(|extent| *extent > 0)
    }

    /// Whether `reshape` can add dimensions anywhere to every tensor of this shape, also to a
    /// view.
    pub fn extendable(shape: &[usize]) -> bool {
        shape.last() != Some(&1) || elements(shape) == 1
    }

    /// Whether `to` is `from` behind added dimensions of extent one.
    pub fn prepends(from: &[usize], to: &[usize]) -> bool {
        to.strip_suffix(from)
            .is_some_and(|added| added.iter().all(|extent| *extent == 1))
    }

    /// Whether every view of shape `from` keeps its elements in the shape `to`.
    pub fn views_keep(from: &[usize], to: &[usize]) -> bool {
        to.len() <= from.len() || extendable(from) || prepends(from, to)
    }

    /// What `reshape` requires, for its result and for the gradient in its backward pass.
    pub fn reshapes(from: &[usize], to: &[usize]) -> bool {
        nonempty(from)
            && elements(to) == elements(from)
            && taken_literally(to)
            && views_keep(from, to)
            && views_keep(to, from)
    }

    /// Whether there is one range per dimension, and each lies inside its dimension.
    pub fn fits(shape: &[usize], ranges: &[Range<usize>]) -> bool {
        ranges.len() == shape.len()
            && ranges
                .iter()
                .zip(shape)
                .all(|(range, extent)| range.start <= range.end && range.end <= *extent)
    }

    /// Shape of the block that the ranges select.
    pub fn extents(ranges: &[Range<usize>]) -> Vec<usize> {
        ranges.iter().map(|range| range.end - range.start).collect()
    }

    /// Whether the block that the ranges select contains this element.
    pub fn holds(ranges: &[Range<usize>], index: &[usize]) -> bool {
        ranges
            .iter()
            .zip(index)
            .all(|(range, entry)| range.start <= *entry && *entry < range.end)
    }

    /// Index of an element within the block that the ranges select.
    pub fn relative(ranges: &[Range<usize>], index: &[usize]) -> Vec<usize> {
        ranges
            .iter()
            .zip(index)
            .map(|(range, entry)| entry - range.start)
            .collect()
    }

    /// Whether a tensor of shape `from` can be repeated along its dimensions of extent one.
    pub fn broadcasts(from: &[usize], to: &[usize]) -> bool {
        from.len() == to.len()
            && from
                .iter()
                .zip(to)
                .all(|(from, to)| *to > 0 && (from == to || *from == 1))
    }

    /// The element that broadcasting repeats at `index`.
    pub fn repeated(from: &[usize], index: &[usize]) -> Vec<usize> {
        from.iter()
            .zip(index)
            .map(|(extent, entry)| if *extent == 1 { 0 } else { *entry })
            .collect()
    }
}

/// Element type of a tensor, with values that tell its elements apart.
trait Kind: Sized {
    /// A host element.
    type Value: Element + Debug + PartialEq;

    /// Element number `number` of the tensor that `seed` names.
    fn value(seed: usize, number: usize) -> Self::Value;

    /// Adds a tensor to a transfer.
    fn register<B: Backend, const D: usize>(
        transaction: Transaction<B>,
        tensor: Tensor<B, D, Self>,
    ) -> Transaction<B>
    where
        Self: BasicOps<B>;
}

/// Implements [`Kind::register`], whose bound Burn does not export, for one kind of element.
macro_rules! register {
    () => {
        /// Adds a tensor to a transfer.
        fn register<B: Backend, const D: usize>(
            transaction: Transaction<B>,
            tensor: Tensor<B, D, Self>,
        ) -> Transaction<B> {
            transaction.register(tensor)
        }
    };
}

impl Kind for Float {
    /// Single precision, whatever the backend computes in.
    type Value = f32;

    /// Distinct numbers that every float type of at least 16 bits represents exactly.
    fn value(seed: usize, number: usize) -> f32 {
        (1 + number + 1_000 * seed) as f32
    }

    register!();
}

impl Kind for Int {
    /// A signed integer.
    type Value = i32;

    /// Distinct numbers.
    fn value(seed: usize, number: usize) -> i32 {
        (1 + number + 1_000 * seed) as i32
    }

    register!();
}

impl Kind for Bool {
    /// A truth value.
    type Value = bool;

    /// An irregular pattern, because two values can't tell all elements apart.
    fn value(seed: usize, number: usize) -> bool {
        (1 + number + 1_000 * seed).wrapping_mul(0x9E37_79B9) >> 7 & 1 == 1
    }

    register!();
}

/// What a proof knows about a tensor.
#[derive(Clone, Debug, PartialEq)]
struct Known<V> {
    /// Extent of every dimension.
    shape: Vec<usize>,
    /// Elements in row-major order.
    values: Vec<V>,
}

impl<V> Known<V> {
    /// Value of the element at `index`.
    fn at(&self, index: &[usize]) -> &V {
        &self.values[model::place(&self.shape, index)]
    }
}

/// Reads tensors in one transfer.
fn known<'a, B: Backend, const D: usize, K: BasicOps<B> + Kind + 'a>(
    tensors: impl IntoIterator<Item = &'a Tensor<B, D, K>>,
) -> Vec<Known<K::Value>> {
    let tensors = tensors.into_iter().collect::<Vec<_>>();
    // A tensor without elements has nothing to read, and CubeCL's CUDA backend fails to read it.
    let filled = |tensor: &&Tensor<B, D, K>| model::nonempty(&tensor.dims());
    let transaction = tensors
        .iter()
        .copied()
        .filter(filled)
        .fold(Transaction::default(), |transaction, tensor| {
            K::register(transaction, tensor.clone())
        });
    let mut read = if tensors.iter().any(filled) {
        transaction.execute()
    } else {
        Vec::new()
    }
    .into_iter();
    tensors
        .iter()
        .map(|tensor| {
            if !filled(tensor) {
                return Known {
                    shape: tensor.dims().to_vec(),
                    values: Vec::new(),
                };
            }
            let data: TensorData = read.next().expect("one result per tensor");
            Known {
                shape: data.shape.to_vec(),
                values: data
                    .convert::<K::Value>()
                    .to_vec()
                    .expect("converted elements"),
            }
        })
        .collect()
}

/// Creates a tensor with a buffer of its own.
///
/// A tensor without elements is allocated only: CubeCL's CUDA backend rejects its upload.
fn contiguous<B: Backend, const D: usize, K: BasicOps<B> + Kind>(
    shape: [usize; D],
    seed: usize,
) -> Tensor<B, D, K> {
    let device = <B as BackendTypes>::Device::default();
    if !model::nonempty(&shape) {
        return Tensor::empty(shape, &device);
    }
    let values = (0..model::elements(&shape))
        .map(|number| K::value(seed, number))
        .collect::<Vec<_>>();
    Tensor::from_data(TensorData::new(values, shape), &device)
}

/// Elements before an aligned part of a larger tensor: 512 bytes for elements of four bytes.
///
/// CubeCL keeps a slice as a view only if it begins and ends at a multiple of the device's
/// alignment, which is at most this on the supported devices, and copies any other slice.
const ALIGNED: usize = 128;

/// Creates tensors of one shape that lie differently in memory.
///
/// The first has a buffer of its own. The second and the third are parts of larger tensors;
/// the third begins and ends at an aligned place. The fourth is the transposed view of
/// another tensor. Backends that have views keep the last two as views.
fn layouts<B: Backend, const D: usize, K: BasicOps<B> + Kind>(
    shape: [usize; D],
    seed: usize,
) -> Vec<Tensor<B, D, K>> {
    let larger = contiguous::<B, D, K>(shape.map(|extent| extent + 1), seed);
    let mut padded = shape;
    padded[D - 1] += ALIGNED;
    let padded = contiguous::<B, D, K>(padded, seed);
    let mut transposed = shape;
    transposed.swap(0, D - 1);
    vec![
        contiguous(shape, seed),
        larger.slice(shape.map(|extent| 1..extent + 1)),
        padded.slice(std::array::from_fn::<_, D, _>(|dimension| {
            let start = if dimension + 1 == D { ALIGNED } else { 0 };
            start..start + shape[dimension]
        })),
        contiguous::<B, D, K>(transposed, seed).swap_dims(0, D - 1),
    ]
}

/// Applies an operation to every layout of a tensor, and hands what is known before and after
/// it to `contract`.
///
/// The operation runs once while there is another clone, which must keep its value, and once as
/// the only user of the tensor, when backends may work in place.
fn check_operation<B, const D: usize, const D2: usize, K>(
    shape: [usize; D],
    operation: impl Fn(Tensor<B, D, K>) -> Tensor<B, D2, K>,
    contract: impl Fn(&Known<K::Value>, &Known<K::Value>),
) where
    B: Backend,
    K: BasicOps<B> + Kind,
{
    let tensors = layouts::<B, D, K>(shape, 0);
    let before = known(&tensors);
    let results = tensors
        .iter()
        .map(|tensor| operation(tensor.clone()))
        .collect::<Vec<_>>();
    let shared = known(&results);
    assert_eq!(
        known(&tensors),
        before,
        "another clone of the tensor changed"
    );
    // A result may be a view of the tensor's memory, and so another user of it.
    drop(results);
    let results = tensors.into_iter().map(operation).collect::<Vec<_>>();
    let alone = known(&results);
    for (before, after) in before.iter().zip(&shared).chain(before.iter().zip(&alone)) {
        contract(before, after);
    }
}

/// Runs `check` for random arguments, the same ones every time: 48, or 16 on a device backend.
///
/// Device backends compile kernels and wait for every transfer. What they decide on the host is
/// checked for every small view by [`cubecl_reshapes_views_as_the_proofs_assume`].
fn for_arguments<B: Backend, S: Strategy>(arguments: S, check: impl Fn(S::Value)) {
    let on_the_host = TypeId::of::<B>() == TypeId::of::<Flex>();
    let config = Config {
        failure_persistence: None,
        ..Config::with_cases(if on_the_host { 48 } else { 16 })
    };
    let generator = TestRng::deterministic_rng(config.rng_algorithm);
    TestRunner::new_with_rng(config, generator)
        .run(&arguments, |arguments| {
            check(arguments);
            Ok(())
        })
        .unwrap_or_else(|failure| panic!("{failure}"));
}

/// Random extents, at most three each; one in twelve is zero.
fn shapes<const D: usize>() -> impl Strategy<Value = [usize; D]> {
    uniform(prop_oneof![1 => Just(0_usize), 11 => 1_usize..=3])
}

/// Random ranges within a shape, some of them empty.
fn ranges<const D: usize>(shape: [usize; D], ends: [(Index, Index); D]) -> [Range<usize>; D] {
    let ranges = std::array::from_fn(|dimension| {
        let (first, second) = ends[dimension];
        let positions = shape[dimension] + 1;
        let (first, second) = (first.index(positions), second.index(positions));
        first.min(second)..first.max(second)
    });
    assert!(model::fits(&shape, &ranges));
    ranges
}

/// A random shape with the same number of elements as a shape that has no empty dimension.
fn regrouped<const D2: usize>(from: &[usize], draws: [Index; 8]) -> [usize; D2] {
    let mut to = [1; D2];
    let factors = from.iter().copied().filter(|extent| *extent > 1);
    for (factor, draw) in factors.zip(draws) {
        to[draw.index(D2)] *= factor;
    }
    to
}

/// Contract of `dims`.
fn dims<B: Backend, const D: usize, K: BasicOps<B> + Kind>() {
    for_arguments::<B, _>(shapes::<D>(), |shape| {
        let tensors = layouts::<B, D, K>(shape, 0);
        for (tensor, known) in tensors.iter().zip(known(&tensors)) {
            assert_eq!(tensor.dims().to_vec(), known.shape);
            assert_eq!(tensor.dims(), shape);
        }
    });
}

/// Contract of `reshape`, from `D` to one to five dimensions.
fn reshape<B: Backend, const D: usize, K: BasicOps<B> + Kind>() {
    reshape_to::<B, D, 1, K>();
    reshape_to::<B, D, 2, K>();
    reshape_to::<B, D, 3, K>();
    reshape_to::<B, D, 4, K>();
    reshape_to::<B, D, 5, K>();
}

/// Random arguments of `reshape`: two shapes with the same elements that satisfy its contract.
///
/// If there are more dimensions, half of the cases put them in front, which is the only way
/// for shapes that are not extendable. If there are fewer, the new shape has to be extendable.
fn reshapes<const D: usize, const D2: usize>() -> impl Strategy<Value = ([usize; D], [usize; D2])> {
    let shapes = uniform::<_, D>(1_usize..=3);
    let arguments = (shapes, any::<[Index; 8]>(), any::<bool>());
    arguments.prop_map(|(from, draws, in_front)| {
        let mut to = if D2 > D && (in_front || !model::extendable(&from)) {
            let mut to = [1; D2];
            to[D2 - D..].copy_from_slice(&from);
            to
        } else {
            regrouped::<D2>(&from, draws)
        };
        if D2 < D && !model::extendable(&to) {
            let longer = to.iter().rposition(|extent| *extent > 1);
            to.swap(longer.expect("more than one element"), D2 - 1);
        }
        assert!(model::reshapes(&from, &to));
        (from, to)
    })
}

/// Contract of `reshape` from `D` to `D2` dimensions.
fn reshape_to<B: Backend, const D: usize, const D2: usize, K: BasicOps<B> + Kind>() {
    for_arguments::<B, _>(reshapes::<D, D2>(), |(from, to)| {
        check_operation::<B, D, D2, K>(
            from,
            |tensor| tensor.reshape(to),
            |before, after| {
                assert_eq!(after.shape, to);
                let mut at_place = vec![Vec::new(); model::elements(&from)];
                for index in model::indices(&from) {
                    at_place[model::place(&from, &index)].push(index);
                }
                for index in model::indices(&to) {
                    let same_place = &at_place[model::place(&to, &index)];
                    assert_eq!(same_place.len(), 1, "every place has one index");
                    assert_eq!(after.at(&index), before.at(&same_place[0]));
                }
            },
        );
    });
}

/// What the contract of `reshape` promises for its backward pass, from `D` to `D2` dimensions.
///
/// The gradient arrives at the result as a view if the next operation exchanged dimensions.
/// Otherwise it is a new tensor, whose rows CubeCL pads on CUDA and ROCm. Either way it must
/// reach the tensor in the same row-major order.
#[cfg(feature = "autodiff")]
fn reshape_gradient<B: Backend, const D: usize, const D2: usize>() {
    use burn::backend::Autodiff;

    for_arguments::<B, _>(reshapes::<D, D2>(), |(from, to)| {
        let tensor = contiguous::<Autodiff<B>, D, Float>(from, 0).require_grad();
        for exchanged in [false, true] {
            let last = if exchanged { D2 - 1 } else { 0 };
            let result = tensor.clone().reshape(to).swap_dims(0, last);
            let weights = contiguous::<Autodiff<B>, D2, Float>(result.dims(), 1);
            let gradients = (result * weights.clone()).sum().backward();
            let gradient = tensor.grad(&gradients).expect("a gradient");
            let arrived = weights.swap_dims(0, last).inner();
            assert_eq!(gradient.dims(), from);
            assert_eq!(
                known([&gradient])[0].values,
                known([&arrived])[0].values,
                "{from:?} to {to:?}, exchanged: {exchanged}"
            );
        }
    });
}

/// Checks the backward pass of `reshape` between one to five dimensions.
#[cfg(feature = "autodiff")]
fn reshape_gradients<B: Backend>() {
    /// Checks the reshapes from each of these numbers of dimensions.
    macro_rules! from_dimensions {
        ($($rank:literal)*) => {$(
            reshape_gradient::<B, $rank, 1>();
            reshape_gradient::<B, $rank, 2>();
            reshape_gradient::<B, $rank, 3>();
            reshape_gradient::<B, $rank, 4>();
            reshape_gradient::<B, $rank, 5>();
        )*};
    }
    from_dimensions!(1 2 3 4 5);
}

/// Contract of `swap_dims`.
fn swap_dims<B: Backend, const D: usize, K: BasicOps<B> + Kind>() {
    let arguments = (shapes::<D>(), any::<(Index, Index)>());
    for_arguments::<B, _>(arguments, |(shape, (left, right))| {
        let (left, right) = (left.index(D), right.index(D));
        check_operation::<B, D, D, K>(
            shape,
            |tensor| tensor.swap_dims(left, right),
            |before, after| {
                assert_eq!(after.shape, model::swapped(&shape, left, right));
                for index in model::indices(&after.shape) {
                    let source = model::swapped(&index, left, right);
                    assert_eq!(after.at(&index), before.at(&source));
                }
            },
        );
    });
}

/// Contract of `slice`.
fn slice<B: Backend, const D: usize, K: BasicOps<B> + Kind>() {
    let arguments = (shapes::<D>(), any::<[(Index, Index); D]>());
    for_arguments::<B, _>(arguments, |(shape, ends)| {
        let ranges = ranges(shape, ends);
        check_operation::<B, D, D, K>(
            shape,
            |tensor| tensor.slice(ranges.clone()),
            |before, after| {
                assert_eq!(after.shape, model::extents(&ranges));
                for index in model::indices(&shape) {
                    if model::holds(&ranges, &index) {
                        let relative = model::relative(&ranges, &index);
                        assert_eq!(after.at(&relative), before.at(&index));
                    }
                }
            },
        );
    });
}

/// Contract of `slice_assign`.
fn slice_assign<B: Backend, const D: usize, K: BasicOps<B> + Kind>() {
    let arguments = (shapes::<D>(), any::<[(Index, Index); D]>());
    for_arguments::<B, _>(arguments, |(shape, ends)| {
        let ranges = ranges(shape, ends);
        let sources = layouts::<B, D, K>(ranges.clone().map(|range| range.len()), 1);
        let known_sources = known(&sources);
        for (values, assigned) in sources.iter().zip(&known_sources) {
            check_operation::<B, D, D, K>(
                shape,
                |tensor| tensor.slice_assign(ranges.clone(), values.clone()),
                |before, after| {
                    assert_eq!(after.shape, shape);
                    for index in model::indices(&shape) {
                        let expected = if model::holds(&ranges, &index) {
                            assigned.at(&model::relative(&ranges, &index))
                        } else {
                            before.at(&index)
                        };
                        assert_eq!(after.at(&index), expected);
                    }
                },
            );
        }
        assert_eq!(
            known(&sources),
            known_sources,
            "the assigned values changed"
        );
    });
}

/// Contract of `expand`.
fn expand<B: Backend, const D: usize, K: BasicOps<B> + Kind>() {
    let arguments = (uniform::<_, D>(1_usize..=3), any::<[bool; D]>());
    for_arguments::<B, _>(arguments, |(to, single)| {
        let from: [usize; D] =
            std::array::from_fn(|dimension| if single[dimension] { 1 } else { to[dimension] });
        assert!(model::broadcasts(&from, &to));
        check_operation::<B, D, D, K>(
            from,
            |tensor| tensor.expand(to),
            |before, after| {
                assert_eq!(after.shape, to);
                for index in model::indices(&to) {
                    assert_eq!(after.at(&index), before.at(&model::repeated(&from, &index)));
                }
            },
        );
    });
}

/// Runs a check for one to five dimensions and every kind of element.
macro_rules! check_every_tensor_type {
    ($check:ident, $backend:ty) => {{
        check_every_tensor_type!(@ranks $check, $backend, Float);
        check_every_tensor_type!(@ranks $check, $backend, Int);
        check_every_tensor_type!(@ranks $check, $backend, Bool);
    }};
    (@ranks $check:ident, $backend:ty, $kind:ty) => {{
        $check::<$backend, 1, $kind>();
        $check::<$backend, 2, $kind>();
        $check::<$backend, 3, $kind>();
        $check::<$backend, 4, $kind>();
        $check::<$backend, 5, $kind>();
    }};
}

/// The check of every assumed operation on one backend, with the operation's name.
fn contracts<B: Backend>() -> [(&'static str, fn()); 6] {
    [
        ("dims", || check_every_tensor_type!(dims, B)),
        ("reshape", || check_every_tensor_type!(reshape, B)),
        ("swap_dims", || check_every_tensor_type!(swap_dims, B)),
        ("slice", || check_every_tensor_type!(slice, B)),
        ("slice_assign", || check_every_tensor_type!(slice_assign, B)),
        ("expand", || check_every_tensor_type!(expand, B)),
    ]
}

/// Checks the contract of one assumed operation.
fn check<B: Backend>(operation: &str) {
    let contracts = contracts::<B>();
    let (_, check) = contracts
        .iter()
        .find(|(name, _)| *name == operation)
        .expect("an assumed operation");
    check();
}

/// Checks the contracts of all assumed operations.
#[cfg(any(feature = "metal", feature = "cuda", feature = "rocm"))]
fn check_every_contract<B: Backend>() {
    for (_, check) in contracts::<B>() {
        check();
    }
    #[cfg(feature = "autodiff")]
    reshape_gradients::<B>();
}

/// `dims` returns the shape that a proof speaks of.
#[test]
fn dims_does_what_the_proofs_assume() {
    check::<Flex>("dims");
}

/// `reshape` keeps the order of the elements.
#[test]
fn reshape_does_what_the_proofs_assume() {
    check::<Flex>("reshape");
}

/// The backward pass of `reshape` keeps the order of the gradient's elements.
#[cfg(feature = "autodiff")]
#[test]
fn gradients_of_reshape_do_what_the_proofs_assume() {
    reshape_gradients::<Flex>();
}

/// `swap_dims` exchanges two indices.
#[test]
fn swap_dims_does_what_the_proofs_assume() {
    check::<Flex>("swap_dims");
}

/// `slice` returns the elements of a block.
#[test]
fn slice_does_what_the_proofs_assume() {
    check::<Flex>("slice");
}

/// `slice_assign` replaces a block and nothing else.
#[test]
fn slice_assign_does_what_the_proofs_assume() {
    check::<Flex>("slice_assign");
}

/// `expand` repeats dimensions with one element.
#[test]
fn expand_does_what_the_proofs_assume() {
    check::<Flex>("expand");
}

/// Every contract holds on Metal.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires a Metal device"]
fn metal_does_what_the_proofs_assume() {
    check_every_contract::<burn::backend::Metal>();
}

/// Every contract holds on CUDA.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_does_what_the_proofs_assume() {
    check_every_contract::<burn::backend::Cuda>();
}

/// Every contract holds on ROCm.
#[cfg(feature = "rocm")]
#[test]
#[ignore = "requires a ROCm device"]
fn rocm_does_what_the_proofs_assume() {
    check_every_contract::<burn::backend::Rocm>();
}

/// The shapes with `rank` dimensions and `elements` elements, of which there is at least one.
fn shapes_with(rank: usize, elements: usize) -> Vec<Vec<usize>> {
    let mut shapes = vec![Vec::new()];
    for _ in 0..rank {
        shapes = shapes
            .iter()
            .flat_map(|shape: &Vec<usize>| {
                (1..=elements).map(|extent| [shape.as_slice(), &[extent]].concat())
            })
            .filter(|shape| elements.is_multiple_of(model::elements(shape)))
            .collect();
    }
    shapes.retain(|shape| model::elements(shape) == elements);
    shapes
}

/// Memory offset of every element, in row-major order.
fn offsets(shape: &[usize], strides: &[usize]) -> Vec<usize> {
    model::indices(shape)
        .iter()
        .map(|index| {
            index
                .iter()
                .zip(strides)
                .map(|(entry, stride)| entry * stride)
                .sum()
        })
        .collect()
}

/// Strides of views with this shape: transposed, partial, and expanded tensors.
///
/// Every order of the dimensions in memory is combined with every choice of dimensions that
/// are a part of a longer one, and with every choice of dimensions that repeat one element.
fn view_strides(shape: &[usize]) -> Vec<Vec<usize>> {
    let rank = shape.len();
    let mut orders = vec![Vec::new()];
    for _ in 0..rank {
        orders = orders
            .iter()
            .flat_map(|order: &Vec<usize>| {
                (0..rank)
                    .filter(|dimension| !order.contains(dimension))
                    .map(|dimension| [order.as_slice(), &[dimension]].concat())
            })
            .collect();
    }
    let mut views = Vec::new();
    for order in &orders {
        for partial in 0..1_usize << rank {
            for repeated in 0..1_usize << rank {
                let mut strides = vec![0; rank];
                let mut stride = 1;
                for dimension in order {
                    if repeated >> dimension & 1 == 0 {
                        strides[*dimension] = stride;
                        stride *= shape[*dimension] + (partial >> dimension & 1);
                    }
                }
                views.push(strides);
            }
        }
    }
    views.sort();
    views.dedup();
    views
}

/// CubeCL's backends keep the elements of every small view wherever the contract applies.
///
/// They decide on the host, with `reshape_action`, whether new strides for the same memory
/// can express a reshape. This compares that decision with the contract for every view with
/// up to three dimensions of extents one to three, and every shape with up to four.
///
/// Dimensions of extent one in front of any view are part of the contract. The library also
/// relies on that where it calls Burn's `unsqueeze` or `unsqueeze_dim(0)`.
#[test]
fn cubecl_reshapes_views_as_the_proofs_assume() {
    for rank in 1..=3 {
        let shapes = (0..rank).fold(vec![Vec::new()], |shapes, _| {
            shapes
                .iter()
                .flat_map(|shape: &Vec<usize>| {
                    (1..=3).map(|extent| [shape.as_slice(), &[extent]].concat())
                })
                .collect::<Vec<_>>()
        });
        for from in shapes {
            let targets = (1..=4)
                .flat_map(|new_rank| shapes_with(new_rank, model::elements(&from)))
                .filter(|to| model::views_keep(&from, to))
                .collect::<Vec<_>>();
            for strides in view_strides(&from) {
                let before = offsets(&from, &strides);
                for to in &targets {
                    if let Some(new) = kept_view(&from, &strides, to) {
                        assert_eq!(
                            offsets(to, &new),
                            before,
                            "{from:?} with strides {strides:?} to {to:?}"
                        );
                    }
                }
            }
        }
    }
}

/// Strides with which CubeCL's backends reshape a view in place, or `None` if they copy it.
fn kept_view(from: &[usize], strides: &[usize], to: &[usize]) -> Option<Vec<usize>> {
    match reshape_action(&from.into(), &strides.into(), &to.into()) {
        ReshapeAction::UpdateStrides { strides } => Some(strides.to_vec()),
        ReshapeAction::NoChange => Some(strides.to_vec()),
        ReshapeAction::Recompute => None,
    }
}

/// CubeCL's backends misread a view that ends in an extent of one, so the contract excludes it.
///
/// It also excludes the opposite reshape, which would do this to a gradient in its backward pass.
///
/// The column `[2, 1]` of a wider matrix has strides `[width, 1]`. With another dimension
/// behind the rows it gets strides that ignore the width, and row one reads the neighbour of
/// row zero. Once an upgrade of Burn corrects this, `extendable` can become simpler, and
/// `layout::reshape` can call Burn's `reshape` for every tensor with elements.
#[test]
fn cubecl_misreads_a_view_that_ends_in_one() {
    let (from, strides, to) = ([2, 1], [5, 1], [2, 1, 1]);
    assert!(!model::reshapes(&from, &to));
    assert!(!model::reshapes(&to, &from));
    let new = kept_view(&from, &strides, &to).expect("a reshape in place");
    assert_eq!(offsets(&from, &strides), [0, 5]);
    assert_eq!(offsets(&to, &new), [0, 1]);
}

/// Two steps that each add a dimension are enough where CubeCL pads the rows of new tensors.
///
/// CUDA and ROCm give a row of three F32 values the space of four, so that a matrix `[2, 3]`
/// has the strides `[4, 1]`. The first added dimension is right, but the result ends in an
/// extent of one, and the second one reads other elements. Both at once are right.
#[test]
fn cubecl_misreads_a_padded_matrix_after_two_steps() {
    let reshape = |from: &[usize], strides: &[usize], to: &[usize]| {
        kept_view(from, strides, to).expect("a reshape in place")
    };
    let expected = [0, 1, 2, 4, 5, 6];
    assert_eq!(offsets(&[2, 3], &[4, 1]), expected);
    let first = reshape(&[2, 3], &[4, 1], &[2, 3, 1]);
    assert_eq!(offsets(&[2, 3, 1], &first), expected);
    assert!(!model::reshapes(&[2, 3, 1], &[2, 3, 1, 1]));
    let second = reshape(&[2, 3, 1], &first, &[2, 3, 1, 1]);
    assert_eq!(offsets(&[2, 3, 1, 1], &second), [0, 1, 2, 3, 4, 5]);
    let both = reshape(&[2, 3], &[4, 1], &[2, 3, 1, 1]);
    assert_eq!(offsets(&[2, 3, 1, 1], &both), expected);
}

/// `reshape` reads a zero as the old extent, which is why its contract excludes most zeros.
#[test]
fn reshape_does_not_take_every_zero_literally() {
    assert!(!model::taken_literally(&[0, 3]));
    let tensor = contiguous::<Flex, 2, Float>([2, 3], 0);
    assert_eq!(tensor.reshape([0, 3]).dims(), [2, 3]);
}

/// `expand` refuses an empty dimension, which is why its contract excludes it.
#[test]
#[should_panic(expected = "must be positive")]
fn expand_refuses_an_empty_dimension() {
    assert!(!model::broadcasts(&[1, 3], &[0, 3]));
    let _ = contiguous::<Flex, 2, Float>([1, 3], 0).expand([0, 3]);
}

/// Names the functions that a file of assumptions declares without a proof.
fn assumed_functions(text: &str) -> Vec<String> {
    let mut assumed = Vec::new();
    let mut lines = text.lines().map(str::trim);
    while let Some(line) = lines.next() {
        if line != "#[verifier::external_body]" {
            continue;
        }
        let item = lines
            .by_ref()
            .find(|line| !line.starts_with("#[") && !line.starts_with("///"))
            .expect("an item after its attribute");
        let item = item.strip_prefix("pub ").unwrap_or(item);
        if let Some(function) = item.strip_prefix("fn ") {
            let end = function
                .find(|character: char| character != '_' && !character.is_ascii_alphanumeric())
                .expect("the end of a function name");
            assumed.push(function[..end].to_owned());
        }
    }
    assumed.sort();
    assumed
}

/// Every operation that the proofs assume has a test, and every test an assumption.
#[test]
fn every_assumed_operation_is_checked() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("verus/assumed/burn.rs");
    let assumed = assumed_functions(&fs::read_to_string(path).expect("read the assumptions"));
    let mut checked = contracts::<Flex>().map(|(operation, _)| operation);
    checked.sort_unstable();
    assert_eq!(assumed, checked);
    for operation in checked {
        let test = format!("#[test]\nfn {operation}_does_what_the_proofs_assume() {{");
        assert!(include_str!("burn_contracts.rs").contains(&test), "{test}");
    }
}
