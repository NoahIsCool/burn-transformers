//! What the proofs assume about Burn's tensor operations.
//!
//! Verus cannot check Burn itself: its kernels run on many devices, in unsafe or generated
//! code. This file states, as contracts without a proof, what a few of Burn's operations do
//! with shapes and with the places of elements. `verus/tensors.rs` proves the crate's own
//! tensor functions against these contracts, and nothing else in `verus/` or `src/` may
//! assume anything (`tests/verus_harness.rs`, `scripts/check_release.py --gate verus`).
//! `tests/burn_contracts.rs` checks every contract below against the real Burn on random
//! shapes and arguments, element by element. One backend is known to break the contract of
//! `reshape`: CubeCL's CPU backend, which the crate uses for tests only
//! (`docs/upstream/15-cubecl-cpu-reshape-copy.md`).
//!
//! Verus compiles this file as a crate named `burn`, so that the shipped sources, which say
//! `use burn::tensor::…`, verify unchanged. A signature here accepts only a part of what
//! Burn's accepts: for example, `slice` takes one plain range per dimension.
//!
//! # Model of a tensor
//!
//! A tensor has a shape and one value per index: `x.at([i₀, i₁, …])`. Integers and
//! Booleans are themselves; a floating-point number is a [`tensor::Number`] that no proof can
//! look into, so the proofs say where a value goes, and nothing about rounding. The model has
//! no data type, device or gradient.

use vstd::prelude::*;

verus! {

/// Counterpart of `burn::tensor`.
pub mod tensor {
    use core::ops::Range;
    use vstd::prelude::*;

    /// Counterpart of `burn::tensor::backend`.
    pub mod backend {
        /// A device family with its kernels; proofs hold for all of them.
        pub trait Backend: Sized {}
    }

    use backend::Backend;

    /// A floating-point number. Proofs can only tell whether two of them are the same one.
    pub ghost struct Number {
        /// Tells numbers apart.
        pub identity: int,
    }

    /// Element type of a tensor.
    pub trait TensorKind {
        /// What an element is in a proof.
        type Value;
    }

    /// Kind of floating-point tensors.
    pub struct Float;

    /// Kind of integer tensors.
    pub struct Int;

    /// Kind of Boolean tensors.
    pub struct Bool;

    impl TensorKind for Float {
        type Value = Number;
    }

    impl TensorKind for Int {
        type Value = int;
    }

    impl TensorKind for Bool {
        type Value = bool;
    }

    /// Operations that every kind of tensor has.
    pub trait BasicOps<B: Backend>: TensorKind {}

    impl<B: Backend> BasicOps<B> for Float {}

    impl<B: Backend> BasicOps<B> for Int {}

    impl<B: Backend> BasicOps<B> for Bool {}

    /// A tensor with `D` dimensions.
    #[verifier::external_body]
    #[verifier::accept_recursive_types(B)]
    #[verifier::accept_recursive_types(K)]
    pub struct Tensor<B: Backend, const D: usize, K = Float> {
        /// Mentions the parameters; the model needs no data.
        marker: core::marker::PhantomData<(B, K)>,
    }

    // Vocabulary

    /// Whether `index` names an element of a tensor with this shape.
    pub open spec fn within(shape: Seq<usize>, index: Seq<int>) -> bool {
        &&& index.len() == shape.len()
        &&& forall|d: int| 0 <= d < shape.len() ==> 0 <= #[trigger] index[d] < shape[d]
    }

    /// Number of elements of a tensor with this shape.
    #[verifier::opaque]
    pub open spec fn elements(shape: Seq<usize>) -> int
        decreases shape.len(),
    {
        if shape.len() == 0 { 1 } else { elements(shape.drop_last()) * shape.last() }
    }

    /// Place of an element in row-major order, where the last index varies fastest.
    #[verifier::opaque]
    pub open spec fn place(shape: Seq<usize>, index: Seq<int>) -> int
        decreases shape.len(),
    {
        if shape.len() == 0 {
            0
        } else {
            place(shape.drop_last(), index.drop_last()) * shape.last() + index.last()
        }
    }

    /// Exchanges two entries.
    pub open spec fn swapped<T>(entries: Seq<T>, left: int, right: int) -> Seq<T> {
        entries.update(left, entries[right]).update(right, entries[left])
    }

    /// Whether there is one range per dimension, and each lies inside its dimension.
    pub open spec fn fits(shape: Seq<usize>, ranges: Seq<Range<usize>>) -> bool {
        &&& ranges.len() == shape.len()
        &&& forall|d: int| 0 <= d < shape.len()
            ==> (#[trigger] ranges[d]).start <= ranges[d].end <= shape[d]
    }

    /// Shape of the block that the ranges select.
    pub open spec fn extents(ranges: Seq<Range<usize>>) -> Seq<usize> {
        Seq::new(ranges.len(), |d: int| (ranges[d].end - ranges[d].start) as usize)
    }

    /// Whether the block that the ranges select contains this element.
    pub open spec fn holds(ranges: Seq<Range<usize>>, index: Seq<int>) -> bool {
        forall|d: int| 0 <= d < ranges.len()
            ==> (#[trigger] ranges[d]).start <= index[d] < ranges[d].end
    }

    /// Index of an element within the block that the ranges select.
    pub open spec fn relative(ranges: Seq<Range<usize>>, index: Seq<int>) -> Seq<int> {
        Seq::new(ranges.len(), |d: int| index[d] - ranges[d].start)
    }

    /// Whether `reshape` takes every extent as it is written.
    ///
    /// Burn reads its arguments as `isize`, and a zero as "the extent that the tensor has in
    /// this dimension".
    pub open spec fn taken_literally(to: Seq<usize>) -> bool {
        forall|d: int| 0 <= d < to.len() ==> 0 < #[trigger] to[d] <= isize::MAX
    }

    /// Whether a tensor of this shape has no empty dimension.
    pub open spec fn nonempty(shape: Seq<usize>) -> bool {
        forall|d: int| 0 <= d < shape.len() ==> 0 < #[trigger] shape[d]
    }

    /// Whether `reshape` can add dimensions anywhere to every tensor of this shape, also to a
    /// view.
    ///
    /// Burn 0.21's CubeCL backends (CUDA, Metal, ROCm, and others) keep the memory of a view
    /// and compute new strides for it. If the last extent is one, those strides are wrong.
    /// `crate::layout::reshape` avoids that. On CUDA and ROCm the same holds for most new
    /// tensors, because CubeCL pads their rows.
    pub open spec fn extendable(shape: Seq<usize>) -> bool {
        shape.last() != 1 || elements(shape) == 1
    }

    /// Whether `to` is `from` behind added dimensions of extent one, which keeps the strides
    /// of every view.
    pub open spec fn prepends(from: Seq<usize>, to: Seq<usize>) -> bool {
        &&& from.len() <= to.len()
        &&& forall|d: int| 0 <= d < to.len() ==> #[trigger] to[d]
            == if d < to.len() - from.len() { 1 } else { from[d - (to.len() - from.len())] }
    }

    /// Whether a tensor of shape `from` can be repeated along its dimensions of extent one
    /// to the shape `to`. Burn refuses to expand to an extent of zero.
    pub open spec fn broadcasts(from: Seq<usize>, to: Seq<usize>) -> bool {
        &&& from.len() == to.len()
        &&& forall|d: int| 0 <= d < from.len()
            ==> 0 < #[trigger] to[d] <= isize::MAX && (from[d] == to[d] || from[d] == 1)
    }

    /// The element that broadcasting repeats at `index`.
    pub open spec fn repeated(from: Seq<usize>, index: Seq<int>) -> Seq<int> {
        Seq::new(from.len(), |d: int| if from[d] == 1 { 0 } else { index[d] })
    }

    /// Whether two tensors have the same elements in the same row-major order.
    pub open spec fn same_order<B: Backend, const D: usize, const D2: usize, K: TensorKind>(
        tensor: Tensor<B, D, K>,
        reshaped: Tensor<B, D2, K>,
    ) -> bool {
        forall|from: Seq<int>, to: Seq<int>|
            #![trigger tensor.at(from), reshaped.at(to)]
            within(tensor.shape(), from) && within(reshaped.shape(), to)
                && place(tensor.shape(), from) == place(reshaped.shape(), to)
                ==> reshaped.at(to) == tensor.at(from)
    }

    // Assumed operations

    impl<B: Backend, const D: usize, K: TensorKind> Tensor<B, D, K> {
        /// Extent of every dimension, one entry per dimension of the type.
        pub uninterp spec fn sizes(&self) -> [usize; D];

        /// Extent of every dimension as a sequence.
        pub open spec fn shape(&self) -> Seq<usize> {
            self.sizes()@
        }

        /// Value of the element at `index`.
        pub uninterp spec fn at(&self, index: Seq<int>) -> K::Value;

        /// Returns the extents.
        #[verifier::external_body]
        pub fn dims(&self) -> (dims: [usize; D])
            ensures
                dims == self.sizes(),
        {
            unimplemented!()
        }

        /// Gives the same elements, in row-major order, another shape.
        ///
        /// A tensor without elements is left out. If it is a view, Burn 0.21's CubeCL backends
        /// can panic (`docs/upstream/19-cubecl-reshape-unit-axis.md`), and where they copy it,
        /// CUDA reports an error at the next read of any tensor
        /// (`docs/upstream/20-cubecl-cuda-empty-tensors.md`).
        ///
        /// The last condition is for the backward pass, which gives the gradient the shape of
        /// this tensor again. The gradient has the shape of the result, and it can be a view, so
        /// it must be [`extendable`] or gain its dimensions in front if this call removes
        /// dimensions.
        #[verifier::external_body]
        pub fn reshape<const D2: usize>(self, shape: [usize; D2]) -> (result: Tensor<B, D2, K>)
            requires
                nonempty(self.shape()),
                elements(shape@) == elements(self.shape()),
                taken_literally(shape@),
                D2 <= D || extendable(self.shape()) || prepends(self.shape(), shape@),
                D <= D2 || extendable(shape@) || prepends(shape@, self.shape()),
            ensures
                result.shape() == shape@,
                same_order(self, result),
        {
            unimplemented!()
        }

        /// Exchanges two dimensions.
        #[verifier::external_body]
        pub fn swap_dims(self, left: usize, right: usize) -> (result: Tensor<B, D, K>)
            requires
                left < D,
                right < D,
            ensures
                result.shape() == swapped(self.shape(), left as int, right as int),
                forall|index: Seq<int>| within(result.shape(), index)
                    ==> #[trigger] result.at(index)
                        == self.at(swapped(index, left as int, right as int)),
        {
            unimplemented!()
        }

        /// Reads a block.
        #[verifier::external_body]
        pub fn slice(self, ranges: [Range<usize>; D]) -> (result: Tensor<B, D, K>)
            requires
                fits(self.shape(), ranges@),
            ensures
                result.shape() == extents(ranges@),
                forall|index: Seq<int>| within(self.shape(), index) && holds(ranges@, index)
                    ==> result.at(#[trigger] relative(ranges@, index)) == self.at(index),
        {
            unimplemented!()
        }

        /// Replaces a block.
        #[verifier::external_body]
        pub fn slice_assign(
            self,
            ranges: [Range<usize>; D],
            values: Tensor<B, D, K>,
        ) -> (result: Tensor<B, D, K>)
            requires
                fits(self.shape(), ranges@),
                values.shape() == extents(ranges@),
            ensures
                result.shape() == self.shape(),
                forall|index: Seq<int>| within(self.shape(), index)
                    ==> #[trigger] result.at(index) == if holds(ranges@, index) {
                        values.at(relative(ranges@, index))
                    } else {
                        self.at(index)
                    },
        {
            unimplemented!()
        }

        /// Repeats the elements along dimensions of extent one.
        #[verifier::external_body]
        pub fn expand(self, shape: [usize; D]) -> (result: Tensor<B, D, K>)
            requires
                broadcasts(self.shape(), shape@),
            ensures
                result.shape() == shape@,
                forall|index: Seq<int>| within(shape@, index)
                    ==> #[trigger] result.at(index) == self.at(repeated(self.shape(), index)),
        {
            unimplemented!()
        }
    }
}

} // verus!
