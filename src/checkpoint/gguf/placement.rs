//! Where the elements of a stored tensor belong in the original tensor.
//!
//! Converters to GGUF reorder rows, transpose expert matrices, interleave or
//! separate halves, and join several tensors. All of these are index maps of
//! one form. Write the position `i` of an element in a stored run in mixed
//! radix, with digits `c_0, …, c_(n-1)` of extents `e_0, …, e_(n-1)`, the last
//! one fastest. The element then belongs at
//!
//! ```text
//! target(i) = offset + c_0 s_0 + c_1 s_1 + … + c_(n-1) s_(n-1)
//! ```
//!
//! in the row-major original, for strides `s_k`. A plain copy is one digit of
//! stride one, a transposed `[r, c]` matrix is `[(r, 1), (c, r)]`.
//!
//! [`Placement`] normalizes such a map, bounds it, and proves it injective;
//! [`scatter`] applies it. Everything here works on integers and byte arrays:
//! no file, dtype, or architecture is involved.

/// Fewest elements worth a second worker thread when scattering.
const PARALLEL_MIN_ELEMENTS: usize = 1 << 16;

/// Rows that the transposing kernel handles together.
///
/// Sixteen values fill a cache line or two of the target, so each line is
/// written once instead of once per row.
const TILE: usize = 16;

/// One digit of an element's position and the distance that it spans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Axis {
    /// Number of values that the digit takes.
    pub(super) extent: u64,
    /// Distance in the target between consecutive values of the digit.
    pub(super) stride: u64,
}

impl Axis {
    /// Describes a digit.
    pub(super) const fn new(extent: u64, stride: u64) -> Self {
        Self { extent, stride }
    }
}

/// Map from positions in a stored run to positions in a row-major target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Placement {
    /// Position of the run's first element.
    offset: u64,
    /// Digits, slowest first; adjacent contiguous digits are merged.
    axes: Vec<Axis>,
    /// Number of elements in the run.
    elements: u64,
}

impl Placement {
    /// Creates the map with the given digits, slowest first.
    ///
    /// Returns `None` when the element count or the end of the run exceeds
    /// `u64`, or when two elements would share a position.
    pub(super) fn new(offset: u64, axes: &[Axis]) -> Option<Self> {
        let elements = axes
            .iter()
            .try_fold(1_u64, |product, axis| product.checked_mul(axis.extent))?;
        if elements == 0 {
            return Some(Self {
                offset,
                axes: Vec::new(),
                elements,
            });
        }
        let mut merged: Vec<Axis> = Vec::with_capacity(axes.len());
        for &axis in axes.iter().filter(|axis| axis.extent > 1) {
            match merged.last_mut() {
                // `(a, b s)` followed by `(b, s)` counts through `a b` values.
                Some(outer) if axis.extent.checked_mul(axis.stride) == Some(outer.stride) => {
                    outer.extent = outer.extent.checked_mul(axis.extent)?;
                    outer.stride = axis.stride;
                }
                _ => merged.push(axis),
            }
        }
        let placement = Self {
            offset,
            axes: merged,
            elements,
        };
        let last = placement.offset.checked_add(span(&placement.axes)?)?;
        last.checked_add(1)?;
        placement.is_injective().then_some(placement)
    }

    /// Creates the map that copies `elements` consecutive values to `offset`.
    pub(super) fn contiguous(offset: u64, elements: u64) -> Option<Self> {
        Self::new(offset, &[Axis::new(elements, 1)])
    }

    /// Returns the number of elements in the run.
    pub(super) const fn elements(&self) -> u64 {
        self.elements
    }

    /// Returns the target position of the run's first element.
    pub(super) const fn offset(&self) -> u64 {
        self.offset
    }

    /// Returns one more than the largest target position, or zero for no elements.
    pub(super) fn end(&self) -> u64 {
        if self.elements == 0 {
            return 0;
        }
        // `new` checked this sum.
        self.offset + span(&self.axes).unwrap_or(0) + 1
    }

    /// Returns the target position of the first element if the run stays in order.
    pub(super) fn contiguous_offset(&self) -> Option<u64> {
        match self.axes[..] {
            [] | [Axis { stride: 1, .. }] => Some(self.offset),
            _ => None,
        }
    }

    /// Returns the number of elements of one value of the slowest digit.
    pub(super) fn elements_per_outer(&self) -> u64 {
        self.axes
            .first()
            .map_or(self.elements, |outer| self.elements / outer.extent)
    }

    /// Returns the target position of element `index`.
    ///
    /// Reducing `index` modulo each extent keeps the result inside the target
    /// even for an index beyond the run.
    #[cfg(test)]
    pub(super) fn target(&self, mut index: u64) -> u64 {
        let mut target = self.offset;
        for axis in self.axes.iter().rev() {
            target += index % axis.extent * axis.stride;
            index /= axis.extent;
        }
        target
    }

    /// Reports whether no two elements share a position.
    ///
    /// Sorted by stride, every digit must step over everything that the
    /// smaller digits together reach. That is sufficient, and every map that
    /// an import rule builds satisfies it.
    fn is_injective(&self) -> bool {
        let mut sorted = self.axes.clone();
        sorted.sort_by_key(|axis| axis.stride);
        let mut reached = 0;
        for axis in sorted {
            if axis.stride <= reached {
                return false;
            }
            // `new` checked that the sum of all these terms fits.
            reached += (axis.extent - 1) * axis.stride;
        }
        true
    }
}

/// Returns the distance between the first and the farthest element.
fn span(axes: &[Axis]) -> Option<u64> {
    axes.iter().try_fold(0_u64, |span, axis| {
        (axis.extent - 1)
            .checked_mul(axis.stride)
            .and_then(|reach| span.checked_add(reach))
    })
}

/// Writes elements `first..` of a run to their places in `target`.
///
/// `source` holds consecutive elements of the run, starting with element
/// `first`. The caller must have checked that the placement ends inside
/// `target`. Runs of consecutive elements are copied whole; a transposed pair
/// of digits is written tile by tile; and when the values of the slowest digit
/// occupy separate parts of the target, worker threads share them.
pub(super) fn scatter<T: Copy + Send + Sync>(
    placement: &Placement,
    first: u64,
    source: &[T],
    target: &mut [T],
) {
    let offset = placement.offset as usize;
    let Some((&outer, inner)) = placement.axes.split_first() else {
        if let (Some(value), Some(slot)) = (source.first(), target.get_mut(offset)) {
            *slot = *value;
        }
        return;
    };
    let block = placement.elements_per_outer() as usize;
    let stride = outer.stride as usize;
    // Reached by one value of the slowest digit, counted from its first element.
    let reach = span(inner).unwrap_or(u64::MAX);
    let separate = !inner.is_empty() && outer.stride > reach;
    let aligned = first.is_multiple_of(block as u64) && source.len().is_multiple_of(block);
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    if !separate || !aligned || threads == 1 || source.len() < PARALLEL_MIN_ELEMENTS {
        write(&placement.axes, first as usize, source, target, offset);
        return;
    }
    let begin = offset + first as usize / block * stride;
    let blocks = source.len() / block;
    let per_thread = blocks.div_ceil(threads);
    std::thread::scope(|scope| {
        let sources = source.chunks(per_thread * block);
        let targets = target[begin..].chunks_mut(per_thread * stride);
        for (source, target) in sources.zip(targets) {
            scope.spawn(move || {
                for (index, values) in source.chunks_exact(block).enumerate() {
                    write(inner, 0, values, target, index * stride);
                }
            });
        }
    });
}

/// Writes elements `first..` of the run that `axes` describe, from `offset` on.
fn write<T: Copy>(axes: &[Axis], first: usize, source: &[T], target: &mut [T], offset: usize) {
    match axes {
        [] => {
            if let (Some(value), Some(slot)) = (source.first(), target.get_mut(offset)) {
                *slot = *value;
            }
        }
        [Axis { stride: 1, .. }] => {
            target[offset + first..][..source.len()].copy_from_slice(source);
        }
        [axis] => {
            let stride = axis.stride as usize;
            for (index, &value) in (first..).zip(source) {
                target[offset + index * stride] = value;
            }
        }
        [rows, columns]
            if columns.stride != 1
                && first == 0
                && source.len() as u64 == rows.extent * columns.extent =>
        {
            transpose(*rows, *columns, source, target, offset);
        }
        [outer, inner @ ..] => {
            let block: usize = inner.iter().map(|axis| axis.extent as usize).product();
            let (mut digit, mut skip) = (first / block, first % block);
            let mut rest = source;
            while !rest.is_empty() {
                let (values, after) = rest.split_at(rest.len().min(block - skip));
                write(
                    inner,
                    skip,
                    values,
                    target,
                    offset + digit * outer.stride as usize,
                );
                (digit, skip, rest) = (digit + 1, 0, after);
            }
        }
    }
}

/// Writes a complete matrix whose columns are not adjacent in the target.
fn transpose<T: Copy>(rows: Axis, columns: Axis, source: &[T], target: &mut [T], offset: usize) {
    let width = columns.extent as usize;
    let (row_stride, column_stride) = (rows.stride as usize, columns.stride as usize);
    for (tile, values) in source.chunks(TILE * width).enumerate() {
        let start = offset + tile * TILE * row_stride;
        for column in 0..width {
            let start = start + column * column_stride;
            for (row, &value) in values[column..].iter().step_by(width).enumerate() {
                target[start + row * row_stride] = value;
            }
        }
    }
}

#[cfg(test)]
#[path = "placement_tests.rs"]
mod tests;
