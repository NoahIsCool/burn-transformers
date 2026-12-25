//! The native-stack budget of template syntax.
//!
//! MiniJinja parses, compiles, and drops a template by recursion over its
//! syntax tree, and the guard's own parser recurses over the same tree. A
//! stack that overflows aborts the process, so the guard refuses a template
//! before that can happen. It measures every path from the root of the
//! template to a leaf expression in one unit, bytes of native stack: each
//! construct on the path adds the weight below, and a path may weigh at most
//! [`STACK_LIMIT`]. Statements count until their end tag (see
//! [`blocks`](super::blocks)), so an expression inside ten nested loops starts
//! with the weight of the ten loops.
//!
//! # Weights
//!
//! A weight is an upper bound of what one level of the construct costs any
//! single phase (the guard's parser, MiniJinja's parser, its code generator
//! with constant folding and closure analysis, or its destructor). The phases
//! run one after the other, so a path's weight bounds the stack each of them
//! needs. The table gives the costliest phase of an unoptimized build, in
//! bytes per level; optimized builds need an eighth to two fifths of it.
//! Linux x86-64 was measured by filling the stack with a pattern (Rust 1.95,
//! MiniJinja 2.19.0); macOS arm64 is the sum of the stack frames of the same
//! call cycle, read from the machine code of a build (the same sum reproduces
//! every measured Linux number exactly).
//!
//! | Construct                                               | Linux  | macOS  | Weight |
//! |---------------------------------------------------------|--------|--------|--------|
//! | brackets: group, list, map, call, subscript, arguments  | 19,440 | 21,408 | 24,576 |
//! | block statement (`if`, `for`, `with`, `set`, `macro`, …) | 10,080 | 10,992 | 12,288 |
//! | `{% block %}` (also evaluated by recursion)             | 11,160 | 12,300 | 49,152 |
//! | `elif`                                                  |  2,432 |  2,688 |  3,072 |
//! | parenthesized assignment target                         |  2,544 |  2,752 |  3,072 |
//! | operator, `else`, attribute, call, filter, or test link |  1,808 |  2,016 |  2,304 |
//!
//! `not in` and `is not` build two nodes and count as two links. The limit is
//! under half of the 2 MiB that Rust gives a spawned thread, so an accepted
//! template leaves the other half to the caller.
//!
//! # Whole renders
//!
//! The most stack that any measured render needs, from the guard to the end
//! of the template's last value, in bytes. The forms are the deepest accepted
//! template of each of 46 constructs and mixtures; 25 operations on values of
//! each of 12 kinds that nest as deep as allowed (see `flow`), and prints of
//! values that hold themselves, which stop at 256 levels; and a comparison or
//! print of such values inside the deepest macros, call blocks, blocks, and
//! recursive loops that the sandbox lets run.
//!
//! | Build       | Platform                | Syntax  | Values  | Calls   |
//! |-------------|-------------------------|---------|---------|---------|
//! | unoptimized | Linux x86-64, Rust 1.95 | 825,967 | 350,807 | 653,175 |
//! | unoptimized | macOS arm64, Rust 1.99  | 893,607 | 378,639 | 687,199 |
//! | optimized   | Linux x86-64, Rust 1.95 | 310,031 | 125,591 | 195,015 |
//! | optimized   | macOS arm64, Rust 1.99  | 330,303 | 132,111 | 187,695 |
//!
//! A 2 MiB stack is thus at least 2.3 times what a render needs without
//! optimization, and 6.3 times with it. Rust 1.92, the oldest supported
//! release, and 1.97 need no more on Linux: at most 825,919 and 300,047 bytes.
//! The tests run the deepest templates on 1 MiB.
//!
//! # Verified behavior
//!
//! Every function here is checked in place by Verus (see `verus/README.md`):
//!
//! - [`entered`] and [`joined`] accept exactly the constructs whose weight
//!   and parts fit the limit, and add exactly;
//! - the parser's use of them is modelled on syntax trees with one weight per
//!   edge (`Syntax`): the model `measured`, which enters right operands and
//!   bracketed parts top-down and joins left operands bottom-up, accepts a
//!   tree exactly when the heaviest path from its root fits, returns that
//!   weight (`height`), and never recurses past the limit itself; any phase
//!   that spends at most the weight of each construct therefore stays within
//!   the limit (`lemma_height_bounds_stack`);
//! - [`total_weight`] is the exact weight of a tag that no parser understood,
//!   whatever its tokens nest, up to saturation just past the limit.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Most native stack, in bytes, the constructs around any point of a template may need: 960 KiB.
///
/// With the measured base cost of a render (at most 25 KiB) an accepted
/// template stays below 1 MiB in unoptimized builds, half the stack Rust
/// gives a spawned thread.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const STACK_LIMIT: usize = 983_040;

/// Weight of one level of brackets: a group, tuple, list, map, subscript, call, or filter argument.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const BRACKET: usize = 24_576;
/// Weight of one open block statement other than `{% block %}`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const STATEMENT: usize = 12_288;
/// Weight of one open `{% block %}`, whose body MiniJinja also evaluates by recursion.
///
/// Blocks run inside each other only as deep as they stand inside each other:
/// the guard refuses `self.name()` in a block, and `loop(...)` that would leave
/// one (see [`blocks`](super::blocks)). Four statements' weight limits that to
/// 20, which keeps their evaluation under a sixth of the budget.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const BLOCK: usize = 49_152;
/// Weight of one `elif`, which MiniJinja nests inside the branch before it.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const BRANCH: usize = 3_072;
/// Weight of one parenthesis around an assignment target.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const TARGET: usize = 3_072;
/// Weight of one link of a chain: an operator, `else`, attribute, call, filter, or test.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const LINK: usize = 2_304;
/// Weight of a token that starts no recursion, for a tag whose syntax tree is not known.
///
/// Half a link: a link of a chain takes two tokens (`.name`, `|name`, `- x`),
/// except for the prefix operators, which count as a whole one.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const TOKEN: usize = LINK / 2;

#[cfg(verus_keep_ghost)]
verus! {

/// A syntax tree reduced to what costs stack: two parts and the weight of the edge to each.
///
/// A chain link has its left operand on the left; a bracketed construct has
/// the items before the last one on the left, at weight zero, and the last
/// item on the right.
pub(crate) enum Syntax {
    /// A name, literal, or empty bracket pair.
    Leaf,
    /// A construct over two parts.
    Node {
        /// The part parsed before the construct was recognized.
        left: Box<Syntax>,
        /// Weight of the construct on the path to `left`.
        left_weight: usize,
        /// The part parsed inside the construct.
        right: Box<Syntax>,
        /// Weight of the construct on the path to `right`.
        right_weight: usize,
    },
}

} // verus!

#[cfg(verus_keep_ghost)]
verus! {

/// The larger of two weights.
pub(crate) open spec fn heavier(left: nat, right: nat) -> nat {
    if left >= right {
        left
    } else {
        right
    }
}

/// Weight of the heaviest path from the root of `tree` to a leaf.
pub(crate) open spec fn height(tree: Syntax) -> nat
    decreases tree,
{
    match tree {
        Syntax::Leaf => 0,
        Syntax::Node { left, left_weight, right, right_weight } => heavier(
            left_weight as nat + height(*left),
            right_weight as nat + height(*right),
        ),
    }
}

/// Stack a recursion over `tree` needs when an edge of weight `w` costs it `cost(w)` bytes.
pub(crate) open spec fn stack_use(tree: Syntax, cost: spec_fn(usize) -> nat) -> nat
    decreases tree,
{
    match tree {
        Syntax::Leaf => 0,
        Syntax::Node { left, left_weight, right, right_weight } => heavier(
            cost(left_weight) + stack_use(*left, cost),
            cost(right_weight) + stack_use(*right, cost),
        ),
    }
}

/// A phase that spends at most each construct's weight needs at most the tree's height.
pub(crate) proof fn lemma_height_bounds_stack(tree: Syntax, cost: spec_fn(usize) -> nat)
    requires
        forall|weight: usize| #[trigger] cost(weight) <= weight,
    ensures
        stack_use(tree, cost) <= height(tree),
    decreases tree,
{
    match tree {
        Syntax::Leaf => {},
        Syntax::Node { left, left_weight, right, right_weight } => {
            lemma_height_bounds_stack(*left, cost);
            lemma_height_bounds_stack(*right, cost);
            assert(cost(left_weight) <= left_weight);
            assert(cost(right_weight) <= right_weight);
        },
    }
}

/// The parser's measure on a syntax tree whose root sits where `used` bytes are in use.
///
/// The recursion is the parser's: the left part is read before the construct
/// is known and joined afterwards, the right part is read inside it. `path`
/// is what the recursion itself has spent on the way to this call, so the
/// first precondition says that the parser never enters a construct before
/// it is counted, and the second that the parser itself stays within the
/// limit, also on a tree that it refuses in the end.
fn measured(tree: &Syntax, used: usize, Ghost(path): Ghost<nat>) -> (result: Option<usize>)
    requires
        used == path,
        path <= STACK_LIMIT,
    ensures
        result is Some <==> used + height(*tree) <= STACK_LIMIT,
        result matches Some(weight) ==> weight == height(*tree),
    decreases tree,
{
    match tree {
        Syntax::Leaf => Some(0),
        Syntax::Node { left, left_weight, right, right_weight } => {
            let left_height = measured(left, used, Ghost(path))?;
            let inside = entered(used, *right_weight)?;
            let right_height = measured(right, inside, Ghost(path + *right_weight as nat))?;
            joined(used, left_height, *left_weight, right_height, *right_weight)
        },
    }
}

/// Sum of `weights`.
pub(crate) open spec fn sum(weights: Seq<usize>) -> nat
    decreases weights.len(),
{
    if weights.len() == 0 {
        0
    } else {
        sum(weights.drop_last()) + weights.last() as nat
    }
}

/// The first weights add up to at most the whole sum.
proof fn lemma_prefix_sum(weights: Seq<usize>, length: int)
    requires
        0 <= length <= weights.len(),
    ensures
        sum(weights.take(length)) <= sum(weights),
    decreases weights.len(),
{
    if length == weights.len() {
        assert(weights.take(length) =~= weights);
    } else {
        lemma_prefix_sum(weights.drop_last(), length);
        assert(weights.drop_last().take(length) =~= weights.take(length));
    }
}

} // verus!

/// Stack in use inside a construct of `weight` opened where `used` bytes are in use.
///
/// Verified: `None` exactly when the construct does not fit the limit,
/// otherwise the exact sum.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(inside =>
    ensures
        inside is Some <==> used + weight <= STACK_LIMIT,
        inside matches Some(total) ==> total == used + weight,
))]
pub(crate) fn entered(used: usize, weight: usize) -> Option<usize> {
    if used <= STACK_LIMIT && weight <= STACK_LIMIT - used {
        Some(used + weight)
    } else {
        None
    }
}

/// Height of a construct over a `left` and a `right` part, each behind its own weight.
///
/// `used` is the stack in use around the construct. Verified: `None` exactly
/// when a path through one of the parts does not fit the limit, otherwise
/// the weight of the heavier of the two.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(height =>
    ensures
        height is Some <==> used + heavier(
            left_weight as nat + left as nat,
            right_weight as nat + right as nat,
        ) <= STACK_LIMIT,
        height matches Some(weight) ==> weight == heavier(
            left_weight as nat + left as nat,
            right_weight as nat + right as nat,
        ),
))]
pub(crate) fn joined(
    used: usize,
    left: usize,
    left_weight: usize,
    right: usize,
    right_weight: usize,
) -> Option<usize> {
    let left = entered(left, left_weight)?;
    let right = entered(right, right_weight)?;
    let height = if left >= right { left } else { right };
    entered(used, height)?;
    Some(height)
}

/// Sum of the token weights of a tag that no parser understands, saturating just past the limit.
///
/// MiniJinja rejects such a tag, but only after it recursed over what it
/// could read, and no reading nests the same token twice. Verified: exactly
/// the sum, or `STACK_LIMIT + 1` when the sum exceeds the limit.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(total =>
    ensures
        sum(weights@) <= STACK_LIMIT ==> total == sum(weights@),
        sum(weights@) > STACK_LIMIT ==> total == STACK_LIMIT + 1,
))]
pub(crate) fn total_weight(weights: &[usize]) -> usize {
    let mut total = 0;
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= weights.len(),
            total <= STACK_LIMIT,
            total == sum(weights@.take(index as int)),
        decreases weights.len() - index,
    ))]
    while index < weights.len() {
        #[cfg(verus_keep_ghost)]
        proof! {
            let grown = weights@.take(index + 1);
            assert(grown.drop_last() =~= weights@.take(index as int));
            assert(grown.last() == weights@[index as int]);
            lemma_prefix_sum(weights@, index + 1);
        }
        match entered(total, weights[index]) {
            Some(sum) => total = sum,
            None => return STACK_LIMIT + 1,
        }
        index += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(weights@.take(index as int) =~= weights@);
    }
    total
}

#[cfg(test)]
#[path = "depth_tests.rs"]
mod tests;
