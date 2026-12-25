//! The native-stack budget of template syntax.
//!
//! MiniJinja parses, compiles, and drops a template by recursion over its
//! syntax tree, and the guard's own parser recurses over the same tree. A
//! stack that overflows aborts the process, so the guard refuses a template
//! before that can happen. It measures every path from the root of the
//! template to a leaf expression in one unit, bytes of native stack: each
//! construct on the path adds the weight below, and a path may weigh at most
//! [`STACK_LIMIT`]. Statements count until their end tag, so an expression
//! inside ten nested loops starts with the weight of the ten loops.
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
//! each of 12 kinds that nest as deep as allowed (see `flow`); and a
//! comparison of two such values inside the deepest macros, call blocks,
//! blocks, and recursive loops that the sandbox lets run.
//!
//! | Build       | Platform               | Syntax  | Values  | Calls   |
//! |-------------|------------------------|---------|---------|---------|
//! | unoptimized | Linux x86-64, Rust 1.95 | 825,951 | 350,679 | 653,159 |
//! | unoptimized | macOS arm64, Rust 1.99 | 893,591 | 374,247 | 678,175 |
//! | optimized   | Linux x86-64, Rust 1.95 | 310,031 | 125,591 | 195,015 |
//! | optimized   | macOS arm64, Rust 1.99 | 330,303 | 132,111 | 187,695 |
//!
//! A 2 MiB stack is thus at least 2.3 times what a render needs without
//! optimization, and 6.3 times with it. Rust 1.92, the oldest supported
//! release, and 1.97 need no more on Linux: at most 825,903 and 300,047 bytes.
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
//! - [`OpenBlocks`] counts exactly the weights of the statements open at each
//!   tag: an end tag that matches releases exactly what its opening tag and
//!   its `elif` branches added, and one that does not match releases nothing;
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
/// Four statements' weight limits nested blocks to 20, which keeps their
/// evaluation under a sixth of the budget.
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

/// The larger of two weights.
pub(crate) open spec fn heavier(left: nat, right: nat) -> nat {
    if left >= right {
        left
    } else {
        right
    }
}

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

/// Total weight of the open statements `blocks`.
pub(crate) open spec fn open_weight(blocks: Seq<OpenBlock>) -> nat
    decreases blocks.len(),
{
    if blocks.len() == 0 {
        0
    } else {
        open_weight(blocks.drop_last()) + blocks.last().weight as nat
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

/// Statements that stay open until their end tag.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Statement {
    /// `{% for %}`.
    For,
    /// `{% if %}` with its `elif` branches.
    If,
    /// `{% with %}`.
    With,
    /// `{% set name %}` without a value.
    Set,
    /// `{% macro %}`.
    Macro,
    /// `{% call %}`.
    Call,
    /// `{% filter %}`.
    Filter,
    /// `{% autoescape %}`.
    AutoEscape,
    /// `{% block %}`.
    Block,
}

/// Whether two statement kinds are the same.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(same =>
    ensures
        same == (left == right),
))]
// Verus has no specification for the derived equality.
fn same_statement(left: Statement, right: Statement) -> bool {
    matches!(
        (left, right),
        (Statement::For, Statement::For)
            | (Statement::If, Statement::If)
            | (Statement::With, Statement::With)
            | (Statement::Set, Statement::Set)
            | (Statement::Macro, Statement::Macro)
            | (Statement::Call, Statement::Call)
            | (Statement::Filter, Statement::Filter)
            | (Statement::AutoEscape, Statement::AutoEscape)
            | (Statement::Block, Statement::Block)
    )
}

/// One open statement and the weight it holds.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OpenBlock {
    /// What opened it, and so which end tag closes it.
    pub(crate) kind: Statement,
    /// Its own weight plus that of its `elif` branches so far.
    pub(crate) weight: usize,
}

/// The statements open at one tag of a template, and their total weight.
///
/// Invariant (`counted`): the total is exactly the sum of the open
/// statements' weights and within the limit.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct OpenBlocks {
    /// Open statements, outermost first.
    blocks: Vec<OpenBlock>,
    /// Sum of their weights.
    used: usize,
}

#[cfg(verus_keep_ghost)]
verus! {

impl OpenBlocks {
    /// The open statements, outermost first.
    pub(crate) closed spec fn blocks(&self) -> Seq<OpenBlock> {
        self.blocks@
    }

    /// The invariant: the total is the exact weight of the open statements, within the limit.
    pub(crate) closed spec fn counted(&self) -> bool {
        &&& self.used == open_weight(self.blocks@)
        &&& self.used <= STACK_LIMIT
    }
}

} // verus!

/// No open statement: the state at the start of a template.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(none =>
    ensures
        none.counted(),
        none.blocks().len() == 0,
))]
pub(crate) fn no_open_blocks() -> OpenBlocks {
    OpenBlocks {
        blocks: Vec::new(),
        used: 0,
    }
}

impl OpenBlocks {
    /// Total weight of the open statements, the stack in use around the next tag.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(used =>
        requires
            self.counted(),
        ensures
            used == open_weight(self.blocks()),
            used <= STACK_LIMIT,
    ))]
    pub(crate) fn used(&self) -> usize {
        self.used
    }

    /// Whether a statement of `kind` is open.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(found =>
        ensures
            found == exists|index: int| 0 <= index < self.blocks().len()
                && (#[trigger] self.blocks()[index]).kind == kind,
    ))]
    pub(crate) fn contains(&self, kind: Statement) -> bool {
        let mut index = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                index <= self.blocks.len(),
                forall|earlier: int| 0 <= earlier < index
                    ==> (#[trigger] self.blocks()[earlier]).kind != kind,
            decreases self.blocks.len() - index,
        ))]
        while index < self.blocks.len() {
            if same_statement(self.blocks[index].kind, kind) {
                #[cfg(verus_keep_ghost)]
                proof! {
                    assert(self.blocks()[index as int].kind == kind);
                }
                return true;
            }
            index += 1;
        }
        false
    }

    /// Opens a statement of `weight`, or returns `false` (and changes nothing) if it does not fit.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(opened =>
        requires
            old(self).counted(),
        ensures
            final(self).counted(),
            opened == (open_weight(old(self).blocks()) + weight <= STACK_LIMIT),
            opened ==> final(self).blocks() == old(self).blocks().push(OpenBlock { kind, weight }),
            !opened ==> final(self).blocks() == old(self).blocks(),
    ))]
    pub(crate) fn open(&mut self, kind: Statement, weight: usize) -> bool {
        let Some(used) = entered(self.used, weight) else {
            return false;
        };
        self.blocks.push(OpenBlock { kind, weight });
        self.used = used;
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(self.blocks@.drop_last() =~= old(self).blocks@);
        }
        true
    }

    /// Adds `weight` to the innermost open statement (an `elif` branch), if it fits.
    ///
    /// Without an open statement there is nothing to extend (MiniJinja
    /// rejects the tag), and nothing changes.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(extended =>
        requires
            old(self).counted(),
        ensures
            final(self).counted(),
            old(self).blocks().len() == 0 ==> extended && final(self).blocks() == old(self).blocks(),
            old(self).blocks().len() > 0 ==> {
                &&& extended == (open_weight(old(self).blocks()) + weight <= STACK_LIMIT)
                &&& !extended ==> final(self).blocks() == old(self).blocks()
                &&& extended ==> {
                    &&& final(self).blocks().drop_last() == old(self).blocks().drop_last()
                    &&& final(self).blocks().len() == old(self).blocks().len()
                    &&& final(self).blocks().last().kind == old(self).blocks().last().kind
                    &&& final(self).blocks().last().weight
                        == old(self).blocks().last().weight + weight
                }
            },
    ))]
    pub(crate) fn extend(&mut self, weight: usize) -> bool {
        let Some(block) = self.blocks.pop() else {
            return true;
        };
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(self.blocks@ =~= old(self).blocks@.drop_last());
        }
        let Some(used) = entered(self.used, weight) else {
            self.blocks.push(block);
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(self.blocks@ =~= old(self).blocks@);
            }
            return false;
        };
        self.blocks.push(OpenBlock {
            kind: block.kind,
            weight: block.weight + weight,
        });
        self.used = used;
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(self.blocks@.drop_last() =~= old(self).blocks@.drop_last());
        }
        true
    }

    /// Closes the innermost open statement if it is of `kind`, releasing exactly its weight.
    ///
    /// An end tag that does not match closes nothing: MiniJinja stops at it
    /// with a syntax error, so what is open stays counted.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(
        requires
            old(self).counted(),
        ensures
            final(self).counted(),
            old(self).blocks().len() > 0 && old(self).blocks().last().kind == kind
                ==> final(self).blocks() == old(self).blocks().drop_last(),
            !(old(self).blocks().len() > 0 && old(self).blocks().last().kind == kind)
                ==> final(self).blocks() == old(self).blocks(),
    ))]
    pub(crate) fn close(&mut self, kind: Statement) {
        let Some(block) = self.blocks.pop() else {
            return;
        };
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(self.blocks@ =~= old(self).blocks@.drop_last());
        }
        if same_statement(block.kind, kind) {
            self.used -= block.weight;
        } else {
            self.blocks.push(block);
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(self.blocks@ =~= old(self).blocks@);
            }
        }
    }
}

#[cfg(test)]
#[path = "depth_tests.rs"]
mod tests;
