//! The statements open at each tag: what they weigh, and which jumps may cross them.
//!
//! # Weight
//!
//! A statement costs native stack until its end tag (see
//! [`depth`](super::depth)). [`OpenBlocks`] keeps the exact sum of the open
//! ones.
//!
//! # Jumps
//!
//! MiniJinja compiles a template to a list of instructions, in which
//! `loop(...)`, `break`, and `continue` are jumps to the start or the end of
//! a loop. It does not check what stands between a jump and its loop:
//!
//! - `loop(...)` goes on at the loop's position in the list that is running.
//!   The body of a `{% block %}` is a list of its own, where that position
//!   holds some other instruction. The body of a macro or `{% call %}` is part
//!   of the list around it, but runs with other variables and operands than
//!   the loop it jumps to.
//! - `break` and `continue` skip the ends of the statements they leave. A
//!   `{% with %}` then keeps its variables, a block `{% set %}` or
//!   `{% filter %}` its capture, and `{% autoescape %}` its mode.
//! - The `{% else %}` part of a loop leaves a truth value on the operand stack
//!   each time that `loop(...)` comes back, and the next filter or call takes
//!   it for an argument.
//!
//! Each of them makes the engine run something else than the template says.
//! No statement about the values of a template would hold then, however
//! carefully its source was read: `loop(...)` in a block could run the store
//! behind a loop once per iteration, past every check of the loop itself. The
//! guard therefore refuses a jump unless it can reach the body of a loop past
//! everything that is open inside it ([`OpenBlocks::allows`]), and an `else`
//! part of a `recursive` loop ([`OpenBlocks::alternative`]).
//!
//! What a jump may cross depends on what the engine holds on to while a body
//! runs ([`Hold`]):
//!
//! | Body | Holds | `loop(...)` | `break`, `continue` |
//! |---|---|---|---|
//! | `if`, the `else` part of a loop | nothing | crosses | cross |
//! | `for` | the loop | arrives | arrive |
//! | `with`, `set`, `filter`, `autoescape` | variables, a capture, a mode | crosses, and comes back | refused |
//! | `macro`, `call`, `block` | instructions or variables of its own | refused | refused |
//!
//! # Verified behavior
//!
//! Every function here is checked in place by Verus (see `verus/README.md`):
//!
//! - [`OpenBlocks`] counts exactly the weights of the statements open at each
//!   tag: an end tag that matches releases exactly what its opening tag and
//!   its `elif` branches added, and one that does not match releases nothing;
//! - [`OpenBlocks::allows`] is true exactly if the body of a loop is open and
//!   the jump may cross every body opened inside it (`reaches_loop`);
//! - [`OpenBlocks::alternative`] refuses exactly the `else` part of the loops
//!   that [`OpenBlocks::recursive`] marked, and after it the loop is no
//!   longer one that a jump can reach.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use super::depth::STACK_LIMIT;
use super::depth::entered;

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

/// One open statement.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OpenBlock {
    /// What opened it, and so which end tag closes it.
    pub(crate) kind: Statement,
    /// Its own weight plus that of its `elif` branches so far.
    pub(crate) weight: usize,
    /// Whether it is a loop declared `recursive`.
    pub(crate) recursive: bool,
    /// Whether its `else` part has begun.
    pub(crate) alternative: bool,
}

/// What MiniJinja holds on to while the body of a statement runs.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Hold {
    /// Nothing: a branch of an `if`, or the `else` part of a loop, which runs after the loop.
    Nothing,
    /// The loop itself, where its jumps arrive.
    Loop,
    /// Variables, a capture, or an escape mode, which only the end tag gives back.
    Scope,
    /// Instructions or variables of its own, in place of those around it.
    Program,
}

/// A jump from the place of a tag to the loop around it.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Jump {
    /// `loop(...)`, which runs the loop once more and then comes back.
    Repeat,
    /// `break` or `continue`, which does not come back.
    Leave,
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

/// What MiniJinja holds on to while the current part of `block` runs.
pub(crate) open spec fn held(block: OpenBlock) -> Hold {
    match block.kind {
        Statement::For => if block.alternative {
            Hold::Nothing
        } else {
            Hold::Loop
        },
        Statement::If => Hold::Nothing,
        Statement::With | Statement::Set | Statement::Filter | Statement::AutoEscape => Hold::Scope,
        Statement::Macro | Statement::Call | Statement::Block => Hold::Program,
    }
}

/// Whether `jump` may cross a body during which MiniJinja holds on to `hold`.
pub(crate) open spec fn crosses(jump: Jump, hold: Hold) -> bool {
    hold is Nothing || hold is Scope && jump is Repeat
}

/// Whether `jump`, made inside the open statements `blocks`, reaches the body of a loop.
pub(crate) open spec fn reaches_loop(blocks: Seq<OpenBlock>, jump: Jump) -> bool {
    exists|index: int|
        #![trigger blocks[index]]
        0 <= index < blocks.len() && held(blocks[index]) is Loop && forall|inside: int|
            #![trigger blocks[inside]]
            index < inside < blocks.len() ==> crosses(jump, held(blocks[inside]))
}

/// `blocks` with `block` in place of the innermost open statement.
pub(crate) open spec fn with_innermost(blocks: Seq<OpenBlock>, block: OpenBlock) -> Seq<OpenBlock> {
    blocks.drop_last().push(block)
}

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

/// What MiniJinja holds on to while the current part of `block` runs.
///
/// Verified: exactly the table in the module documentation (`held`).
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(hold =>
    ensures
        hold == held(block),
))]
fn hold_of(block: OpenBlock) -> Hold {
    match block.kind {
        Statement::For => {
            if block.alternative {
                Hold::Nothing
            } else {
                Hold::Loop
            }
        }
        Statement::If => Hold::Nothing,
        Statement::With | Statement::Set | Statement::Filter | Statement::AutoEscape => Hold::Scope,
        Statement::Macro | Statement::Call | Statement::Block => Hold::Program,
    }
}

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

    /// Whether `jump`, made at the next tag, reaches the body of a loop.
    ///
    /// It arrives at the innermost loop whose body is open, or is stopped by
    /// a body inside that loop that it may not cross.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(allowed =>
        ensures
            allowed == reaches_loop(self.blocks(), jump),
    ))]
    pub(crate) fn allows(&self, jump: Jump) -> bool {
        let mut index = self.blocks.len();
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                index <= self.blocks.len(),
                forall|inside: int|
                    #![trigger self.blocks()[inside]]
                    index <= inside < self.blocks().len()
                        ==> crosses(jump, held(self.blocks()[inside])),
            decreases index,
        ))]
        while index > 0 {
            index -= 1;
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(self.blocks()[index as int] == self.blocks[index as int]);
            }
            match hold_of(self.blocks[index]) {
                Hold::Nothing => {}
                Hold::Loop => return true,
                Hold::Scope => {
                    if !matches!(jump, Jump::Repeat) {
                        return false;
                    }
                }
                Hold::Program => return false,
            }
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
            opened ==> final(self).blocks() == old(self).blocks().push(
                OpenBlock { kind, weight, recursive: false, alternative: false },
            ),
            !opened ==> final(self).blocks() == old(self).blocks(),
    ))]
    pub(crate) fn open(&mut self, kind: Statement, weight: usize) -> bool {
        let Some(used) = entered(self.used, weight) else {
            return false;
        };
        self.blocks.push(OpenBlock {
            kind,
            weight,
            recursive: false,
            alternative: false,
        });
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
                let innermost = old(self).blocks().last();
                &&& extended == (open_weight(old(self).blocks()) + weight <= STACK_LIMIT)
                &&& !extended ==> final(self).blocks() == old(self).blocks()
                &&& extended ==> final(self).blocks() == with_innermost(
                    old(self).blocks(),
                    OpenBlock { weight: (innermost.weight + weight) as usize, ..innermost },
                )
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
            recursive: block.recursive,
            alternative: block.alternative,
        });
        self.used = used;
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(self.blocks@.drop_last() =~= old(self).blocks@.drop_last());
        }
        true
    }

    /// Records that the innermost open statement is a loop declared `recursive`.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(
        requires
            old(self).counted(),
        ensures
            final(self).counted(),
            old(self).blocks().len() == 0 ==> final(self).blocks() == old(self).blocks(),
            old(self).blocks().len() > 0 ==> final(self).blocks() == with_innermost(
                old(self).blocks(),
                OpenBlock { recursive: true, ..old(self).blocks().last() },
            ),
    ))]
    pub(crate) fn recursive(&mut self) {
        let Some(mut block) = self.blocks.pop() else {
            return;
        };
        block.recursive = true;
        self.blocks.push(block);
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(self.blocks@.drop_last() =~= old(self).blocks@.drop_last());
        }
    }

    /// Begins the `else` part of the innermost open statement.
    ///
    /// Returns `false` (and changes nothing) if that is a `recursive` loop.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(begun =>
        requires
            old(self).counted(),
        ensures
            final(self).counted(),
            old(self).blocks().len() == 0 ==> begun && final(self).blocks() == old(self).blocks(),
            old(self).blocks().len() > 0 ==> {
                let innermost = old(self).blocks().last();
                &&& begun == !innermost.recursive
                &&& !begun ==> final(self).blocks() == old(self).blocks()
                &&& begun ==> final(self).blocks() == with_innermost(
                    old(self).blocks(),
                    OpenBlock { alternative: true, ..innermost },
                )
            },
    ))]
    pub(crate) fn alternative(&mut self) -> bool {
        let Some(mut block) = self.blocks.pop() else {
            return true;
        };
        let begun = !block.recursive;
        if begun {
            block.alternative = true;
        }
        self.blocks.push(block);
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(self.blocks@.drop_last() =~= old(self).blocks@.drop_last());
            if !begun {
                assert(self.blocks@ =~= old(self).blocks@);
            }
        }
        begun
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
#[path = "blocks_tests.rs"]
mod tests;
