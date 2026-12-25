//! Which keyword-argument values of a tag are conditional expressions.
//!
//! Jinja2 reads `f(key=a if c else b)` as a call whose argument is the
//! conditional expression; MiniJinja has no conditional in that place. The
//! rewrite that adds the missing parentheses has to find every value that has
//! an `if` of its own, outside any bracket the value itself opens.
//!
//! # Method
//!
//! A value starts after a `=` that follows a word directly inside `(`, and
//! ends before the next `,` or closing bracket at the same nesting, or with
//! the tag. Values nest (`f(a=g(b=1 if c else 2) if d else 3)`), and a chain
//! such as `f(a=b=c if d else e)` counts as two values with the same end
//! (MiniJinja then rejects it). Reading every value on its own takes time
//! quadratic in the length of the tag, which let a template of a few hundred
//! kilobytes occupy a renderer for minutes. [`conditional_ends`] reads the tag
//! once: the values that have not ended are kept on a stack, an `if` marks the
//! innermost ones, and `,` or a closing bracket ends them. Each value is
//! marked at most once and ended once, so the pass is linear.
//!
//! # Verified behavior
//!
//! `verus/tokenization.rs` checks every function here in place:
//! [`conditional_ends`] returns, for every position, exactly where the
//! conditional value that starts there ends (`gives_conditional`,
//! `value_end`), and 0 where none starts, for every sequence of items, with
//! brackets matched or not.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// What one lexeme of a tag means for finding keyword-argument values.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Item {
    /// `(`, which may open a call's arguments.
    Parenthesis,
    /// `[` or `{`.
    Bracket,
    /// `)`, `]`, or `}`.
    Close,
    /// `,`.
    Comma,
    /// The word `if`.
    If,
    /// Any other word.
    Word,
    /// A single `=`.
    Assign,
    /// Anything else.
    Other,
}

/// A keyword argument's value that has not ended yet.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OpenValue {
    /// Its first item.
    pub(crate) first: usize,
    /// Number of brackets open around it.
    pub(crate) level: usize,
    /// Whether an `if` of its own has been read.
    pub(crate) conditional: bool,
}

#[cfg(verus_keep_ghost)]
verus! {

/// The brackets open before item `index`, outermost first; `true` for a parenthesis.
///
/// A closing bracket closes the innermost open one, whatever its kind.
pub(crate) open spec fn open_before(items: Seq<Item>, index: int) -> Seq<bool>
    decreases index,
{
    if index <= 0 {
        Seq::empty()
    } else {
        let before = open_before(items, index - 1);
        match items[index - 1] {
            Item::Parenthesis => before.push(true),
            Item::Bracket => before.push(false),
            Item::Close => if before.len() > 0 {
                before.drop_last()
            } else {
                before
            },
            _ => before,
        }
    }
}

/// Where a value ends that has opened `depth` brackets of its own before item `index`.
pub(crate) open spec fn value_end(items: Seq<Item>, index: int, depth: nat) -> int
    decreases items.len() - index,
{
    if index >= items.len() {
        items.len() as int
    } else {
        match items[index] {
            Item::Parenthesis | Item::Bracket => value_end(items, index + 1, depth + 1),
            Item::Close => if depth == 0 {
                index
            } else {
                value_end(items, index + 1, (depth - 1) as nat)
            },
            Item::Comma => if depth == 0 {
                index
            } else {
                value_end(items, index + 1, depth)
            },
            _ => value_end(items, index + 1, depth),
        }
    }
}

/// Whether that value still has an `if` outside its own brackets.
pub(crate) open spec fn has_if(items: Seq<Item>, index: int, depth: nat) -> bool
    decreases items.len() - index,
{
    if index >= items.len() {
        false
    } else {
        match items[index] {
            Item::Parenthesis | Item::Bracket => has_if(items, index + 1, depth + 1),
            Item::Close => depth > 0 && has_if(items, index + 1, (depth - 1) as nat),
            Item::Comma => depth > 0 && has_if(items, index + 1, depth),
            Item::If => depth == 0 || has_if(items, index + 1, depth),
            _ => has_if(items, index + 1, depth),
        }
    }
}

/// Whether item `equals` gives a keyword argument its value.
pub(crate) open spec fn gives_value(items: Seq<Item>, equals: int) -> bool {
    &&& 0 < equals < items.len()
    &&& items[equals] == Item::Assign
    &&& items[equals - 1] == Item::Word || items[equals - 1] == Item::If
    &&& open_before(items, equals).len() > 0
    &&& open_before(items, equals).last()
}

/// Whether item `equals` gives a keyword argument a conditional expression.
pub(crate) open spec fn gives_conditional(items: Seq<Item>, equals: int) -> bool {
    gives_value(items, equals) && has_if(items, equals + 1, 0)
}

/// What [`conditional_ends`] returns for the value that starts at item `first`.
pub(crate) open spec fn conditional_end(items: Seq<Item>, first: int) -> int {
    if gives_conditional(items, first - 1) {
        value_end(items, first, 0)
    } else {
        0
    }
}

/// A value ends inside the tag, at or after the item it is read from.
proof fn lemma_value_end_bounds(items: Seq<Item>, index: int, depth: nat)
    requires
        0 <= index <= items.len(),
    ensures
        index <= value_end(items, index, depth) <= items.len(),
    decreases items.len() - index,
{
    if index < items.len() {
        lemma_value_end_bounds(items, index + 1, depth);
        lemma_value_end_bounds(items, index + 1, depth + 1);
        if depth > 0 {
            lemma_value_end_bounds(items, index + 1, (depth - 1) as nat);
        }
    }
}

/// A conditional value holds at least its `if`.
pub(crate) proof fn lemma_conditional_value_bounds(items: Seq<Item>, first: int)
    ensures
        gives_conditional(items, first - 1) ==> first < value_end(items, first, 0) <= items.len(),
{
    if gives_conditional(items, first - 1) {
        lemma_value_end_bounds(items, first, 0);
        if first < items.len() {
            lemma_value_end_bounds(items, first + 1, 0);
            lemma_value_end_bounds(items, first + 1, 1);
        }
    }
}

/// Whether `value` describes, after `index` items inside `level` brackets, a value of `items`.
pub(crate) open spec fn tracks(
    items: Seq<Item>,
    value: OpenValue,
    index: int,
    level: int,
) -> bool {
    &&& gives_value(items, value.first - 1)
    &&& value.first <= index
    &&& 1 <= value.level <= level
    &&& value_end(items, value.first as int, 0) == value_end(
        items,
        index,
        (level - value.level) as nat,
    )
    &&& has_if(items, value.first as int, 0) == (value.conditional || has_if(
        items,
        index,
        (level - value.level) as nat,
    ))
}

/// Whether one of `values` starts at item `first`.
pub(crate) open spec fn open_at(values: Seq<OpenValue>, first: int) -> bool {
    exists|open: int| 0 <= open < values.len() && (#[trigger] values[open]).first == first
}

/// Whether inner values come after outer ones, and an `if` that one of them has marks the earlier
/// ones at its level as well.
pub(crate) open spec fn ordered(values: Seq<OpenValue>) -> bool {
    forall|outer: int, inner: int|
        0 <= outer < inner < values.len() ==> {
            &&& (#[trigger] values[outer]).level <= (#[trigger] values[inner]).level
            &&& values[outer].first < values[inner].first
            &&& values[outer].level == values[inner].level && values[inner].conditional
                ==> values[outer].conditional
        }
}

/// Whether `ends` holds the result for every value that has ended among the first `index` items.
pub(crate) open spec fn settled(
    items: Seq<Item>,
    ends: Seq<usize>,
    values: Seq<OpenValue>,
    index: int,
) -> bool {
    &&& ends.len() == items.len() + 1
    &&& forall|first: int|
        0 <= first < ends.len() ==> #[trigger] ends[first] == (if first <= index && !open_at(
            values,
            first,
        ) {
            conditional_end(items, first)
        } else {
            0
        })
}

/// The state of [`conditional_ends`] after it has read `index` items.
pub(crate) open spec fn progress(
    items: Seq<Item>,
    index: int,
    values: Seq<OpenValue>,
    ends: Seq<usize>,
) -> bool {
    &&& 0 <= index <= items.len()
    &&& ordered(values)
    &&& forall|open: int|
        0 <= open < values.len() ==> tracks(
            items,
            #[trigger] values[open],
            index,
            open_before(items, index).len() as int,
        )
    &&& settled(items, ends, values, index)
}

/// An item that neither starts, marks, nor ends a value leaves the values as they are.
proof fn lemma_quiet_item(items: Seq<Item>, index: int, values: Seq<OpenValue>, ends: Seq<usize>)
    requires
        progress(items, index, values, ends),
        index < items.len(),
        items[index] != Item::Close && items[index] != Item::Comma && items[index] != Item::If,
        !gives_value(items, index),
    ensures
        progress(items, index + 1, values, ends),
{
    let (before, after) = (open_before(items, index).len(), open_before(items, index + 1).len());
    assert(before <= after);
    assert forall|open: int| 0 <= open < values.len() implies tracks(
        items,
        #[trigger] values[open],
        index + 1,
        after as int,
    ) by {
        assert(tracks(items, values[open], index, before as int));
    }
}

/// An `if` marks the values at the innermost level and no other.
proof fn lemma_if_item(
    items: Seq<Item>,
    index: int,
    values: Seq<OpenValue>,
    ends: Seq<usize>,
    marked: Seq<OpenValue>,
)
    requires
        progress(items, index, values, ends),
        index < items.len(),
        items[index] == Item::If,
        marked.len() == values.len(),
        forall|open: int|
            0 <= open < values.len() ==> #[trigger] marked[open] == (OpenValue {
                first: values[open].first,
                level: values[open].level,
                conditional: values[open].conditional || values[open].level == open_before(
                    items,
                    index,
                ).len(),
            }),
    ensures
        progress(items, index + 1, marked, ends),
{
    let level = open_before(items, index).len() as int;
    assert(open_before(items, index + 1) == open_before(items, index));
    assert forall|open: int| 0 <= open < marked.len() implies tracks(
        items,
        #[trigger] marked[open],
        index + 1,
        level,
    ) by {
        assert(tracks(items, values[open], index, level));
    }
    assert(ordered(marked)) by {
        assert forall|outer: int, inner: int| 0 <= outer < inner < marked.len() implies {
            &&& (#[trigger] marked[outer]).level <= (#[trigger] marked[inner]).level
            &&& marked[outer].first < marked[inner].first
            &&& marked[outer].level == marked[inner].level && marked[inner].conditional
                ==> marked[outer].conditional
        } by {
            assert(values[outer].level <= values[inner].level);
        }
    }
    assert forall|first: int| 0 <= first < ends.len() implies open_at(marked, first) == open_at(
        values,
        first,
    ) by {
        if open_at(values, first) {
            let open = choose|open: int|
                0 <= open < values.len() && (#[trigger] values[open]).first == first;
            assert(marked[open].first == first);
        }
        if open_at(marked, first) {
            let open = choose|open: int|
                0 <= open < marked.len() && (#[trigger] marked[open]).first == first;
            assert(values[open].first == first);
        }
    }
}

/// A `,` or closing bracket ends the values at the innermost level and no other.
proof fn lemma_ending_item(
    items: Seq<Item>,
    index: int,
    values: Seq<OpenValue>,
    ends: Seq<usize>,
    kept: int,
    after: Seq<usize>,
)
    requires
        progress(items, index, values, ends),
        index < items.len(),
        items[index] == Item::Close || items[index] == Item::Comma,
        0 <= kept <= values.len(),
        forall|open: int|
            0 <= open < values.len() ==> (open < kept <==> (#[trigger] values[open]).level
                < open_before(items, index).len()),
        after.len() == ends.len(),
        forall|first: int|
            0 <= first < ends.len() && !open_at(values, first) ==> #[trigger] after[first]
                == ends[first],
        forall|open: int|
            0 <= open < values.len() ==> after[(#[trigger] values[open]).first as int] == (if open
                >= kept && values[open].conditional {
                index
            } else {
                ends[values[open].first as int] as int
            }),
    ensures
        progress(items, index + 1, values.take(kept), after),
{
    let level = open_before(items, index).len() as int;
    let left = values.take(kept);
    assert forall|open: int| 0 <= open < left.len() implies tracks(
        items,
        #[trigger] left[open],
        index + 1,
        open_before(items, index + 1).len() as int,
    ) by {
        assert(left[open] == values[open]);
        assert(tracks(items, values[open], index, level));
    }
    assert(ordered(left)) by {
        assert forall|outer: int, inner: int| 0 <= outer < inner < left.len() implies {
            &&& (#[trigger] left[outer]).level <= (#[trigger] left[inner]).level
            &&& left[outer].first < left[inner].first
            &&& left[outer].level == left[inner].level && left[inner].conditional
                ==> left[outer].conditional
        } by {
            assert(left[outer] == values[outer] && left[inner] == values[inner]);
        }
    }
    assert forall|first: int| 0 <= first < after.len() implies #[trigger] after[first] == (
    if first <= index + 1 && !open_at(left, first) {
        conditional_end(items, first)
    } else {
        0
    }) by {
        assert(ends[first] == (if first <= index && !open_at(values, first) {
            conditional_end(items, first)
        } else {
            0
        }));
        if open_at(values, first) {
            let open = choose|open: int|
                0 <= open < values.len() && (#[trigger] values[open]).first == first;
            assert(tracks(items, values[open], index, level));
            if open < kept {
                assert(left[open].first == first);
            } else if open_at(left, first) {
                let other = choose|other: int|
                    0 <= other < left.len() && (#[trigger] left[other]).first == first;
                assert(values[other].first < values[open].first);
            }
        } else if open_at(left, first) {
            let open = choose|open: int|
                0 <= open < left.len() && (#[trigger] left[open]).first == first;
            assert(values[open].first == first);
        }
    }
}

/// A `=` after a word directly inside parentheses starts a value behind it.
proof fn lemma_starting_item(items: Seq<Item>, index: int, values: Seq<OpenValue>, ends: Seq<usize>)
    requires
        progress(items, index, values, ends),
        gives_value(items, index),
        index < usize::MAX,
    ensures
        progress(
            items,
            index + 1,
            values.push(
                OpenValue {
                    first: (index + 1) as usize,
                    level: open_before(items, index).len() as usize,
                    conditional: false,
                },
            ),
            ends,
        ) || open_before(items, index).len() > usize::MAX,
{
    let level = open_before(items, index).len() as int;
    if level <= usize::MAX {
        let started = OpenValue {
            first: (index + 1) as usize,
            level: level as usize,
            conditional: false,
        };
        let after = values.push(started);
        assert(open_before(items, index + 1) == open_before(items, index));
        assert forall|open: int| 0 <= open < after.len() implies tracks(
            items,
            #[trigger] after[open],
            index + 1,
            level,
        ) by {
            if open < values.len() {
                assert(after[open] == values[open]);
                assert(tracks(items, values[open], index, level));
            }
        }
        assert(ordered(after)) by {
            assert forall|outer: int, inner: int| 0 <= outer < inner < after.len() implies {
                &&& (#[trigger] after[outer]).level <= (#[trigger] after[inner]).level
                &&& after[outer].first < after[inner].first
                &&& after[outer].level == after[inner].level && after[inner].conditional
                    ==> after[outer].conditional
            } by {
                assert(after[outer] == values[outer]);
                assert(tracks(items, values[outer], index, level));
                if inner < values.len() {
                    assert(after[inner] == values[inner]);
                }
            }
        }
        assert forall|first: int| 0 <= first < ends.len() implies open_at(after, first) == (
        open_at(values, first) || first == index + 1) by {
            if open_at(values, first) {
                let open = choose|open: int|
                    0 <= open < values.len() && (#[trigger] values[open]).first == first;
                assert(after[open].first == first);
            }
            if first == index + 1 {
                assert(after[values.len() as int].first == first);
            }
            if open_at(after, first) {
                let open = choose|open: int|
                    0 <= open < after.len() && (#[trigger] after[open]).first == first;
                if open < values.len() {
                    assert(values[open].first == first);
                }
            }
        }
    }
}

} // verus!

/// Whether `item` can name a keyword argument.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(word =>
    ensures
        word == (item == Item::Word || item == Item::If),
))]
fn is_word(item: Item) -> bool {
    matches!(item, Item::Word | Item::If)
}

/// Marks the values inside exactly `level` brackets, at an `if` that belongs to all of them.
///
/// The values before a marked one at the same level are marked already, so
/// the marks of a whole tag take linear time.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        ordered(old(values)@),
        forall|open: int| 0 <= open < old(values).len()
            ==> (#[trigger] old(values)@[open]).level <= level,
    ensures
        final(values).len() == old(values).len(),
        forall|open: int| 0 <= open < old(values).len() ==> #[trigger] final(values)@[open]
            == (OpenValue {
                first: old(values)@[open].first,
                level: old(values)@[open].level,
                conditional: old(values)@[open].conditional || old(values)@[open].level == level,
            }),
))]
fn mark_conditional(values: &mut [OpenValue], level: usize) {
    let mut unmarked = values.len();
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            unmarked <= values.len(),
            values.len() == old(values).len(),
            ordered(old(values)@),
            forall|open: int| 0 <= open < old(values).len()
                ==> (#[trigger] old(values)@[open]).level <= level,
            forall|open: int| 0 <= open < unmarked
                ==> #[trigger] values@[open] == old(values)@[open],
            forall|open: int| unmarked <= open < old(values).len() ==> #[trigger] values@[open]
                == (OpenValue {
                    first: old(values)@[open].first,
                    level: old(values)@[open].level,
                    conditional: true,
                }) && old(values)@[open].level == level,
        decreases unmarked,
    ))]
    while unmarked > 0 {
        let value = values[unmarked - 1];
        if value.level != level || value.conditional {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(old(values)@[unmarked - 1] == value);
            }
            return;
        }
        values[unmarked - 1] = OpenValue {
            first: value.first,
            level: value.level,
            conditional: true,
        };
        unmarked -= 1;
    }
}

/// Ends the values inside `level` or more brackets before item `end`.
///
/// The conditional ones among them get their `end` recorded.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        ordered(old(values)@),
        forall|open: int| 0 <= open < old(values).len()
            ==> (#[trigger] old(values)@[open]).first < old(ends).len(),
    ensures
        final(ends).len() == old(ends).len(),
        final(values).len() <= old(values).len(),
        final(values)@ == old(values)@.take(final(values).len() as int),
        forall|open: int| 0 <= open < old(values).len()
            ==> (open < final(values).len() <==> (#[trigger] old(values)@[open]).level < level),
        forall|first: int| 0 <= first < old(ends).len() && !open_at(old(values)@, first)
            ==> #[trigger] final(ends)@[first] == old(ends)@[first],
        forall|open: int| 0 <= open < old(values).len()
            ==> final(ends)@[(#[trigger] old(values)@[open]).first as int]
                == if open >= final(values).len() && old(values)@[open].conditional {
                    end
                } else {
                    old(ends)@[old(values)@[open].first as int]
                },
))]
fn end_values(values: &mut Vec<OpenValue>, level: usize, end: usize, ends: &mut [usize]) {
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(values@ =~= old(values)@.take(values.len() as int));
    }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            ordered(old(values)@),
            forall|open: int| 0 <= open < old(values).len()
                ==> (#[trigger] old(values)@[open]).first < old(ends).len(),
            ends.len() == old(ends).len(),
            values.len() <= old(values).len(),
            values@ == old(values)@.take(values.len() as int),
            forall|open: int| values.len() <= open < old(values).len()
                ==> (#[trigger] old(values)@[open]).level >= level,
            forall|first: int| 0 <= first < old(ends).len() && !open_at(old(values)@, first)
                ==> #[trigger] ends@[first] == old(ends)@[first],
            forall|open: int| 0 <= open < old(values).len()
                ==> ends@[(#[trigger] old(values)@[open]).first as int]
                    == if open >= values.len() && old(values)@[open].conditional {
                        end
                    } else {
                        old(ends)@[old(values)@[open].first as int]
                    },
        decreases values.len(),
    ))]
    loop {
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost length = values.len() as int;
            let ghost before = ends@;
        }
        let Some(value) = values.pop() else {
            return;
        };
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(value == old(values)@[length - 1]);
            assert(values@ =~= old(values)@.take(length - 1));
        }
        if value.level < level {
            values.push(value);
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(values@ =~= old(values)@.take(length));
            }
            return;
        }
        if value.conditional {
            ends[value.first] = end;
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|first: int| 0 <= first < old(ends).len() && !open_at(old(values)@, first)
                implies #[trigger] ends@[first] == old(ends)@[first] by {
                assert(first != value.first);
                assert(before[first] == old(ends)@[first]);
            }
            assert forall|open: int| 0 <= open < old(values).len() implies ends@[(#[trigger] old(
                values,
            )@[open]).first as int] == if open >= values.len() && old(values)@[open].conditional {
                end
            } else {
                old(ends)@[old(values)@[open].first as int]
            } by {
                // Different values start at different items.
                if open < length - 1 {
                    assert(old(values)@[open].first < old(values)@[length - 1].first);
                } else if open > length - 1 {
                    assert(old(values)@[length - 1].first < old(values)@[open].first);
                }
            }
        }
    }
}

/// For every item, where the conditional value of a keyword argument that starts there ends, or 0.
///
/// The result has one more entry than there are items, for a `=` that ends
/// the tag. Verified: exactly `conditional_end`, and an end is past its start.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(ends =>
    ensures
        ends.len() == items.len() + 1,
        forall|first: int| 0 <= first <= items.len()
            ==> #[trigger] ends@[first] == conditional_end(items@, first),
        forall|first: int| 0 <= first <= items.len()
            ==> #[trigger] ends@[first] == 0 || first < ends@[first] <= items.len(),
))]
pub(crate) fn conditional_ends(items: &[Item]) -> Vec<usize> {
    let mut ends = Vec::with_capacity(items.len());
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            ends.len() <= items.len(),
            forall|first: int| 0 <= first < ends.len() ==> #[trigger] ends@[first] == 0,
        decreases items.len() - ends.len(),
    ))]
    while ends.len() < items.len() {
        ends.push(0);
    }
    ends.push(0);
    let mut brackets: Vec<bool> = Vec::new();
    let mut values: Vec<OpenValue> = Vec::new();
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= items.len(),
            brackets@ == open_before(items@, index as int),
            progress(items@, index as int, values@, ends@),
        decreases items.len() - index,
    ))]
    while index < items.len() {
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost (values_before, ends_before) = (values@, ends@);
        }
        match items[index] {
            Item::Parenthesis => {
                brackets.push(true);
                #[cfg(verus_keep_ghost)]
                proof! {
                    lemma_quiet_item(items@, index as int, values@, ends@);
                }
            }
            Item::Bracket => {
                brackets.push(false);
                #[cfg(verus_keep_ghost)]
                proof! {
                    lemma_quiet_item(items@, index as int, values@, ends@);
                }
            }
            Item::Close | Item::Comma => {
                #[cfg(verus_keep_ghost)]
                proof! {
                    assert forall|open: int| 0 <= open < values.len() implies (
                    #[trigger] values@[open]).first < ends.len() by {
                        assert(tracks(
                            items@,
                            values@[open],
                            index as int,
                            brackets.len() as int,
                        ));
                    }
                }
                end_values(&mut values, brackets.len(), index, &mut ends);
                #[cfg(verus_keep_ghost)]
                proof! {
                    lemma_ending_item(
                        items@,
                        index as int,
                        values_before,
                        ends_before,
                        values.len() as int,
                        ends@,
                    );
                }
                if matches!(items[index], Item::Close) {
                    brackets.pop();
                }
            }
            Item::If => {
                #[cfg(verus_keep_ghost)]
                proof! {
                    assert forall|open: int| 0 <= open < values.len() implies (
                    #[trigger] values@[open]).level <= brackets.len() by {
                        assert(tracks(
                            items@,
                            values@[open],
                            index as int,
                            brackets.len() as int,
                        ));
                    }
                }
                mark_conditional(&mut values, brackets.len());
                #[cfg(verus_keep_ghost)]
                proof! {
                    lemma_if_item(items@, index as int, values_before, ends@, values@);
                }
            }
            Item::Assign => {
                let in_call = match brackets.last() {
                    Some(parenthesis) => *parenthesis,
                    None => false,
                };
                if in_call && index > 0 && is_word(items[index - 1]) {
                    #[cfg(verus_keep_ghost)]
                    proof! {
                        lemma_starting_item(items@, index as int, values@, ends@);
                    }
                    values.push(OpenValue {
                        first: index + 1,
                        level: brackets.len(),
                        conditional: false,
                    });
                } else {
                    #[cfg(verus_keep_ghost)]
                    proof! {
                        lemma_quiet_item(items@, index as int, values@, ends@);
                    }
                }
            }
            Item::Word | Item::Other => {
                #[cfg(verus_keep_ghost)]
                proof! {
                    lemma_quiet_item(items@, index as int, values@, ends@);
                }
            }
        }
        index += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|open: int| 0 <= open < values.len() implies (#[trigger] values@[open]).first
            < ends.len() && values@[open].level >= 1 by {
            assert(tracks(items@, values@[open], index as int, brackets.len() as int));
        }
    }
    #[cfg(verus_keep_ghost)]
    proof_decl! {
        let ghost (values_before, ends_before) = (values@, ends@);
    }
    end_values(&mut values, 0, items.len(), &mut ends);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|first: int| 0 <= first <= items.len() implies #[trigger] ends@[first]
            == conditional_end(items@, first) by {
            assert(ends_before[first] == (if !open_at(values_before, first) {
                conditional_end(items@, first)
            } else {
                0
            }));
            if open_at(values_before, first) {
                let open = choose|open: int|
                    0 <= open < values_before.len() && (#[trigger] values_before[open]).first
                        == first;
                assert(tracks(items@, values_before[open], index as int, brackets.len() as int));
            }
        }
        assert forall|first: int| 0 <= first <= items.len() implies #[trigger] ends@[first]
            == 0 || first < ends@[first] <= items.len() by {
            lemma_conditional_value_bounds(items@, first);
        }
    }
    ends
}

#[cfg(test)]
#[path = "keywords_tests.rs"]
mod tests;
