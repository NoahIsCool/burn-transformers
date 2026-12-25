//! How deep the values a template builds can nest: flow constraints and their solution.
//!
//! MiniJinja compares, prints, and drops a list that holds a list by native
//! recursion, one level per nesting, and it has no hook for any of the three.
//! A loop such as `{% for i in range(40000) %}{% set x = [x] %}{% endfor %}`
//! therefore overflows the stack while the last `x` is dropped. The guard
//! finds the places where that can happen before the template runs, and adds
//! a run-time check to those places only, so a template that cannot build deep
//! values is compiled exactly as written. The solution says nothing about a
//! template that moves values in a way this model does not follow, for
//! instance through a `{% block %}`; it gets a check at every place (see
//! `values`).
//!
//! # Theory
//!
//! Nesting is counted in containers: a string or number has depth 0, a list
//! or map one more than its deepest item. Every variable of the template or
//! of one of its loops, blocks, and macros, and every namespace attribute, is
//! one *cell*, which stands for every value it ever holds (see `values` for
//! the details). An expression's depth is bounded by one cell:
//! taking an item lowers the bound by one and a list or map literal raises it
//! by one, so every bound has the form `max(cell - less, 0) + more`
//! ([`Bound`]). A place where a value can get into a cell (`{% set %}`, a loop
//! target, a call argument, ...) is a *flow*: the cell is at least as deep as
//! the bound of the value. An expression that yields one of two values gets a
//! cell of its own with a flow from each.
//!
//! [`Flows::solve`] computes depths that satisfy every flow, starting from
//! the depth of the template's context and repeating until nothing changes,
//! which is the least solution of the constraints. A cycle that adds a level
//! each time (`x` flows into `x` with `+ 1`) has no finite solution; its cells
//! climb past [`VALUE_NESTING`] and stay at "unbounded". The order in which
//! statements run is ignored, so a variable that is wrapped once and never
//! again may also count as unbounded. That costs it a run-time check, which
//! fails only for a value past the limit, and for a namespace or `loop` whose
//! contents it cannot measure.
//!
//! # Verified behavior
//!
//! Every function is checked in place by Verus (see `verus/README.md`):
//!
//! - [`inner`], [`wrapped`], and [`Flows::join`] cover what they describe: if
//!   a bound covers a value, the derived bound covers the value's items, the
//!   value inside that many more containers, and either joined value
//!   (`covered`);
//! - [`Flows::solve`] returns depths that satisfy every flow and floor
//!   (`solved`), and the least such depths if its steps suffice for one sweep
//!   per level that the cells can climb, with no overflow and in bounded time;
//! - for every sequence of flows a run of the template can take, in any order
//!   and number, no cell ever holds a value deeper than its solved depth
//!   unless that is unbounded (`lemma_no_run_exceeds_the_solution`), so an
//!   expression for which [`exceeds`] is false never yields a value nested
//!   deeper than [`VALUE_NESTING`] (`lemma_bounded_values_stay_shallow`).
//!
//! That the guard's parser emits a flow for every way a value moves, or calls
//! the template one that this model does not follow, is not part of the proof;
//! the Rust tests compare the bounds with the values that generated templates
//! really build.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Most containers a value may nest when it is stored, and when MiniJinja descends into it.
///
/// Without optimization, a render that uses a value of this depth needs at
/// most 374,391 bytes of stack, 1.8 KiB per level, and 678,191 bytes inside
/// the deepest calls the sandbox lets run (see the table in [`depth`](super::depth),
/// which also counts prints: they stop at 256 levels).
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const VALUE_NESTING: usize = 208;
/// Most containers the template context may nest.
///
/// `serde_json` parses 128 levels; the others are for the lists and maps a
/// caller puts around such a value (a message's content inside the message
/// inside the list of messages inside the context).
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const CONTEXT_NESTING: usize = 136;
/// Depth of a cell with no useful bound: more than [`VALUE_NESTING`], perhaps without limit.
#[cfg_attr(verus_keep_ghost, verus_verify)]
const UNBOUNDED: usize = 209;
/// Most flow evaluations [`Flows::solve`] spends before it calls every cell unbounded.
///
/// A sweep evaluates each flow once and carries a value along every chain
/// that stands in source order, so most templates need a few; one with a
/// growing value needs 209. Of 146 published templates, the largest has 7,845
/// flows and needs 17 sweeps, 133,365 evaluations.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const SOLVE_STEPS: usize = 4_194_304;

/// An upper bound of a value's depth: `max(depth(cell) - less, 0) + more`.
///
/// A `more` above [`VALUE_NESTING`] means that nothing is known.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Bound {
    /// The cell the value came from; cell 0 always has depth 0.
    pub(crate) cell: usize,
    /// Containers opened on the way from the cell's value.
    pub(crate) less: usize,
    /// Containers built around the result.
    pub(crate) more: usize,
}

/// One way for a value to get into a cell.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Flow {
    /// Bound of the value.
    pub(crate) from: Bound,
    /// The cell it gets into.
    pub(crate) to: usize,
}

#[cfg(verus_keep_ghost)]
verus! {

/// One store of a run: the flow it took and the depth of the value it moved.
pub(crate) struct Store {
    /// Index of the flow.
    pub flow: int,
    /// Depth of the value.
    pub depth: nat,
}

} // verus!

#[cfg(verus_keep_ghost)]
verus! {

/// Deepest value `bound` allows when the cells hold values of the depths `held`.
pub(crate) open spec fn reach(bound: Bound, held: Seq<nat>) -> nat {
    let from = held[bound.cell as int];
    (if from > bound.less {
        (from - bound.less) as nat
    } else {
        0
    }) + bound.more as nat
}

/// Depth of what is `levels` containers inside a value of depth `depth`.
pub(crate) open spec fn below(depth: nat, levels: nat) -> nat {
    if depth > levels {
        (depth - levels) as nat
    } else {
        0
    }
}

/// Whether a value of depth `actual` agrees with `bound`, or the bound claims nothing.
pub(crate) open spec fn covered(actual: nat, bound: Bound, held: Seq<nat>) -> bool {
    bound.more > VALUE_NESTING || actual <= reach(bound, held)
}

/// The depth `bound` has under solved depths, `UNBOUNDED` when past the limit.
pub(crate) open spec fn level_of(bound: Bound, depths: Seq<usize>) -> nat {
    let held = Seq::new(depths.len(), |cell: int| depths[cell] as nat);
    if depths[bound.cell as int] > VALUE_NESTING || reach(bound, held) > VALUE_NESTING {
        (VALUE_NESTING + 1) as nat
    } else {
        reach(bound, held)
    }
}

/// Whether `depths` satisfies `flow`.
pub(crate) open spec fn satisfied(flow: Flow, depths: Seq<usize>) -> bool {
    depths[flow.to as int] >= level_of(flow.from, depths)
}

/// Whether the cell depths `held` are possible before a run stored anything.
pub(crate) open spec fn initial(floors: Seq<usize>, held: Seq<nat>) -> bool {
    &&& held.len() == floors.len()
    &&& forall|cell: int| 0 <= cell < floors.len() ==> #[trigger] held[cell] <= floors[cell]
}

/// Deepest value each cell held after the stores `run`.
pub(crate) open spec fn held_after(flows: Seq<Flow>, start: Seq<nat>, run: Seq<Store>) -> Seq<nat>
    decreases run.len(),
{
    if run.len() == 0 {
        start
    } else {
        let before = held_after(flows, start, run.drop_last());
        let to = flows[run.last().flow].to as int;
        before.update(
            to,
            if before[to] >= run.last().depth {
                before[to]
            } else {
                run.last().depth
            },
        )
    }
}

/// Whether every store of `run` takes an existing flow with a value its bound covers.
pub(crate) open spec fn possible(flows: Seq<Flow>, start: Seq<nat>, run: Seq<Store>) -> bool
    decreases run.len(),
{
    run.len() > 0 ==> {
        &&& possible(flows, start, run.drop_last())
        &&& 0 <= run.last().flow < flows.len()
        &&& covered(
            run.last().depth,
            flows[run.last().flow].from,
            held_after(flows, start, run.drop_last()),
        )
    }
}

/// A covered value is at most as deep as its solved bound, unless that is unbounded.
proof fn lemma_covered_value(actual: nat, bound: Bound, held: Seq<nat>, depths: Seq<usize>)
    requires
        held.len() == depths.len(),
        bound.cell < depths.len(),
        covered(actual, bound, held),
        forall|cell: int|
            0 <= cell < depths.len() ==> depths[cell] > VALUE_NESTING || #[trigger] held[cell]
                <= depths[cell],
    ensures
        level_of(bound, depths) > VALUE_NESTING || actual <= level_of(bound, depths),
{
    assert(depths[bound.cell as int] > VALUE_NESTING || held[bound.cell as int]
        <= depths[bound.cell as int]);
}

impl Flows {
    /// The cells' starting depths.
    pub(crate) closed spec fn floors(&self) -> Seq<usize> {
        self.floors@
    }

    /// The recorded flows.
    pub(crate) closed spec fn flows(&self) -> Seq<Flow> {
        self.flows@
    }

    /// Cell 0 is the flat cell, and every flow joins two existing cells and never enters cell 0.
    pub(crate) open spec fn well_formed(&self) -> bool {
        &&& self.floors().len() > 0
        &&& self.floors()[0] == 0
        &&& forall|cell: int|
            0 <= cell < self.floors().len() ==> #[trigger] self.floors()[cell] <= VALUE_NESTING
        &&& forall|index: int|
            0 <= index < self.flows().len() ==> {
                &&& (#[trigger] self.flows()[index]).from.cell < self.floors().len()
                &&& 0 < self.flows()[index].to < self.floors().len()
            }
    }

    /// Whether `depths` has every cell between its floor and "unbounded".
    pub(crate) open spec fn in_range(&self, depths: Seq<usize>) -> bool {
        &&& depths.len() == self.floors().len()
        &&& depths[0] == 0
        &&& forall|cell: int|
            0 <= cell < depths.len() ==> self.floors()[cell] <= #[trigger] depths[cell]
                <= VALUE_NESTING + 1
    }

    /// Whether `depths` satisfies every floor and flow.
    pub(crate) open spec fn solved(&self, depths: Seq<usize>) -> bool {
        &&& self.in_range(depths)
        &&& forall|index: int|
            0 <= index < self.flows().len() ==> #[trigger] satisfied(self.flows()[index], depths)
    }
}

/// Whether no cell is deeper in `left` than in `right`.
pub(crate) open spec fn at_most(left: Seq<usize>, right: Seq<usize>) -> bool {
    &&& left.len() == right.len()
    &&& forall|cell: int| 0 <= cell < left.len() ==> #[trigger] left[cell] <= right[cell]
}

/// The sum of all depths, which every sweep that changes something raises.
pub(crate) open spec fn total(depths: Seq<usize>) -> nat
    decreases depths.len(),
{
    if depths.len() == 0 {
        0
    } else {
        total(depths.drop_last()) + depths.last() as nat
    }
}

/// Raising cells, at least one of them, raises the sum.
proof fn lemma_total_rises(before: Seq<usize>, after: Seq<usize>)
    requires
        at_most(before, after),
    ensures
        total(before) <= total(after),
        (exists|cell: int| 0 <= cell < after.len() && before[cell] < #[trigger] after[cell])
            ==> total(before) < total(after),
    decreases before.len(),
{
    if before.len() > 0 {
        assert(before.last() <= after.last()) by {
            assert(before[before.len() - 1] <= after[before.len() - 1]);
        }
        assert forall|cell: int| 0 <= cell < before.len() - 1 implies #[trigger] before.drop_last()[cell]
            <= after.drop_last()[cell] by {
            assert(before[cell] <= after[cell]);
        }
        lemma_total_rises(before.drop_last(), after.drop_last());
        if exists|cell: int| 0 <= cell < after.len() && before[cell] < #[trigger] after[cell] {
            let cell = choose|cell: int|
                0 <= cell < after.len() && before[cell] < #[trigger] after[cell];
            if cell < before.len() - 1 {
                assert(before.drop_last()[cell] < after.drop_last()[cell]);
            }
        }
    }
}

/// No cell climbs past `VALUE_NESTING + 1`, so neither does the sum past that many times the cells.
proof fn lemma_total_bounded(depths: Seq<usize>)
    requires
        forall|cell: int| 0 <= cell < depths.len() ==> #[trigger] depths[cell] <= VALUE_NESTING + 1,
    ensures
        total(depths) <= (VALUE_NESTING + 1) * depths.len(),
    decreases depths.len(),
{
    if depths.len() > 0 {
        assert(depths[depths.len() - 1] <= VALUE_NESTING + 1);
        assert forall|cell: int| 0 <= cell < depths.len() - 1 implies #[trigger] depths.drop_last()[cell]
            <= VALUE_NESTING + 1 by {
            assert(depths[cell] <= VALUE_NESTING + 1);
        }
        lemma_total_bounded(depths.drop_last());
        assert((VALUE_NESTING + 1) * (depths.len() - 1) + (VALUE_NESTING + 1) == (VALUE_NESTING + 1)
            * depths.len()) by (nonlinear_arith);
    }
}

/// Deeper cells never give a bound a smaller depth.
proof fn lemma_level_rises(bound: Bound, before: Seq<usize>, after: Seq<usize>)
    requires
        at_most(before, after),
        bound.cell < before.len(),
    ensures
        level_of(bound, before) <= level_of(bound, after),
{
    assert(before[bound.cell as int] <= after[bound.cell as int]);
}

/// No run stores a value deeper than the solved depth of its cell, unless that is unbounded.
pub(crate) proof fn lemma_no_run_exceeds_the_solution(
    flows: Flows,
    depths: Seq<usize>,
    start: Seq<nat>,
    run: Seq<Store>,
)
    requires
        flows.well_formed(),
        flows.solved(depths),
        initial(flows.floors(), start),
        possible(flows.flows(), start, run),
    ensures
        held_after(flows.flows(), start, run).len() == depths.len(),
        forall|cell: int|
            0 <= cell < depths.len() ==> depths[cell] > VALUE_NESTING || #[trigger] held_after(
                flows.flows(),
                start,
                run,
            )[cell] <= depths[cell],
    decreases run.len(),
{
    if run.len() == 0 {
        assert forall|cell: int| 0 <= cell < depths.len() implies depths[cell] > VALUE_NESTING
            || #[trigger] held_after(flows.flows(), start, run)[cell] <= depths[cell] by {
            assert(start[cell] <= flows.floors()[cell]);
            assert(flows.floors()[cell] <= depths[cell]);
        }
    } else {
        lemma_no_run_exceeds_the_solution(flows, depths, start, run.drop_last());
        let before = held_after(flows.flows(), start, run.drop_last());
        let store = run.last();
        let flow = flows.flows()[store.flow];
        lemma_covered_value(store.depth, flow.from, before, depths);
        assert(satisfied(flow, depths));
    }
}

/// An expression whose bound does not exceed the limit never yields a deeper value.
pub(crate) proof fn lemma_bounded_values_stay_shallow(
    flows: Flows,
    depths: Seq<usize>,
    start: Seq<nat>,
    run: Seq<Store>,
    bound: Bound,
    actual: nat,
)
    requires
        flows.well_formed(),
        flows.solved(depths),
        initial(flows.floors(), start),
        possible(flows.flows(), start, run),
        bound.cell < depths.len(),
        covered(actual, bound, held_after(flows.flows(), start, run)),
        level_of(bound, depths) <= VALUE_NESTING,
    ensures
        actual <= VALUE_NESTING,
{
    lemma_no_run_exceeds_the_solution(flows, depths, start, run);
    lemma_covered_value(actual, bound, held_after(flows.flows(), start, run), depths);
}

} // verus!

/// The bound of a value that holds nothing, such as a string.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const FLAT: Bound = Bound {
    cell: 0,
    less: 0,
    more: 0,
};

/// Bound of the items (or keys, or attributes) of a value bounded by `bound`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(items =>
    ensures
        items.cell == bound.cell,
        forall|actual: nat, held: Seq<nat>| #[trigger]
            covered(actual, bound, held) ==> covered(below(actual, 1), items, held),
))]
pub(crate) fn inner(bound: Bound) -> Bound {
    opened(bound, 1)
}

/// Bound of whatever is `levels` containers inside a value bounded by `bound`.
///
/// Verified: it covers `levels` less than anything `bound` covers.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(part =>
    ensures
        part.cell == bound.cell,
        forall|actual: nat, held: Seq<nat>| #[trigger]
            covered(actual, bound, held) ==> covered(below(actual, levels as nat), part, held),
))]
pub(crate) fn opened(bound: Bound, levels: usize) -> Bound {
    let Bound { cell, less, more } = bound;
    if more > VALUE_NESTING {
        bound
    } else if levels <= more {
        Bound {
            cell,
            less,
            more: more - levels,
        }
    } else {
        Bound {
            cell,
            less: less.saturating_add(levels - more),
            more: 0,
        }
    }
}

/// Bound of a value bounded by `bound` inside `levels` more containers.
///
/// Verified: it covers `levels` more than anything `bound` covers.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(outer =>
    ensures
        outer.cell == bound.cell,
        forall|actual: nat, held: Seq<nat>| #[trigger]
            covered(actual, bound, held) ==> covered(actual + levels as nat, outer, held),
))]
pub(crate) fn wrapped(bound: Bound, levels: usize) -> Bound {
    Bound {
        cell: bound.cell,
        less: bound.less,
        more: if bound.more > VALUE_NESTING || levels > VALUE_NESTING - bound.more {
            UNBOUNDED
        } else {
            bound.more + levels
        },
    }
}

/// Whether `wide` covers every value `narrow` covers.
///
/// Verified for every state in which cell 0 is flat; a `false` claims nothing.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(wider =>
    ensures
        wider ==> forall|actual: nat, held: Seq<nat>| held[0] == 0 && #[trigger]
            covered(actual, narrow, held) ==> covered(actual, wide, held),
))]
fn dominates(wide: Bound, narrow: Bound) -> bool {
    wide.more > VALUE_NESTING
        || (wide.more >= narrow.more
            && (narrow.cell == 0 || (wide.cell == narrow.cell && wide.less <= narrow.less)))
}

/// The solved depth of `bound`, or `UNBOUNDED` past the limit.
///
/// Verified: exactly `level_of`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(level =>
    requires
        bound.cell < depths.len(),
    ensures
        level == level_of(bound, depths@),
))]
fn solved_level(bound: Bound, depths: &[usize]) -> usize {
    let held = depths[bound.cell];
    if held > VALUE_NESTING || bound.more > VALUE_NESTING {
        return UNBOUNDED;
    }
    let level = held.saturating_sub(bound.less) + bound.more;
    if level > VALUE_NESTING {
        UNBOUNDED
    } else {
        level
    }
}

/// Whether a value bounded by `bound` may nest deeper than [`VALUE_NESTING`].
///
/// Verified: exactly when its solved level is past the limit.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(deep =>
    requires
        bound.cell < depths.len(),
    ensures
        deep == (level_of(bound, depths@) > VALUE_NESTING),
))]
pub(crate) fn exceeds(bound: Bound, depths: &[usize]) -> bool {
    solved_level(bound, depths) > VALUE_NESTING
}

/// The cells of one template and the flows between them.
///
/// Invariant (`well_formed`): cell 0 is flat and no flow enters it, and every
/// flow joins existing cells.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug)]
pub(crate) struct Flows {
    /// Depth each cell can have before the template stores anything.
    floors: Vec<usize>,
    /// Every recorded flow, in source order.
    flows: Vec<Flow>,
}

/// A graph with only the flat cell.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(empty =>
    ensures
        empty.well_formed(),
        empty.floors().len() == 1,
        empty.flows().len() == 0,
))]
pub(crate) fn no_flows() -> Flows {
    Flows {
        floors: vec![0; 1],
        flows: Vec::new(),
    }
}

impl Flows {
    /// Adds a cell whose values start at most `floor` deep and returns its index.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(cell =>
        requires
            old(self).well_formed(),
            floor <= VALUE_NESTING,
        ensures
            final(self).well_formed(),
            0 < cell == old(self).floors().len(),
            final(self).floors() == old(self).floors().push(floor),
            final(self).flows() == old(self).flows(),
    ))]
    pub(crate) fn cell(&mut self, floor: usize) -> usize {
        let cell = self.floors.len();
        self.floors.push(floor);
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|cell: int| 0 <= cell < self.floors().len()
                implies #[trigger] self.floors()[cell] <= VALUE_NESTING by {
                if cell < old(self).floors().len() {
                    assert(self.floors()[cell] == old(self).floors()[cell]);
                }
            }
            assert forall|index: int| 0 <= index < self.flows().len() implies {
                &&& (#[trigger] self.flows()[index]).from.cell < self.floors().len()
                &&& 0 < self.flows()[index].to < self.floors().len()
            } by {
                assert(self.flows()[index] == old(self).flows()[index]);
            }
        }
        cell
    }

    /// Number of cells.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(cells =>
        ensures
            cells == self.floors().len(),
    ))]
    pub(crate) fn cells(&self) -> usize {
        self.floors.len()
    }

    /// Depth `cell` can have before the template stores anything.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(floor =>
        requires
            cell < self.floors().len(),
        ensures
            floor == self.floors()[cell as int],
    ))]
    pub(crate) fn floor(&self, cell: usize) -> usize {
        self.floors[cell]
    }

    /// Every recorded flow, in source order.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(flows =>
        ensures
            flows@ == self.flows(),
    ))]
    pub(crate) fn recorded(&self) -> &[Flow] {
        self.flows.as_slice()
    }

    /// Records that a value bounded by `from` can get into cell `to`.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(
        requires
            old(self).well_formed(),
            from.cell < old(self).floors().len(),
            0 < to < old(self).floors().len(),
        ensures
            final(self).well_formed(),
            final(self).floors() == old(self).floors(),
            final(self).flows() == old(self).flows().push(Flow { from, to }),
    ))]
    pub(crate) fn flow(&mut self, from: Bound, to: usize) {
        self.flows.push(Flow { from, to });
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|cell: int| 0 <= cell < self.floors().len()
                implies #[trigger] self.floors()[cell] <= VALUE_NESTING by {
                assert(self.floors()[cell] == old(self).floors()[cell]);
            }
            assert forall|index: int| 0 <= index < self.flows().len() implies {
                &&& (#[trigger] self.flows()[index]).from.cell < self.floors().len()
                &&& 0 < self.flows()[index].to < self.floors().len()
            } by {
                if index < old(self).flows().len() {
                    assert(self.flows()[index] == old(self).flows()[index]);
                }
            }
        }
    }

    /// Bound of an expression that yields a value bounded by `left` or one bounded by `right`.
    ///
    /// Verified: the result covers whatever the two cover, either directly or
    /// as a new cell with a flow from each.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(either =>
        requires
            old(self).well_formed(),
            left.cell < old(self).floors().len(),
            right.cell < old(self).floors().len(),
        ensures
            final(self).well_formed(),
            either.cell < final(self).floors().len(),
            old(self).floors().is_prefix_of(final(self).floors()),
            old(self).flows().is_prefix_of(final(self).flows()),
            ({
                &&& final(self).flows() == old(self).flows()
                &&& forall|actual: nat, held: Seq<nat>| held[0] == 0 && (
                    #[trigger] covered(actual, left, held) || #[trigger] covered(actual, right, held))
                    ==> covered(actual, either, held)
            }) || ({
                &&& either == Bound { cell: either.cell, less: 0, more: 0 }
                &&& final(self).flows() == old(self).flows().push(
                    Flow { from: left, to: either.cell },
                ).push(Flow { from: right, to: either.cell })
            }),
    ))]
    pub(crate) fn join(&mut self, left: Bound, right: Bound) -> Bound {
        if dominates(left, right) {
            left
        } else if dominates(right, left) {
            right
        } else {
            let cell = self.cell(0);
            self.flow(left, cell);
            self.flow(right, cell);
            Bound {
                cell,
                less: 0,
                more: 0,
            }
        }
    }

    /// The least depths that satisfy every floor and flow; a cell past the limit has depth `UNBOUNDED`.
    ///
    /// Sweeps over the flows until a sweep changes nothing. Every change
    /// raises a cell, so the sweeps end; should they need more than
    /// `SOLVE_STEPS` evaluations, every cell but the flat one is called
    /// unbounded, which satisfies everything. Verified: the result satisfies
    /// everything, and it is the least such solution whenever the steps
    /// suffice for one sweep per level that the cells can climb.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(depths =>
        requires
            self.well_formed(),
        ensures
            self.solved(depths@),
            ((VALUE_NESTING + 1) * self.floors().len() + 1) * self.flows().len() <= SOLVE_STEPS
                ==> forall|other: Seq<usize>| #[trigger] self.solved(other)
                    ==> at_most(depths@, other),
    ))]
    pub(crate) fn solve(&self) -> Vec<usize> {
        let mut depths = self.uniform(None);
        let mut steps = SOLVE_STEPS;
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(0 * self.flows.len() == 0) by (nonlinear_arith);
            assert(0 <= total(depths@) * self.flows.len()) by (nonlinear_arith);
        }
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                self.well_formed(),
                self.in_range(depths@),
                forall|other: Seq<usize>| #[trigger] self.solved(other) ==> at_most(depths@, other),
                steps <= SOLVE_STEPS,
                SOLVE_STEPS - steps <= total(depths@) * self.flows.len(),
            decreases steps,
        ))]
        loop {
            #[cfg(verus_keep_ghost)]
            proof_decl! {
                let ghost before = depths@;
            }
            if steps < self.flows.len() {
                #[cfg(verus_keep_ghost)]
                proof! {
                    lemma_total_bounded(before);
                    let (flows, cells) = (self.flows.len() as int, before.len() as int);
                    assert(total(before) * flows <= ((VALUE_NESTING + 1) * cells) * flows)
                        by (nonlinear_arith)
                        requires
                            total(before) <= (VALUE_NESTING + 1) * cells,
                            flows >= 0,
                    ;
                    assert(((VALUE_NESTING + 1) * cells + 1) * flows
                        == ((VALUE_NESTING + 1) * cells) * flows + flows) by (nonlinear_arith);
                }
                return self.uniform(Some(UNBOUNDED));
            }
            if !self.sweep(&mut depths, &mut steps) {
                return depths;
            }
            #[cfg(verus_keep_ghost)]
            proof! {
                lemma_total_rises(before, depths@);
                let flows = self.flows.len() as int;
                assert((total(before) + 1) * flows == total(before) * flows + flows)
                    by (nonlinear_arith);
                assert((total(before) + 1) * flows <= total(depths@) * flows) by (nonlinear_arith)
                    requires
                        total(before) + 1 <= total(depths@),
                        flows >= 0,
                ;
            }
        }
    }

    /// Raises the cells to the depth of each flow into them, once per flow; `false` if none changed.
    ///
    /// Each flow costs one of `steps`. Verified: cells only rise, never past
    /// a solution, `true` exactly when one of them rose, `false` only when
    /// every flow is satisfied, and exactly one step spent per flow.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(changed =>
        requires
            self.well_formed(),
            self.in_range(old(depths)@),
            self.flows().len() <= *old(steps),
        ensures
            *final(steps) == *old(steps) - self.flows().len(),
            self.in_range(final(depths)@),
            at_most(old(depths)@, final(depths)@),
            changed <==> exists|cell: int| 0 <= cell < final(depths)@.len()
                && old(depths)@[cell] < #[trigger] final(depths)@[cell],
            changed ==> self.flows().len() > 0,
            !changed ==> self.solved(final(depths)@),
            forall|other: Seq<usize>| #[trigger] self.solved(other) && at_most(old(depths)@, other)
                ==> at_most(final(depths)@, other),
    ))]
    fn sweep(&self, depths: &mut Vec<usize>, steps: &mut usize) -> bool {
        let mut changed = false;
        let mut index = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                self.well_formed(),
                index <= self.flows.len() <= *old(steps),
                *steps == *old(steps) - index,
                self.in_range(depths@),
                at_most(old(depths)@, depths@),
                changed <==> exists|cell: int| 0 <= cell < depths@.len()
                    && old(depths)@[cell] < #[trigger] depths@[cell],
                changed ==> index > 0,
                !changed ==> forall|earlier: int| 0 <= earlier < index
                    ==> #[trigger] satisfied(self.flows()[earlier], depths@),
                forall|other: Seq<usize>| #[trigger] self.solved(other) && at_most(old(depths)@, other)
                    ==> at_most(depths@, other),
            decreases self.flows.len() - index,
        ))]
        while index < self.flows.len() {
            let flow = self.flows[index];
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(self.flows()[index as int] == flow);
            }
            let level = solved_level(flow.from, depths.as_slice());
            if level > depths[flow.to] {
                #[cfg(verus_keep_ghost)]
                proof! {
                    assert forall|other: Seq<usize>| #[trigger] self.solved(other)
                        && at_most(depths@, other) implies level <= other[flow.to as int] by {
                        lemma_level_rises(flow.from, depths@, other);
                        assert(satisfied(self.flows()[index as int], other));
                    }
                    assert(old(depths)@[flow.to as int] <= depths@[flow.to as int]);
                }
                depths[flow.to] = level;
                changed = true;
                #[cfg(verus_keep_ghost)]
                proof! {
                    assert(old(depths)@[flow.to as int] < depths@[flow.to as int]);
                }
            }
            index += 1;
            *steps -= 1;
        }
        changed
    }

    /// The floors, or `depth` for every cell but the flat one.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(depths =>
        requires
            self.well_formed(),
            depth matches Some(level) ==> level == VALUE_NESTING + 1,
        ensures
            self.in_range(depths@),
            depth is None ==> depths@ == self.floors(),
            depth is Some ==> self.solved(depths@),
    ))]
    fn uniform(&self, depth: Option<usize>) -> Vec<usize> {
        let mut depths = Vec::with_capacity(self.floors.len());
        depths.push(0);
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(self.floors()[0] == 0);
            assert(depths@ =~= self.floors@.take(1));
        }
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                self.well_formed(),
                1 <= depths.len() <= self.floors.len(),
                depths@[0] == 0,
                depth matches Some(level) ==> level == VALUE_NESTING + 1,
                depth is None ==> depths@ == self.floors@.take(depths.len() as int),
                forall|cell: int| 0 <= cell < depths.len()
                    ==> self.floors@[cell] <= #[trigger] depths@[cell] <= VALUE_NESTING + 1,
                depth is Some ==> forall|cell: int| 0 < cell < depths.len()
                    ==> #[trigger] depths@[cell] == VALUE_NESTING + 1,
            decreases self.floors.len() - depths.len(),
        ))]
        while depths.len() < self.floors.len() {
            let floor = self.floors[depths.len()];
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(self.floors()[depths.len() as int] == floor);
            }
            depths.push(match depth {
                Some(level) => level,
                None => floor,
            });
            #[cfg(verus_keep_ghost)]
            proof! {
                if depth is None {
                    assert(depths@ =~= self.floors@.take(depths.len() as int));
                }
            }
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(self.floors@.take(self.floors.len() as int) =~= self.floors@);
            if depth is Some {
                assert forall|index: int| 0 <= index < self.flows().len()
                    implies #[trigger] satisfied(self.flows()[index], depths@) by {
                    assert(self.flows()[index].to > 0);
                    assert(depths@[self.flows()[index].to as int] == VALUE_NESTING + 1);
                }
            }
        }
        depths
    }
}

#[cfg(test)]
#[path = "flow_tests.rs"]
mod tests;
