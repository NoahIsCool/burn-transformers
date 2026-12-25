//! How deep values can nest while macros call each other: the cells once more per nested call.
//!
//! The analysis in `flow` keeps one cell per variable and forgets the order
//! in which statements run. A macro that hands a deeper value to itself,
//!
//! ```jinja
//! {% macro type(t) %}{{ type(t|items) if t is mapping }}{% endmacro %}
//! ```
//!
//! therefore looks as if its parameter grew without a limit. It does not: a
//! macro returns text, so the deeper `t` exists only inside the nested call,
//! and the sandbox ends the render after a few calls inside each other. Many
//! published templates print the type of a tool's parameter in this way.
//!
//! # Theory
//!
//! [`unroll`] copies every cell and flow once per *call depth*, the number of
//! macro calls around the code that runs. What a value stored at depth `d`
//! can be read as depends on what the cell stands for ([`Scope`]):
//!
//! | Cell | Read at depth |
//! |---|---|
//! | an attribute of a namespace, a `loop` (`Shared`) | every |
//! | a variable (`Variable`) | `d` and deeper, by the macros around whose call it is assigned |
//! | the value of an expression (`Local`) | `d` |
//! | an argument of a macro (`Argument`) | `d + 1`, by the macro that is called |
//!
//! A cycle through an argument then climbs from one copy to the next, once
//! per nested call, instead of climbing forever. Only a value that comes back
//! from a nested call, through a namespace or a `loop`, still grows without a
//! limit. The solution of the unrolled flows is found by the same solver.
//!
//! # Verified behavior
//!
//! Every function is checked in place by Verus (see `verus/README.md`):
//!
//! - [`unroll`] makes a copy of every cell, with its floor, and of every flow
//!   for each call depth, and passes every variable on to the deeper copies
//!   (`unrolls`), without an overflow;
//! - for every sequence of stores, each made at any of these depths and
//!   reading only what the table lets it see, no value is deeper than the
//!   solved depth of the copy it can be read from, unless that is unbounded
//!   (`lemma_no_nested_run_exceeds_the_solution`); and
//! - an expression for which [`exceeds_in_calls`] is false therefore yields
//!   no value past the nesting limit at any of these depths
//!   (`lemma_nested_values_stay_shallow`).

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

use super::flow::{Bound, Flows, exceeds, no_flows};
#[cfg(verus_keep_ghost)]
use super::flow::{Flow, VALUE_NESTING, below, initial, level_of, satisfied};

/// Who reads the values of a cell when macros call each other.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Scope {
    /// Everyone: what a namespace or a loop holds.
    Shared,
    /// The call that assigns it and the calls inside that one: a variable.
    Variable,
    /// The call that computes it: the value of an expression.
    Local,
    /// The macro that is being called: one of its arguments.
    Argument,
}

#[cfg(verus_keep_ghost)]
verus! {

/// One store of a run: the flow it took, the macro calls around it, and the value's depth.
pub(crate) struct NestedStore {
    /// Index of the flow.
    pub flow: int,
    /// Number of macro calls around the code that stores.
    pub call: int,
    /// Depth of the value.
    pub depth: nat,
}

} // verus!

#[cfg(verus_keep_ghost)]
verus! {

/// The copy of `cell` that code at call depth `call` uses; the flat cell has only one.
pub(crate) open spec fn copy_of(cell: int, scopes: Seq<Scope>, call: int) -> int {
    if cell == 0 || scopes[cell] is Shared {
        cell
    } else {
        call * scopes.len() + cell
    }
}

/// `bound` as it stands for a value of the code at call depth `call`.
pub(crate) open spec fn during(bound: Bound, scopes: Seq<Scope>, call: int) -> Bound {
    Bound { cell: copy_of(bound.cell as int, scopes, call) as usize, ..bound }
}

/// The call depth at which a value stored at depth `call` in a cell of `scope` is first read.
pub(crate) open spec fn landing(scope: Scope, call: int) -> int {
    if scope is Argument {
        call + 1
    } else {
        call
    }
}

/// Whether what is stored at call depth `from` in a cell of `scope` can be read at depth `call`.
pub(crate) open spec fn sees(scope: Scope, from: int, call: int) -> bool {
    match scope {
        Scope::Shared => true,
        Scope::Variable => from <= call,
        Scope::Local => from == call,
        Scope::Argument => from + 1 == call,
    }
}

/// The copy of `flow` for the code at call depth `call`.
pub(crate) open spec fn moved(flow: Flow, scopes: Seq<Scope>, call: int) -> Flow {
    Flow {
        from: during(flow.from, scopes, call),
        to: copy_of(flow.to as int, scopes, landing(scopes[flow.to as int], call)) as usize,
    }
}

/// The flow by which code at call depth `call` reads what `cell` held one call further out.
pub(crate) open spec fn inherited(cell: int, scopes: Seq<Scope>, call: int) -> Flow {
    Flow {
        from: Bound { cell: copy_of(cell, scopes, call - 1) as usize, less: 0, more: 0 },
        to: copy_of(cell, scopes, call) as usize,
    }
}

/// Whether `unrolled` has a copy of every cell and flow for each call depth from 0 to `calls`.
pub(crate) open spec fn unrolls(
    unrolled: Flows,
    flows: Flows,
    scopes: Seq<Scope>,
    calls: int,
) -> bool {
    &&& unrolled.well_formed()
    &&& unrolled.floors().len() == (calls + 1) * scopes.len() <= usize::MAX
    &&& forall|cell: int, call: int|
        0 <= cell < scopes.len() && 0 <= call <= calls ==> {
            &&& 0 <= #[trigger] copy_of(cell, scopes, call) < unrolled.floors().len()
            &&& unrolled.floors()[copy_of(cell, scopes, call)] == flows.floors()[cell]
        }
    &&& forall|index: int, call: int|
        0 <= index < flows.flows().len() && 0 <= call && landing(
            scopes[flows.flows()[index].to as int],
            call,
        ) <= calls ==> unrolled.flows().contains(#[trigger] moved(flows.flows()[index], scopes, call))
    &&& forall|cell: int, call: int|
        0 < cell < scopes.len() && scopes[cell] is Variable && 0 < call <= calls
            ==> unrolled.flows().contains(#[trigger] inherited(cell, scopes, call))
}

/// Deepest value that code at call depth `call` can read from `cell` after the stores `run`.
pub(crate) open spec fn seen_after(
    flows: Seq<Flow>,
    scopes: Seq<Scope>,
    start: Seq<nat>,
    run: Seq<NestedStore>,
    cell: int,
    call: int,
) -> nat
    decreases run.len(),
{
    if run.len() == 0 {
        start[cell]
    } else {
        let before = seen_after(flows, scopes, start, run.drop_last(), cell, call);
        let store = run.last();
        if flows[store.flow].to == cell && sees(scopes[cell], store.call, call) && store.depth
            > before {
            store.depth
        } else {
            before
        }
    }
}

/// Whether a value of depth `actual` agrees with `bound` for code that reads `seen` from its cell.
pub(crate) open spec fn agrees(actual: nat, bound: Bound, seen: nat) -> bool {
    bound.more > VALUE_NESTING || actual <= below(seen, bound.less as nat) + bound.more
}

/// Whether every store of `run` takes a flow with a value its bound allows at its call depth.
pub(crate) open spec fn nested_run(
    flows: Seq<Flow>,
    scopes: Seq<Scope>,
    start: Seq<nat>,
    run: Seq<NestedStore>,
    calls: int,
) -> bool
    decreases run.len(),
{
    run.len() > 0 ==> {
        let store = run.last();
        let from = flows[store.flow].from;
        &&& nested_run(flows, scopes, start, run.drop_last(), calls)
        &&& 0 <= store.flow < flows.len()
        &&& 0 <= store.call <= calls
        &&& agrees(
            store.depth,
            from,
            seen_after(flows, scopes, start, run.drop_last(), from.cell as int, store.call),
        )
    }
}

/// Every copy lies within the `calls + 1` rows of cells, and there are no more rows than copies.
proof fn lemma_copy_in_range(cell: int, scopes: Seq<Scope>, call: int, calls: int)
    requires
        0 <= cell < scopes.len(),
        0 <= call <= calls,
    ensures
        0 <= copy_of(cell, scopes, call) < (calls + 1) * scopes.len(),
        call * scopes.len() + cell < (calls + 1) * scopes.len(),
        calls + 1 <= (calls + 1) * scopes.len(),
{
    let cells = scopes.len() as int;
    assert(0 <= call * cells && call * cells + cells <= (calls + 1) * cells && cells <= (calls + 1)
        * cells && calls + 1 <= (calls + 1) * cells) by (nonlinear_arith)
        requires
            0 <= call <= calls,
            0 < cells,
    ;
}

/// What a value of depth `actual` allows its cell, once `depths` satisfies the flow that stores it.
proof fn lemma_stored_value(actual: nat, bound: Bound, seen: nat, to: int, depths: Seq<usize>)
    requires
        agrees(actual, bound, seen),
        bound.cell < depths.len(),
        depths[bound.cell as int] > VALUE_NESTING || seen <= depths[bound.cell as int],
    ensures
        level_of(bound, depths) > VALUE_NESTING || actual <= level_of(bound, depths),
{
}

/// A deeper call finds a variable at least as deep as the calls around it do.
proof fn lemma_inherits(
    unrolled: Flows,
    flows: Flows,
    scopes: Seq<Scope>,
    calls: int,
    depths: Seq<usize>,
    cell: int,
    from: int,
    call: int,
)
    requires
        unrolls(unrolled, flows, scopes, calls),
        unrolled.solved(depths),
        0 < cell < scopes.len(),
        scopes[cell] is Variable,
        0 <= from <= call <= calls,
    ensures
        depths[copy_of(cell, scopes, from)] <= depths[copy_of(cell, scopes, call)],
    decreases call,
{
    if from < call {
        lemma_inherits(unrolled, flows, scopes, calls, depths, cell, from, call - 1);
        let flow = inherited(cell, scopes, call);
        assert(unrolled.flows().contains(flow));
        let index = choose|index: int|
            0 <= index < unrolled.flows().len() && unrolled.flows()[index] == flow;
        assert(satisfied(unrolled.flows()[index], depths));
        let (outer, inner) = (copy_of(cell, scopes, call - 1), copy_of(cell, scopes, call));
        assert(0 <= outer < unrolled.floors().len() && 0 <= inner < unrolled.floors().len());
        assert(flow.from.cell == outer && flow.to == inner);
        assert(depths[outer] <= VALUE_NESTING + 1);
    }
}

/// No value a run stores is deeper than the solved depth of any copy it can be read from.
pub(crate) proof fn lemma_no_nested_run_exceeds_the_solution(
    unrolled: Flows,
    flows: Flows,
    scopes: Seq<Scope>,
    calls: int,
    depths: Seq<usize>,
    start: Seq<nat>,
    run: Seq<NestedStore>,
    cell: int,
    call: int,
)
    requires
        flows.well_formed(),
        scopes.len() == flows.floors().len(),
        unrolls(unrolled, flows, scopes, calls),
        unrolled.solved(depths),
        initial(flows.floors(), start),
        nested_run(flows.flows(), scopes, start, run, calls),
        0 <= cell < scopes.len(),
        0 <= call <= calls,
    ensures
        depths[copy_of(cell, scopes, call)] > VALUE_NESTING || seen_after(
            flows.flows(),
            scopes,
            start,
            run,
            cell,
            call,
        ) <= depths[copy_of(cell, scopes, call)],
    decreases run.len(),
{
    let here = copy_of(cell, scopes, call);
    assert(0 <= here < unrolled.floors().len());
    if run.len() == 0 {
        assert(start[cell] <= flows.floors()[cell]);
        assert(unrolled.floors()[here] <= depths[here]);
    } else {
        let store = run.last();
        let flow = flows.flows()[store.flow];
        let scope = scopes[cell];
        lemma_no_nested_run_exceeds_the_solution(
            unrolled, flows, scopes, calls, depths, start, run.drop_last(), cell, call,
        );
        if flow.to == cell && sees(scope, store.call, call) {
            let source = flow.from.cell as int;
            lemma_no_nested_run_exceeds_the_solution(
                unrolled, flows, scopes, calls, depths, start, run.drop_last(), source, store.call,
            );
            assert(0 <= copy_of(source, scopes, store.call) < unrolled.floors().len());
            let landed = landing(scope, store.call);
            assert(0 <= copy_of(cell, scopes, landed) < unrolled.floors().len());
            let copy = moved(flow, scopes, store.call);
            assert(unrolled.flows().contains(copy));
            let index = choose|index: int|
                0 <= index < unrolled.flows().len() && unrolled.flows()[index] == copy;
            assert(satisfied(unrolled.flows()[index], depths));
            let seen = seen_after(
                flows.flows(), scopes, start, run.drop_last(), source, store.call,
            );
            lemma_stored_value(store.depth, copy.from, seen, copy.to as int, depths);
            if scope is Variable {
                lemma_inherits(unrolled, flows, scopes, calls, depths, cell, store.call, call);
            }
        }
    }
}

/// An expression that exceeds the limit at no call depth never yields a deeper value.
pub(crate) proof fn lemma_nested_values_stay_shallow(
    unrolled: Flows,
    flows: Flows,
    scopes: Seq<Scope>,
    calls: int,
    depths: Seq<usize>,
    start: Seq<nat>,
    run: Seq<NestedStore>,
    bound: Bound,
    call: int,
    actual: nat,
)
    requires
        flows.well_formed(),
        scopes.len() == flows.floors().len(),
        unrolls(unrolled, flows, scopes, calls),
        unrolled.solved(depths),
        initial(flows.floors(), start),
        nested_run(flows.flows(), scopes, start, run, calls),
        bound.cell < scopes.len(),
        0 <= call <= calls,
        agrees(
            actual,
            bound,
            seen_after(flows.flows(), scopes, start, run, bound.cell as int, call),
        ),
        !exceeds_somewhere(bound, scopes, calls, depths),
    ensures
        actual <= VALUE_NESTING,
{
    let cell = bound.cell as int;
    lemma_no_nested_run_exceeds_the_solution(
        unrolled, flows, scopes, calls, depths, start, run, cell, call,
    );
    assert(0 <= copy_of(cell, scopes, call) < unrolled.floors().len());
    let copy = during(bound, scopes, call);
    let seen = seen_after(flows.flows(), scopes, start, run, cell, call);
    lemma_stored_value(actual, copy, seen, 0, depths);
    assert(level_of(during(bound, scopes, call), depths) <= VALUE_NESTING);
}

/// Whether `bound` is past the limit at some call depth from 0 to `calls`.
pub(crate) open spec fn exceeds_somewhere(
    bound: Bound,
    scopes: Seq<Scope>,
    calls: int,
    depths: Seq<usize>,
) -> bool {
    exists|call: int|
        0 <= call <= calls && level_of(#[trigger] during(bound, scopes, call), depths)
            > VALUE_NESTING
}

/// What a sequence contains it still contains with one more element, and it contains that one.
proof fn lemma_push_contains(flows: Seq<Flow>, last: Flow)
    ensures
        flows.push(last).contains(last),
        forall|flow: Flow| #[trigger] flows.contains(flow) ==> flows.push(last).contains(flow),
{
    let longer = flows.push(last);
    assert(longer[flows.len() as int] == last);
    assert forall|flow: Flow| #[trigger] flows.contains(flow) implies longer.contains(flow) by {
        let index = choose|index: int| 0 <= index < flows.len() && flows[index] == flow;
        assert(longer[index] == flow);
    }
}

} // verus!

/// The copy of `cell` that code at call depth `call` uses.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(copy =>
    requires
        cell < scopes.len(),
        call * scopes.len() + cell <= usize::MAX,
    ensures
        copy == copy_of(cell as int, scopes@, call as int),
))]
fn copied_cell(cell: usize, scopes: &[Scope], call: usize) -> usize {
    if cell == 0 || matches!(scopes[cell], Scope::Shared) {
        return cell;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(call * scopes.len() <= call * scopes.len() + cell);
    }
    call * scopes.len() + cell
}

/// `bound` as it stands for a value of the code at call depth `call`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(copy =>
    requires
        bound.cell < scopes.len(),
        call * scopes.len() + bound.cell <= usize::MAX,
    ensures
        copy == during(bound, scopes@, call as int),
))]
pub(super) fn copied_bound(bound: Bound, scopes: &[Scope], call: usize) -> Bound {
    Bound {
        cell: copied_cell(bound.cell, scopes, call),
        less: bound.less,
        more: bound.more,
    }
}

/// Whether a value bounded by `bound` may nest too deeply at any call depth from 0 to `calls`.
///
/// `depths` is the solution of the [`unroll`]ed flows. Verified: exactly when
/// one of the bound's copies exceeds the limit.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(deep =>
    requires
        bound.cell < scopes.len(),
        depths.len() == (calls + 1) * scopes.len(),
    ensures
        deep == exceeds_somewhere(bound, scopes@, calls as int, depths@),
))]
pub(crate) fn exceeds_in_calls(
    bound: Bound,
    scopes: &[Scope],
    calls: usize,
    depths: &[usize],
) -> bool {
    let mut call = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            bound.cell < scopes.len(),
            depths.len() == (calls + 1) * scopes.len(),
            call <= calls,
            forall|earlier: int| 0 <= earlier < call ==> level_of(
                #[trigger] during(bound, scopes@, earlier),
                depths@,
            ) <= VALUE_NESTING,
        decreases calls - call,
    ))]
    loop {
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_copy_in_range(bound.cell as int, scopes@, call as int, calls as int);
        }
        if exceeds(copied_bound(bound, scopes, call), depths) {
            return true;
        }
        if call == calls {
            return false;
        }
        call += 1;
    }
}

/// The cells and flows of `flows` once for each call depth from 0 to `calls`.
///
/// `scopes` tells who reads each cell. `None` if the copies could not be
/// numbered. Verified: `unrolls`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(unrolled =>
    requires
        flows.well_formed(),
        scopes.len() == flows.floors().len(),
    ensures
        match unrolled {
            Some(unrolled) => unrolls(unrolled, *flows, scopes@, calls as int),
            None => (calls + 1) * scopes.len() > usize::MAX,
        },
))]
pub(crate) fn unroll(flows: &Flows, scopes: &[Scope], calls: usize) -> Option<Flows> {
    let copies = calls.checked_add(1);
    #[cfg(verus_keep_ghost)]
    proof! {
        if calls == usize::MAX {
            let cells = scopes.len() as int;
            assert((calls + 1) * cells >= calls + 1) by (nonlinear_arith)
                requires
                    cells >= 1,
            ;
        }
    }
    let copies = copies?;
    copies.checked_mul(scopes.len())?;
    let mut unrolled = copied_cells(flows, scopes, calls);
    let mut call = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            flows.well_formed(),
            scopes.len() == flows.floors().len(),
            (calls + 1) * scopes.len() <= usize::MAX,
            call <= calls,
            unrolled.well_formed(),
            unrolled.floors().len() == (calls + 1) * scopes.len(),
            forall|cell: int, call: int| 0 <= cell < scopes.len() && 0 <= call <= calls ==> {
                &&& 0 <= #[trigger] copy_of(cell, scopes@, call) < unrolled.floors().len()
                &&& unrolled.floors()[copy_of(cell, scopes@, call)] == flows.floors()[cell]
            },
            forall|index: int, earlier: int| 0 <= index < flows.flows().len() && 0 <= earlier < call
                && landing(scopes[flows.flows()[index].to as int], earlier) <= calls
                ==> unrolled.flows().contains(#[trigger] moved(flows.flows()[index], scopes@, earlier)),
            forall|cell: int, earlier: int| 0 < cell < scopes.len() && scopes[cell] is Variable
                && 0 < earlier <= call
                ==> unrolled.flows().contains(#[trigger] inherited(cell, scopes@, earlier)),
        decreases calls - call,
    ))]
    loop {
        move_flows(&mut unrolled, flows, scopes, call, calls);
        if call == calls {
            return Some(unrolled);
        }
        call += 1;
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_copy_in_range(0, scopes@, call as int, calls as int);
            let cells = scopes.len() as int;
            assert((call + 1) * cells <= (calls + 1) * cells) by (nonlinear_arith)
                requires
                    0 <= call <= calls,
                    0 <= cells,
            ;
        }
        pass_on(&mut unrolled, scopes, call);
    }
}

/// The cells of `flows` once for each call depth from 0 to `calls`, without a flow.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(copies =>
    requires
        flows.well_formed(),
        scopes.len() == flows.floors().len(),
        (calls + 1) * scopes.len() <= usize::MAX,
    ensures
        copies.well_formed(),
        copies.floors().len() == (calls + 1) * scopes.len(),
        copies.flows().len() == 0,
        forall|cell: int, call: int| 0 <= cell < scopes.len() && 0 <= call <= calls ==> {
            &&& 0 <= #[trigger] copy_of(cell, scopes@, call) < copies.floors().len()
            &&& copies.floors()[copy_of(cell, scopes@, call)] == flows.floors()[cell]
        },
))]
fn copied_cells(flows: &Flows, scopes: &[Scope], calls: usize) -> Flows {
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_copy_in_range(0, scopes@, calls as int, calls as int);
        assert(0int % scopes.len() as int == 0);
    }
    let cells = scopes.len();
    let total = (calls + 1) * cells;
    // The flat cell comes with the empty graph.
    let mut copies = no_flows();
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            flows.well_formed(),
            cells == scopes.len(),
            cells == flows.floors().len(),
            total == (calls + 1) * cells,
            copies.well_formed(),
            copies.floors().len() <= total,
            copies.flows().len() == 0,
            forall|index: int| 0 <= index < copies.floors().len()
                ==> #[trigger] copies.floors()[index] == flows.floors()[index % cells as int],
        decreases total - copies.floors().len(),
    ))]
    while copies.cells() < total {
        let cell = copies.cells() % cells;
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(flows.floors()[cell as int] <= VALUE_NESTING);
        }
        copies.cell(flows.floor(cell));
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|cell: int, call: int| 0 <= cell < scopes.len() && 0 <= call <= calls implies {
            &&& 0 <= #[trigger] copy_of(cell, scopes@, call) < copies.floors().len()
            &&& copies.floors()[copy_of(cell, scopes@, call)] == flows.floors()[cell]
        } by {
            lemma_copy_in_range(cell, scopes@, call, calls as int);
            let index = copy_of(cell, scopes@, call);
            assert(copies.floors()[index] == flows.floors()[index % cells as int]);
            vstd::arithmetic::div_mod::lemma_small_mod(cell as nat, cells as nat);
            vstd::arithmetic::div_mod::lemma_mod_multiples_vanish(call, cell, cells as int);
            assert(cells as int * call == call * cells as int) by (nonlinear_arith);
        }
    }
    copies
}

/// Lets code at call depth `call` read every variable of the calls around it.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        old(unrolled).well_formed(),
        0 < call < usize::MAX,
        (call + 1) * scopes.len() <= old(unrolled).floors().len() <= usize::MAX,
    ensures
        final(unrolled).well_formed(),
        final(unrolled).floors() == old(unrolled).floors(),
        forall|flow: Flow| #[trigger] old(unrolled).flows().contains(flow)
            ==> final(unrolled).flows().contains(flow),
        forall|cell: int| 0 < cell < scopes.len() && scopes[cell] is Variable
            ==> final(unrolled).flows().contains(#[trigger] inherited(cell, scopes@, call as int)),
))]
fn pass_on(unrolled: &mut Flows, scopes: &[Scope], call: usize) {
    let mut cell = 1;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            unrolled.well_formed(),
            unrolled.floors() == old(unrolled).floors(),
            unrolled.floors().len() <= usize::MAX,
            (call + 1) * scopes.len() <= unrolled.floors().len(),
            0 < call < usize::MAX,
            1 <= cell,
            forall|flow: Flow| #[trigger] old(unrolled).flows().contains(flow)
                ==> unrolled.flows().contains(flow),
            forall|earlier: int| 0 < earlier < cell && earlier < scopes.len()
                && scopes[earlier] is Variable
                ==> unrolled.flows().contains(#[trigger] inherited(earlier, scopes@, call as int)),
        decreases scopes.len() - cell,
    ))]
    while cell < scopes.len() {
        if matches!(scopes[cell], Scope::Variable) {
            #[cfg(verus_keep_ghost)]
            proof! {
                lemma_copy_in_range(cell as int, scopes@, call as int, call as int);
                lemma_copy_in_range(cell as int, scopes@, call - 1, call as int);
                let flow = inherited(cell as int, scopes@, call as int);
                lemma_push_contains(unrolled.flows(), flow);
            }
            let from = Bound {
                cell: copied_cell(cell, scopes, call - 1),
                less: 0,
                more: 0,
            };
            unrolled.flow(from, copied_cell(cell, scopes, call));
        }
        cell += 1;
    }
}

/// Records what the code at call depth `call` can store.
///
/// The arguments of the deepest calls reach no macro.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        old(unrolled).well_formed(),
        old(unrolled).floors().len() == (calls + 1) * scopes.len(),
        flows.well_formed(),
        scopes.len() == flows.floors().len(),
        call <= calls,
        (calls + 1) * scopes.len() <= usize::MAX,
    ensures
        final(unrolled).well_formed(),
        final(unrolled).floors() == old(unrolled).floors(),
        forall|flow: Flow| #[trigger] old(unrolled).flows().contains(flow)
            ==> final(unrolled).flows().contains(flow),
        forall|index: int| 0 <= index < flows.flows().len()
            && landing(scopes[flows.flows()[index].to as int], call as int) <= calls
            ==> final(unrolled).flows().contains(
                #[trigger] moved(flows.flows()[index], scopes@, call as int)),
))]
fn move_flows(unrolled: &mut Flows, flows: &Flows, scopes: &[Scope], call: usize, calls: usize) {
    let recorded = flows.recorded();
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            recorded@ == flows.flows(),
            unrolled.well_formed(),
            unrolled.floors() == old(unrolled).floors(),
            unrolled.floors().len() == (calls + 1) * scopes.len(),
            flows.well_formed(),
            scopes.len() == flows.floors().len(),
            call <= calls,
            (calls + 1) * scopes.len() <= usize::MAX,
            forall|flow: Flow| #[trigger] old(unrolled).flows().contains(flow)
                ==> unrolled.flows().contains(flow),
            forall|earlier: int| 0 <= earlier < index && earlier < flows.flows().len()
                && landing(scopes[flows.flows()[earlier].to as int], call as int) <= calls
                ==> unrolled.flows().contains(
                    #[trigger] moved(flows.flows()[earlier], scopes@, call as int)),
        decreases recorded.len() - index,
    ))]
    while index < recorded.len() {
        let flow = recorded[index];
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(flows.flows()[index as int] == flow);
            lemma_copy_in_range(flow.from.cell as int, scopes@, call as int, calls as int);
        }
        let landed = if matches!(scopes[flow.to], Scope::Argument) {
            call + 1
        } else {
            call
        };
        if landed <= calls {
            #[cfg(verus_keep_ghost)]
            proof! {
                lemma_copy_in_range(flow.to as int, scopes@, landed as int, calls as int);
                lemma_push_contains(unrolled.flows(), moved(flow, scopes@, call as int));
            }
            unrolled.flow(
                copied_bound(flow.from, scopes, call),
                copied_cell(flow.to, scopes, landed),
            );
        }
        index += 1;
    }
}

#[cfg(test)]
#[path = "calls_tests.rs"]
mod tests;
