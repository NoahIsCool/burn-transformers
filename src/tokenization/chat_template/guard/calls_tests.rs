//! Tests of the cells and flows told apart by call depth.

use proptest::prelude::*;

use super::{
    super::flow::{FLAT, Flow, VALUE_NESTING},
    *,
};

/// The bound of whatever `cell` holds, inside `more` containers.
fn held(cell: usize, more: usize) -> Bound {
    Bound {
        cell,
        less: 0,
        more,
    }
}

/// Whether the values of `bound` exceed the limit when calls nest up to `calls` deep.
fn deep(flows: &Flows, scopes: &[Scope], calls: usize, bound: Bound) -> bool {
    let unrolled = unroll(flows, scopes, calls).unwrap();
    exceeds_in_calls(bound, scopes, calls, &unrolled.solve())
}

/// A macro that hands its parameter to itself inside `more` new containers.
fn recursive_macro(more: usize) -> (Flows, [Scope; 3]) {
    let mut flows = no_flows();
    let parameter = flows.cell(136);
    let argument = flows.cell(0);
    flows.flow(held(argument, 0), parameter);
    flows.flow(held(parameter, more), argument);
    (flows, [Scope::Local, Scope::Variable, Scope::Argument])
}

/// An argument grows once per nested call, so its depth ends with the calls.
#[test]
fn arguments_grow_with_each_nested_call_only() {
    let (flows, scopes) = recursive_macro(7);
    assert!(exceeds(held(1, 0), &flows.solve()));
    // 136 + 7 * 10 levels, and 208 are allowed.
    assert!(!deep(&flows, &scopes, 10, held(1, 0)));
    assert!(!deep(&flows, &scopes, 10, held(1, 2)));
    assert!(deep(&flows, &scopes, 10, held(1, 3)));
    assert!(deep(&flows, &scopes, 11, held(1, 0)));
    // Without a nested call only the top level runs.
    assert!(!deep(&flows, &scopes, 0, held(1, 72)));
    assert!(deep(&flows, &scopes, 0, held(1, 73)));
}

/// What a namespace holds comes back from a nested call, so it still grows without a limit.
#[test]
fn shared_cells_lead_back_to_the_outermost_call() {
    let (mut flows, _) = recursive_macro(1);
    let attribute = flows.cell(0);
    flows.flow(held(1, 0), attribute);
    let scopes = [
        Scope::Local,
        Scope::Variable,
        Scope::Argument,
        Scope::Shared,
    ];
    assert!(!deep(&flows, &scopes, 10, held(attribute, 0)));
    flows.flow(held(attribute, 0), 1);
    assert!(deep(&flows, &scopes, 10, held(attribute, 0)));
    assert!(deep(&flows, &scopes, 10, held(1, 0)));
}

/// A macro reads the variables of the calls around it, but not the results of their expressions.
#[test]
fn only_variables_are_read_by_nested_calls() {
    let mut flows = no_flows();
    let (variable, value) = (flows.cell(3), flows.cell(5));
    let scopes = [Scope::Local, Scope::Variable, Scope::Local];
    let unrolled = unroll(&flows, &scopes, 2).unwrap();
    assert_eq!(unrolled.cells(), 9);
    let copies = |cell| [0, 1, 2].map(|call| copied_cell(cell, &scopes, call));
    assert_eq!(copies(0), [0, 0, 0]);
    assert_eq!(copies(variable), [1, 4, 7]);
    assert_eq!(copies(value), [2, 5, 8]);
    for (call, copy) in copies(value).into_iter().enumerate() {
        assert_eq!(unrolled.floor(copy), 5);
        assert_eq!(unrolled.floor(copies(variable)[call]), 3);
    }
    let passed_on = |from: usize, to: usize| Flow {
        from: held(from, 0),
        to,
    };
    assert_eq!(unrolled.recorded(), [passed_on(1, 4), passed_on(4, 7)]);
}

/// More copies than can be numbered are refused rather than mixed up.
#[test]
fn copies_that_cannot_be_numbered_are_refused() {
    let mut flows = no_flows();
    flows.cell(0);
    let scopes = [Scope::Local; 2];
    assert!(unroll(&flows, &scopes, usize::MAX).is_none());
    assert!(unroll(&flows, &scopes, usize::MAX / 2).is_none());
}

prop_compose! {
    /// Up to six cells with their floors and scopes, and flows between them.
    fn any_calls()(
        cells in prop::collection::vec(
            (
                0usize..12,
                prop::sample::select(vec![
                    Scope::Shared,
                    Scope::Variable,
                    Scope::Local,
                    Scope::Argument,
                ]),
            ),
            1..6,
        ),
    )(
        edges in prop::collection::vec(
            (0..=cells.len(), 0usize..3, 0usize..4, 1..=cells.len()),
            0..12,
        ),
        cells in Just(cells),
    ) -> (Vec<(usize, Scope)>, Vec<(usize, usize, usize, usize)>) {
        (cells, edges)
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    /// Whatever nested calls store, in any order, no reader finds more than the solution allows.
    ///
    /// The run keeps every stored value with the call depth it was stored at
    /// and looks each read up in that list, which shares nothing with the copies.
    #[test]
    fn no_nested_run_exceeds_the_solution(
        graph in any_calls(),
        calls in 0usize..5,
        run in prop::collection::vec((any::<prop::sample::Index>(), 0usize..5), 0..200),
    ) {
        let (cells, edges) = graph;
        let mut flows = no_flows();
        let mut scopes = vec![Scope::Local];
        for &(floor, scope) in &cells {
            flows.cell(floor);
            scopes.push(scope);
        }
        let edges = edges
            .into_iter()
            .map(|(cell, less, more, to)| (Bound { cell, less, more }, to))
            .collect::<Vec<_>>();
        for &(from, to) in &edges {
            flows.flow(from, to);
        }
        let mut stored = Vec::<(usize, usize, u64)>::new();
        let read = |stored: &[(usize, usize, u64)], bound: Bound, call: usize| {
            let seen = stored
                .iter()
                .filter(|&&(cell, from, _)| {
                    cell == bound.cell
                        && match scopes[cell] {
                            Scope::Shared => true,
                            Scope::Variable => from <= call,
                            Scope::Local => from == call,
                            Scope::Argument => from + 1 == call,
                        }
                })
                .map(|&(_, _, depth)| depth)
                .chain([flows.floor(bound.cell) as u64])
                .max()
                .unwrap_or(0);
            seen.saturating_sub(bound.less as u64) + bound.more as u64
        };
        if !edges.is_empty() {
            for (step, call) in run {
                let (from, to) = edges[step.index(edges.len())];
                if call <= calls {
                    let depth = read(&stored, from, call);
                    stored.push((to, call, depth));
                }
            }
        }
        let unrolled = unroll(&flows, &scopes, calls).unwrap();
        let depths = unrolled.solve();
        for cell in 0..scopes.len() {
            for call in 0..=calls {
                let solved = depths[copied_cell(cell, &scopes, call)];
                let seen = read(&stored, held(cell, 0), call);
                prop_assert!(
                    solved > VALUE_NESTING || seen <= solved as u64,
                    "cell {} at depth {} shows {} levels, not {}", cell, call, seen, solved
                );
            }
            // Calls only ever tell values apart: the flat solution is never lower.
            let flat = exceeds(held(cell, 0), &flows.solve());
            prop_assert!(flat || !exceeds_in_calls(held(cell, 0), &scopes, calls, &depths));
        }
        prop_assert_eq!(depths[0], 0);
        prop_assert!(!exceeds_in_calls(FLAT, &scopes, calls, &depths));
    }
}
