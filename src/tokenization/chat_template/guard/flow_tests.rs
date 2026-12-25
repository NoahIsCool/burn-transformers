//! Tests of the nesting constraints and their solution.

use proptest::prelude::*;

use super::*;

/// The bound of whatever `cell` holds.
fn held(cell: usize) -> Bound {
    Bound {
        cell,
        less: 0,
        more: 0,
    }
}

/// Depth of a value taken through `bound` when the cells hold `depths`.
fn moved(bound: Bound, depths: &[u64]) -> u64 {
    depths[bound.cell].saturating_sub(bound.less as u64) + bound.more as u64
}

/// Opening and wrapping cancel out where levels remain, and stop at nothing and at the limit.
#[test]
fn bounds_move_by_whole_levels() {
    let bound = held(3);
    assert_eq!(inner(wrapped(bound, 2)), wrapped(bound, 1));
    assert_eq!(opened(wrapped(bound, 2), 2), bound);
    assert_eq!(
        opened(wrapped(bound, 2), 5),
        Bound {
            cell: 3,
            less: 3,
            more: 0
        }
    );
    // What was opened first does not come back.
    assert_eq!(
        wrapped(inner(bound), 1),
        Bound {
            cell: 3,
            less: 1,
            more: 1
        }
    );
    assert_eq!(wrapped(FLAT, VALUE_NESTING).more, VALUE_NESTING);
    for unknown in [
        wrapped(FLAT, VALUE_NESTING + 1),
        wrapped(FLAT, usize::MAX),
        wrapped(wrapped(FLAT, VALUE_NESTING), 1),
        inner(wrapped(FLAT, usize::MAX)),
    ] {
        assert_eq!(unknown.more, UNBOUNDED);
        assert!(exceeds(unknown, &[0]));
    }
}

/// A value that is only copied stays as deep as it was; one that is wrapped each time has no bound.
#[test]
fn cycles_are_bounded_unless_they_add_a_level() {
    let solve = |build: &dyn Fn(&mut Flows, usize, usize)| {
        let mut flows = no_flows();
        let (x, y) = (flows.cell(5), flows.cell(0));
        build(&mut flows, x, y);
        let depths = flows.solve();
        (depths[x], depths[y])
    };
    let (copied, _) = solve(&|flows, x, y| {
        flows.flow(held(x), y);
        flows.flow(held(y), x);
    });
    assert_eq!(copied, 5);
    let opened_again = solve(&|flows, x, y| {
        flows.flow(wrapped(held(x), 3), y);
        flows.flow(opened(held(y), 3), x);
    });
    assert_eq!(opened_again, (5, 8));
    let grown = solve(&|flows, x, y| {
        flows.flow(wrapped(held(x), 2), y);
        flows.flow(inner(held(y)), x);
    });
    assert_eq!(grown, (UNBOUNDED, UNBOUNDED));
    // A cell that nothing deep flows into is unaffected.
    let apart = solve(&|flows, x, _| flows.flow(wrapped(held(x), 1), x));
    assert_eq!(apart, (UNBOUNDED, 0));
}

/// Joining two bounds of one cell keeps the wider one instead of a new cell.
#[test]
fn joins_reuse_a_bound_that_covers_both() {
    let mut flows = no_flows();
    let (x, y) = (flows.cell(1), flows.cell(2));
    let wide = wrapped(held(x), 1);
    assert_eq!(flows.join(held(x), wide), wide);
    assert_eq!(flows.join(wide, held(x)), wide);
    assert_eq!(flows.join(FLAT, held(y)), held(y));
    assert_eq!(flows.join(wrapped(FLAT, 1), wide), wide);
    let unknown = wrapped(FLAT, usize::MAX);
    assert_eq!(flows.join(wide, unknown), unknown);
    assert_eq!(flows.floors.len(), 3);
    // Neither covers the other here.
    let both = flows.join(wide, held(y));
    assert_eq!(both, held(3));
    assert_eq!(flows.solve()[3], 2);
}

/// Too many flows for the budget of steps are answered with "unbounded", quickly.
#[test]
fn exhausted_steps_claim_nothing() {
    // Each sweep moves the depth by one cell only, because the flows are recorded back to front.
    let chain = |length: usize| {
        let mut flows = no_flows();
        let cells = (0..=length).map(|_| flows.cell(0)).collect::<Vec<_>>();
        for pair in cells.windows(2).rev() {
            flows.flow(held(pair[0]), pair[1]);
        }
        flows.flow(wrapped(FLAT, 7), cells[0]);
        let depths = flows.solve();
        (depths[0], depths[cells[length]])
    };
    assert_eq!(chain(1_000), (0, 7));
    assert_eq!(chain(4_000), (0, UNBOUNDED));
}

prop_compose! {
    /// A bound of one of `cells` cells.
    fn any_bound(cells: usize)(
        cell in 0..cells,
        less in 0usize..4,
        more in prop_oneof![9 => 0usize..4, 1 => Just(UNBOUNDED)],
    ) -> Bound {
        Bound { cell, less, more }
    }
}

prop_compose! {
    /// Up to seven cells with their floors, and flows between them.
    fn any_graph()(floors in prop::collection::vec(0usize..12, 1..7))(
        flows in prop::collection::vec(
            (any_bound(floors.len() + 1), 1..=floors.len()),
            0..14,
        ),
        floors in Just(floors),
    ) -> (Vec<usize>, Vec<(Bound, usize)>) {
        (floors, flows)
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    /// The solution is the least one: what a plain iteration without a ceiling converges to.
    #[test]
    fn solutions_are_least(graph in any_graph()) {
        let (floors, edges) = graph;
        let mut flows = no_flows();
        let mut expected = vec![0u64];
        for &floor in &floors {
            flows.cell(floor);
            expected.push(floor as u64);
        }
        for &(from, to) in &edges {
            flows.flow(from, to);
        }
        // After this many sweeps every cell on or behind a growing cycle is past the limit.
        // Such a cell counts as unbounded, so taking items out of it does not help.
        for _ in 0..(VALUE_NESTING + 8) * expected.len() {
            for &(from, to) in &edges {
                let level = match moved(from, &expected) {
                    level if level < UNBOUNDED as u64 => level,
                    _ => 100_000,
                };
                expected[to] = expected[to].max(level);
            }
        }
        let depths = flows.solve();
        for (cell, (&solved, &least)) in depths.iter().zip(&expected).enumerate() {
            prop_assert_eq!(
                solved as u64,
                least.min(UNBOUNDED as u64),
                "cell {} of {:?} {:?}", cell, floors, edges
            );
        }
    }

    /// Whatever order a run takes the flows in, no cell holds more than its solution.
    #[test]
    fn no_run_exceeds_the_solution(
        graph in any_graph(),
        run in prop::collection::vec(any::<prop::sample::Index>(), 0..200),
    ) {
        let (floors, edges) = graph;
        let mut flows = no_flows();
        let mut holds = vec![0u64];
        for &floor in &floors {
            flows.cell(floor);
            holds.push(floor as u64);
        }
        for &(from, to) in &edges {
            flows.flow(from, to);
        }
        let depths = flows.solve();
        if !edges.is_empty() {
            for step in run {
                let (from, to) = edges[step.index(edges.len())];
                holds[to] = holds[to].max(moved(from, &holds));
            }
        }
        for (cell, &depth) in depths.iter().enumerate() {
            prop_assert!(
                exceeds(held(cell), &depths) || holds[cell] <= depth as u64,
                "cell {} holds {} levels, not {}", cell, holds[cell], depth
            );
        }
    }
}
