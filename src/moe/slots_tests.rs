//! Checks of the way between rows grouped by expert and slots grouped by token.

use proptest::prelude::*;

use super::super::assignment::plan_expert_assignments;
use super::rows_of_assignments;

/// Two tokens with two slots each: expert 0 runs slot 1 of token 0, and so on.
#[test]
fn a_small_plan_is_inverted_by_hand() {
    // Assignments 0..4 go to experts 2, 0, 1, 2, so the rows are 1 | 2 | 0, 3.
    let plan = plan_expert_assignments(&[2, 0, 1, 2], 3).unwrap();
    assert_eq!(plan.order, [1, 2, 0, 3]);
    assert_eq!(rows_of_assignments(&plan.order), [2, 0, 1, 3]);
    assert!(rows_of_assignments(&[]).is_empty());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// Gathering by the inverse and then by the order returns every row to its place.
    #[test]
    fn both_directions_undo_each_other(
        experts in 1_i64..6,
        seeds in proptest::collection::vec(0_i64..60, 1..48),
    ) {
        // Experts that nobody chose, repeated experts, and ties all occur.
        let ids = seeds.iter().map(|seed| seed % experts).collect::<Vec<_>>();
        let order = plan_expert_assignments(&ids, experts as usize).unwrap().order;
        let inverse = rows_of_assignments(&order);
        prop_assert_eq!(inverse.len(), ids.len());
        for (assignment, &row) in inverse.iter().enumerate() {
            prop_assert_eq!(order[row], assignment);
        }
        for (row, &assignment) in order.iter().enumerate() {
            prop_assert_eq!(inverse[assignment], row);
        }
    }
}
