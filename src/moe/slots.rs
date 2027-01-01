//! Where the rows of a dispatch belong in the `[token, slot]` layout.
//!
//! Dispatch evaluates one expert after the other, so row `r` of its results belongs
//! to assignment `order[r] = token * K + slot` (see [`super::assignment`]). Whoever
//! looks at a token wants its `K` slots side by side instead. The inverse permutation
//! gives both directions as gathers, which copy every value bit for bit:
//!
//! ```text
//! slots[a] = rows[inverse[a]]        rows[r] = slots[order[r]]
//! ```

/// Returns the row that holds each assignment, so that `inverse[order[r]] == r`.
///
/// `order` lists every assignment `0..order.len()` exactly once, as the order of an
/// [`ExpertAssignmentPlan`](super::assignment::ExpertAssignmentPlan) does.
pub(super) fn rows_of_assignments(order: &[usize]) -> Vec<usize> {
    let mut inverse = vec![0; order.len()];
    for (row, &assignment) in order.iter().enumerate() {
        inverse[assignment] = row;
    }
    inverse
}

#[cfg(test)]
#[path = "slots_tests.rs"]
mod tests;
