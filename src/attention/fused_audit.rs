//! Test-only per-thread count of attention calls that leave the matrices to the backend.
//!
//! [`super::evaluate`] reports every call it hands to the backend's own operation. Such a
//! call shows neither scores nor probabilities, so the count tells which kernel ran
//! without comparing the last bits of its output. The count is thread-local because the
//! test harness runs tests on separate threads.

use core::cell::Cell;

std::thread_local! {
    /// Calls recorded on this thread since it started.
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

/// Records one call of the backend's operation.
pub(crate) fn record() {
    CALLS.with(|calls| calls.set(calls.get() + 1));
}

/// Runs `operation` and returns its result with the number of calls it made.
pub(crate) fn count<R>(operation: impl FnOnce() -> R) -> (R, usize) {
    let before = CALLS.with(Cell::get);
    let result = operation();
    (result, CALLS.with(Cell::get) - before)
}
