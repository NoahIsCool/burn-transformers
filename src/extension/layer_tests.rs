//! Tests of the states that hold several states.

use super::{super::test_support::Count, *};

/// Pairs, lists, and options pass every operation on to each state that they hold.
#[test]
fn collections_change_all_of_their_states() {
    let collected = |rows: [usize; 2]| {
        let count = || Count(rows.to_vec());
        (count(), vec![Some(count()), None, Some(count())])
    };
    let mut state = collected([3, 2]);
    state.truncate(&[1, 2]).unwrap();
    assert_eq!(state, collected([1, 2]));
    state.reorder(&[1, 0]).unwrap();
    assert_eq!(state, collected([2, 1]));
    state.reset().unwrap();
    assert_eq!(state, collected([0, 0]));
}

/// Remembers something that it cannot take back.
#[derive(Clone, Debug)]
struct Endless;

impl LayerState for Endless {
    /// Forgets everything at once.
    fn reset(&mut self) -> Result<()> {
        Ok(())
    }

    /// Is the same for every row.
    fn reorder(&mut self, _rows: &[usize]) -> Result<()> {
        Ok(())
    }
}

/// One state without a way back keeps the whole collection from going back, and is named.
#[test]
fn a_collection_goes_back_only_with_all_of_its_states() {
    let mut state = (Count(vec![3]), vec![Some(Endless)]);
    let message = state.truncate(&[2]).unwrap_err().to_string();
    for part in ["cannot forget", "`LayerState::truncate` for", "Endless"] {
        assert!(message.contains(part), "{message}");
    }
    state.reorder(&[0]).unwrap();
    state.reset().unwrap();
    assert_eq!(state.0, Count(vec![0]));
}
