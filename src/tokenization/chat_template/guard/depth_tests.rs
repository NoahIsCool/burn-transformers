//! Stack-weight tests: exact limits, saturation, and open statements against a plain model.

use proptest::prelude::*;

use super::*;

/// Every statement kind once.
const STATEMENTS: [Statement; 9] = [
    Statement::For,
    Statement::If,
    Statement::With,
    Statement::Set,
    Statement::Macro,
    Statement::Call,
    Statement::Filter,
    Statement::AutoEscape,
    Statement::Block,
];

/// The limit itself is accepted and one byte more is not, on either side of a construct.
#[test]
fn the_limit_is_inclusive() {
    assert_eq!(entered(0, STACK_LIMIT), Some(STACK_LIMIT));
    assert_eq!(entered(1, STACK_LIMIT), None);
    assert_eq!(entered(STACK_LIMIT, 0), Some(STACK_LIMIT));
    assert_eq!(entered(STACK_LIMIT + 1, 0), None);
    assert_eq!(entered(usize::MAX, usize::MAX), None);
    let rest = STACK_LIMIT - LINK;
    assert_eq!(joined(0, rest, LINK, 0, BRACKET), Some(STACK_LIMIT));
    assert_eq!(joined(1, rest, LINK, 0, BRACKET), None);
    assert_eq!(joined(0, 0, LINK, rest, LINK), Some(STACK_LIMIT));
    assert_eq!(joined(0, 0, LINK, rest + 1, LINK), None);
    assert_eq!(joined(0, 5, 1, 2, 2), Some(6));
    assert_eq!(joined(0, usize::MAX, 1, 0, 0), None);
}

/// Token weights add up exactly and stop just past the limit instead of overflowing.
#[test]
fn token_weights_saturate_past_the_limit() {
    assert_eq!(total_weight(&[]), 0);
    assert_eq!(
        total_weight(&[BRACKET, LINK, TOKEN]),
        BRACKET + LINK + TOKEN
    );
    assert_eq!(total_weight(&[STACK_LIMIT]), STACK_LIMIT);
    assert_eq!(total_weight(&[STACK_LIMIT, 1]), STACK_LIMIT + 1);
    assert_eq!(total_weight(&[usize::MAX, usize::MAX]), STACK_LIMIT + 1);
}

/// An end tag releases what its statement and its branches added, and only if it matches.
#[test]
fn statements_release_exactly_their_own_weight() {
    let mut blocks = no_open_blocks();
    assert!(blocks.extend(BRANCH), "nothing to extend");
    assert_eq!(blocks.used(), 0);
    assert!(blocks.open(Statement::For, STATEMENT));
    assert!(blocks.open(Statement::If, STATEMENT));
    assert!(blocks.extend(BRANCH) && blocks.extend(BRANCH));
    assert_eq!(blocks.used(), 2 * STATEMENT + 2 * BRANCH);
    assert!(blocks.contains(Statement::If) && !blocks.contains(Statement::Block));
    blocks.close(Statement::For);
    assert_eq!(blocks.used(), 2 * STATEMENT + 2 * BRANCH, "mismatched");
    blocks.close(Statement::If);
    assert_eq!(blocks.used(), STATEMENT);
    blocks.close(Statement::For);
    blocks.close(Statement::For);
    assert_eq!(blocks, no_open_blocks());
    // A statement or branch that does not fit changes nothing.
    assert!(blocks.open(Statement::Block, STACK_LIMIT));
    assert!(!blocks.open(Statement::If, 1) && !blocks.extend(1));
    assert_eq!(blocks.used(), STACK_LIMIT);
    blocks.close(Statement::Block);
    assert_eq!(blocks.used(), 0);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Any sequence of tags leaves the counter equal to a plain list of the open statements.
    #[test]
    fn open_statements_match_a_plain_model(
        steps in prop::collection::vec((0_usize..3, 0..STATEMENTS.len(), 0_usize..200_000), 0..60)
    ) {
        let mut blocks = no_open_blocks();
        let mut model: Vec<(Statement, usize)> = Vec::new();
        for (step, kind, weight) in steps {
            let kind = STATEMENTS[kind];
            let total = |model: &[(Statement, usize)]| model.iter().map(|open| open.1).sum::<usize>();
            let fits = total(&model) + weight <= STACK_LIMIT;
            match step {
                0 => {
                    prop_assert_eq!(blocks.open(kind, weight), fits);
                    if fits {
                        model.push((kind, weight));
                    }
                }
                1 => {
                    prop_assert_eq!(blocks.extend(weight), fits || model.is_empty());
                    if let Some(open) = model.last_mut().filter(|_| fits) {
                        open.1 += weight;
                    }
                }
                _ => {
                    blocks.close(kind);
                    if model.last().is_some_and(|open| open.0 == kind) {
                        model.pop();
                    }
                }
            }
            prop_assert_eq!(blocks.used(), total(&model));
            for kind in STATEMENTS {
                prop_assert_eq!(blocks.contains(kind), model.iter().any(|open| open.0 == kind));
            }
        }
    }
}
