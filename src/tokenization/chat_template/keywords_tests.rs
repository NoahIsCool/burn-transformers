//! Tests of the pass that finds conditional keyword-argument values.

use proptest::prelude::*;

use super::*;

/// The items of a tag written one character per item: `( [ ) , i w =` and `.` for anything else.
fn items(tag: &str) -> Vec<Item> {
    tag.chars()
        .map(|character| match character {
            '(' => Item::Parenthesis,
            '[' => Item::Bracket,
            ')' | ']' => Item::Close,
            ',' => Item::Comma,
            'i' => Item::If,
            'w' => Item::Word,
            '=' => Item::Assign,
            _ => Item::Other,
        })
        .collect()
}

/// The conditional values of a tag as pairs of their first item and the item after their last.
fn values(tag: &str) -> Vec<(usize, usize)> {
    conditional_ends(&items(tag))
        .into_iter()
        .enumerate()
        .filter(|&(_, end)| end > 0)
        .collect()
}

/// The end of the value that starts at item `first` if it is conditional, found by reading only that value.
///
/// This is how the rewrite worked before: correct, but quadratic in the length of a tag.
fn end_by_reading_the_value(items: &[Item], first: usize) -> usize {
    let mut depth = 0;
    let mut conditional = false;
    let mut end = first;
    for item in &items[first..] {
        match item {
            Item::Parenthesis | Item::Bracket => depth += 1,
            Item::Close | Item::Comma if depth == 0 => break,
            Item::Close => depth -= 1,
            Item::If if depth == 0 => conditional = true,
            _ => {}
        }
        end += 1;
    }
    if conditional { end } else { 0 }
}

/// Reference for [`conditional_ends`]: every value read on its own.
fn reference(items: &[Item]) -> Vec<usize> {
    let mut brackets = Vec::new();
    let mut ends = vec![0; items.len() + 1];
    for (position, item) in items.iter().enumerate() {
        match item {
            Item::Parenthesis => brackets.push(true),
            Item::Bracket => brackets.push(false),
            Item::Close => {
                brackets.pop();
            }
            Item::Assign
                if brackets.last() == Some(&true)
                    && position > 0
                    && matches!(items[position - 1], Item::Word | Item::If) =>
            {
                ends[position + 1] = end_by_reading_the_value(items, position + 1);
            }
            _ => {}
        }
    }
    ends
}

/// A value is found with its own `if` only, up to its own end.
#[test]
fn values_with_an_if_of_their_own_are_found() {
    let cases: [(&str, &[(usize, usize)]); 16] = [
        ("", &[]),
        ("w(w=w)", &[]),
        ("w(w=wiw.w)", &[(4, 9)]),
        ("w(w=wiw,w=w)", &[(4, 7)]),
        // The conditional may be the second argument, or both may be.
        ("w(w=w,w=wiw)", &[(8, 11)]),
        ("w(w=wiw,w=wiw)", &[(4, 7), (10, 13)]),
        // An `if` inside brackets belongs to what the brackets hold.
        ("w(w=(wiw))", &[]),
        ("w(w=[wiw],w)", &[]),
        ("w(w=[w]iw)", &[(4, 9)]),
        // A value inside a value: each has its own `if`.
        ("w(w=w(w=wiw)iw)", &[(4, 14), (8, 11)]),
        ("w(w=w(w=w)iw)", &[(4, 12)]),
        ("w(w=w(w=wiw))", &[(8, 11)]),
        // Not a keyword argument: brackets, no word, or no call.
        ("w[w=wiw]", &[]),
        ("w(.=wiw)", &[]),
        ("w=wiw", &[]),
        // Two values with one end, as `f(a=b=c if d)`.
        ("w(w=w=wiw)", &[(4, 9), (6, 9)]),
    ];
    for (tag, expected) in cases {
        assert_eq!(values(tag), expected, "{tag}");
    }
}

/// Unmatched brackets and tags that end early do not confuse the pass.
#[test]
fn broken_tags_are_read_to_their_end() {
    // The closing bracket ends the value whatever its kind.
    assert_eq!(values("w(w=wiw]w=w"), [(4, 7)]);
    // A value that never closes ends with the tag.
    assert_eq!(values("w(w=wiw"), [(4, 7)]);
    assert_eq!(values("w(w=w([w=wiw"), []);
    // A stray closing bracket closes nothing, and an empty value has no `if`.
    assert_eq!(values(")))w(w=wiw)"), [(7, 10)]);
    assert_eq!(values("w(w="), []);
    assert_eq!(values("w(w=,i)"), []);
}

/// Hundreds of thousands of open values take no longer than as many closed ones.
///
/// Reading each value on its own took over a minute for the first two tags.
#[test]
fn long_chains_and_deep_nests_take_linear_time() {
    /// How many values stand in one tag.
    const VALUES: usize = 200_000;
    let chained = format!("w({}wi", "w=".repeat(VALUES));
    assert_eq!(values(&chained).len(), VALUES);
    let nested = format!("{}wi{}", "w(w=".repeat(VALUES), "i)".repeat(VALUES));
    assert_eq!(values(&nested).len(), VALUES);
    // Every `if` meets all the values an earlier one marked.
    let marked = format!("w({}w{}", "w=".repeat(VALUES), "i".repeat(VALUES));
    assert_eq!(values(&marked).len(), VALUES);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4096))]

    /// The single pass finds exactly what reading every value on its own finds.
    #[test]
    fn the_pass_agrees_with_reading_every_value(tag in "[(\\[),iw=.]{0,48}") {
        let items = items(&tag);
        prop_assert_eq!(conditional_ends(&items), reference(&items));
    }

    /// The same for tags that are mostly nested keyword arguments.
    #[test]
    fn the_pass_agrees_on_nested_calls(parts in prop::collection::vec(
        prop::sample::select(vec!["w(w=", "w=", "wiw", ")", ",", "[", "w", "i"]), 0..40,
    )) {
        let items = items(&parts.concat());
        prop_assert_eq!(conditional_ends(&items), reference(&items));
    }
}
