//! The books of a sequence: which cached tokens it accepts and which columns it gives them.

use burn::backend::Flex;

use super::*;

/// Deterministic F32 CPU backend.
type Cpu = Flex<f32, i32>;

/// Opens the books of `plan`.
fn open(plan: &SequencePlan) -> Sequence<Cpu> {
    Sequence::open(plan).unwrap()
}

/// Describes a pass by its mask; every row keeps all its columns as slots.
fn masked(valid: &[bool], lengths: &[usize]) -> PassLayout<Cpu> {
    PassLayout::masked(valid, lengths, &Default::default()).unwrap()
}

/// Runs one pass from its first column to its last.
fn pass(sequence: &mut Sequence<Cpu>, layout: &PassLayout<Cpu>) -> Result<()> {
    sequence.begin(layout)?;
    sequence.advance(layout.columns())
}

/// Reads the first `positions` entries of every row's column table.
fn table(sequence: &Sequence<Cpu>, positions: usize) -> Option<Vec<i32>> {
    let columns = sequence.key_columns(&Default::default())?;
    let rows = columns.dims()[0];
    let columns = columns.clone().slice([0..rows, 0..positions]);
    Some(columns.into_data().to_vec().unwrap())
}

/// Returns the message of a refused pass.
fn refusal(result: Result<()>) -> String {
    result.unwrap_err().to_string()
}

/// Without padding, positions are columns and no table is needed.
#[test]
fn unpadded_sequences_need_no_table() {
    let mut sequence = open(&SequencePlan::new(6));
    pass(&mut sequence, &PassLayout::dense(4, &[0, 0])).unwrap();
    pass(&mut sequence, &PassLayout::dense(1, &[4, 4])).unwrap();
    assert_eq!(
        (sequence.start(), sequence.offset(), sequence.limit()),
        (0, 5, 6)
    );
    assert_eq!(table(&sequence, 5), None);
}

/// Padding in any pass shifts later positions of its row, and the table is corrected.
#[test]
fn tables_follow_padding_of_every_pass() {
    let mut sequence = open(&SequencePlan::new(8));
    // Row 0 is `[pad, a, b]`.
    pass(
        &mut sequence,
        &masked(&[false, true, true, true, true, true], &[0, 0]),
    )
    .unwrap();
    assert_eq!(table(&sequence, 3).unwrap(), [1, 2, 3, 0, 1, 2]);
    // One token per column is what the table predicted, so it is not built again.
    let known = sequence.table.get().unwrap().host.clone();
    pass(&mut sequence, &PassLayout::dense(1, &[2, 3])).unwrap();
    assert_eq!(sequence.table.get().unwrap().host, known);
    assert_eq!(table(&sequence, 4).unwrap(), [1, 2, 3, 4, 0, 1, 2, 3]);
    // Row 1 pauses for one column; its next token lies one column further on.
    pass(&mut sequence, &masked(&[true, false], &[3, 4])).unwrap();
    assert_eq!(table(&sequence, 4).unwrap(), [1, 2, 3, 4, 0, 1, 2, 3]);
    pass(&mut sequence, &PassLayout::dense(2, &[4, 4])).unwrap();
    assert_eq!(
        table(&sequence, 6).unwrap(),
        [1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 5, 6]
    );
}

/// A table grows with the sequence and stays right beyond its first width.
#[test]
fn tables_grow_with_the_sequence() {
    let mut sequence = open(&SequencePlan::new(100));
    pass(&mut sequence, &masked(&[false, true], &[0])).unwrap();
    for cached in 1..80 {
        pass(&mut sequence, &PassLayout::dense(1, &[cached])).unwrap();
        let columns = table(&sequence, cached + 1).unwrap();
        let expected: Vec<i32> = (1..).take(cached + 1).collect();
        assert_eq!(columns, expected);
    }
}

/// A cache that holds tokens before the first pass must be declared, with its padding.
#[test]
fn cached_prompts_are_declared_in_the_plan() {
    let undeclared = refusal(open(&SequencePlan::new(9)).begin(&PassLayout::dense(1, &[3, 3])));
    assert!(
        undeclared.contains("holds 3 tokens of row 0"),
        "{undeclared}"
    );
    assert!(undeclared.contains("SequencePlan::after"), "{undeclared}");

    let mut continued = open(&SequencePlan::new(9).after(3));
    assert_eq!((continued.start(), continued.offset()), (3, 3));
    pass(&mut continued, &PassLayout::dense(1, &[3, 3])).unwrap();
    assert_eq!(table(&continued, 4), None);

    let prompt = [false, true, true, true, true, true];
    let plan = SequencePlan::new(9).after_prompt(&prompt, 2).unwrap();
    let mut padded = open(&plan);
    assert_eq!(padded.start(), 3);
    pass(&mut padded, &PassLayout::dense(1, &[2, 3])).unwrap();
    assert_eq!(table(&padded, 3).unwrap(), [1, 2, 3, 0, 1, 2]);
    // The wrong half of a declared prompt is still a wrong prompt.
    let error = refusal(open(&plan).begin(&PassLayout::dense(1, &[3, 3])));
    assert!(
        error.contains("row 0") && error.contains("plan says 2"),
        "{error}"
    );
}

/// Malformed prompts and plans that are too short for them are errors.
#[test]
fn inconsistent_plans_are_errors() {
    let plan = SequencePlan::new(9);
    for (valid, batch) in [(&[true; 3][..], 2), (&[][..], 1), (&[true][..], 0)] {
        let error = plan.clone().after_prompt(valid, batch).unwrap_err();
        assert!(matches!(error, Error::Shape { .. }), "{error}");
    }
    let error = Sequence::<Cpu>::open(&SequencePlan::new(2).after(3))
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("more than the planned 2"),
        "{error}"
    );
    assert!(Sequence::<Cpu>::open(&SequencePlan::new(3).after(3)).is_ok());
    // The latest description of the cached columns counts.
    let plan = plan.after_prompt(&[false, true], 1).unwrap().after(2);
    assert_eq!(plan, SequencePlan::new(9).after(2));
}

/// A pass between the hooked ones, a truncated cache, or other rows are all noticed.
#[test]
fn passes_must_continue_the_recorded_tokens() {
    let mut sequence = open(&SequencePlan::new(9));
    pass(&mut sequence, &PassLayout::dense(2, &[0, 0])).unwrap();
    for (cached, reason) in [([2, 3], "row 1"), ([1, 2], "row 0")] {
        let error = refusal(sequence.begin(&PassLayout::dense(1, &cached)));
        assert!(error.contains(reason), "{error}");
        assert!(error.contains("account for 2"), "{error}");
    }
    let error = refusal(sequence.begin(&PassLayout::dense(1, &[2])));
    assert!(
        error.contains("1 rows cannot continue a sequence of 2"),
        "{error}"
    );
    let error = refusal(open(&SequencePlan::new(9)).begin(&PassLayout::dense(1, &[])));
    assert!(error.contains("at least one row"), "{error}");
    // None of the refusals changed the books.
    pass(&mut sequence, &PassLayout::dense(1, &[2, 2])).unwrap();
    assert_eq!(sequence.offset(), 3);
}

/// Neither passes nor skipped columns may exceed the plan, whatever their size.
#[test]
fn sequences_end_at_the_planned_column() {
    let mut sequence = open(&SequencePlan::new(4));
    sequence.advance(2).unwrap();
    assert!(refusal(sequence.advance(3)).contains("exceeds the planned 4"));
    assert!(refusal(sequence.advance(usize::MAX)).contains("exceeds the planned 4"));
    assert!(refusal(sequence.begin(&PassLayout::dense(3, &[0]))).contains("exceeds"));
    // Skipped columns hold no token, so the cache is still empty after them.
    pass(&mut sequence, &PassLayout::dense(2, &[0])).unwrap();
    assert_eq!(table(&sequence, 2).unwrap(), [2, 3]);
}
