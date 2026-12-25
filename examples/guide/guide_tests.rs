//! Trains the guide's model once and checks the book's main claims about it.

use std::sync::{Mutex, MutexGuard, PoisonError};

use transformers::{
    SplitMix64, attention::AttentionPrecisionMode, intervention::Hooks,
    models::custom::ModularCausalLm,
};

use super::*;
use crate::{
    data::{MAX_PERIOD, MIN_PERIOD, RepeatedBatch, TOKENS, VOCABULARY},
    generate::continuations,
    inspect::{attention_patterns, head_scores},
    intervene::{ablated_loss, patch_copied_token},
    probe::accuracies,
    training::{TrainingConfig, evaluate, held_out, train},
};

/// Keeps tests that draw weights from running at the same time.
///
/// The backend has one random generator for the whole program. A second test would take
/// numbers out of the seeded sequence, and the guide's model would start from other weights.
fn drawing_alone() -> MutexGuard<'static, ()> {
    /// Held by the one test that may draw. A failed test releases it as well.
    static GENERATOR: Mutex<()> = Mutex::new(());
    GENERATOR.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Every row repeats a segment of distinct tokens whose length is its recorded period.
#[test]
fn sequences_repeat_distinct_tokens_with_their_period() {
    let batch = RepeatedBatch::sample(200, &mut SplitMix64::new(3));
    for (row, &period) in batch.rows.iter().zip(&batch.periods) {
        assert_eq!(row.len(), TOKENS + 1);
        assert!((MIN_PERIOD..=MAX_PERIOD).contains(&period));
        let mut segment = row[..period].to_vec();
        segment.sort_unstable();
        segment.dedup();
        assert_eq!(segment.len(), period);
        assert!(
            segment
                .iter()
                .all(|&id| (0..VOCABULARY as i32).contains(&id))
        );
        assert!((period..=TOKENS).all(|position| row[position] == row[position - period]));
    }
}

/// Inputs and targets are the same rows shifted by one, and the mask starts at the second copy.
#[test]
fn targets_shift_by_one_and_the_mask_marks_copyable_tokens() {
    let device = Default::default();
    let batch = RepeatedBatch::sample(3, &mut SplitMix64::new(4));
    let input = batch
        .input::<Cpu>(&device)
        .token_ids
        .into_data()
        .to_vec::<i32>()
        .unwrap();
    let targets = batch
        .targets::<Cpu>(&device)
        .into_data()
        .to_vec::<i32>()
        .unwrap();
    let repeats = batch
        .repeats::<Cpu>(&device)
        .into_data()
        .to_vec::<f32>()
        .unwrap();
    for (row, &period) in batch.periods.iter().enumerate() {
        for position in 0..TOKENS {
            let index = row * TOKENS + position;
            assert_eq!(input[index], batch.rows[row][position]);
            assert_eq!(targets[index], batch.rows[row][position + 1]);
            assert_eq!(repeats[index] == 1.0, position >= period);
        }
    }
}

/// A model that has never run is saved with its own weights, although Burn draws them late.
#[test]
fn an_unused_model_is_saved_with_its_own_weights() {
    let _alone = drawing_alone();
    let device = Default::default();
    let model = ModularCausalLm::<Cpu>::init(model::architecture(), &device)
        .unwrap()
        .with_attention_precision(AttentionPrecisionMode::EagerFp32Softmax);
    let directory = tempfile::tempdir().unwrap();
    model::save(&model, directory.path()).unwrap();
    let reloaded = model::load::<Cpu>(directory.path(), &device).unwrap();
    let batch = held_out();
    let losses = |model| evaluate(model, &batch, &mut Hooks::new(), &device).unwrap();
    let (saved, loaded) = (losses(&model), losses(&reloaded));
    assert_eq!(saved.first_copy, loaded.first_copy);
    assert_eq!(saved.repeats, loaded.repeats);
}

/// The trained model copies through the two-step circuit, survives a save, and generates.
#[test]
fn trained_model_shows_the_induction_circuit_the_book_describes() {
    let _alone = drawing_alone();
    let device = Default::default();
    let mut curve = Vec::new();
    let config = TrainingConfig::default();
    let trained = train::<Autodiff<Cpu>>(&config, &device, |_, losses| curve.push(losses)).unwrap();
    let directory = tempfile::tempdir().unwrap();
    model::save(&trained, directory.path()).unwrap();
    let model = model::load::<Cpu>(directory.path(), &device).unwrap();

    // Reloading reproduces the last reported losses, so the record is complete.
    let last = curve.last().unwrap();
    let losses = evaluate(&model, &held_out(), &mut Hooks::new(), &device).unwrap();
    assert!((losses.repeats - last.repeats).abs() < 1e-4);

    // It starts at chance everywhere and ends far below chance only on repeats.
    let chance = (VOCABULARY as f32).ln();
    assert!((curve[0].repeats - chance).abs() < 0.1);
    assert!(losses.repeats < 0.5, "{losses:?}");
    assert!(losses.first_copy > chance - 0.1, "{losses:?}");

    // Copying appears suddenly: little progress until step 150, most of it by step 250.
    let (before, after) = (curve[3].repeats, curve[5].repeats);
    assert!(before > 3.0 && after < 1.0, "{before} then {after}");

    // Block 0 looks one token back; block 1 looks at the token to copy.
    let batch = held_out();
    let patterns = attention_patterns(&model, &batch, &device).unwrap();
    for scores in head_scores(&patterns, &batch, &device).unwrap() {
        if scores.head.0 == 0 {
            assert!(scores.previous_token > 5.0 * scores.induction, "{scores:?}");
        } else {
            assert!(scores.induction > 0.4, "{scores:?}");
            assert!(scores.previous_token < 0.05, "{scores:?}");
        }
    }

    // Every head matters, and removing either half of the circuit is worse than guessing.
    for block in 0..2 {
        for head in 0..2 {
            let loss = ablated_loss(&model, &[(block, head)], &device).unwrap();
            assert!(loss > 0.8, "L{block}H{head}: {loss}");
        }
        let loss = ablated_loss(&model, &[(block, 0), (block, 1)], &device).unwrap();
        assert!(loss > chance, "block {block}: {loss}");
    }
    let patching = patch_copied_token(&model, &device).unwrap();
    assert_eq!(
        (patching.clean, patching.corrupted, patching.patched),
        (14, 50, 14)
    );

    // Block 0 adds the previous token to each position, and block 1 the next one.
    let table = accuracies::<Autodiff<Cpu>>(&model, &device).unwrap();
    let [embedding, first, second] = &table[..] else {
        panic!("one row per probed point: {table:?}")
    };
    assert!(embedding[0] < 0.1 && embedding[1] > 0.9 && embedding[2] < 0.1);
    assert!(first[0] > 0.8 && first[1] > 0.9 && first[2] < 0.1);
    assert!(second[0] > 0.7 && second[1] > 0.7 && second[2] > 0.9);

    let batch = RepeatedBatch::sample(16, &mut SplitMix64::new(5));
    let pairs = continuations(&model, &batch, &device).unwrap();
    let correct = pairs
        .iter()
        .flat_map(|(expected, generated)| expected.iter().zip(generated))
        .filter(|(expected, generated)| expected == generated)
        .count();
    assert!(
        correct * 10 > pairs.len() * 16 * 8,
        "{correct} of {} tokens",
        pairs.len() * 16
    );

    // `save` stores the architecture of the model it is given, not always the guide's.
    let mut spec = model::architecture();
    spec.layers.truncate(1);
    let smaller = model::init::<Cpu>(spec.clone(), &device).unwrap();
    model::save(&smaller, directory.path()).unwrap();
    let reloaded = model::load::<Cpu>(directory.path(), &device).unwrap();
    assert_eq!(*reloaded.spec(), spec);
}
