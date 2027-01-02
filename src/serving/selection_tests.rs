//! Joint token choice against one processor per request.

use proptest::prelude::*;

use super::*;
use crate::serving::test_support::{TestBackend, cases_or, settings};

/// Vocabulary of the made-up scores.
const VOCABULARY: usize = 16;

/// Turns host values into `[rows, VOCABULARY]` scores.
fn scores(values: &[f32]) -> Tensor<TestBackend, 2> {
    let shape = [values.len() / VOCABULARY, VOCABULARY];
    Tensor::from_data(TensorData::new(values.to_vec(), shape), &Default::default())
}

/// Creates the choosers of several requests with one prompt each.
fn choosers(requests: &[(GenerationConfig, Vec<u32>)]) -> Vec<Chooser<TestBackend>> {
    requests
        .iter()
        .map(|(config, prompt)| {
            Chooser::new(config.clone(), VOCABULARY, prompt, &Default::default()).unwrap()
        })
        .collect()
}

/// The choice of one request as `generate_causal` makes it.
struct Reference {
    /// Processor with its own random stream.
    processor: LogitsProcessor<TestBackend>,
    /// Tokens of the request.
    history: TokenHistory<TestBackend>,
    /// Stopping rules.
    tracker: GenerationTracker,
}

impl Reference {
    /// Prepares the reference of one request.
    fn new((config, prompt): &(GenerationConfig, Vec<u32>)) -> Self {
        let device = Default::default();
        let lengths = [prompt.len()];
        Self {
            processor: LogitsProcessor::new(config.clone(), VOCABULARY, &device).unwrap(),
            history: TokenHistory::from_token_rows(
                config,
                VOCABULARY,
                &[prompt.as_slice()],
                &lengths,
                &device,
            )
            .unwrap(),
            tracker: GenerationTracker::new(config.clone(), VOCABULARY, 1).unwrap(),
        }
    }

    /// Chooses the next token from one row of scores.
    fn choose(&mut self, row: &[f32]) -> Chosen {
        let processed = self
            .processor
            .process_with_history(scores(row), &self.history)
            .unwrap();
        let selection = self.processor.select_with_log_probs(processed).unwrap();
        let (tokens, log_probabilities) = read_token_selection(selection, VOCABULARY).unwrap();
        self.history.record(&tokens, &[true]).unwrap();
        let step = self.tracker.generated(0).unwrap().len();
        Chosen {
            step,
            token_id: tokens[0],
            log_probability: log_probabilities[0],
            finish_reason: self.tracker.push(0, tokens[0]).unwrap().cloned(),
        }
    }
}

proptest! {
    #![proptest_config(cases_or(200))]

    /// Any mixture of settings, calls, and rows gives every request its own choice.
    #[test]
    fn requests_choose_together_as_they_choose_alone(
        requests in prop::collection::vec(
            (settings(VOCABULARY as u32), prop::collection::vec(0..VOCABULARY as u32, 1..=6)),
            1..=5,
        ),
        steps in prop::collection::vec(
            // Scores of ten rows, and in which row each request finds its own.
            (
                prop::collection::vec(-4.0..4.0_f32, 10 * VOCABULARY),
                prop::sample::subsequence((0..10_usize).collect::<Vec<_>>(), 5),
                1..=9_usize,
            ),
            1..=6,
        ),
    ) {
        let mut references: Vec<_> = requests.iter().map(Reference::new).collect();
        let mut together = choosers(&requests);
        for (values, rows, split) in steps {
            // The ten rows belong to two model calls of `split` and `10 - split` rows.
            let calls = [
                scores(&values[..split * VOCABULARY]),
                scores(&values[split * VOCABULARY..]),
            ];
            let rows = &rows[..together.len()];
            let places: Vec<_> = rows
                .iter()
                .map(|&row| if row < split { (0, row) } else { (1, row - split) })
                .collect();
            let chosen = choose(&calls, &places, &mut together).unwrap();
            let mut finished = Vec::new();
            for (index, result) in chosen.into_iter().enumerate() {
                let row = &values[rows[index] * VOCABULARY..][..VOCABULARY];
                let expected = references[index].choose(row);
                let result = result.unwrap();
                prop_assert!(
                    (result.log_probability - expected.log_probability).abs() < 1e-6,
                    "{result:?} instead of {expected:?}"
                );
                let result = Chosen { log_probability: expected.log_probability, ..result };
                prop_assert_eq!(&result, &expected);
                finished.push(expected.finish_reason.is_some());
            }
            // Finished requests leave, as in the engine.
            let mut keep = finished.iter().map(|&finished| !finished);
            references.retain(|_| keep.next().unwrap());
            let mut keep = finished.iter().map(|&finished| !finished);
            together.retain(|_| keep.next().unwrap());
            if together.is_empty() {
                break;
            }
        }
    }
}

/// Requests share a batch exactly when the same arithmetic applies to their rows.
#[test]
fn equal_arithmetic_shares_a_batch() {
    let greedy = GenerationConfig::default();
    let sampled = GenerationConfig {
        strategy: SamplingStrategy::Sample,
        ..Default::default()
    };
    let groups = |configs: &[GenerationConfig]| {
        let requests: Vec<_> = configs
            .iter()
            .map(|config| (config.clone(), vec![1]))
            .collect();
        batches(&choosers(&requests))
    };
    // Seeds, limits, and stopping rules do not concern the arithmetic, and
    // greedy selection ignores temperature and truncation.
    assert_eq!(
        groups(&[
            greedy.clone(),
            sampled.clone(),
            GenerationConfig {
                temperature: 0.5,
                top_k: Some(3),
                max_new_tokens: 9,
                ..greedy.clone()
            },
            GenerationConfig {
                seed: 7,
                eos_token_ids: vec![2],
                stop_sequences: vec![vec![1, 2]],
                ..sampled.clone()
            },
        ]),
        [vec![0, 2], vec![1, 3]]
    );
    // Every control of the distribution separates sampled requests.
    let separate = [
        sampled.clone(),
        GenerationConfig {
            temperature: 0.5,
            ..sampled.clone()
        },
        GenerationConfig {
            top_k: Some(3),
            ..sampled.clone()
        },
        GenerationConfig {
            top_p: Some(0.5),
            ..sampled.clone()
        },
        GenerationConfig {
            min_p: Some(0.5),
            ..sampled.clone()
        },
        GenerationConfig {
            logit_bias: [(3, 1.0)].into(),
            ..sampled.clone()
        },
    ];
    assert_eq!(groups(&separate).len(), separate.len());
    // Whatever looks at earlier tokens keeps a request apart, even from its twin.
    for config in [
        GenerationConfig {
            repetition_penalty: 1.1,
            ..greedy.clone()
        },
        GenerationConfig {
            presence_penalty: 0.1,
            ..greedy.clone()
        },
        GenerationConfig {
            frequency_penalty: 0.1,
            ..greedy.clone()
        },
        GenerationConfig {
            no_repeat_ngram_size: 2,
            ..greedy.clone()
        },
        GenerationConfig {
            min_new_tokens: 2,
            eos_token_ids: vec![1],
            ..greedy.clone()
        },
    ] {
        assert_eq!(groups(&[config.clone(), config]), [[0], [1]]);
    }
    // Without an EOS token there is nothing to suppress.
    let minimum = GenerationConfig {
        min_new_tokens: 2,
        ..greedy
    };
    assert_eq!(groups(&[minimum.clone(), minimum]), [[0, 1]]);
}

/// A non-finite score ends only the request that would have chosen it.
#[test]
fn a_bad_row_fails_alone() {
    let requests = vec![(GenerationConfig::default(), vec![1]); 3];
    let mut choosers = choosers(&requests);
    let mut values = vec![0.0; 3 * VOCABULARY];
    values[5] = 2.0;
    values[VOCABULARY..2 * VOCABULARY].fill(f32::NAN);
    values[2 * VOCABULARY + 7] = 2.0;
    let results = choose(&[scores(&values)], &[(0, 0), (0, 1), (0, 2)], &mut choosers).unwrap();
    assert_eq!(results[0].as_ref().unwrap().token_id, 5);
    let error = results[1].as_ref().unwrap_err().to_string();
    assert!(error.contains("non-finite log probability"), "{error}");
    assert_eq!(results[2].as_ref().unwrap().token_id, 7);
}

/// Rows of several calls arrive in the order asked for.
#[test]
fn rows_are_gathered_from_every_call() {
    let first: Vec<f32> = (0..3 * VOCABULARY).map(|value| value as f32).collect();
    let second: Vec<f32> = first.iter().map(|value| value + 1000.0).collect();
    let calls = [scores(&first), scores(&second)];
    for rows in [
        vec![(0, 0)],
        vec![(0, 1), (0, 2)],
        vec![(0, 0), (0, 2)],
        vec![(0, 0), (0, 1), (0, 2), (1, 1)],
        vec![(0, 2), (1, 0), (1, 2)],
    ] {
        let expected: Vec<f32> = rows
            .iter()
            .flat_map(|&(call, row)| {
                [&first, &second][call][row * VOCABULARY..][..VOCABULARY].to_vec()
            })
            .collect();
        let gathered = gather(&calls, &rows);
        assert_eq!(gathered.dims(), [rows.len(), VOCABULARY]);
        assert_eq!(gathered.into_data().to_vec::<f32>().unwrap(), expected);
    }
}

/// A step in which no token is due reads nothing.
#[test]
fn nothing_due_chooses_nothing() {
    let results = choose::<TestBackend>(&[], &[], &mut []).unwrap();
    assert!(results.is_empty());
}

/// Settings the vocabulary cannot satisfy and foreign prompt tokens are refused.
#[test]
fn invalid_requests_have_no_chooser() {
    let device = Default::default();
    let invalid = GenerationConfig {
        top_k: Some(VOCABULARY + 1),
        ..Default::default()
    };
    assert!(Chooser::<TestBackend>::new(invalid, VOCABULARY, &[1], &device).is_err());
    let penalized = GenerationConfig {
        repetition_penalty: 1.2,
        ..Default::default()
    };
    let outside = VOCABULARY as u32;
    assert!(Chooser::<TestBackend>::new(penalized, VOCABULARY, &[outside], &device).is_err());
}
