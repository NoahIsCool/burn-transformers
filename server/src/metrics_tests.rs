//! Tests of the metrics text.

use super::*;

/// The labels of [`Outcome::ALL`] belong to the counters they index.
#[test]
fn outcomes_index_their_counters() {
    for (index, outcome) in Outcome::ALL.into_iter().enumerate() {
        assert_eq!(outcome as usize, index);
    }
}

/// Every line is a comment or a name with a number, and every metric is described once.
#[test]
fn metrics_are_valid_text() {
    let metrics = Metrics::default();
    metrics.count(Outcome::Finished);
    metrics.count(Outcome::Finished);
    metrics.count(Outcome::Busy);
    metrics.first_token(Duration::from_millis(250));
    metrics.whole_request(Duration::from_millis(1500));
    let load = Load {
        running: 3,
        waiting: 1,
        busy: Duration::from_millis(125),
        ..Load::default()
    };
    let text = metrics.render(&load);
    let mut described = Vec::new();
    for line in text.lines() {
        if let Some(comment) = line.strip_prefix("# TYPE ") {
            let (name, kind) = comment.split_once(' ').unwrap();
            assert!(["counter", "gauge", "summary"].contains(&kind), "{line}");
            assert!(!described.contains(&name.to_owned()), "{line}");
            described.push(name.to_owned());
        } else if !line.starts_with("# HELP ") {
            let (name, value) = line.rsplit_once(' ').unwrap();
            assert!(value.parse::<f64>().is_ok(), "{line}");
            let metric = described.last().unwrap();
            assert!(name.starts_with(metric.as_str()), "{line} follows {metric}");
        }
    }
    for line in [
        "transformers_requests_total{outcome=\"finished\"} 2",
        "transformers_requests_total{outcome=\"busy\"} 1",
        "transformers_requests_total{outcome=\"failed\"} 0",
        "transformers_time_to_first_token_seconds_sum 0.25",
        "transformers_time_to_first_token_seconds_count 1",
        "transformers_request_seconds_sum 1.5",
        "transformers_answers_running 3",
        "transformers_answers_waiting 1",
        "transformers_engine_busy_seconds_total 0.125",
    ] {
        assert!(
            text.lines().any(|found| found == line),
            "{line} is missing in\n{text}"
        );
    }
}
