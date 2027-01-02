//! Counters for `GET /metrics`, in the text format of Prometheus.
//!
//! The engine counts tokens and steps. Requests are counted here, because the
//! engine does not know why a request ended: an answer that ends at a stop
//! string and one whose client left are both canceled for the engine.

use std::{
    fmt::Write,
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

use crate::worker::Load;

/// How a request to one of the generating routes ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// Every answer was finished.
    Finished,
    /// The client left first.
    Canceled,
    /// The server failed.
    Failed,
    /// The request was invalid.
    Invalid,
    /// All slots and the queue were full.
    Busy,
}

impl Outcome {
    /// Every outcome, in the order of the counters.
    const ALL: [Self; 5] = [
        Self::Finished,
        Self::Canceled,
        Self::Failed,
        Self::Invalid,
        Self::Busy,
    ];

    /// Returns the outcome's label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Finished => "finished",
            Self::Canceled => "canceled",
            Self::Failed => "failed",
            Self::Invalid => "invalid",
            Self::Busy => "busy",
        }
    }
}

/// Number of measurements and their sum.
#[derive(Debug, Default)]
struct Total {
    /// Number of measurements.
    count: AtomicU64,
    /// Sum in microseconds.
    microseconds: AtomicU64,
}

impl Total {
    /// Adds one measurement.
    fn add(&self, duration: Duration) {
        let microseconds = u64::try_from(duration.as_micros()).unwrap_or(u64::MAX);
        self.count.fetch_add(1, Ordering::Relaxed);
        self.microseconds.fetch_add(microseconds, Ordering::Relaxed);
    }
}

/// Counters of the HTTP side.
#[derive(Debug, Default)]
pub struct Metrics {
    /// Requests by [`Outcome`].
    requests: [AtomicU64; Outcome::ALL.len()],
    /// Time from the arrival of a request to its first token.
    first_token: Total,
    /// Time from the arrival of a request to the end of its last answer.
    whole_request: Total,
}

impl Metrics {
    /// Counts a request that ended.
    pub fn count(&self, outcome: Outcome) {
        self.requests[outcome as usize].fetch_add(1, Ordering::Relaxed);
    }

    /// Records how long a request waited for its first token.
    pub fn first_token(&self, after: Duration) {
        self.first_token.add(after);
    }

    /// Records how long a finished request took.
    pub fn whole_request(&self, after: Duration) {
        self.whole_request.add(after);
    }

    /// Writes all metrics, together with the engine's.
    pub fn render(&self, load: &Load) -> String {
        let statistics = &load.statistics;
        let mut text = String::new();
        let counters = [
            (
                "prompt_tokens",
                "Prompt tokens computed.",
                statistics.prompt_tokens,
            ),
            (
                "reused_prompt_tokens",
                "Prompt tokens copied from another request instead of being computed.",
                statistics.reused_tokens,
            ),
            (
                "generated_tokens",
                "Tokens generated.",
                statistics.generated_tokens,
            ),
            ("engine_steps", "Steps of the engine.", statistics.steps),
            ("model_calls", "Calls of the model.", statistics.model_calls),
        ];
        for (name, help, value) in counters {
            header(&mut text, &format!("{name}_total"), "counter", help);
            line(&mut text, &format!("{name}_total"), "", value);
        }
        let name = "engine_busy_seconds_total";
        header(
            &mut text,
            name,
            "counter",
            "Time the engine spent in steps.",
        );
        line(&mut text, name, "", load.busy.as_secs_f64());
        for (name, help, value) in [
            (
                "answers_running",
                "Answers that occupy a slot.",
                load.running,
            ),
            (
                "answers_waiting",
                "Answers that wait for a slot.",
                load.waiting,
            ),
        ] {
            header(&mut text, name, "gauge", help);
            line(&mut text, name, "", value);
        }
        let name = "requests_total";
        header(
            &mut text,
            name,
            "counter",
            "Requests to the generating routes that ended.",
        );
        for outcome in Outcome::ALL {
            let labels = format!("{{outcome=\"{}\"}}", outcome.label());
            let count = self.requests[outcome as usize].load(Ordering::Relaxed);
            line(&mut text, name, &labels, count);
        }
        for (name, help, total) in [
            (
                "time_to_first_token_seconds",
                "Time from the arrival of a request to its first token.",
                &self.first_token,
            ),
            (
                "request_seconds",
                "Time from the arrival of a finished request to its end.",
                &self.whole_request,
            ),
        ] {
            header(&mut text, name, "summary", help);
            let seconds = total.microseconds.load(Ordering::Relaxed) as f64 / 1e6;
            line(&mut text, &format!("{name}_sum"), "", seconds);
            line(
                &mut text,
                &format!("{name}_count"),
                "",
                total.count.load(Ordering::Relaxed),
            );
        }
        text
    }
}

/// Writes the description of a metric.
fn header(text: &mut String, name: &str, kind: &str, help: &str) {
    // Writing to a string cannot fail.
    let _ = writeln!(text, "# HELP transformers_{name} {help}");
    let _ = writeln!(text, "# TYPE transformers_{name} {kind}");
}

/// Writes one value of a metric.
fn line(text: &mut String, name: &str, labels: &str, value: impl std::fmt::Display) {
    let _ = writeln!(text, "transformers_{name}{labels} {value}");
}

#[cfg(test)]
#[path = "metrics_tests.rs"]
mod tests;
