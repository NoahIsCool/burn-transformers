//! A real model behind the server.
//!
//! All other tests serve tiny random models. These two need a real one, so they
//! are ignored by default:
//!
//! ```text
//! TRANSFORMERS_SERVER_MODEL=/path/to/model \
//! TRANSFORMERS_SERVER_REFERENCE_DIR=/path/to/reference-bundle \
//! cargo test --release --manifest-path server/Cargo.toml --test real_model -- \
//!   --ignored --nocapture --test-threads 1
//! ```
//!
//! - `TRANSFORMERS_SERVER_MODEL` is what the command line takes: a folder, a
//!   GGUF file, or the name of a model in the Hugging Face cache.
//! - `TRANSFORMERS_SERVER_OPTIONS` holds more of the command line, such as
//!   `--backend metal --dtype f16 --slots 16`.
//! - `TRANSFORMERS_SERVER_REFERENCE_DIR` is a bundle that
//!   `scripts/generate_causal_lm_reference.py` wrote for the same weights. Only
//!   [`answers_match_the_reference`] needs it.
//! - `TRANSFORMERS_SERVER_TOLERANCE` is the number `τ` below.
//!
//! # What must agree
//!
//! A row of a batch is not rounded like a row alone, so two right answers may
//! differ in the last digits of their scores, and in a token where the best
//! scores are almost equal. Let `τ` be the largest accepted difference between
//! the logits of two evaluations of the same text. The log probability of a
//! token is its logit minus the `log ∑ exp` of all logits. Each of the two
//! changes by at most `τ`, so the log probability changes by at most `2τ`.
//!
//! The same is true of the tokens `a` and `b` with which two greedy answers
//! part. If their logits are `x` and `y`, then `y_b ≥ y_a ≥ x_a - τ`, and
//! `y_b ≤ x_b + τ ≤ x_a + τ`. So the log probabilities of two answers must
//! agree within `2τ` up to and including the first token that differs. Later
//! tokens continue different texts and are not compared.
//!
//! The best token of a reference must be the server's if its logit leads by
//! more than `2τ`.
//!
//! In F32, `τ` is `1e-3`, as in the library's own gates for real checkpoints
//! (`RELEASE_GATES.md`). Half precision has no measured default, so `τ` must be
//! set there, and it must be set for CUDA GPUs that round the inputs of F32
//! products to TF32, which need more than the default. Both tests print the
//! largest difference that they find.

use std::{env, fs, net::SocketAddr, path::Path, time::Instant};

use clap::Parser;
use serde_json::{Value, json};
use tokio::{
    net::TcpListener,
    sync::oneshot,
    task::{JoinHandle, JoinSet, spawn_blocking},
};
use transformers_server::{Options, ServerError, Service, options::Precision};

#[path = "support/client.rs"]
mod client;

/// The tolerance `τ` in F32; see the module documentation.
const F32_TOLERANCE: f64 = 1e-3;

/// New tokens of every answer that is compared with itself.
const TOKENS: usize = 64;

/// How often every prompt is sent while others run.
const ROUNDS: usize = 3;

/// Fewest steps of a reference that must lead by more than `2τ`.
const DECISIVE_STEPS: usize = 2;

/// Texts to continue. Two of them begin alike.
const PROMPTS: [&str; 5] = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Rotary position embeddings encode relative distance because",
    "Rotary position embeddings encode relative distance, but learned ones",
    "The clockmaker lived between two rivers. In spring, when the snow of the mountains came \
     down as water, both of them rose, and nobody could visit him for weeks. That was when he \
     did his best work. His clocks were known in every town along the coast, and",
];

/// A server in this process.
struct Server {
    /// Where it listens.
    address: SocketAddr,
    /// Tells it to stop.
    stop: oneshot::Sender<()>,
    /// Ends when it has stopped.
    task: JoinHandle<Result<(), ServerError>>,
}

impl Server {
    /// Serves on a free port.
    async fn start(service: Service) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (stop, stopped) = oneshot::channel();
        let stopped = async {
            let _ = stopped.await;
        };
        Self {
            address,
            stop,
            task: tokio::spawn(service.serve(listener, stopped, client::PATIENCE)),
        }
    }

    /// Stops it, which must not fail.
    async fn end(self) {
        self.stop.send(()).unwrap();
        self.task.await.unwrap().unwrap();
    }
}

/// Loads the model that the environment names, and returns it with `τ`.
async fn load() -> (Service, f64) {
    let load = || {
        let model = env::var("TRANSFORMERS_SERVER_MODEL");
        let model = model.expect("TRANSFORMERS_SERVER_MODEL must name a model");
        let options = env::var("TRANSFORMERS_SERVER_OPTIONS").unwrap_or_default();
        let arguments = ["transformers-server", &model].into_iter();
        let options = Options::parse_from(arguments.chain(options.split_whitespace()));
        let tolerance = match env::var("TRANSFORMERS_SERVER_TOLERANCE") {
            Ok(tolerance) => tolerance.parse().expect("the tolerance is a number"),
            Err(_) if options.dtype == Precision::F32 => F32_TOLERANCE,
            Err(_) => panic!("only F32 has a default for TRANSFORMERS_SERVER_TOLERANCE"),
        };
        (Service::start(&options, None).unwrap(), tolerance)
    };
    spawn_blocking(load).await.unwrap()
}

/// Asks for a greedy answer of `count` tokens.
///
/// Returns the text and the log probability of each. The penalties are named
/// because the model's own defaults may contain some.
async fn ask(address: SocketAddr, prompt: Value, count: usize) -> Vec<(String, f64)> {
    let body = json!({
        "prompt": prompt, "max_tokens": count, "ignore_eos": true, "temperature": 0,
        "repetition_penalty": 1, "presence_penalty": 0, "frequency_penalty": 0,
        "logprobs": 0, "stream": true,
    });
    let reply = client::post(address, "/v1/completions", &body).await;
    if reply.status != 200 {
        panic!("{}", reply.whole().await);
    }
    let mut answer = Vec::new();
    for event in reply.events().await {
        let report = &event["choices"][0]["logprobs"];
        let texts = report["tokens"].as_array().into_iter().flatten();
        let values = report["token_logprobs"].as_array().into_iter().flatten();
        answer.extend(texts.zip(values).map(|(text, value)| {
            let text = text.as_str().expect("the text of a token");
            (text.to_owned(), value.as_f64().expect("a finite number"))
        }));
    }
    assert_eq!(answer.len(), count, "tokens of the answer");
    answer
}

/// Compares two greedy answers up to and including the first different token.
///
/// Returns how many tokens that are, and the largest difference between the
/// log probabilities.
fn compare(one: &[(String, f64)], other: &[(String, f64)]) -> (usize, f64) {
    let same = one
        .iter()
        .zip(other)
        .take_while(|(one, other)| one.0 == other.0);
    let compared = (same.count() + 1).min(one.len());
    let differences = one
        .iter()
        .zip(other)
        .map(|(one, other)| (one.1 - other.1).abs());
    (compared, differences.take(compared).fold(0.0, f64::max))
}

/// An answer does not depend on what else the server does.
///
/// Every prompt is first answered alone. Then all are sent several times at the
/// same moment, so that they share model calls and the beginnings of prompts,
/// and wait for each other.
#[tokio::test]
#[ignore = "needs a real model in TRANSFORMERS_SERVER_MODEL"]
async fn answers_do_not_depend_on_other_requests() {
    let (service, tolerance) = load().await;
    let server = Server::start(service).await;
    let address = server.address;
    let report = |answers: usize, how: &str, start: Instant| {
        let speed = (answers * TOKENS) as f64 / start.elapsed().as_secs_f64();
        println!("{answers} answers of {TOKENS} tokens {how}: {speed:.1} tokens/s");
    };

    let start = Instant::now();
    let mut alone = Vec::new();
    for prompt in PROMPTS {
        alone.push(ask(address, json!(prompt), TOKENS).await);
    }
    report(alone.len(), "one after the other", start);

    let start = Instant::now();
    let mut running = JoinSet::new();
    for number in 0..ROUNDS * PROMPTS.len() {
        let index = number % PROMPTS.len();
        running.spawn(async move { (index, ask(address, json!(PROMPTS[index]), TOKENS).await) });
    }
    let together = running.join_all().await;
    report(together.len(), "at the same time", start);
    server.end().await;

    let (mut compared, mut parted, mut largest) = (0, 0, 0.0_f64);
    for (index, answer) in &together {
        let (tokens, difference) = compare(&alone[*index], answer);
        compared += tokens;
        parted += usize::from(alone[*index][tokens - 1].0 != answer[tokens - 1].0);
        largest = largest.max(difference);
    }
    let all = together.len() * TOKENS;
    println!(
        "{parted} answers part from the one alone; the log probabilities of {compared} of {all} \
         tokens were compared and differ by at most {largest:.2e}"
    );
    assert!(largest <= 2.0 * tolerance, "more than two tolerances");
    assert!(2 * compared >= all, "too few tokens were compared");
}

/// What the official implementation computes for the token after a text.
struct Step {
    /// The tokens of the text.
    text: Vec<u32>,
    /// The best next token.
    token: u32,
    /// How far its logit leads.
    lead: f64,
    /// Its log probability, if the bundle has the logits.
    log_probability: Option<f64>,
}

/// Reads the ends of the prompts and the greedy continuation from a bundle.
fn steps(directory: &Path, vocabulary: usize) -> Vec<Step> {
    let read = |name: &str| fs::read(directory.join(name)).expect("a file of the bundle");
    let manifest: Value = serde_json::from_slice(&read("reference.json")).unwrap();
    assert_eq!(
        manifest["vocabulary_size"], vocabulary,
        "the bundle belongs to another model"
    );
    let token = |value: &Value| u32::try_from(value.as_u64().unwrap()).unwrap();
    let mut steps = Vec::new();
    for prompt in manifest["prompts"].as_array().unwrap() {
        let logits = read(prompt["logits_file"].as_str().unwrap());
        // The last of the rows belongs to the token after the prompt.
        let (_, logits) = logits.split_at(logits.len() - vocabulary * size_of::<f32>());
        let (logits, _) = logits.as_chunks();
        let logits = logits
            .iter()
            .map(|&bytes| f64::from(f32::from_le_bytes(bytes)));
        let best = logits.clone().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = logits.map(|logit| (logit - best).exp()).sum();
        steps.push(Step {
            text: serde_json::from_value(prompt["token_ids"].clone()).unwrap(),
            token: token(&prompt["last_top1"]),
            lead: prompt["last_margin"].as_f64().unwrap(),
            log_probability: Some(-sum.ln()),
        });
    }
    let greedy = &manifest["greedy"];
    let mut text = steps[greedy["prompt_index"].as_u64().unwrap() as usize]
        .text
        .clone();
    for step in greedy["steps"].as_array().unwrap() {
        let token = token(&step["token"]);
        steps.push(Step {
            text: text.clone(),
            token,
            lead: step["margin"].as_f64().unwrap(),
            log_probability: None,
        });
        text.push(token);
    }
    steps
}

/// The server's tokens and log probabilities are those of the official implementation.
///
/// It gets every prompt of the bundle, and the first one with each beginning of
/// its greedy continuation, all at the same time, and adds one token to each.
/// So a token after a tie is judged, too, because the text before it is the
/// reference's.
#[tokio::test]
#[ignore = "needs a real model in TRANSFORMERS_SERVER_MODEL and its reference bundle"]
async fn answers_match_the_reference() {
    let directory = env::var("TRANSFORMERS_SERVER_REFERENCE_DIR");
    let directory = directory.expect("TRANSFORMERS_SERVER_REFERENCE_DIR must name a bundle");
    let (service, tolerance) = load().await;
    let model = service.model();
    let steps = steps(Path::new(&directory), model.vocabulary_size);
    let tokens = steps.iter().map(|step| step.token);
    let texts: Vec<String> = tokens
        .map(|token| model.tokenizer.decode(&[token], false).unwrap())
        .collect();

    let server = Server::start(service).await;
    let mut running = JoinSet::new();
    for (index, step) in steps.iter().enumerate() {
        let (address, prompt) = (server.address, json!(step.text));
        running.spawn(async move { (index, ask(address, prompt, 1).await) });
    }
    let answers = running.join_all().await;
    server.end().await;

    let (mut decisive, mut wrong, mut largest) = (0, Vec::new(), 0.0_f64);
    for (index, answer) in &answers {
        let ((text, log_probability), step) = (&answer[0], &steps[*index]);
        if let Some(expected) = step.log_probability {
            largest = largest.max((log_probability - expected).abs());
        }
        if step.lead > 2.0 * tolerance {
            decisive += 1;
            if *text != texts[*index] {
                wrong.push((index, text, &texts[*index]));
            }
        }
    }
    println!(
        "{decisive} of {} tokens are decisive, {} of them wrong; the log probabilities after the \
         prompts differ by at most {largest:.2e}",
        answers.len(),
        wrong.len(),
    );
    assert!(
        wrong.is_empty(),
        "step, token, and expected token: {wrong:?}"
    );
    assert!(largest <= 2.0 * tolerance, "more than two tolerances");
    assert!(decisive >= DECISIVE_STEPS, "too few decisive steps");
}
