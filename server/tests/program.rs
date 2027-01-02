//! The program itself: its options, its log, and how it reacts to signals.
#![cfg(unix)]

use std::{
    io::{BufRead, BufReader},
    net::{SocketAddr, TcpListener},
    process::{Child, Command, ExitStatus, Stdio},
    sync::mpsc::{Receiver, channel},
    thread,
    time::{Duration, Instant},
};

use serde_json::json;

#[path = "support/client.rs"]
mod client;
#[path = "support/fixture.rs"]
mod fixture;

use client::{PATIENCE, Reply, send};

/// The variable that may hold the key.
const KEY_VARIABLE: &str = "TRANSFORMERS_SERVER_API_KEY";

/// A running program that is killed when a test ends early.
struct Program {
    /// The process.
    process: Child,
    /// The lines of its log.
    log: Receiver<String>,
    /// The part of the log that was read.
    seen: String,
}

impl Drop for Program {
    /// Ends the process if it still runs.
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

impl Program {
    /// Starts the program with some variables in its environment.
    fn start<'a>(
        arguments: &[&str],
        variables: impl IntoIterator<Item = (&'a str, &'a str)>,
    ) -> Self {
        let mut command = Command::new(env!("CARGO_BIN_EXE_transformers-server"));
        command.args(arguments);
        command.env_remove(KEY_VARIABLE).envs(variables);
        let mut process = command.stderr(Stdio::piped()).spawn().unwrap();
        let mut lines = BufReader::new(process.stderr.take().unwrap());
        let (sender, log) = channel();
        // A thread of its own reads, so that no test waits forever for a line.
        thread::spawn(move || {
            let mut line = String::new();
            while lines.read_line(&mut line).unwrap() > 0 {
                let _ = sender.send(core::mem::take(&mut line));
            }
        });
        Self {
            process,
            log,
            seen: String::new(),
        }
    }

    /// Reads the log up to a line with this text, and returns what follows it.
    fn wait_for(&mut self, text: &str) -> String {
        while let Ok(line) = self.log.recv_timeout(PATIENCE) {
            self.seen += &line;
            if let Some((_, rest)) = line.split_once(text) {
                return rest.trim().to_owned();
            }
        }
        panic!("`{text}` is not in the log: {}", self.seen);
    }

    /// Waits until the program listens, and returns its address.
    fn address(&mut self) -> SocketAddr {
        self.wait_for("listening on http://").parse().unwrap()
    }

    /// Tells whether the program can receive the signal of Ctrl-C.
    ///
    /// Some shells block it in everything that they start in the background,
    /// and the program inherits that from the tests. Linux reports it. macOS
    /// never does, so there a test of this signal fails in such a shell.
    fn hears_interrupts(&self) -> bool {
        /// The signal's bit in a set of signals.
        const INTERRUPT: u64 = 1 << 1;
        let process = self.process.id().to_string();
        let arguments = ["-o", "blocked=", "-p", &process];
        let output = Command::new("ps").args(arguments).output().unwrap();
        let blocked = String::from_utf8(output.stdout).unwrap();
        u64::from_str_radix(blocked.trim(), 16).unwrap() & INTERRUPT == 0
    }

    /// Sends a signal.
    fn signal(&self, name: &str) {
        let process = self.process.id().to_string();
        let status = Command::new("kill").args([name, &process]).status();
        assert!(status.unwrap().success());
    }

    /// Waits for the end and returns the whole log.
    fn end(mut self) -> (ExitStatus, String) {
        let start = Instant::now();
        let status = loop {
            if let Some(status) = self.process.try_wait().unwrap() {
                break status;
            }
            assert!(start.elapsed() < PATIENCE, "the program does not end");
            std::thread::sleep(Duration::from_millis(5));
        };
        // The log ends with the program.
        let rest: String = self.log.iter().collect();
        (status, core::mem::take(&mut self.seen) + &rest)
    }
}

/// The program answers, stops at a signal, and keeps secrets out of its log.
#[tokio::test]
async fn the_program_serves_and_stops() {
    let directory = fixture::model_directory();
    let path = directory.path().to_str().unwrap();
    let settings = directory.path().join("generation_config.json");
    std::fs::write(settings, r#"{"num_beams": 4}"#).unwrap();
    let arguments = [path, "--address=127.0.0.1:0", "--log=debug"];
    let mut program = Program::start(&arguments, [(KEY_VARIABLE, "open-sesame")]);
    let address = program.address();
    let body = json!({"prompt": "PRIVATE WORDS", "max_tokens": 40, "ignore_eos": true});
    let headers = [
        ("Content-Type", "application/json"),
        ("Authorization", "Bearer open-sesame"),
    ];
    let line = "POST /v1/completions?token=in-the-query";
    let connection = send(address, line, &headers, body.to_string().as_bytes()).await;
    let reply = Reply::read(connection).await;
    assert_eq!(reply.status, 200);
    let answer = reply.json().await;
    let text = answer["choices"][0]["text"].as_str().unwrap().to_owned();
    program.signal("-TERM");
    let (status, log) = program.end();
    assert!(status.success(), "{log}");
    assert!(log.contains("outcome=\"finished\""), "{log}");
    assert!(log.contains("generated_tokens=40"), "{log}");
    // The model's own settings ask for a search that the server does not have.
    assert!(log.contains("setting=num_beams value=4"), "{log}");
    for secret in ["PRIVATE", "open-sesame", "in-the-query", &text] {
        assert!(!log.contains(secret), "{secret} in {log}");
    }
}

/// Whoever cannot wait for running answers sends a second signal.
#[tokio::test]
async fn a_second_signal_ends_the_program_at_once() {
    let directory = fixture::model_directory();
    let path = directory.path().to_str().unwrap();
    let body = json!({
        "prompt": "x", "max_tokens": fixture::POSITIONS / 3, "ignore_eos": true, "stream": true,
    });
    for signal in ["-TERM", "-INT"] {
        let mut program = Program::start(&[path, "--address=127.0.0.1:0", "--grace=3600"], []);
        let address = program.address();
        if signal == "-INT" && !program.hears_interrupts() {
            eprintln!("SIGINT is blocked here, so Ctrl-C is not tested");
            continue;
        }
        let mut reply = client::post(address, "/v1/completions", &body).await;
        assert!(reply.event().await.unwrap().is_some());
        program.signal(signal);
        // The first signal must have arrived before the second one counts.
        program.wait_for("stopping");
        program.signal(signal);
        let (status, log) = program.end();
        assert_eq!(status.code(), Some(1), "{signal}: {log}");
    }
}

/// A model in the Hugging Face cache is found by its name.
#[tokio::test]
async fn cached_models_are_found_by_name() {
    let (cache, _) = fixture::hub_cache();
    let cache = [("HF_HUB_CACHE", cache.path().to_str().unwrap())];
    let of_commit = format!("tiny/llama@{}", fixture::COMMIT);
    for name in ["tiny/llama", "tiny/llama@main", &of_commit] {
        let mut program = Program::start(&[name, "--address=127.0.0.1:0"], cache);
        let models = client::get(program.address(), "/v1/models").await;
        assert_eq!(models.json().await["data"][0]["id"], "tiny/llama");
        program.signal("-TERM");
        let (status, log) = program.end();
        assert!(status.success(), "{log}");
        assert!(log.contains(fixture::COMMIT), "{log}");
    }
    for (name, explanation) in [
        ("tiny/other", "hf download tiny/other"),
        ("tiny/llama@v2", "revision `v2`"),
    ] {
        let (status, log) = Program::start(&[name, "--address=127.0.0.1:0"], cache).end();
        assert_eq!(status.code(), Some(1), "{log}");
        assert!(log.contains(explanation), "{log}");
    }
}

/// Unusable options end the program with an explanation.
#[test]
fn unusable_options_are_explained() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let taken = format!("--address={}", listener.local_addr().unwrap());
    let free = "--address=127.0.0.1:0";
    let directory = fixture::model_directory();
    let path = directory.path().to_str().unwrap();
    let beyond = format!("--context={}", fixture::POSITIONS + 1);
    let limit = format!("max_position_embeddings {}", fixture::POSITIONS);
    for (arguments, key, code, explanation) in [
        (
            &["/no/such/model", free][..],
            None,
            1,
            "there is no file or folder /no/such/model",
        ),
        (&["/no/such/model", &taken], None, 1, "cannot listen on"),
        (&["/no/such/model", free], Some("a b"), 1, "API key"),
        (
            &["/no/such/model", free, "--api-key-file=/no/such/key"],
            Some("key"),
            1,
            "both",
        ),
        (&["/no/such/model", free, "--slots=0"], None, 1, "--slots"),
        (&["/no/such/model", "--slots=many"], None, 2, "--slots"),
        // A longer context than the model was trained for would give nonsense.
        (&[path, free, &beyond], None, 1, &limit),
        (&[], None, 2, "MODEL"),
    ] {
        let key = key.map(|key| (KEY_VARIABLE, key));
        let (status, log) = Program::start(arguments, key).end();
        assert_eq!(status.code(), Some(code), "{arguments:?}: {log}");
        assert!(log.contains(explanation), "{arguments:?}: {log}");
    }
}
