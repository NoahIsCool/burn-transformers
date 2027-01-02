//! The server from outside: real connections and a tiny model.
//!
//! What the server answers is compared with what the library computes for the
//! same request alone.

use std::{net::SocketAddr, path::Path, time::Duration};

use burn::{
    backend::Flex,
    tensor::{Tensor, TensorData},
};
use clap::Parser;
use serde_json::{Value, json};
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle};
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalGenerationRequest, CausalLmInput, ChatMessage,
    ChatTemplateOptions, FinishReason, ForwardOptions, GeneratedSequence, GenerationConfig,
    LocalTokenizer, LogitsSelection, SamplingStrategy,
    cache::CacheConfig,
    checkpoint::{DTypePolicy, LoadOptions, TensorDType},
    generate_causal,
};
use transformers_server::{Options, ServerError, Service, access::ApiKey};

#[path = "support/client.rs"]
mod client;
#[path = "support/fixture.rs"]
mod fixture;

use client::{Reply, get, post, send, send_json, soon};

/// Backend of the reference, the same as the server's.
type TestBackend = Flex<f32, i32>;

/// Largest accepted difference between scores computed in a batch and alone;
/// the F32 tolerance of the library's tiny golden fixtures.
const TOLERANCE: f32 = 1e-4;
/// More new tokens than any test waits for; they need [`LONG_CONTEXT`].
const FOREVER: usize = fixture::POSITIONS - 100;
/// Lets an answer use all positions of the model instead of the default 4096.
const LONG_CONTEXT: &str = "--context=8192";

/// The server's model without the server.
struct Reference {
    /// The weights.
    model: AutoCausalLm<TestBackend>,
    /// The tokenizer.
    tokenizer: LocalTokenizer,
}

/// What the library answers to one request.
struct Answer {
    /// Its text, without the bytes of an incomplete last character.
    text: String,
    /// Its tokens.
    sequence: GeneratedSequence,
}

impl Answer {
    /// Returns the API's word for the end of the answer.
    fn finish_reason(&self) -> &'static str {
        match self.sequence.finish_reason {
            FinishReason::Length => "length",
            _ => "stop",
        }
    }
}

impl Reference {
    /// Loads the model in F32, as the server does by default.
    fn load(model: &Path) -> Self {
        let options = AutoLoadOptions {
            checkpoint: LoadOptions {
                dtype_policy: DTypePolicy::Cast(TensorDType::F32),
                ..Default::default()
            },
            ..Default::default()
        };
        let loaded = AutoCausalLm::load_local(model, &options, &Default::default());
        let parts = loaded.unwrap().into_named_parts();
        Self {
            model: parts.model,
            tokenizer: parts.tokenizer.unwrap(),
        }
    }

    /// Returns the tokens of a text.
    fn tokens(&self, text: &str) -> Vec<u32> {
        let encoding = self.tokenizer.encode(text, &Default::default()).unwrap();
        encoding.token_ids()[0].clone()
    }

    /// Returns the input of one row.
    fn input(tokens: &[u32]) -> CausalLmInput<TestBackend> {
        let values: Vec<i64> = tokens.iter().map(|&token| i64::from(token)).collect();
        let values = TensorData::new(values, [1, tokens.len()]);
        CausalLmInput::new(Tensor::from_data(values, &Default::default()))
    }

    /// Computes one answer.
    fn answer(&self, prompt: &[u32], generation: GenerationConfig) -> Answer {
        let request = CausalGenerationRequest {
            prompt: Self::input(prompt),
            cache: CacheConfig::new(1, prompt.len() + generation.max_new_tokens).unwrap(),
            generation,
            prefill_chunk_size: None,
            vocabulary_size: self.model.config().vocabulary_size(),
        };
        let output = generate_causal(&self.model, request).unwrap();
        let sequence = output.sequences.into_iter().next().unwrap();
        let text = self.tokenizer.decode(&sequence.token_ids, true).unwrap();
        Answer {
            text: text.trim_end_matches('\u{FFFD}').to_owned(),
            sequence,
        }
    }

    /// Computes a greedy answer, or `None` if batching could change it.
    ///
    /// In a batch the scores are rounded differently. The best two scores of
    /// every step must differ by more than two tolerances; otherwise the
    /// prompt is no good fixture.
    fn decisive_answer(&self, prompt: &str, max_new_tokens: usize) -> Option<Answer> {
        let prompt_tokens = self.tokens(prompt);
        let answer = self.answer(&prompt_tokens, greedy(max_new_tokens));
        let generated = &answer.sequence.token_ids;
        let tokens = [&prompt_tokens[..], &generated[..generated.len() - 1]].concat();
        let options = ForwardOptions {
            logits: LogitsSelection::All,
            ..Default::default()
        };
        let output = self.model.forward(Self::input(&tokens), &options).unwrap();
        let scores: Vec<f32> = output.logits.into_data().to_vec().unwrap();
        let decisive = scores
            .chunks(self.model.config().vocabulary_size())
            .skip(prompt_tokens.len() - 1)
            .all(|scores| {
                let mut scores = scores.to_vec();
                scores.sort_by(|left, right| right.total_cmp(left));
                scores[0] - scores[1] > 2.0 * TOLERANCE
            });
        decisive.then_some(answer)
    }
}

/// Greedy search that ends at the fixture's end-of-sequence token.
fn greedy(max_new_tokens: usize) -> GenerationConfig {
    GenerationConfig {
        max_new_tokens,
        eos_token_ids: vec![2],
        ..Default::default()
    }
}

/// A running server.
struct Server {
    /// Where it listens.
    address: SocketAddr,
    /// Tells it to stop; dropping it has the same effect.
    stop: oneshot::Sender<()>,
    /// Ends when the server has stopped.
    task: JoinHandle<Result<(), ServerError>>,
    /// The same model.
    reference: Reference,
}

impl Server {
    /// Starts a server without a key.
    async fn start(flags: &[&str]) -> Self {
        Self::with_key(flags, None).await
    }

    /// Starts a server for the model directory.
    async fn with_key(flags: &[&str], key: Option<&str>) -> Self {
        let directory = fixture::model_directory();
        Self::serving(directory.path(), flags, key).await
    }

    /// Starts a server for a model on a free port.
    async fn serving(model: &Path, flags: &[&str], key: Option<&str>) -> Self {
        let model = model.to_owned();
        let key = key.map(|key| ApiKey::new(key).unwrap());
        let mut arguments = vec!["transformers-server".to_owned()];
        arguments.extend(flags.iter().map(|&flag| flag.to_owned()));
        arguments.push("--model-name=tiny".to_owned());
        let (service, grace, reference) = tokio::task::spawn_blocking(move || {
            arguments.push(model.to_str().unwrap().to_owned());
            let options = Options::parse_from(arguments);
            let service = Service::start(&options, key).unwrap();
            let reference = Reference::load(&model);
            (service, options.grace_period(), reference)
        })
        .await
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (stop, stopped) = oneshot::channel();
        let stopped = async {
            let _ = stopped.await;
        };
        Self {
            address,
            stop,
            task: tokio::spawn(service.serve(listener, stopped, grace)),
            reference,
        }
    }

    /// Returns a plain completion.
    async fn complete(&self, body: Value) -> Value {
        let reply = post(self.address, "/v1/completions", &body).await;
        let (status, answer) = (reply.status, reply.json().await);
        assert_eq!(status, 200, "{answer}");
        answer
    }

    /// Returns one metric.
    async fn metric(&self, name: &str) -> f64 {
        let text = get(self.address, "/metrics").await.whole().await;
        let name = format!("transformers_{name} ");
        let value = text.lines().find_map(|line| line.strip_prefix(&name));
        value
            .unwrap_or_else(|| panic!("{name} in {text}"))
            .parse()
            .unwrap()
    }

    /// Waits until a metric has a value.
    async fn wait_for(&self, name: &str, value: f64) {
        soon(async {
            while self.metric(name).await != value {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await;
    }
}

/// Returns the texts that the parts of a stream add up to, and why they ended.
fn assemble(events: &[Value], field: &str) -> Vec<(String, String)> {
    let mut answers = Vec::new();
    for choice in events
        .iter()
        .flat_map(|event| event["choices"].as_array().unwrap())
    {
        let index = choice["index"].as_u64().unwrap() as usize;
        if answers.len() <= index {
            answers.resize(index + 1, (String::new(), String::new()));
        }
        let (text, end) = &mut answers[index];
        assert_eq!(end, "", "nothing follows the end of an answer");
        *text += choice
            .pointer(field)
            .map_or("", |text| text.as_str().unwrap());
        *end += choice["finish_reason"].as_str().unwrap_or("");
    }
    answers
}

/// The settings of a request choose the same tokens as in the library.
#[tokio::test]
async fn completions_are_those_of_the_library() {
    let server = Server::start(&[]).await;
    let sampled = GenerationConfig {
        strategy: SamplingStrategy::Sample,
        ..greedy(24)
    };
    let cases = [
        (json!({"temperature": 0}), greedy(24)),
        (
            json!({"seed": 5}),
            GenerationConfig {
                seed: 5,
                ..sampled.clone()
            },
        ),
        (
            json!({"temperature": 0.7, "top_p": 0.9, "top_k": 40, "seed": -7}),
            GenerationConfig {
                temperature: 0.7,
                top_p: Some(0.9),
                top_k: Some(40),
                seed: (-7_i64).cast_unsigned(),
                ..sampled.clone()
            },
        ),
        (
            json!({
                "min_p": 0.02, "repetition_penalty": 1.3, "presence_penalty": 0.5,
                "frequency_penalty": 0.25, "logit_bias": {"50": 2.5}, "seed": 123,
            }),
            GenerationConfig {
                min_p: Some(0.02),
                repetition_penalty: 1.3,
                presence_penalty: 0.5,
                frequency_penalty: 0.25,
                logit_bias: [(50, 2.5)].into(),
                seed: 123,
                ..sampled.clone()
            },
        ),
        (
            json!({"temperature": 1.5, "ignore_eos": true, "seed": 1}),
            GenerationConfig {
                temperature: 1.5,
                eos_token_ids: Vec::new(),
                seed: 1,
                ..sampled.clone()
            },
        ),
    ];
    for prompt in ["The cat sat", "a", "Hello, world!", "x = 12 * 7"] {
        let tokens = server.reference.tokens(prompt);
        for (settings, generation) in &cases {
            let mut body = settings.clone();
            body["model"] = json!("tiny");
            body["prompt"] = json!(prompt);
            body["max_tokens"] = json!(24);
            let answer = server.complete(body.clone()).await;
            let expected = server.reference.answer(&tokens, generation.clone());
            let choice = &answer["choices"][0];
            assert_eq!(choice["text"], json!(expected.text), "{body}");
            assert_eq!(choice["finish_reason"], expected.finish_reason(), "{body}");
            assert_eq!(answer["model"], "tiny");
            let generated = expected.sequence.token_ids.len();
            let usage = &answer["usage"];
            assert_eq!(usage["prompt_tokens"], json!(tokens.len()));
            assert_eq!(usage["completion_tokens"], json!(generated));
            assert_eq!(usage["total_tokens"], json!(tokens.len() + generated));
            // Tokens are a prompt as good as their text.
            body["prompt"] = json!(tokens);
            assert_eq!(server.complete(body).await["choices"], answer["choices"]);
        }
    }
}

/// A GGUF file is served with the tokens and the settings that it contains.
#[tokio::test]
async fn gguf_files_are_served_like_folders() {
    let directory = tempfile::TempDir::new().unwrap();
    let path = fixture::gguf_file(directory.path());
    let server = Server::serving(&path, &[], None).await;
    let mut texts = 0;
    for prompt in ["the cat", "a b c", "in the end", "1, 2, 3,", "the the a"] {
        let Some(expected) = server.reference.decisive_answer(prompt, 24) else {
            continue;
        };
        let body = json!({"prompt": prompt, "max_tokens": 24, "temperature": 0});
        let answer = server.complete(body).await;
        let choice = &answer["choices"][0];
        assert_eq!(choice["text"], json!(expected.text), "{prompt}");
        assert_eq!(choice["finish_reason"], expected.finish_reason());
        texts += usize::from(!expected.text.is_empty());
    }
    assert!(texts >= 3, "only {texts} prompts are good fixtures");
}

/// A conversation is answered as the text that the chat template makes of it.
#[tokio::test]
async fn chat_answers_continue_the_rendered_conversation() {
    let server = Server::start(&["--max-new-tokens=20"]).await;
    let messages = json!([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "Hi!"}]},
    ]);
    let body = json!({"messages": messages, "temperature": 0});
    let reply = post(server.address, "/v1/chat/completions", &body).await;
    assert_eq!(reply.status, 200);
    let answer = reply.json().await;

    let conversation = [
        ChatMessage::text("system", "Be brief."),
        ChatMessage::text("user", "Hi!"),
    ];
    let template = ChatTemplateOptions {
        add_generation_prompt: true,
        ..Default::default()
    };
    let tokenizer = &server.reference.tokenizer;
    let rendered = tokenizer.render_chat(&conversation, &template).unwrap();
    assert_eq!(rendered, "system: Be brief.\nuser: Hi!\nassistant:");
    // Without a limit in the request, the server's applies.
    let tokens = server.reference.tokens(&rendered);
    let expected = server.reference.answer(&tokens, greedy(20));
    let choice = &answer["choices"][0];
    assert_eq!(choice["message"]["content"], json!(expected.text));
    assert_eq!(choice["message"]["role"], "assistant");
    assert_eq!(choice["finish_reason"], expected.finish_reason());
    assert_eq!(answer["usage"]["prompt_tokens"], json!(tokens.len()));

    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let reply = post(server.address, "/v1/chat/completions", &streamed).await;
    assert_eq!(reply.header("content-type"), Some("text/event-stream"));
    assert_eq!(reply.header("cache-control"), Some("no-cache"));
    let events = reply.events().await;
    let first = &events[0]["choices"][0]["delta"];
    assert_eq!(first, &json!({"role": "assistant", "content": ""}));
    assert!(events.iter().all(|event| event["id"] == events[0]["id"]));
    assert!(events.iter().all(|event| event.get("usage").is_none()));
    assert_eq!(
        assemble(&events, "/delta/content"),
        [(expected.text.clone(), expected.finish_reason().to_owned())]
    );
}

/// A chat needs a template, and the template must accept the conversation.
#[tokio::test]
async fn chats_without_a_usable_template_are_refused() {
    let directory = tempfile::TempDir::new().unwrap();
    let model = fixture::gguf_file(directory.path());
    let template = directory.path().join("strict.jinja");
    std::fs::write(&template, "{{ raise_exception('two users in a row') }}").unwrap();
    let flag = format!("--chat-template={}", template.display());
    let body = json!({"messages": [{"role": "user", "content": "the cat"}]});
    for (flags, parameter, explanation) in [
        // The file itself has none.
        (&[][..], Value::Null, "--chat-template"),
        (&[flag.as_str()], json!("messages"), "two users in a row"),
    ] {
        let server = Server::serving(&model, flags, None).await;
        let reply = post(server.address, "/v1/chat/completions", &body).await;
        assert_eq!(reply.status, 400, "{flags:?}");
        let error = &reply.json().await["error"];
        assert_eq!(error["param"], parameter);
        let message = error["message"].as_str().unwrap();
        assert!(message.contains(explanation), "{message}");
    }
}

/// Streams carry the same answers, piece by piece, and the counts if wanted.
#[tokio::test]
async fn streams_add_up_to_whole_answers() {
    let server = Server::start(&[]).await;
    let body = json!({"prompt": ["Good day", "1, 2, 3,"], "n": 2, "max_tokens": 30, "seed": 3});
    let whole = server.complete(body.clone()).await;
    let mut streamed = body;
    streamed["stream"] = json!(true);
    streamed["stream_options"] = json!({"include_usage": true});
    let reply = post(server.address, "/v1/completions", &streamed).await;
    let mut events = reply.events().await;
    let counts = events.pop().unwrap();
    assert_eq!(counts["choices"], json!([]));
    for count in ["prompt_tokens", "completion_tokens", "total_tokens"] {
        assert_eq!(counts["usage"][count], whole["usage"][count], "{count}");
    }
    assert!(events.iter().all(|event| event["usage"] == Value::Null));
    let expected: Vec<_> = whole["choices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|choice| {
            let text = |field: &str| choice[field].as_str().unwrap().to_owned();
            (text("text"), text("finish_reason"))
        })
        .collect();
    assert_eq!(expected.len(), 4);
    assert_eq!(assemble(&events, "/text"), expected);
}

/// Several answers to one prompt are those of consecutive seeds, prompt by prompt.
#[tokio::test]
async fn answers_are_numbered_by_prompt_and_seed() {
    let server = Server::start(&[]).await;
    let prompts = ["Good day", "1, 2, 3,"];
    let body = json!({"prompt": prompts, "n": 3, "max_tokens": 12, "seed": 40});
    let answer = server.complete(body).await;
    let choices = answer["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 6);
    let mut generated = 0;
    for (index, choice) in choices.iter().enumerate() {
        assert_eq!(choice["index"], json!(index));
        let single = json!({
            "prompt": prompts[index / 3], "max_tokens": 12, "seed": 40 + index % 3,
        });
        let single = server.complete(single).await;
        assert_eq!(choice["text"], single["choices"][0]["text"], "{index}");
        generated += single["usage"]["completion_tokens"].as_u64().unwrap();
    }
    assert_eq!(answer["usage"]["prompt_tokens"], json!(8 + 8));
    assert_eq!(answer["usage"]["completion_tokens"], json!(generated));
}

/// Without a seed, answers differ from each other.
#[tokio::test]
async fn seeds_are_random_unless_given() {
    let server = Server::start(&[]).await;
    let body = json!({"prompt": "Once", "max_tokens": 32, "temperature": 2, "ignore_eos": true});
    let mut texts = Vec::new();
    for _ in 0..3 {
        let answer = server.complete(body.clone()).await;
        texts.push(answer["choices"][0]["text"].clone());
    }
    assert!(texts[0] != texts[1] && texts[1] != texts[2] && texts[0] != texts[2]);
}

/// The probabilities of chosen tokens are the library's, in both formats.
#[tokio::test]
async fn probabilities_are_those_of_the_library() {
    let server = Server::start(&[]).await;
    let prompt = "The cat sat";
    let tokens = server.reference.tokens(prompt);
    let expected = server.reference.answer(&tokens, greedy(16)).sequence;
    let close = |reported: &Value, expected: f64| {
        let reported = reported.as_f64().unwrap();
        assert!((reported - expected).abs() < 1e-4, "{reported} {expected}");
    };
    let body = json!({"prompt": prompt, "max_tokens": 16, "temperature": 0, "logprobs": 0});
    let answer = server.complete(body).await;
    let reports = &answer["choices"][0]["logprobs"];
    // The end-of-sequence token has no text and is not reported.
    let text_tokens: Vec<_> = expected
        .token_ids
        .iter()
        .zip(&expected.log_probabilities)
        .filter(|&(&token, _)| token != 2)
        .collect();
    assert_eq!(
        reports["tokens"].as_array().unwrap().len(),
        text_tokens.len()
    );
    for (index, &(&token, &log_probability)) in text_tokens.iter().enumerate() {
        close(&reports["token_logprobs"][index], log_probability);
        let text = server.reference.tokenizer.decode(&[token], false).unwrap();
        assert_eq!(reports["tokens"][index], json!(text));
    }

    let body = json!({
        "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8, "temperature": 0,
        "logprobs": true, "ignore_eos": true, "stream": true,
    });
    let reply = post(server.address, "/v1/chat/completions", &body).await;
    let events = reply.events().await;
    let tokens = server.reference.tokens("user: Hi\nassistant:");
    let endless = GenerationConfig {
        eos_token_ids: Vec::new(),
        ..greedy(8)
    };
    let expected = server.reference.answer(&tokens, endless).sequence;
    let reports: Vec<&Value> = events
        .iter()
        .filter_map(|event| event["choices"][0]["logprobs"]["content"].as_array())
        .flatten()
        .collect();
    assert_eq!(reports.len(), 8);
    for (report, &log_probability) in reports.iter().zip(&expected.log_probabilities) {
        close(&report["logprob"], log_probability);
    }
}

/// An answer ends before a stop string, and its slot is free again.
#[tokio::test]
async fn stop_strings_end_answers() {
    let server = Server::start(&["--slots=1", "--queue=1", LONG_CONTEXT]).await;
    let prompt = "Hello, world!";
    let tokens = server.reference.tokens(prompt);
    let endless = GenerationConfig {
        eos_token_ids: Vec::new(),
        ..greedy(60)
    };
    let answer = server.reference.answer(&tokens, endless);
    let characters: Vec<char> = answer.text.chars().collect();
    let stop: String = characters[20..23].iter().collect();
    let before = answer.text.split(&stop).next().unwrap();
    let decode = |count: usize| {
        let tokens = &answer.sequence.token_ids[..count];
        server.reference.tokenizer.decode(tokens, true).unwrap()
    };
    let needed = (1..=60).find(|&count| decode(count).contains(&stop));
    let needed = needed.unwrap();

    let mut body = json!({
        "prompt": prompt, "temperature": 0, "ignore_eos": true,
        "stop": ["never in this text", stop],
    });
    // The string may also end with the last token that the answer may have.
    for limit in [needed, FOREVER] {
        body["max_tokens"] = json!(limit);
        let whole = server.complete(body.clone()).await;
        assert_eq!(whole["choices"][0]["text"], json!(before));
        assert_eq!(whole["choices"][0]["finish_reason"], "stop");
        assert_eq!(whole["usage"]["completion_tokens"], json!(needed));
    }

    body["stream"] = json!(true);
    let reply = post(server.address, "/v1/completions", &body).await;
    let expected = (before.to_owned(), "stop".to_owned());
    assert_eq!(assemble(&reply.events().await, "/text"), [expected]);
    server.wait_for("answers_running", 0.0).await;
    // All answers together are shorter than the limit of one.
    assert!(server.metric("generated_tokens_total").await < FOREVER as f64);
}

/// Many clients share few slots, and each gets the answer it would get alone.
#[tokio::test(flavor = "multi_thread")]
async fn many_clients_get_their_own_answers() {
    let server = Server::start(&["--slots=3", "--prompt-step=8"]).await;
    let shared = "A long beginning that many prompts share, ";
    let mut variants = 0..100;
    let mut cases = Vec::new();
    for index in 0..24 {
        let max_tokens = 1 + index * 7 % 40;
        let (prompt, expected) = variants
            .by_ref()
            .find_map(|variant| {
                let prompt = match index % 3 {
                    0 => format!("{shared}number {variant}"),
                    1 => format!("Q{variant}: "),
                    _ => format!("{}{variant} words{shared}", "many ".repeat(index)),
                };
                let answer = server.reference.decisive_answer(&prompt, max_tokens)?;
                Some((prompt, answer.text))
            })
            .expect("most prompts are good fixtures");
        let body = json!({
            "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
            "stream": index % 2 == 0,
        });
        cases.push((body, expected));
    }
    let mut clients = Vec::new();
    for (index, (body, expected)) in cases.into_iter().enumerate() {
        let address = server.address;
        clients.push(tokio::spawn(async move {
            // They do not all arrive at once.
            tokio::time::sleep(Duration::from_millis(index as u64 % 5 * 3)).await;
            let reply = post(address, "/v1/completions", &body).await;
            assert_eq!(reply.status, 200);
            let answer = if index % 2 == 0 {
                assemble(&reply.events().await, "/text").remove(0).0
            } else {
                let answer = reply.json().await;
                answer["choices"][0]["text"].as_str().unwrap().to_owned()
            };
            assert_eq!(answer, expected, "{body}");
        }));
    }
    for client in clients {
        soon(client).await.unwrap();
    }
    assert_eq!(
        server.metric("requests_total{outcome=\"finished\"}").await,
        24.0
    );
    assert!(server.metric("reused_prompt_tokens_total").await > 0.0);
    // Several answers were computed in one call.
    let calls = server.metric("model_calls_total").await;
    assert!(server.metric("generated_tokens_total").await > calls);
}

/// When a client leaves, its answer is not computed any further.
#[tokio::test]
async fn clients_that_leave_free_their_slots() {
    let server = Server::start(&["--slots=1", LONG_CONTEXT]).await;
    let forever = json!({"prompt": "Go", "max_tokens": FOREVER, "ignore_eos": true});
    let mut streamed = forever.clone();
    streamed["stream"] = json!(true);
    let canceled = "requests_total{outcome=\"canceled\"}";

    // While its answer waits for a slot.
    let mut running = post(server.address, "/v1/completions", &streamed).await;
    assert!(running.event().await.unwrap().is_some());
    let waiting = send_json(server.address, "/v1/completions", &forever).await;
    server.wait_for("answers_waiting", 1.0).await;
    drop(waiting);
    server.wait_for("answers_waiting", 0.0).await;
    server.wait_for(canceled, 1.0).await;
    assert_eq!(server.metric("answers_running").await, 1.0);

    // While its answer is streamed.
    drop(running);
    server.wait_for("answers_running", 0.0).await;
    server.wait_for(canceled, 2.0).await;

    // While it waits for the whole answer.
    let whole = send_json(server.address, "/v1/completions", &forever).await;
    server.wait_for("answers_running", 1.0).await;
    drop(whole);
    server.wait_for("answers_running", 0.0).await;
    server.wait_for(canceled, 3.0).await;

    assert!(server.metric("generated_tokens_total").await < FOREVER as f64);
    let answer = server
        .complete(json!({"prompt": "Go", "max_tokens": 2}))
        .await;
    assert_eq!(answer["object"], "text_completion");
}

/// Requests that cannot be answered are refused with a reason.
#[tokio::test]
async fn bad_requests_are_explained() {
    let server = Server::start(&[
        "--context=50",
        "--max-new-tokens=40",
        "--max-body=2000",
        "--slots=2",
        "--queue=2",
    ])
    .await;
    let completions = "/v1/completions";
    let chat = "/v1/chat/completions";
    let hello = json!([{"role": "user", "content": "Hello"}]);
    let long = "x".repeat(51);
    let mut unexpected = Vec::new();
    for (path, body, status, parameter) in [
        (completions, json!({}), 400, json!("prompt")),
        (completions, json!({"prompt": ""}), 400, json!("prompt")),
        (completions, json!({"prompt": []}), 400, json!("prompt")),
        (completions, json!({"prompt": [96]}), 400, Value::Null),
        // Fits by itself, but not together with its answer.
        (
            completions,
            json!({"prompt": "x".repeat(20), "max_tokens": 32}),
            400,
            Value::Null,
        ),
        (completions, json!({"prompt": long}), 400, Value::Null),
        (
            completions,
            json!({"prompt": "x", "max_tokens": 41}),
            400,
            json!("max_tokens"),
        ),
        (completions, json!({"prompt": "x", "n": 5}), 400, json!("n")),
        (
            completions,
            json!({"prompt": "x", "echo": true}),
            400,
            json!("echo"),
        ),
        (
            completions,
            json!({"prompt": "x", "model": "gpt-4"}),
            404,
            json!("model"),
        ),
        (
            completions,
            json!({"prompt": "x".repeat(2000)}),
            413,
            Value::Null,
        ),
        (chat, json!({}), 400, json!("messages")),
        (chat, json!({"messages": []}), 400, json!("messages")),
        (
            chat,
            json!({"messages": hello, "adapter": "mine"}),
            400,
            json!("adapter"),
        ),
        (
            chat,
            json!({"messages": hello, "tools": [{}]}),
            400,
            json!("tools"),
        ),
        (
            chat,
            json!({"messages": hello, "temperature": -1}),
            400,
            Value::Null,
        ),
        ("/v1/embeddings", json!({"input": "x"}), 404, Value::Null),
        ("/v1/models", json!({}), 405, Value::Null),
    ] {
        let reply = post(server.address, path, &body).await;
        let found = reply.status;
        assert_eq!(reply.header("content-type"), Some("application/json"));
        let error = &reply.json().await["error"];
        assert_eq!(error["type"], "invalid_request_error");
        let message = error["message"].as_str().unwrap();
        if found != status || error["param"] != parameter || message.is_empty() {
            unexpected.push(format!("{path} {body}: {found} {error}"));
        }
    }
    assert!(unexpected.is_empty(), "{unexpected:#?}");
    // What is no JSON, or does not say that it is.
    let json_type = [("Host", "localhost"), ("Content-Type", "application/json")];
    for (headers, body, status) in [
        (&json_type[..], &b"{\"prompt\": \"x\""[..], 400),
        (&json_type[..], b"[]", 400),
        (&json_type[..], b"\xFF\xFE", 400),
        (&json_type[..1], b"{\"prompt\": \"x\"}", 415),
    ] {
        let line = "POST /v1/completions";
        let connection = send(server.address, line, headers, body).await;
        assert_eq!(Reply::read(connection).await.status, status, "{body:?}");
    }
    let reply = get(server.address, "/v1/completions").await;
    assert_eq!(reply.status, 405);
    // None of this disturbed the server, and the longest possible request fits.
    let body = json!({"prompt": "x".repeat(20), "max_tokens": 31, "ignore_eos": true});
    let answer = server.complete(body).await;
    assert_eq!(answer["usage"]["completion_tokens"], 31);
    assert_eq!(
        server.metric("requests_total{outcome=\"failed\"}").await,
        0.0
    );
}

/// A key is needed if there is one. Without one, foreign host names are
/// refused, unless the server is open to others.
#[tokio::test]
async fn strangers_are_kept_out() {
    let server = Server::with_key(&[], Some("secret")).await;
    let line = "GET /v1/models";
    for (headers, status) in [
        (&[][..], 401),
        (&[("Authorization", "Bearer wrong")][..], 401),
        (&[("Authorization", "Bearer secret")][..], 200),
        // With a key, the name of the host does not matter.
        (
            &[
                ("Host", "models.example"),
                ("Authorization", "Bearer secret"),
            ][..],
            200,
        ),
    ] {
        let reply = Reply::read(send(server.address, line, headers, b"").await).await;
        assert_eq!(reply.status, status, "{headers:?}");
        let challenge = (status == 401).then_some("Bearer");
        assert_eq!(reply.header("www-authenticate"), challenge);
    }
    assert_eq!(get(server.address, "/health").await.status, 200);

    for (address, status) in [("127.0.0.1:0", 403), ("0.0.0.0:0", 200)] {
        let server = Server::start(&["--address", address]).await;
        let headers = [("Host", "models.example")];
        let reply = Reply::read(send(server.address, line, &headers, b"").await).await;
        assert_eq!(reply.status, status, "{address}");
    }
}

/// When every slot and the queue are taken, clients are told to come back.
#[tokio::test]
async fn a_full_server_says_so() {
    let server = Server::start(&["--slots=1", "--queue=1", LONG_CONTEXT]).await;
    let forever = json!({
        "prompt": "Go", "max_tokens": FOREVER, "ignore_eos": true, "stream": true,
    });
    let running = send_json(server.address, "/v1/completions", &forever).await;
    server.wait_for("answers_running", 1.0).await;
    let waiting = send_json(server.address, "/v1/completions", &forever).await;
    server.wait_for("answers_waiting", 1.0).await;
    let reply = post(server.address, "/v1/completions", &forever).await;
    assert_eq!(reply.status, 429);
    assert_eq!(reply.header("retry-after"), Some("1"));
    assert_eq!(reply.json().await["error"]["type"], "rate_limit_error");
    assert_eq!(server.metric("requests_total{outcome=\"busy\"}").await, 1.0);
    drop((running, waiting));
    server.wait_for("answers_running", 0.0).await;
    server
        .complete(json!({"prompt": "Go", "max_tokens": 1}))
        .await;
}

/// Running answers finish after the signal to stop, and nobody new gets in.
#[tokio::test]
async fn stopping_waits_for_running_answers() {
    let server = Server::start(&[]).await;
    let body = json!({
        "prompt": "Go", "max_tokens": 300, "ignore_eos": true, "stream": true,
    });
    let mut reply = post(server.address, "/v1/completions", &body).await;
    let first = reply.event().await.unwrap().unwrap();
    server.stop.send(()).unwrap();
    let mut events: Vec<Value> = vec![serde_json::from_str(&first).unwrap()];
    events.extend(reply.events().await);
    assert_eq!(assemble(&events, "/text")[0].1, "length");
    soon(server.task).await.unwrap().unwrap();
    let refused = tokio::net::TcpStream::connect(server.address).await;
    assert!(refused.is_err(), "nobody listens any more");
}

/// Answers that take longer than the grace period end with an error.
#[tokio::test]
async fn stopping_does_not_wait_forever() {
    let server = Server::start(&["--grace=0", LONG_CONTEXT]).await;
    let mut body = json!({
        "prompt": "Go", "max_tokens": FOREVER, "ignore_eos": true, "stream": true,
    });
    let mut streamed = post(server.address, "/v1/completions", &body).await;
    assert!(streamed.event().await.unwrap().is_some());
    body["stream"] = json!(false);
    let whole = send_json(server.address, "/v1/completions", &body).await;
    server.wait_for("answers_running", 2.0).await;
    server.stop.send(()).unwrap();
    let mut last = None;
    while let Some(event) = streamed.event().await.unwrap() {
        last = Some(event);
    }
    let last: Value = serde_json::from_str(&last.unwrap()).unwrap();
    assert_eq!(last["error"]["type"], "server_error");
    assert_eq!(Reply::read(whole).await.status, 503);
    soon(server.task).await.unwrap().unwrap();
}

/// The routes that describe the server.
#[tokio::test]
async fn the_server_describes_itself() {
    let server = Server::start(&["--context=77"]).await;
    let health = get(server.address, "/health").await;
    assert_eq!(
        (health.status, health.json().await),
        (200, json!({"status": "ok"}))
    );
    let models = get(server.address, "/v1/models").await.json().await;
    let model = &models["data"][0];
    assert_eq!(
        (&model["id"], &model["max_model_len"]),
        (&json!("tiny"), &json!(77))
    );
    assert_eq!(
        &get(server.address, "/v1/models/tiny").await.json().await,
        model
    );
    for unknown in ["/v1/models/other", "/v1/models/%FF", "/v1/models/a/b"] {
        assert_eq!(get(server.address, unknown).await.status, 404, "{unknown}");
    }
    let metrics = get(server.address, "/metrics").await;
    let kind = metrics.header("content-type").unwrap().to_owned();
    assert!(kind.starts_with("text/plain; version=0.0.4"), "{kind}");
}
