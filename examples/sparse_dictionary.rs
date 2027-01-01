//! Take a model's activation apart with a sparse dictionary, and put it back.
//!
//! A sparse dictionary writes an activation `x` as a sum of a few learned
//! directions, `x ≈ b + Σ_j f_j d_j`. For one batch, [`report`] prints
//!
//! 1. the strongest features `f_j` at each token,
//! 2. how much of the activation's variance the sum explains, and how much of
//!    the model's next-token loss survives when the sum replaces the activation,
//! 3. what the model predicts after one feature is removed, and which tokens
//!    make that feature most active.
//!
//! Without arguments nothing is loaded. The example trains a small transformer
//! to count: in `+3 7 0 3 +1 4 5 6 +2 8 0 2`, every digit is the digit before it
//! plus the latest step, modulo 10. Then it trains a TopK dictionary on what the
//! transformer's MLP reads, and reports on sentences that neither has seen:
//!
//! ```text
//! cargo run --release --locked --features autodiff --example sparse_dictionary
//! ```
//!
//! With local folders it loads a model and a published dictionary for it. The
//! published name of the activation decides where the dictionary attaches:
//!
//! ```text
//! cargo run --release --locked --features autodiff,tokenizers --example sparse_dictionary -- \
//!     --model models/gpt2 \
//!     --dictionary models/gpt2-small-res-jb/blocks.8.hook_resid_pre \
//!     --center-channels true \
//!     --text "<|endoftext|>The capital of France is Paris."
//! ```
//!
//! `--tokens 50256,464,3139,286,4881,318,6342,13`, the same sentence in GPT-2's
//! token IDs, replaces the text and the `tokenizers` feature, and `--layer 5`
//! selects one layer of a circuit-tracer folder. `--input-scale` and
//! `--center-channels` state what some files leave out; `DICTIONARIES.md`
//! explains both and lists the formats.
//!
//! Activations are F32 on the CPU, `[batch, token, channel]`.

use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error as StdError,
    path::Path,
};

use burn::{
    backend::{Autodiff, Flex},
    module::AutodiffModule,
    optim::{AdamConfig, AdamWConfig, GradientsParams, Optimizer},
    tensor::{Int, Tensor, TensorData, activation::softmax, backend::Backend},
};
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalLmInput, CausalLmOutput, ForwardOptions, LogitsSelection,
    SplitMix64, TokenMask,
    architecture::{
        Activation, AttentionSpec, DecoderLayerSpec, DecoderSpec, DenseFeedForwardSpec,
        FeedForwardSpec, HookedModel, MixerSpec, NormPlacement, NormalizationSpec,
        PositionEncodingSpec, ResidualTopology, RopeScaling,
    },
    checkpoint::{DTypePolicy, LoadOptions, TensorDType},
    dictionary::{
        ActivationDictionary, ActivationSite, AttachedDictionary, BlockLayouts, FeatureActivation,
        InputPolicy, PublishedSite, ReconstructionStatistics, SparseAutoencoder,
        SparseAutoencoderConfig, SparseFeatures, SplicedLoss,
        load::{self, DictionaryLoadOptions, PublishedDictionary},
    },
    intervention::Hooks,
    models::{
        custom::ModularCausalLm,
        gpt2::{Gpt2Config, Gpt2ForCausalLm},
    },
    training::cross_entropy,
};

/// CPU backend with F32 activations and I32 token IDs.
type Cpu = Flex<f32, i32>;
/// The same backend with gradients.
type Ad = Autodiff<Cpu>;
/// Any failure, with its explanation.
type Failure = Box<dyn StdError>;

/// Runs the download-free demonstration, or reports on local files.
fn main() -> Result<(), Failure> {
    let arguments = arguments(std::env::args().skip(1))?;
    if arguments.is_empty() {
        demonstration()?;
    } else {
        published(&arguments)?;
    }
    Ok(())
}

// The report, for any causal model and any dictionary.

/// A batch in which to look at activations.
struct Sample<'a> {
    /// Rows of equal length, without padding.
    input: CausalLmInput<Cpu>,
    /// First position whose token can be predicted from those before it.
    first_predicted: usize,
    /// Text of a token.
    name: &'a dyn Fn(i64) -> String,
}

/// Rows of tokens without padding.
fn unpadded<B: Backend>(token_ids: Tensor<B, 2, Int>) -> CausalLmInput<B> {
    CausalLmInput {
        token_ids,
        token_mask: None,
        position_ids: None,
    }
}

/// Logits of every position.
fn all_logits() -> ForwardOptions {
    ForwardOptions {
        logits: LogitsSelection::All,
        ..ForwardOptions::default()
    }
}

/// Mean cross-entropy, in nats, of the tokens from position `first` on, each
/// predicted from the logits one position earlier.
fn next_token_loss<B: Backend>(
    logits: Tensor<B, 3>,
    tokens: Tensor<B, 2, Int>,
    first: usize,
) -> transformers::Result<Tensor<B, 1>> {
    let [batch, length, vocabulary] = logits.dims();
    let predicted = batch * (length - first);
    let logits = logits.slice([0..batch, first - 1..length - 1, 0..vocabulary]);
    let targets = tokens.slice([0..batch, first..length]);
    cross_entropy(
        logits.reshape([predicted, vocabulary]),
        targets.reshape([predicted]),
    )
}

/// Prints what a dictionary finds in a sample and how well it replaces the activation.
fn report<M, D>(
    model: &M,
    sample: &Sample<'_>,
    attached: &AttachedDictionary<'_, Cpu, D>,
) -> Result<(ReconstructionStatistics, SplicedLoss), Failure>
where
    M: HookedModel<Cpu, Input = CausalLmInput<Cpu>, Output = CausalLmOutput<Cpu>>,
    D: ActivationDictionary<Cpu> + ?Sized,
{
    let tokens = sample.input.token_ids.clone();
    let last = tokens.dims()[1] - 1;
    // Runs the model with some hooks.
    let run = |hooks: &mut Hooks<'_, Cpu>| {
        let output = model.forward_with_hooks(sample.input.clone(), &all_logits(), hooks)?;
        transformers::Result::Ok(output.logits)
    };

    // ANCHOR: read
    // Features of the unmodified model.
    let mut hooks = Hooks::new();
    let captured = attached.capture(&mut hooks);
    let clean = run(&mut hooks)?;
    let features = captured.features(&hooks)?;
    let mut statistics = ReconstructionStatistics::new();
    captured.record(&hooks, &mut statistics)?;
    // ANCHOR_END: read
    println!("{:<16} strongest features", "token");
    let first_row = tokens.clone().into_data();
    for (position, token) in first_row.iter::<i64>().take(last + 1).enumerate() {
        let strongest = features.top(0, position, 4);
        let strongest = strongest.iter().map(|active| {
            let text = format!("{} ({:.2})", active.feature, active.value);
            format!("{text:<16}")
        });
        let name = (sample.name)(token);
        println!("{name:<16} {}", strongest.collect::<String>().trim_end());
    }

    // ANCHOR: fidelity
    // Fidelity: the activation as it is, replaced by the dictionary's output, and set to zero.
    let loss = attached.spliced_loss(|hooks| {
        let loss = next_token_loss(run(hooks)?, tokens.clone(), sample.first_predicted)?;
        Ok(f64::from(loss.into_scalar()))
    })?;
    // ANCHOR_END: fidelity
    println!(
        "\n{:.1} of {} features active per token; explained variance {}",
        features.mean_active(),
        features.shape()[2],
        percent(statistics.explained_variance()),
    );
    println!(
        "next-token loss {:.4} clean, {:.4} spliced, {:.4} without the activation: {} recovered",
        loss.clean,
        loss.spliced,
        loss.ablated,
        percent(loss.recovered()),
    );

    // Cause and effect: remove the last token's strongest feature everywhere.
    let Some(strongest) = features.top(0, last, 1).first().copied() else {
        return Ok((statistics, loss));
    };
    // ANCHOR: cause
    let mut hooks = Hooks::new();
    attached.ablate(&mut hooks, strongest.feature)?;
    let ablated = run(&mut hooks)?;
    // ANCHOR_END: cause
    println!(
        "\nafter the last token of the first row the model predicts {}, without feature {} {}",
        prediction(clean, last, sample.name),
        strongest.feature,
        prediction(ablated, last, sample.name),
    );
    println!(
        "\nfeature {} is most active on the last token of",
        strongest.feature
    );
    let places = most_active(&features, strongest.feature, sample);
    for (text, value) in places.iter().take(6) {
        println!("  {text:<16} {value:.2}");
    }
    Ok((statistics, loss))
}

// ANCHOR: meaning
/// Where a feature is active, strongest first: each token after up to three before it.
///
/// Equal texts are listed once, with the largest value.
fn most_active(
    features: &SparseFeatures,
    feature: usize,
    sample: &Sample<'_>,
) -> Vec<(String, f64)> {
    let [rows, length, _] = features.shape();
    let tokens = sample.input.token_ids.clone().into_data();
    let names: Vec<String> = tokens.iter::<i64>().map(sample.name).collect();
    let mut found = Vec::new();
    for row in 0..rows {
        for position in 0..length {
            let active = features.token(row, position).unwrap_or_default();
            if let Some(active) = active.iter().find(|active| active.feature == feature) {
                let start = position.saturating_sub(3);
                let text = &names[row * length + start..=row * length + position];
                found.push((text.join(" "), active.value));
            }
        }
    }
    found.sort_by(|left, right| right.1.total_cmp(&left.1));
    let mut seen = BTreeSet::new();
    found.retain(|(text, _)| seen.insert(text.clone()));
    found
}
// ANCHOR_END: meaning

/// Formats a fraction that may be undefined.
fn percent(fraction: Option<f64>) -> String {
    fraction.map_or("undefined".into(), |value| {
        format!("{:.1} %", 100.0 * value)
    })
}

/// The most probable token after `position` of the first row, with its probability.
fn prediction(logits: Tensor<Cpu, 3>, position: usize, name: &dyn Fn(i64) -> String) -> String {
    let [_, _, vocabulary] = logits.dims();
    let logits = logits.slice([0..1, position..position + 1, 0..vocabulary]);
    softmax(logits, 2)
        .into_data()
        .iter::<f32>()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(&right.1))
        .map_or(String::new(), |(token, probability)| {
            format!("{:?} ({:.1} %)", name(token as i64), 100.0 * probability)
        })
}

// Without downloads: a synthetic language, a small transformer, and a dictionary.

/// The first tokens of the language are the digits below this number; the steps follow them.
const DIGITS: usize = 10;
/// Steps `+1`, `+2`, … by which a sentence counts.
const STEPS: usize = 3;
/// Groups of a sentence, each of which states a step and counts on by it.
const GROUPS: usize = 3;
/// Tokens of a group: the step and three digits.
const GROUP: usize = 4;
/// Tokens of a sentence.
const LENGTH: usize = GROUPS * GROUP;
/// Residual width of the transformer.
const WIDTH: usize = 24;
/// Features of the dictionary.
const FEATURES: usize = 96;
/// Sentences in each training batch.
const BATCH: usize = 32;
/// Seed of the initial parameters and of the batches.
const SEED: u64 = 20_261_224;

/// Trains a model and a dictionary, and requires that the dictionary preserves the model.
fn demonstration() -> Result<(), Failure> {
    Cpu::seed(&Default::default(), SEED);
    let model = train_model(200)?;
    // ANCHOR: site
    // Published dictionaries name their activation like this. It is the residual
    // stream that the MLP reads, after attention has added the latest step.
    let published: PublishedSite = "blocks.0.hook_resid_mid".parse()?;
    let site = architecture().published_site(published)?;
    // ANCHOR_END: site
    let dictionary = train_dictionary(&model, &site, 400)?;

    println!("\n{published}, in sentences held out from both:\n");
    let sentences = sentences::<Cpu>(true);
    let rows = sentences.dims()[0];
    let sample = Sample {
        // Without its last digit, a sentence ends where the model has something to predict.
        input: unpadded(sentences.slice([0..rows, 0..LENGTH - 1])),
        first_predicted: 2, // The first digit is random.
        name: &|token| match token as usize {
            digit if digit < DIGITS => digit.to_string(),
            step => format!("+{}", step - DIGITS + 1),
        },
    };
    // ANCHOR: attach
    let attached = AttachedDictionary::new(&dictionary, site);
    // ANCHOR_END: attach
    let (statistics, loss) = report(&model, &sample, &attached)?;
    if statistics.explained_variance() < Some(0.9) || loss.recovered() < Some(0.9) {
        return Err("the dictionary must explain and recover at least 90 %".into());
    }
    Ok(())
}

/// Every sentence of one of two disjoint sets, `[sentence, LENGTH]`.
///
/// A sentence is determined by its steps and by the invisible digit from which
/// it starts to count. A quarter of all combinations is held out.
fn sentences<B: Backend>(held_out: bool) -> Tensor<B, 2, Int> {
    let mut tokens = Vec::new();
    for choice in 0..DIGITS * STEPS.pow(GROUPS as u32) {
        let mut digit = choice % DIGITS;
        let steps: [usize; GROUPS] = std::array::from_fn(|group| {
            1 + (choice / DIGITS / STEPS.pow(group as u32) + group) % STEPS
        });
        let mix = (1..).zip(steps).map(|(factor, step)| factor * step);
        if (digit + mix.sum::<usize>()).is_multiple_of(4) != held_out {
            continue;
        }
        for step in steps {
            tokens.push((DIGITS + step - 1) as i64);
            for _ in 1..GROUP {
                digit = (digit + step) % DIGITS;
                tokens.push(digit as i64);
            }
        }
    }
    let rows = tokens.len() / LENGTH;
    Tensor::from_data(TensorData::new(tokens, [rows, LENGTH]), &Default::default())
}

/// Draws the row numbers of a batch, each below `rows`.
fn draw<B: Backend>(random: &mut SplitMix64, rows: usize) -> Tensor<B, 1, Int> {
    let batch = (0..BATCH).map(|_| (random.next_u64() % rows as u64) as i64);
    let batch = TensorData::new(batch.collect::<Vec<_>>(), [BATCH]);
    Tensor::from_data(batch, &Default::default())
}

/// One pre-normalized block with rotary attention and a gated MLP.
fn architecture() -> DecoderSpec {
    let norm = NormalizationSpec::Rms {
        epsilon: 1e-6,
        zero_centered: false,
    };
    let block = DecoderLayerSpec {
        mixer: MixerSpec::Attention(AttentionSpec {
            query_heads: 3,
            key_value_heads: 3,
            head_dim: 8,
            query_key_norm: false,
            output_gate: false,
            position: PositionEncodingSpec::Rope {
                theta: 10_000.0,
                rotary_dim: 8,
                scaling: RopeScaling::None,
            },
        }),
        feed_forward: FeedForwardSpec::Dense(DenseFeedForwardSpec {
            intermediate_size: 4 * WIDTH,
            activation: Activation::Silu,
            bias: false,
        }),
        mixer_norm: norm,
        feed_forward_norm: norm,
        norm_placement: NormPlacement::Pre,
        residual: ResidualTopology::Add,
    };
    DecoderSpec {
        vocabulary_size: DIGITS + STEPS,
        hidden_size: WIDTH,
        layers: vec![block],
        final_norm: norm,
        tie_word_embeddings: false,
        max_position_embeddings: LENGTH,
        embedding_scale: None,
        final_logit_softcap: None,
    }
}

/// Trains the transformer on next-token prediction.
///
/// Decoupled weight decay keeps it from learning the training sentences by heart.
fn train_model(steps: usize) -> Result<ModularCausalLm<Cpu>, Failure> {
    let spec = architecture();
    let policy = spec.scaled_init_policy(0.1);
    let mut model = ModularCausalLm::<Ad>::init_with(spec, &policy, &Default::default())?;
    let sentences = sentences::<Ad>(false);
    let rows = sentences.dims()[0];
    let mut random = SplitMix64::new(SEED);
    let mut adam = AdamWConfig::new().with_weight_decay(0.1).init();
    let mut last = f32::NAN;
    for _ in 0..steps {
        let batch = sentences.clone().select(0, draw(&mut random, rows));
        let logits = model
            .forward(unpadded(batch.clone()), &all_logits())?
            .logits;
        let loss = next_token_loss(logits, batch, 2)?;
        last = loss.clone().into_scalar();
        let gradients = GradientsParams::from_grads(loss.backward(), &model);
        model = adam.step(1e-2, model, gradients);
    }
    println!("transformer: next-token loss {last:.4} after {steps} steps");
    Ok(model.valid())
}

// ANCHOR: train
/// Trains a TopK sparse autoencoder on one activation of the frozen model.
fn train_dictionary(
    model: &ModularCausalLm<Cpu>,
    site: &ActivationSite,
    steps: usize,
) -> Result<SparseAutoencoder<Cpu>, Failure> {
    // The data are captured activations; the model needs to run only once.
    let mut hooks = Hooks::new();
    let captured = site.capture(&mut hooks);
    let input = unpadded(sentences(false));
    model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;
    let activation = Tensor::<Ad, 3>::from_inner(captured.get(&hooks)?);
    let rows = activation.dims()[0];

    let mut dictionary =
        SparseAutoencoderConfig::new(WIDTH, FEATURES, FeatureActivation::TopK { k: 4 })
            .with_input(InputPolicy::subtracting_decoder_bias())
            .init::<Ad>(&Default::default())?;
    let mut random = SplitMix64::new(SEED);
    let mut adam = AdamConfig::new().init();
    let mut last = f32::NAN;
    for _ in 0..steps {
        let batch = activation.clone().select(0, draw(&mut random, rows));
        // TopK fixes the number of active features, so no sparsity penalty is needed.
        let loss = dictionary.loss(batch, None, 0.0)?.total;
        last = loss.clone().into_scalar();
        let gradients = GradientsParams::from_grads(loss.backward(), &dictionary);
        dictionary = adam.step(5e-3, dictionary, gradients);
    }
    println!("dictionary: squared error {last:.4} per token after {steps} steps");
    Ok(dictionary.valid())
}
// ANCHOR_END: train

// With local files.

/// Loads a model and a dictionary from the folders in `arguments` and reports on one text.
fn published(arguments: &BTreeMap<String, String>) -> Result<(), Failure> {
    let get = |name: &str| arguments.get(name).map(String::as_str);
    let require = |name: &str| get(name).ok_or_else(|| format!("--{name} is missing"));
    let (root, path) = (Path::new(require("model")?), require("dictionary")?);
    let device = Default::default();
    let options = DictionaryLoadOptions {
        dtype: DTypePolicy::Cast(TensorDType::F32),
        input_scale: get("input-scale").map(str::parse).transpose()?,
        center_channels: get("center-channels").map(str::parse).transpose()?,
        ..DictionaryLoadOptions::default()
    };
    let dictionary = match get("layer") {
        Some(layer) => load::circuit_tracer::<Cpu>(path, layer.parse()?, &options, &device)?,
        None => load::dictionary(path, &options, &device)?,
    };
    println!(
        "{:?} from {} to {}, trained on {}",
        dictionary.dictionary.kind(),
        dictionary.source()?,
        dictionary.target()?,
        dictionary.model.as_deref().unwrap_or("an unnamed model"),
    );
    let (tokens, name) = tokens(root, get("tokens"), get("text"))?;

    // GPT-2 is loaded by its own module, every other causal family by the registry.
    let config = root.join("config.json");
    let config =
        std::fs::read(&config).map_err(|error| format!("{}: {error}", config.display()))?;
    let family: serde_json::Value = serde_json::from_slice(&config)?;
    if family["model_type"] == "gpt2" {
        let config: Gpt2Config = serde_json::from_slice(&config)?;
        let mut model = Gpt2ForCausalLm::<Cpu>::init(config, &device)?;
        model.load_checkpoint(root, &LoadOptions::default())?;
        return report_on_text(&model, &dictionary, tokens, &name);
    }
    let options = AutoLoadOptions {
        checkpoint: LoadOptions {
            dtype_policy: DTypePolicy::Cast(TensorDType::F32),
            ..LoadOptions::default()
        },
        load_tokenizer: false,
        ..AutoLoadOptions::default()
    };
    let model = AutoCausalLm::<Cpu>::load_local(root, &options, &device)?;
    report_on_text(&model, &dictionary, tokens, &name)
}

/// Attaches a published dictionary to a model and reports on one row of tokens.
///
/// The first token is left alone and not counted. Its activation is often an
/// outlier that would dominate every average, whatever the dictionary does;
/// `DICTIONARIES.md` gives an example.
fn report_on_text<M>(
    model: &M,
    dictionary: &PublishedDictionary<Cpu>,
    tokens: Vec<i64>,
    name: &dyn Fn(i64) -> String,
) -> Result<(), Failure>
where
    M: HookedModel<Cpu, Input = CausalLmInput<Cpu>, Output = CausalLmOutput<Cpu>> + BlockLayouts,
{
    let length = tokens.len();
    if length < 2 {
        return Err("give at least two tokens".into());
    }
    let tokens = Tensor::from_data(TensorData::new(tokens, [1, length]), &Default::default());
    let positions = Tensor::<Cpu, 1, Int>::arange(0..length as i64, &Default::default());
    let in_scope = TokenMask::new(positions.greater_elem(0).reshape([1, length]));
    let attached = dictionary.attach(model)?.with_mask(in_scope);
    let sample = Sample {
        input: unpadded(tokens),
        first_predicted: 1,
        name,
    };
    report(model, &sample, &attached)?;
    Ok(())
}

/// Names tokens for the report.
type TokenNames = Box<dyn Fn(i64) -> String>;

/// Token IDs given as numbers, or those of a text, with the function that names them.
fn tokens(
    root: &Path,
    ids: Option<&str>,
    text: Option<&str>,
) -> Result<(Vec<i64>, TokenNames), Failure> {
    match (ids, text) {
        (Some(ids), None) => {
            let ids = ids.split(',').map(|id| id.trim().parse());
            Ok((
                ids.collect::<Result<_, _>>()?,
                Box::new(|id| id.to_string()),
            ))
        }
        (None, Some(text)) => tokenize(root, text),
        _ => Err("give either --text or --tokens".into()),
    }
}

/// Encodes a text with the model's own tokenizer and the special tokens it adds.
#[cfg(feature = "tokenizers")]
fn tokenize(root: &Path, text: &str) -> Result<(Vec<i64>, TokenNames), Failure> {
    let tokenizer = transformers::LocalTokenizer::from_directory(root)?;
    let encoded = tokenizer.encode(text, &transformers::EncodeOptions::default())?;
    let tokens = encoded.token_ids()[0].iter().map(|id| i64::from(*id));
    let name = move |id: i64| {
        let text = u32::try_from(id)
            .ok()
            .and_then(|id| tokenizer.decode(&[id], false).ok());
        text.map_or(id.to_string(), |text| text.replace('\n', "\\n"))
    };
    Ok((tokens.collect(), Box::new(name)))
}

/// Explains how to give a text.
#[cfg(not(feature = "tokenizers"))]
fn tokenize(_root: &Path, _text: &str) -> Result<(Vec<i64>, TokenNames), Failure> {
    Err("--text needs --features autodiff,tokenizers; or give token IDs with --tokens".into())
}

/// Reads `--name value` pairs with known names.
fn arguments(
    mut arguments: impl Iterator<Item = String>,
) -> Result<BTreeMap<String, String>, Failure> {
    let known = [
        "model",
        "dictionary",
        "layer",
        "text",
        "tokens",
        "input-scale",
        "center-channels",
    ];
    let mut found = BTreeMap::new();
    while let Some(argument) = arguments.next() {
        let name = argument
            .strip_prefix("--")
            .filter(|name| known.contains(name));
        let name = name.ok_or_else(|| {
            format!(
                "unknown argument {argument:?}; known are --{}",
                known.join(", --")
            )
        })?;
        let value = arguments
            .next()
            .ok_or_else(|| format!("--{name} needs a value"))?;
        found.insert(name.to_owned(), value);
    }
    Ok(found)
}

#[cfg(test)]
#[path = "sparse_dictionary/tests.rs"]
mod tests;
