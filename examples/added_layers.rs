//! Put a layer of your own into a model: a transcoder learns an MLP, then takes its place.
//!
//! Run: cargo run --release --locked --features autodiff --example added_layers
//!
//! A transcoder computes an MLP's output from its input through a layer of sparse
//! features, which are easier to interpret than the MLP's neurons. This example
//!
//! 1. captures the inputs and outputs of one MLP with hooks,
//! 2. trains a transcoder on them with plain Burn,
//! 3. lets the model compute the transcoder instead of the MLP, and clamps one
//!    feature while the model generates text with its cache,
//! 4. runs both and adds what the transcoder misses, so that the model computes
//!    what it did before and an ablation shows the effect of one feature alone.
//!
//! The tiny model has random weights and needs no download. It shows the mechanics;
//! features of a real model need real activations. `AutoCausalLm::load_local` returns
//! a model that takes the same layer, if the checkpoint belongs to the Llama family or
//! to Gemma. In the other families layers can be inserted after an activation, but not
//! yet replace a computation or run while text is generated.

use burn::{
    backend::{Autodiff, Flex},
    module::{AutodiffModule, Module},
    nn::{Linear, LinearConfig},
    optim::{AdamConfig, GradientsParams, Optimizer},
    tensor::{
        Distribution, Int, Tensor,
        activation::relu,
        backend::{Backend, BackendTypes},
    },
};
use transformers::{
    CausalGenerationRequest, CausalLmInput, CausalLmOutput, ForwardOptions, GenerationConfig,
    HookedCausalLanguageModel, HookedModel, LogitsSelection, Result,
    cache::CacheConfig,
    extension::{ExtendedModel, LayerStep, TokenLayer},
    generation::generate_causal_with_hooks,
    intervention::{Axis, Component, Hooks, Layer, Point, PointInfo},
    models::AutoCausalLm,
};

/// CPU tensor backend with F32 activations and I32 token IDs.
type Cpu = Flex<f32, i32>;
/// The backend's device.
type Device = <Cpu as BackendTypes>::Device;

/// Channels of the model's residual stream.
const WIDTH: usize = 16;
/// Features of the transcoder.
const FEATURES: usize = 64;
/// Number of different tokens.
const VOCABULARY: usize = 64;

// ANCHOR: layer
/// Computes `D relu(E x + e) + d` for the input `x` of an MLP.
#[derive(Module, Debug)]
struct Transcoder<B: Backend> {
    /// Encoder `E` and `e`, from channels to features.
    encoder: Linear<B>,
    /// Decoder `D` and `d`, from features to channels.
    decoder: Linear<B>,
    /// Whether to add the part of the original output that the features miss.
    #[module(skip)]
    adds_error: bool,
}

impl<B: Backend> Transcoder<B> {
    /// Creates an untrained transcoder that stands alone.
    fn new(device: &B::Device) -> Self {
        Self {
            encoder: LinearConfig::new(WIDTH, FEATURES).init(device),
            decoder: LinearConfig::new(FEATURES, WIDTH).init(device),
            adds_error: false,
        }
    }

    /// Address of the features, `[batch, token, feature]`, of the transcoder at `layer`.
    fn features(layer: Layer) -> Point<3> {
        layer.point("features", [Axis::Batch, Axis::Token, Axis::Channel])
    }

    /// Computes the features of `[batch, token, channel]` states.
    fn encode(&self, input: Tensor<B, 3>) -> Tensor<B, 3> {
        relu(self.encoder.forward(input))
    }
}

/// Every token is transcoded on its own, so cached generation needs nothing more.
impl<B: Backend> TokenLayer for Transcoder<B> {
    /// The backend of the matrices.
    type Backend = B;

    /// Lists the features, so that hooks can capture and edit them.
    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        vec![Self::features(layer).info()]
    }

    /// Computes the MLP's output, or what the features make of it.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let features = self.encode(hidden.clone());
        // Hooks act here.
        let edited = step.apply(Self::features(step.layer()), features.clone())?;
        let output = self.decoder.forward(edited);
        if !self.adds_error {
            return Ok(output);
        }
        let error = step.original(hidden)? - self.decoder.forward(features);
        Ok(output + error)
    }
}
// ANCHOR_END: layer

/// Runs the four steps and checks each result.
fn main() -> Result<()> {
    let device = Default::default();
    Cpu::seed(&device, 7);
    let model = tiny_model(&device)?;
    let mlp = Layer::decoder(1).mlp();

    // 1. What the MLP reads and writes, for tokens to train on and others to test with.
    let (inputs, outputs) = activations(&model, random_tokens(48, &device), mlp)?;
    let (held_out, expected) = activations(&model, random_tokens(16, &device), mlp)?;

    // 2. Training needs neither the model nor hooks.
    let transcoder = train(inputs, outputs);
    let features = transcoder.encode(held_out);
    let unexplained = variance(transcoder.decoder.forward(features.clone()) - expected.clone())
        / variance(expected);
    let active = features.clone().greater_elem(0.0).float().mean();
    println!(
        "The transcoder misses {:.1}% of the MLP's variance and uses {:.0}% of its features per token.",
        100.0 * unexplained,
        100.0 * active.into_scalar()
    );
    assert!(unexplained < 0.2, "training should explain the MLP");
    let strongest = features
        .mean_dim(1)
        .mean_dim(0)
        .flatten::<1>(0, 2)
        .argmax(0);
    let strongest = strongest.into_scalar() as usize;

    // 3. The model computes the transcoder instead of the MLP.
    let prompt = random_tokens(1, &device).narrow(1, 0, 4);
    let original = logits(&model, prompt.clone(), &mut Hooks::new())?;
    let mut without = Hooks::new();
    without.edit(mlp.output(), |output| output.zeros_like());
    let without = logits(&model, prompt.clone(), &mut without)?;

    // ANCHOR: replace
    let mut replaced = ExtendedModel::new(model.clone());
    let address = replaced.replace(mlp, transcoder.clone())?;
    // ANCHOR_END: replace
    let with = logits(&replaced, prompt.clone(), &mut Hooks::new())?;
    println!(
        "The logits move by up to {:.3} without the MLP, and by up to {:.3} with the transcoder instead.",
        largest(without - original.clone()),
        largest(with - original.clone())
    );

    // ANCHOR: clamp
    // The layer is part of the model, and hooks reach its features in every cached pass.
    let feature = Transcoder::<Cpu>::features(address).channels(strongest..=strongest);
    let mut clamp = Hooks::new();
    clamp.edit(feature, |feature| feature.full_like(40.0));
    // ANCHOR_END: clamp
    println!("Text generated with the transcoder:");
    let text = generate(&replaced, &prompt, &mut Hooks::new())?;
    println!("  as it is                {text:?}");
    let text = generate(&replaced, &prompt, &mut clamp)?;
    println!("  with feature {strongest:>2} at 40   {text:?}");

    // 4. With the error added, nothing changes until a feature does.
    // ANCHOR: wrap
    let mut faithful = ExtendedModel::new(model);
    let watching = Transcoder {
        adds_error: true,
        ..transcoder
    };
    let address = faithful.wrap(mlp, watching)?;
    // ANCHOR_END: wrap
    let same = logits(&faithful, prompt.clone(), &mut Hooks::new())?;
    let gap = largest(same - original.clone());
    assert!(
        gap < 1e-4,
        "the error should restore the output, off by {gap}"
    );

    // ANCHOR: ablate
    let feature = Transcoder::<Cpu>::features(address).channels(strongest..=strongest);
    let mut ablation = Hooks::new();
    ablation.edit(feature, |feature| feature.zeros_like());
    // ANCHOR_END: ablate
    let effect = largest(logits(&faithful, prompt, &mut ablation)? - original);
    assert!(
        effect > gap,
        "ablating the strongest feature should change the logits"
    );
    println!(
        "With the MLP's error added back, the logits stay within {gap:.1e}, and ablating feature \
         {strongest} moves them by up to {effect:.3}."
    );
    Ok(())
}

/// Builds a two-block Llama with random weights, as `load_local` would build a trained one.
fn tiny_model(device: &Device) -> Result<AutoCausalLm<Cpu>> {
    let config = format!(
        r#"{{"model_type": "llama", "vocab_size": {VOCABULARY}, "hidden_size": {WIDTH},
            "intermediate_size": 32, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 4,
            "max_position_embeddings": 32}}"#
    );
    AutoCausalLm::from_config_json(&config, device)
}

/// Draws `[rows, 12]` token IDs uniformly.
fn random_tokens(rows: usize, device: &Device) -> Tensor<Cpu, 2, Int> {
    let range = Distribution::Uniform(0.0, VOCABULARY as f64);
    Tensor::<Cpu, 2>::random([rows, 12], range, device).int()
}

/// Reads what a computation of the model gets and what it returns, `[row, token, channel]`.
fn activations(
    model: &AutoCausalLm<Cpu>,
    tokens: Tensor<Cpu, 2, Int>,
    component: Component,
) -> Result<(Tensor<Cpu, 3>, Tensor<Cpu, 3>)> {
    let mut hooks = Hooks::new();
    let input = hooks.capture(component.input());
    let output = hooks.capture(component.output());
    model.forward_with_hooks(
        CausalLmInput::new(tokens),
        &ForwardOptions::default(),
        &mut hooks,
    )?;
    Ok((hooks.get(&input)?, hooks.get(&output)?))
}

// ANCHOR: train
/// Fits a transcoder to an MLP's inputs and outputs: squared error plus an L1 penalty on features.
fn train(inputs: Tensor<Cpu, 3>, outputs: Tensor<Cpu, 3>) -> Transcoder<Cpu> {
    let inputs = Tensor::<Autodiff<Cpu>, 3>::from_inner(inputs);
    let outputs = Tensor::from_inner(outputs);
    let mut transcoder = Transcoder::new(&inputs.device());
    let mut optimizer = AdamConfig::new().init();
    for _ in 0..600 {
        let features = transcoder.encode(inputs.clone());
        let error = transcoder.decoder.forward(features.clone()) - outputs.clone();
        let loss = error.square().mean() + features.mean() * 1e-3;
        let gradients = GradientsParams::from_grads(loss.backward(), &transcoder);
        transcoder = optimizer.step(1e-2, transcoder, gradients);
    }
    transcoder.valid()
}
// ANCHOR_END: train

/// Computes the logits of every token in one stateless pass.
fn logits<M>(
    model: &M,
    tokens: Tensor<Cpu, 2, Int>,
    hooks: &mut Hooks<'_, Cpu>,
) -> Result<Tensor<Cpu, 3>>
where
    M: HookedModel<Cpu, Input = CausalLmInput<Cpu>, Output = CausalLmOutput<Cpu>>,
{
    let options = ForwardOptions {
        logits: LogitsSelection::All,
        ..Default::default()
    };
    let output = model.forward_with_hooks(CausalLmInput::new(tokens), &options, hooks)?;
    Ok(output.logits)
}

/// Continues the prompt greedily with the model's cache.
fn generate<M: HookedCausalLanguageModel<Cpu>>(
    model: &M,
    prompt: &Tensor<Cpu, 2, Int>,
    hooks: &mut Hooks<'_, Cpu>,
) -> Result<Vec<u32>> {
    let request = CausalGenerationRequest {
        prompt: CausalLmInput::new(prompt.clone()),
        cache: CacheConfig::new(1, 16)?,
        generation: GenerationConfig {
            max_new_tokens: 10,
            ..Default::default()
        },
        prefill_chunk_size: None,
        vocabulary_size: VOCABULARY,
    };
    let output = generate_causal_with_hooks(model, request, hooks)?;
    Ok(output.sequences[0].token_ids.clone())
}

/// Variance over rows and tokens, summed over channels.
fn variance(states: Tensor<Cpu, 3>) -> f32 {
    let states = states.flatten::<2>(0, 1);
    let centered = states.clone() - states.mean_dim(0);
    centered.square().mean_dim(0).sum().into_scalar()
}

/// The largest absolute entry.
fn largest(difference: Tensor<Cpu, 3>) -> f32 {
    difference.abs().max().into_scalar()
}
