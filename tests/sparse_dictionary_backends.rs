//! Sparse dictionaries on an accelerator against deterministic Flex, with equal parameters.
//!
//! `tests/sparse_dictionary_goldens.rs` compares every published format with an
//! independent implementation. This suite compares two backends, and covers what
//! has no published values: all operations of every activation rule and input
//! policy, excluded tokens, losses with their gradients, and dictionaries that
//! act inside a running model, in complete and in cached passes.
//!
//! # Exact decisions
//!
//! An activation rule compares pre-activations with thresholds or with each
//! other, and where two of them are close, rounding could make two backends
//! choose different features. All parameters and activations here are therefore
//! multiples of 1/64 below four. Their products and the sums over [`WIDTH`]
//! channels have at most 17 significant bits, so F32 holds them exactly, even
//! on a GPU that rounds the factors of a matrix product to the 11 bits of TF32
//! (`tests/support/backend_numerics.rs`). Where a dictionary does not normalize
//! its input, every backend must find exactly the same features.
//!
//! Features come in pairs with equal encoder vectors and different decoder
//! vectors. They always tie, and a ranking rule must keep the one with the
//! smaller index on every backend.
//!
//! # Running
//!
//! The comparison of Flex with itself is an ordinary test, which proves that
//! the parameters are equal and the results repeatable. The accelerator tests are
//! ignored and print the largest deviation of each part:
//!
//! ```text
//! cargo test --locked --features metal,autodiff --test sparse_dictionary_backends -- --ignored --nocapture --test-threads 1
//! cargo test --locked --features cuda,autodiff --test sparse_dictionary_backends -- --ignored --nocapture --test-threads 1
//! ```
//!
//! Decoded values and gradients are not exact. They must agree within the bound
//! of `tests/support/tiny_goldens.rs` that fits the device's matrix products.

#![cfg(all(feature = "flex", feature = "autodiff"))]

#[path = "support/backend_numerics.rs"]
mod backend_numerics;
#[path = "support/tiny_goldens.rs"]
mod tiny_goldens;

use backend_numerics::{Bound, Gap, host};
use burn::{
    backend::{Autodiff, Flex},
    module::{Module, ModuleMapper, ModuleVisitor, Param},
    tensor::{
        Tensor, TensorData,
        backend::{AutodiffBackend, Backend, BackendTypes},
    },
};
use tiny_goldens::{Golden, PADDING, PREFILL, all_logits, fixture, load, mask};
use transformers::{
    AutoCausalLm, ForwardOptions, Result, SplitMix64, TokenMask,
    architecture::HookedCausalLanguageModel,
    cache::CacheConfig,
    dictionary::{
        AttachedCrossLayerTranscoder, AttachedDictionary, BlockLayouts, CrossLayerPass,
        CrossLayerTranscoder, CrossLayerTranscoderConfig, FeatureActivation, FeatureEdit,
        InputNormalization, InputPolicy, LayerFeatureEdit, PublishedSite, ReconstructionStatistics,
        SparseAutoencoder, SparseAutoencoderConfig, Transcoder, TranscoderConfig,
    },
    intervention::{Hooks, SequencePlan},
};

/// Deterministic F32 CPU backend.
type Cpu = Flex<f32, i32>;

/// The only device of [`Cpu`].
fn cpu() -> <Cpu as BackendTypes>::Device {
    Default::default()
}

/// Channels of every activation outside the model.
const WIDTH: usize = 8;
/// Channels of a transcoder's prediction.
const OUTPUT: usize = 6;
/// Features per dictionary.
const FEATURES: usize = 16;
/// Layers of the cross-layer transcoder.
const LAYERS: usize = 3;
/// Which tokens of the activations are in scope, `[batch, token]`.
const SCOPE: [[bool; 5]; 2] = [[true; 5], [false, false, true, true, true]];
/// Seed of all parameters and activations.
const SEED: u64 = 20_261_224;

/// JumpReLU whose thresholds get a gradient from pre-activations within two of them.
///
/// The default window is so narrow that it would contain none of these values.
const JUMP_RELU: FeatureActivation = FeatureActivation::JumpRelu { bandwidth: 4.0 };

/// One edit of each kind.
const EDITS: [FeatureEdit; 4] = [
    FeatureEdit::scale(2, 3.0),
    FeatureEdit::ablate(4),
    FeatureEdit::set(7, 1.5),
    FeatureEdit::add(10, -0.25),
];

// Parameters.

/// Random multiples of 1/64.
struct Grid {
    /// Source of all values.
    random: SplitMix64,
    /// Names of the modules and the parameter being filled, outermost first.
    path: Vec<String>,
}

impl Grid {
    /// Starts a stream.
    fn new(seed: u64) -> Self {
        Self {
            random: SplitMix64::new(seed),
            path: Vec::new(),
        }
    }

    /// Draws `count` values in `-bound..=bound`.
    fn draw(&mut self, count: usize, bound: u64) -> Vec<f32> {
        (0..count)
            .map(|_| (self.random.next_u64() % (128 * bound + 1)) as f32 / 64.0 - bound as f32)
            .collect()
    }

    /// Draws a `[batch, token, channel]` activation with values in `-2..=2`.
    fn activation<B: Backend>(&mut self, channels: usize, device: &B::Device) -> Tensor<B, 3> {
        let shape = [SCOPE.len(), SCOPE[0].len(), channels];
        let values = self.draw(shape.iter().product(), 2);
        Tensor::from_data(TensorData::new(values, shape), device)
    }
}

impl<B: Backend> ModuleMapper<B> for Grid {
    /// Remembers where the mapper is.
    fn enter_module(&mut self, name: &str, _container: &str) {
        self.path.push(name.to_owned());
    }

    /// Forgets the innermost name.
    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
    }

    /// Replaces a parameter; every backend draws the same values.
    ///
    /// The encoder of an odd feature equals that of the feature before it.
    /// Thresholds are not negative.
    fn map_float<const D: usize>(&mut self, parameter: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        let path = self.path.join(".");
        parameter.map(|value| {
            let shape = value.dims();
            let mut values = self.draw(shape.iter().product(), 1);
            if path.ends_with("encoder.weight") || path.ends_with("encoder.bias") {
                for pair in values.chunks_mut(2) {
                    pair[1] = pair[0];
                }
            }
            if path.ends_with("threshold") {
                for value in &mut values {
                    *value = value.abs() / 2.0;
                }
            }
            let data = TensorData::new(values, shape);
            Tensor::from_data(data, &value.device()).set_require_grad(value.is_require_grad())
        })
    }
}

/// Gives a new module the parameters that belong to `seed`.
fn filled<B: Backend, M: Module<B>>(module: Result<M>, seed: u64) -> M {
    module.unwrap().map(&mut Grid::new(seed))
}

// Results.

/// Row-major values of one operation.
struct Outcome {
    /// Operation, for messages.
    name: String,
    /// Its values.
    values: Vec<f32>,
    /// Whether all backends must agree exactly.
    exact: bool,
}

/// Values of several operations in a fixed order.
#[derive(Default)]
struct Outcomes(
    /// One entry per operation.
    Vec<Outcome>,
);

impl Outcomes {
    /// Adds host values that may differ by rounding.
    fn push(&mut self, name: impl Into<String>, values: Vec<f32>) {
        let name = name.into();
        self.0.push(Outcome {
            name,
            values,
            exact: false,
        });
    }

    /// Adds a tensor that may differ by rounding.
    fn close<B: Backend, const D: usize>(&mut self, name: impl Into<String>, tensor: Tensor<B, D>) {
        self.push(name, host(tensor));
    }

    /// Adds a tensor that every backend computes without rounding, if `exact`.
    fn features<B: Backend, const D: usize>(
        &mut self,
        name: impl Into<String>,
        tensor: Tensor<B, D>,
        exact: bool,
    ) {
        self.close(name, tensor);
        if let Some(outcome) = self.0.last_mut() {
            outcome.exact = exact;
        }
    }

    /// Checks these values against those of Flex, and prints the largest deviation.
    fn check(self, reference: Self, bound: Bound, context: &str) {
        let names = |outcomes: &Self| {
            let names = outcomes.0.iter().map(|outcome| outcome.name.clone());
            names.collect::<Vec<_>>()
        };
        assert_eq!(names(&self), names(&reference), "{context}: operations");
        let mut largest = Gap::default();
        for (actual, expected) in self.0.into_iter().zip(reference.0) {
            let context = format!("{context}: {}", actual.name);
            assert!(
                expected.values.iter().any(|value| *value != 0.0),
                "{context}: nothing to compare"
            );
            if expected.exact {
                let whole = |value: &f32| (value * 4096.0).fract() == 0.0;
                assert!(expected.values.iter().all(whole), "{context} is rounded");
                assert!(actual.values == expected.values, "{context} differs");
                continue;
            }
            let gap = bound.assert_close(&actual.values, &expected.values, &context);
            if gap.relative() > largest.relative() {
                largest = gap;
            }
        }
        eprintln!(
            "{context}: largest deviation {:.2e} at magnitude {:.2}",
            largest.deviation, largest.scale
        );
    }
}

/// Reads the gradients of all parameters.
struct Gradients<'a, B: Backend> {
    /// Result of the backward pass.
    gradients: &'a <Autodiff<B> as AutodiffBackend>::Gradients,
    /// Where the values go.
    outcomes: &'a mut Outcomes,
    /// Names of the modules and the parameter being visited, outermost first.
    path: Vec<String>,
}

impl<B: Backend> ModuleVisitor<Autodiff<B>> for Gradients<'_, B> {
    /// Remembers where the visitor is.
    fn enter_module(&mut self, name: &str, _container: &str) {
        self.path.push(name.to_owned());
    }

    /// Forgets the innermost name.
    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
    }

    /// Records the gradient of one parameter, if it has any.
    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<Autodiff<B>, D>>) {
        if let Some(gradient) = parameter.val().grad(self.gradients) {
            let name = format!("gradient of {}", self.path.join("."));
            self.outcomes.close(name, gradient);
        }
    }
}

// Dictionaries by themselves.

/// Every activation rule, with the input policy under which it is tested.
fn rules() -> Vec<(FeatureActivation, InputPolicy)> {
    let plain = InputPolicy::subtracting_decoder_bias();
    let normalized = |normalization, center_channels| InputPolicy {
        normalization,
        center_channels,
        ..plain
    };
    vec![
        (FeatureActivation::Relu, plain),
        (
            FeatureActivation::Relu,
            normalized(InputNormalization::LayerNorm, false),
        ),
        (
            FeatureActivation::Relu,
            normalized(InputNormalization::ConstantNorm, true),
        ),
        // An odd number, so that the last place always falls into a pair.
        (FeatureActivation::TopK { k: 3 }, plain),
        (FeatureActivation::GroupMax { groups: 4 }, plain),
        (FeatureActivation::BatchTopK { k: 3 }, plain),
        (JUMP_RELU, plain),
        (FeatureActivation::Gated, plain),
    ]
}

/// Weight of the sparsity term, which rules with a fixed number of features refuse.
fn sparsity_weight(activation: FeatureActivation) -> f64 {
    match activation {
        FeatureActivation::Relu | FeatureActivation::JumpRelu { .. } | FeatureActivation::Gated => {
            0.25
        }
        _ => 0.0,
    }
}

/// The tokens in scope.
fn scope<B: Backend>(device: &B::Device) -> TokenMask<B> {
    TokenMask::new(Tensor::from_data(SCOPE, device))
}

/// Puts NaN into every token that is not in scope.
fn spoiled<B: Backend>(activation: Tensor<B, 3>, mask: &TokenMask<B>) -> Tensor<B, 3> {
    let excluded = mask.as_tensor().clone().bool_not().unsqueeze_dim::<3>(2);
    let excluded = excluded.expand(activation.dims());
    activation.mask_fill(excluded, f32::NAN)
}

/// Evaluates every operation of an autoencoder.
fn autoencoder<B: Backend>(
    config: SparseAutoencoderConfig,
    device: &B::Device,
) -> Result<Outcomes> {
    let module: SparseAutoencoder<B> = filled(config.init(device), SEED);
    let input = Grid::new(SEED + 1).activation::<B>(WIDTH, device);
    let mask = scope(device);
    let exact = config.input.normalization == InputNormalization::None;
    // The magnitude path of a gated encoder contains an exponential.
    let exact_features = exact && config.activation != FeatureActivation::Gated;
    let mut outcomes = Outcomes::default();

    let hidden = module.pre_activations(input.clone())?;
    outcomes.features("pre-activations", hidden, exact);
    let features = module.encode(input.clone())?;
    outcomes.features("features", features, exact_features);
    let sparse = module.encode_sparse(input.clone(), None)?;
    let scale = module.token_scale(input.clone())?;
    let decoded = module.decode_sparse(&sparse, Some(&scale))?;
    outcomes.close("reconstruction from host features", decoded);
    let selected = module.read_features(input.clone(), &[10, 0, 11, 4, 6])?;
    outcomes.features("selected features", selected, exact_features);

    let output = module.forward_masked(spoiled(input.clone(), &mask), Some(&mask))?;
    let mut statistics = ReconstructionStatistics::new();
    let target = output.reconstruction.clone() + output.error.clone();
    statistics.record(target, output.error.clone(), Some(&mask))?;
    let measures = [
        statistics.mean_squared_error(),
        statistics.explained_variance(),
    ];
    let measures = measures.map(|measure| measure.unwrap() as f32);
    outcomes.push("statistics", measures.to_vec());
    outcomes.features("features in scope", output.features, exact_features);
    outcomes.close("reconstruction in scope", output.reconstruction);
    outcomes.close("error in scope", output.error);
    let sparse = module.encode_sparse(spoiled(input.clone(), &mask), Some(&mask))?;
    let sparse = sparse.to_dense::<B>(device);
    outcomes.features("host features in scope", sparse, exact_features);

    let edited = module.reconstruct_edited(input.clone(), &EDITS)?;
    outcomes.close("edited reconstruction", edited);
    outcomes.close("edit", module.edit(input.clone(), &EDITS)?);
    outcomes.close("decoder norms", module.decoder_norms());
    let directions = module.decoder_directions(&[15, 3])?;
    outcomes.features("decoder directions", directions, true);
    let directions = module.encoder_directions(&[15, 3])?;
    outcomes.features("encoder directions", directions, true);
    if config.activation == FeatureActivation::Relu {
        let unit = module.clone().normalize_decoder()?;
        outcomes.close("rescaled features", unit.encode(input.clone())?);
    }
    if matches!(config.activation, FeatureActivation::BatchTopK { .. }) {
        let batch = module.encode_batch(spoiled(input, &mask), Some(&mask))?;
        outcomes.features("features of a batch", batch.features, true);
        let smallest = batch.smallest_kept.unwrap();
        outcomes.features("smallest kept", smallest.clone(), true);
        let updated = module.update_batch_threshold(Some(smallest), 0.25)?;
        let threshold = updated.encoder.threshold.unwrap().val();
        outcomes.close("running threshold", threshold);
    }
    Ok(outcomes)
}

/// Evaluates an autoencoder's loss and all its gradients.
fn autoencoder_loss<B: Backend>(
    config: SparseAutoencoderConfig,
    device: &B::Device,
) -> Result<Outcomes> {
    let module: SparseAutoencoder<Autodiff<B>> = filled(config.init(device), SEED);
    let mask = scope(device);
    let input = Grid::new(SEED + 1).activation(WIDTH, device);
    let input = spoiled(input, &mask);
    let loss = module.loss(input, Some(&mask), sparsity_weight(config.activation))?;
    Ok(gradients(&module, loss.total))
}

/// Records a loss and the gradients of all parameters.
fn gradients<B: Backend, M: Module<Autodiff<B>>>(
    module: &M,
    loss: Tensor<Autodiff<B>, 1>,
) -> Outcomes {
    let mut outcomes = Outcomes::default();
    outcomes.close("loss", loss.clone());
    let gradients = loss.backward();
    module.visit(&mut Gradients {
        gradients: &gradients,
        outcomes: &mut outcomes,
        path: Vec::new(),
    });
    // At least those of a matrix and a bias on either side.
    assert!(outcomes.0.len() > 4, "gradients are missing");
    outcomes
}

/// Evaluates a transcoder with a skip connection and another output width.
fn transcoder<B: Backend>(config: TranscoderConfig, device: &B::Device) -> Result<Outcomes> {
    let module: Transcoder<B> = filled(config.init(device), SEED + 2);
    let mut grid = Grid::new(SEED + 3);
    let input = grid.activation::<B>(WIDTH, device);
    let target = grid.activation::<B>(OUTPUT, device);
    let mask = scope(device);
    let mut outcomes = Outcomes::default();
    let output = module.forward_masked(
        spoiled(input.clone(), &mask),
        spoiled(target.clone(), &mask),
        Some(&mask),
    )?;
    outcomes.features("features in scope", output.features, true);
    outcomes.close("prediction in scope", output.reconstruction);
    outcomes.close("error in scope", output.error);
    let edited = module.predict_edited(input.clone(), &EDITS)?;
    outcomes.close("edited prediction", edited);
    outcomes.close("edit", module.edit(input, target, &EDITS)?);
    Ok(outcomes)
}

/// Evaluates a transcoder's loss and all its gradients.
fn transcoder_loss<B: Backend>(config: TranscoderConfig, device: &B::Device) -> Result<Outcomes> {
    let module: Transcoder<Autodiff<B>> = filled(config.init(device), SEED + 2);
    let mut grid = Grid::new(SEED + 3);
    let input = grid.activation(WIDTH, device);
    let target = grid.activation(OUTPUT, device);
    let mask = scope(device);
    let loss = module.loss(input, target, Some(&mask), 0.25)?;
    Ok(gradients(&module, loss.total))
}

/// Evaluates a cross-layer transcoder and the effect of edits at two layers.
fn cross_layer<B: Backend>(
    config: CrossLayerTranscoderConfig,
    device: &B::Device,
) -> Result<Outcomes> {
    let module: CrossLayerTranscoder<B> = filled(config.init(device), SEED + 4);
    let mut grid = Grid::new(SEED + 5);
    let mask = scope(device);
    let mut activations = || {
        let layers = (0..LAYERS).map(|_| spoiled(grid.activation::<B>(WIDTH, device), &mask));
        layers.collect::<Vec<_>>()
    };
    let (inputs, targets) = (activations(), activations());
    let mut outcomes = Outcomes::default();
    let output = module.forward(&inputs, &targets, Some(&mask))?;
    for (layer, features) in output.features.into_iter().enumerate() {
        outcomes.features(format!("features {layer}"), features, true);
    }
    for (layer, prediction) in output.predictions.into_iter().enumerate() {
        outcomes.close(format!("prediction {layer}"), prediction);
    }
    for (layer, error) in output.errors.into_iter().enumerate() {
        outcomes.close(format!("error {layer}"), error);
    }
    let edits = [0, 2].map(|layer| LayerFeatureEdit {
        layer,
        edit: FeatureEdit::add(3, 1.5),
    });
    let mut pass = CrossLayerPass::edit_effects(&module, &edits, Some(&mask))?;
    for (layer, input) in inputs.into_iter().enumerate() {
        pass.read(layer, input)?;
        let effect = pass.effect(layer)?.unwrap();
        outcomes.close(format!("edit {layer}"), effect);
    }
    Ok(outcomes)
}

/// Compares all dictionaries on `B` with Flex.
fn compare_dictionaries<B: Backend>(device: &B::Device, bound: Bound) {
    for (activation, input) in rules() {
        let context = format!("{activation:?} with {input:?}");
        let config = SparseAutoencoderConfig::new(WIDTH, FEATURES, activation).with_input(input);
        autoencoder::<B>(config, device).unwrap().check(
            autoencoder::<Cpu>(config, &cpu()).unwrap(),
            bound,
            &context,
        );
        autoencoder_loss::<B>(config, device).unwrap().check(
            autoencoder_loss::<Cpu>(config, &cpu()).unwrap(),
            bound,
            &format!("{context}, training"),
        );
    }
    for activation in [FeatureActivation::Relu, JUMP_RELU] {
        let context = format!("transcoder with {activation:?}");
        let config = TranscoderConfig::new(WIDTH, FEATURES, activation)
            .with_output_width(OUTPUT)
            .with_skip(true);
        transcoder::<B>(config, device).unwrap().check(
            transcoder::<Cpu>(config, &cpu()).unwrap(),
            bound,
            &context,
        );
        transcoder_loss::<B>(config, device).unwrap().check(
            transcoder_loss::<Cpu>(config, &cpu()).unwrap(),
            bound,
            &format!("{context}, training"),
        );
    }
    for activation in [FeatureActivation::TopK { k: 3 }, JUMP_RELU] {
        let config = CrossLayerTranscoderConfig {
            width: WIDTH,
            layers: LAYERS,
            features_per_layer: FEATURES,
            activation,
            skip: true,
        };
        cross_layer::<B>(config, device).unwrap().check(
            cross_layer::<Cpu>(config, &cpu()).unwrap(),
            bound,
            &format!("cross-layer transcoder with {activation:?}"),
        );
    }
}

// Dictionaries in a model.

/// Dictionaries for the activations of a model with four layers.
struct Attachments<B: Backend> {
    /// Autoencoder of the residual stream.
    residual: SparseAutoencoder<B>,
    /// Transcoder of one MLP.
    mlp: Transcoder<B>,
    /// Transcoder of all MLPs.
    all_mlps: CrossLayerTranscoder<B>,
}

impl<B: Backend> Attachments<B> {
    /// Creates dictionaries for residual streams of `width` channels.
    ///
    /// Their rule is ReLU, because no other one is continuous: the activations
    /// of a model are not exact, so another rule could choose differently.
    fn new(width: usize, layers: usize, device: &B::Device) -> Self {
        let activation = FeatureActivation::Relu;
        let residual = SparseAutoencoderConfig::new(width, 2 * width, activation);
        let mlp = TranscoderConfig::new(width, 2 * width, activation);
        let all_mlps = CrossLayerTranscoderConfig {
            width,
            layers,
            features_per_layer: width,
            activation,
            skip: false,
        };
        Self {
            residual: filled(residual.init(device), SEED + 6),
            mlp: filled(mlp.init(device), SEED + 7),
            all_mlps: filled(all_mlps.init(device), SEED + 8),
        }
    }
}

/// How a model reads a text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Passes {
    /// All columns in one pass.
    One,
    /// The first [`PREFILL`] columns, and then one column in each pass.
    Cached,
}

/// Reads the golden's text and returns the logits of every column that holds two tokens.
///
/// In cached passes these are only the columns from the last of the prompt on.
fn read<B: Backend>(
    model: &AutoCausalLm<B>,
    golden: &Golden,
    passes: Passes,
    hooks: &mut Hooks<'_, B>,
    device: &B::Device,
) -> Result<Tensor<B, 3>> {
    let (rows, columns) = (golden.input_ids.len(), golden.columns());
    if passes == Passes::One {
        let output = model.forward_with_hooks(golden.input(device), &all_logits(), hooks)?;
        let vocabulary = golden.vocabulary;
        let tokens = [0..rows, PADDING..columns, 0..vocabulary];
        return Ok(output.logits.slice(tokens));
    }
    let options = ForwardOptions::default();
    let mut state = model.new_decode_state(CacheConfig::new(rows, columns)?, rows, device)?;
    let points = model.cached_activation_points()?;
    hooks.run_passes(points, SequencePlan::new(columns), |hooks| {
        let prompt = golden.columns_input(0..PREFILL, device);
        let output = model.prefill_with_hooks(prompt, &mut state, &options, hooks)?;
        let mut logits = vec![output.logits];
        for column in PREFILL..columns {
            let token = golden.step(column, device);
            let output = model.decode_with_hooks(token, &mut state, &options, hooks)?;
            logits.push(output.logits);
        }
        Ok(Tensor::cat(logits, 1))
    })
}

/// Lets dictionaries act on a small Llama checkpoint and records what the model then computes.
///
/// Padding and the first token of each row are not in scope.
fn attached<B: Backend>(passes: Passes, device: &B::Device) -> Result<Outcomes> {
    let golden = Golden::case("llama3");
    let model = load::<B>(&fixture("llama3"), device);
    let [entries, _, width] = golden.hidden_shape;
    let layers = entries - 1;
    let dictionaries = Attachments::<B>::new(width, layers, device);

    let mut included = golden.attention_mask.clone();
    for row in &mut included {
        let first = row.iter().position(|&valid| valid != 0).unwrap();
        row[first] = 0;
        if passes == Passes::Cached {
            row.truncate(PREFILL);
        }
    }
    let included = mask::<B>(&included, device);

    let site = |name| model.published_site(name);
    let place = site(PublishedSite::ResidualPost(1))?;
    let residual = AttachedDictionary::new(&dictionaries.residual, place);
    let (source, target) = (PublishedSite::MlpInput, PublishedSite::MlpContribution);
    let mlp = AttachedDictionary::between(&dictionaries.mlp, site(source(2))?, site(target(2))?);
    let sites = (0..layers).map(|layer| Ok((site(source(layer))?, site(target(layer))?)));
    let sites = sites.collect::<Result<Vec<_>>>()?;
    let all_mlps = AttachedCrossLayerTranscoder::new(&dictionaries.all_mlps, sites)?;
    let (residual, mlp, all_mlps) = match passes {
        Passes::One => (
            residual.with_mask(included.clone()),
            mlp.with_mask(included.clone()),
            all_mlps.with_mask(included),
        ),
        Passes::Cached => (
            residual.with_prompt_mask(included.clone()),
            mlp.with_prompt_mask(included.clone()),
            all_mlps.with_prompt_mask(included),
        ),
    };

    let mut outcomes = Outcomes::default();
    let edits = [FeatureEdit::scale(2, 0.5), FeatureEdit::add(5, 0.25)];
    let layer_edits = [0, 2].map(|layer| LayerFeatureEdit {
        layer,
        edit: FeatureEdit::add(3, 0.5),
    });
    for action in ["replacing", "editing", "editing across layers"] {
        let mut hooks = Hooks::new();
        match action {
            "replacing" => {
                mlp.replace(&mut hooks, &edits)?;
                residual.replace(&mut hooks, &edits)?;
            }
            "editing" => {
                mlp.edit(&mut hooks, &edits)?;
                residual.edit(&mut hooks, &edits)?;
            }
            _ => all_mlps.edit(&mut hooks, &layer_edits)?,
        }
        let captured = residual.capture(&mut hooks);
        let logits = read(&model, &golden, passes, &mut hooks, device)?;
        outcomes.close(format!("logits after {action}"), logits);
        let features = captured.features(&hooks)?.to_dense::<B>(device);
        outcomes.close(format!("features after {action}"), features);
        let mut statistics = ReconstructionStatistics::new();
        captured.record(&hooks, &mut statistics)?;
        let error = statistics.mean_squared_error().unwrap() as f32;
        outcomes.push(format!("squared error after {action}"), vec![error]);
    }
    Ok(outcomes)
}

/// Compares dictionaries that act inside a model on `B` with Flex.
fn compare_attached<B: Backend>(device: &B::Device, bound: Bound) {
    for passes in [Passes::One, Passes::Cached] {
        let actual = attached::<B>(passes, device).unwrap();
        let expected = attached::<Cpu>(passes, &cpu()).unwrap();
        actual.check(expected, bound, &format!("attached, {passes:?}"));
    }
}

// Backends.

/// Admits no deviation at all.
const EQUAL: Bound = Bound {
    absolute: 0.0,
    relative: 0.0,
};

/// Flex repeats every operation exactly, so both sides have equal parameters and inputs.
#[test]
fn dictionaries_match_themselves_on_flex() {
    compare_dictionaries::<Cpu>(&cpu(), EQUAL);
}

/// Flex repeats a model's passes with dictionaries exactly.
#[test]
fn attached_dictionaries_match_themselves_on_flex() {
    compare_attached::<Cpu>(&cpu(), EQUAL);
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal {
    //! Metal against Flex, held to the bound of its probed matrix precision.

    use burn::backend::Metal;

    use super::tiny_goldens::golden_bound;

    /// Metal: every operation of every dictionary, and its gradients.
    #[test]
    #[ignore = "requires a Metal device"]
    fn metal_dictionaries_match_flex() {
        let device = Default::default();
        super::compare_dictionaries::<Metal>(&device, golden_bound::<Metal>(&device));
    }

    /// Metal: dictionaries that act inside a model.
    #[test]
    #[ignore = "requires a Metal device"]
    fn metal_attached_dictionaries_match_flex() {
        let device = Default::default();
        super::compare_attached::<Metal>(&device, golden_bound::<Metal>(&device));
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    //! CUDA against Flex, held to the bound of its probed matrix precision (F32 or TF32).

    use burn::backend::Cuda;

    use super::tiny_goldens::golden_bound;

    /// CUDA: every operation of every dictionary, and its gradients.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_dictionaries_match_flex() {
        let device = Default::default();
        super::compare_dictionaries::<Cuda>(&device, golden_bound::<Cuda>(&device));
    }

    /// CUDA: dictionaries that act inside a model.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_attached_dictionaries_match_flex() {
        let device = Default::default();
        super::compare_attached::<Cuda>(&device, golden_bound::<Cuda>(&device));
    }
}
