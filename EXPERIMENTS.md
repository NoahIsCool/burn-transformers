# Transformer experiments

Start with [activation_workbench.rs](examples/activation_workbench.rs). It builds
tiny transformers, captures one token's neurons, ablates and restores them,
inserts a small module, enables bidirectional attention, and then runs one
family-generic experiment on a modular decoder, GPT-2, and a Llama-family
model. No downloads are needed:

```sh
cargo run --release --locked --example activation_workbench
```

The fragments below assume an initialized model, an input, and a backend `B`;
the workbench supplies the complete setup. For a trained circuit, read the
[grokking experiment](examples/mechanistic/grokking.md). In your own project,
depend on the package `burn-transformers`; its library is imported as
`transformers`, as below ([adding the dependency](README.md#adding-the-dependency)).

<!-- Maintainers: `python3 scripts/check_release.py --gate guides` compiles
every Rust block in this guide. A fragment names the hidden context it compiles
in with a `doctest NAME` comment directly above its fence; the matching
`doctest-context NAME` comment, beside the fragment that first uses it, holds
that context with `__FRAGMENT__` where the fragment goes. -->

For architecture changes, start with these complete examples:

| Experiment | What to change |
| --- | --- |
| [Logit attribution](examples/logit_attribution.rs) | Which heads, neurons, and prompt tokens make a model prefer one answer over another? |
| [Added layers](examples/added_layers.rs) | Put your own trained layer in the place of a model's MLP, and edit its features during generation. |
| [T5 classifier](examples/t5_classifier.rs) | Per-layer heads and MLP widths, a module between stages, and a masked pooling head. |
| [Qwen prefix](examples/qwen_prefix.rs) | Select pretrained blocks, inspect their neurons, and replace the vocabulary head. |
| [Custom composition](examples/custom_composition.rs) | Replace attention with your own sequence mixer, omit normalization, and connect different residual widths. |
| [MLA encoder-decoder](examples/mla_encoder_decoder.rs) | Reuse compressed attention for self/cross-attention and edit its latent source representation. |

The default commands demonstrate architecture and intervention with untrained
task heads. Add `--features autodiff` and `-- --train` to the T5, composition,
and MLA examples to train them. The [training guide](TRAINING.md) also covers
frozen Qwen adapters and native Burn Learner integration. The
[paper examples](examples/README.md) include actual training and retained
published-checkpoint measurements.

## Load a model you already have

`AutoCausalLm::load_local` reads a folder with `config.json`, SafeTensors
weights, and `tokenizer.json`; it downloads nothing. A model that `hf download`,
Transformers, or vLLM fetched needs no copy: find it by name in the Hugging Face
cache and load it in place.

```rust
use burn::backend::Flex;
use transformers::{
    AutoCausalLm, AutoLoadOptions, LoadedModel, Result, checkpoint::HubCache,
};

fn load_from_cache() -> Result<LoadedModel<AutoCausalLm<Flex>>> {
    // `None` means the `main` branch; a tag, `refs/pr/3`, or a commit also works.
    let snapshot = HubCache::from_env()?.snapshot("google/gemma-2-2b-it", None)?;
    let device = Default::default();
    let loaded = AutoCausalLm::load_local(&snapshot, &AutoLoadOptions::default(), &device)?;
    // Keep the exact commit with your results.
    println!("{:?} at {:?}", loaded.source().repository(), loaded.source().revision());
    Ok(loaded)
}
```

`HubCache::from_env` honors `HF_HUB_CACHE`, `HF_HOME`, and `XDG_CACHE_HOME`
like the Python tools; `HubCache::at(folder)` uses another cache. A cached
model's files are links into the `blobs` folder of the same `models--…` folder.
That is the only place outside the model folder to which links may lead: a link
to anywhere else is an error that names its target.

### Load a GGUF file

The same call opens a model that was converted for llama.cpp. Pass a `.gguf`
file, any part of a split model, or a folder that contains exactly one model:

```rust
use burn::backend::Flex;
use transformers::{
    AutoCausalLm, AutoLoadOptions, LoadedModel, Result, checkpoint::HubCache,
};

fn load_gguf() -> Result<LoadedModel<AutoCausalLm<Flex>>> {
    let snapshot = HubCache::from_env()?.snapshot("ggml-org/SmolLM3-3B-GGUF", None)?;
    let file = snapshot.path().join("SmolLM3-Q4_K_M.gguf");
    let device = Default::default();
    let loaded = AutoCausalLm::load_local(&file, &AutoLoadOptions::default(), &device)?;
    // Keep with your results what the weights are: here, blocks of about 4 bits.
    if let Some(origin) = &loaded.load_report().gguf {
        for storage in &origin.storage {
            println!("{} tensors in {}", storage.tensors, storage.tensor_type);
        }
        // Settings that the file does not hold, with the values used instead.
        println!("assumed: {:?}", origin.assumed);
    }
    Ok(loaded)
}
```

You get a model of the same type as from the SafeTensors checkpoint, with the
same parameter names and activation points, so every experiment in this guide
runs unchanged. The import reverses what the converter did, such as reordered
query and key rows, shifted Gemma norms, and merged experts. Configuration,
tokenizer, chat template, and defaults for sampling also come from the file. The
documentation of `checkpoint::gguf` lists the architectures and block types; a
feature that the model here cannot represent is an error that names it.

Keep five things in mind:

- **Quantized weights are other weights.** Blocks are decoded exactly, but they
  are not the published numbers, and activations differ from those of the
  original checkpoint. For statements about the published model use SafeTensors,
  or a file whose report lists only `f32`, `f16`, or `bf16`.
- **Files leave settings out.** llama.cpp's converter drops what llama.cpp takes
  for granted, for example the activation function, or that a Mistral, Qwen, or
  SmolLM3 model only attends to a sliding window. The import assumes the same
  values and lists them in `assumed`. Compare them with the `config.json` of the
  original: Mistral 7B v0.1 attends to the last 4,096 tokens, but its import to
  all, so for longer texts they are different models.
- **Nothing stays packed.** The decoded model needs the memory of the original:
  in F32 about seven times the size of a 4-bit file. Set `dtype_policy` in
  `AutoLoadOptions::checkpoint` to `DTypePolicy::Cast(TensorDType::F16)` to halve
  that on a backend that computes in F16.
- **The tokenizer is rebuilt.** A file only names the rules that split a text. If
  the name is unknown, the error says so. The flags `lstrip`, `rstrip`,
  `single_word`, and `normalized` of added tokens are not in the file at all, so
  a tokenizer that uses them gives other token IDs for some texts. In both cases
  put the original `tokenizer.json` next to the file, or set
  `load_tokenizer: false` and pass token IDs.
- **Generation may stop earlier.** It ends at every token that ends it in
  llama.cpp. These can be more than the original names, among them `</s>` where a
  vocabulary has that text. `generation` in `AutoLoadOptions` replaces them.

To see what a file contains and what its import would assume, without loading
it, run `cargo run --release --example gguf_inspect -- MODEL.gguf`.

## One experiment, any model

Three traits make an experiment independent of the model family:

- `HookedModel` lists a model's activation points and runs a complete
  stateless forward pass inside one hook scope.
- `StagedModel` runs a stack in explicit stages: `embed`, `run_layers` over a
  contiguous block range, and `normalize`, exchanging a `HiddenState`.
- `HookedCausalLanguageModel` runs the same hooks in cached passes, and
  therefore while text is generated
  ([below](#steer-and-read-generated-text)).

Every causal family implements the first two. T5 implements `HookedModel` for the full
model and both traits for `T5Encoder`; a modular seq2seq model implements
`HookedModel` and stages through `encoder_stages()` and `decoder_stages(…)`.
`AutoCausalLm` implements these two for every registered family, `AutoSeq2SeqLm`
implements `HookedModel`, and a `LoadedModel` forwards both to its model, so
this function for causal models runs on a concrete family, on an `AutoCausalLm`,
or directly on a checkpoint loaded with `AutoCausalLm::load_local`. (Cached
passes need the model inside, `loaded.model()`.)

```rust
use burn::tensor::backend::Backend;
use transformers::{
    CausalLmInput, CausalLmOutput, ForwardOptions, Result,
    architecture::{HookedModel, StagedModel},
    intervention::{Hooks, Layer},
};

fn residual_experiment<B: Backend, M>(
    model: &M,
    clean: CausalLmInput<B>,
    corrupted: CausalLmInput<B>,
) -> Result<()>
where
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>> + StagedModel<B>,
{
    // Activation cache: capture every point the model lists, whatever its rank.
    // Attention scores and patterns grow with the square of the text. For a long
    // one, skip them: `.filter(|point| !point.axes.contains(&Axis::Key))`.
    let mut cache = Hooks::new();
    let handles = model
        .activation_points()?
        .into_iter()
        .map(|point| cache.capture_dynamic(point))
        .collect::<Vec<_>>();
    let output = model.forward_with_hooks(clean.clone(), &ForwardOptions::default(), &mut cache)?;
    for handle in &handles {
        let activation = cache.get_dynamic(handle)?; // still on the device
        println!("{}: {:?}", handle.point().name, activation.shape);
    }

    // Ablation: zero the residual stream leaving block 0.
    let mut ablate = Hooks::new();
    ablate.edit(Layer::decoder(0).residual_post(), |x| x.zeros_like());
    let ablated = model.forward_with_hooks(clean.clone(), &ForwardOptions::default(), &mut ablate)?;

    // Patching across runs: resume a corrupted run from the clean block-0 residual.
    let clean_state = model.run_layers(model.embed(clean)?, 0..1)?;
    let mut patched = model.run_layers(model.embed(corrupted)?, 0..1)?;
    patched.hidden = clean_state.hidden;
    let patched = model.normalize(model.run_layers(patched, 1..model.num_layers())?)?;
    Ok(())
}
```

Concrete types keep their own inherent methods of the same names, which take
precedence in method-call syntax (Qwen's inherent `embed`, for example, borrows
its input); generic code bounded by the traits sees the uniform signatures.

## Capture what you need

Choose a computation point, then optionally narrow it. Indices start at zero;
selecting one token or head keeps that dimension with length one.

<!-- doctest-context hooked-model
use burn::tensor::backend::Backend;
use transformers::{CausalLmInput, CausalLmOutput, ForwardOptions, Result, architecture::HookedModel};

fn fragment<B: Backend, M>(model: &M, input: CausalLmInput<B>, options: ForwardOptions) -> Result<()>
where
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>>,
{
    __FRAGMENT__
    Ok(())
}
-->
<!-- doctest hooked-model -->
```rust
use transformers::intervention::{Hooks, Layer};

let neurons = Layer::decoder(0).mlp_activation().token(1);
let mut hooks = Hooks::<B>::new();
let saved = hooks.capture(&neurons);
let output = model.forward_with_hooks(input.clone(), &options, &mut hooks)?;
let activation = hooks.get(&saved)?; // [batch, 1, intermediate_width]
```

Captures stay on the tensor's device and detach from the gradient graph by
default. Use `capture_with_grad` when a loss must depend on a capture. Use
`observe` to compute a small statistic without storing the activation in hooks:

<!-- doctest-context hooks
use burn::tensor::backend::Backend;
use transformers::intervention::{Hooks, Layer};

fn fragment<B: Backend>() {
    let neurons = Layer::decoder(0).mlp_activation().token(1);
    let mut hooks = Hooks::<B>::new();
    __FRAGMENT__
}
-->
<!-- doctest hooks -->
```rust
hooks.observe(&neurons, |x| println!("mean: {:?}", x.mean().into_scalar()));
```

Here `into_scalar()` explicitly transfers a result to the host. An observer
sees a detached view and never rewrites the activation, so it adds no edit or
constraint work of its own. The activation itself has to exist, though:
observing attention scores or a pattern makes that layer compute its complete
quadratic matrix ([below](#attention-scores-patterns-and-sinks)).
Register all actions before the forward call. Reusing hooks reruns the actions
and replaces their captures; a failed call discards partial and previous
captures.

## Change an activation or patch another run

<!-- doctest-context neuron-patch
use burn::tensor::backend::Backend;
use transformers::{
    CausalLmInput, CausalLmOutput, ForwardOptions, Result,
    architecture::HookedModel,
    intervention::{Hooks, Layer},
};

fn fragment<B: Backend, M>(
    model: &M,
    input: CausalLmInput<B>,
    corrupted_input: CausalLmInput<B>,
    options: ForwardOptions,
) -> Result<()>
where
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>>,
{
    let neurons = Layer::decoder(0).mlp_activation().token(1);
    let mut hooks = Hooks::<B>::new();
    let saved = hooks.capture(&neurons);
    model.forward_with_hooks(input.clone(), &options, &mut hooks)?;
    let activation = hooks.get(&saved)?;
    __FRAGMENT__
    Ok(())
}
-->
<!-- doctest neuron-patch -->
```rust
let mut ablate = Hooks::<B>::new();
ablate.edit(&neurons, |x| x.zeros_like());
let ablated = model.forward_with_hooks(input.clone(), &options, &mut ablate)?;

let mut patch = Hooks::<B>::new();
patch.replace(&neurons, activation);
let patched = model.forward_with_hooks(corrupted_input, &options, &mut patch)?;
```

Actions at the same point execute in registration order. A capture before an
edit records the original; a capture afterward records the changed tensor.
Callbacks receive only the selected slice. Other entries at that point remain
intact, while later computation can propagate the change.

Replacements must retain the selected shape, dtype, and device. Use `try_edit`
for a callback that returns the crate's `Result`. Errors come in two kinds:

- **Registration mistakes**, found before any computation (an unknown point,
  an axis the point does not have, an empty or duplicate selection), are
  `Error::Configuration`.
- **Failures while the model runs** (a selection outside the tensor, reported
  as `outside extent N`; a callback error; a shape-changing edit; a violated
  constraint) are `Error::Intervention { point, reason, cause }`. It names the
  point and keeps a callback's original error in `cause` for matching.

To change a block's width, compose modules with explicit adapters instead of
returning a different shape from a tensor edit.

## Steer and read generated text

`generate_causal_with_hooks` takes the request of `generate_causal` and a
`Hooks` collection. Nothing is recomputed: every model call stays one cached
prefill or decode step, and the actions address the whole text by column. With
a prompt of `P` columns, padding included, columns `0..P` are the prompt and
column `P + i` is generated token `i` of every row.

<!-- doctest-context hooked-generation
use burn::tensor::{Tensor, backend::Backend};
use transformers::{
    CausalGenerationRequest, Result, architecture::HookedCausalLanguageModel,
    generation::generate_causal_with_hooks, intervention::{Hooks, Layer},
};

fn fragment<B: Backend, M: HookedCausalLanguageModel<B>>(
    model: &M,
    request: CausalGenerationRequest<B>,
    direction: Tensor<B, 3>,
) -> Result<()> {
    __FRAGMENT__
    Ok(())
}
-->
<!-- doctest hooked-generation -->
```rust
let prompt = request.prompt.token_ids.dims()[1];
let layer = Layer::decoder(1);
let mut hooks = Hooks::new();
// Steer the generated tokens only; without a selection the prompt changes too.
hooks.edit(layer.residual_post().tokens(prompt..), |hidden| hidden + direction.clone());
// No query may look at column 0, now or later.
hooks.edit(layer.self_attention().pattern().keys(..1), |links| links.zeros_like());
let read = hooks.capture(layer.residual_post());
let output = generate_causal_with_hooks(model, request, &mut hooks)?;
let states = hooks.get(&read)?; // [batch, columns processed, hidden]
println!("{:?} {:?}", output.sequences[0].token_ids, states.dims());
```

The rules follow from one promise: hooks do not notice the cache. Every
capture, and the effect of every edit on every later token, equals that of one
stateless hooked pass over the complete text, as long as an edit treats each
token on its own.

- A callback runs once per pass that holds part of its selection, and a pass
  may hold the whole prompt, a part of it, or one token. An edit may combine
  rows, heads, and channels as it likes, but not tokens: a mean over the token
  axis would be another mean in every pass. Compute such statistics beforehand
  and capture them in the closure. `edit_at` and `observe_at` also pass a
  `Site`: which pass, and which columns.
- An edited key or value is what enters the cache, so later tokens attend to
  it. A recurrent state likewise keeps what edits of its
  [points](#look-inside-a-recurrent-mixer) did to it. Edits of other activations
  act through what they change downstream.
- The last generated token is never read back, so its column has no
  activations. In a batch this holds for the last token of every row; from
  there on, a row that has ended reads zero.
- Generation may stop before it reaches a selected column. That is not an
  error: `hooks.unreached()` lists such actions, and reading a capture that
  names a column beyond the end is an error of `hooks.get`.
- A capture joins the passes along the token axis. A point without one, such as a
  mean per row that a [layer of yours](#add-layers-to-a-loaded-model) emits, keeps
  only the value of the latest pass. Emit a value per token and summarize the
  capture instead.
- Padding reads zero, and so do attention patterns wherever a query may not
  attend. *Scores* have a defined value only where it may: a pass also scores
  those of its keys that its mask then hides, and reads zero for keys that only
  a later pass holds. An edit of scores that compares keys, or that combines
  rows of unequal padding, must leave both out.
- Nemotron-H computes two things differently with a cache, with and without
  hooks, because its reference does. A pass with several tokens of a row raises
  each learned time step of a Mamba-2 mixer to `time_step_min`, and a row that
  continues with a single token does not. And in a complete pass the short
  convolution reads padding between two tokens of a row, which a cache leaves
  out.
- A failing action aborts the pass before the cache changes.

For your own decoding loop, call `prefill_with_hooks` and `decode_with_hooks`.
On its own, each call is one scope: token 0 is its first input column, and
attention keys are cache positions. Wrap the loop in
`hooks.run_passes(model.cached_activation_points()?, plan, body)` to address
the whole text as above. `SequencePlan::new(columns)` says how long the text may
become, and `.after(columns)` or `.after_prompt(mask, batch)` what the cache
already holds. Rust's documentation of `Hooks::run_passes` has a complete loop.
Beam search and speculative decoding take no hooks.
To steer the answers to many requests at once, [serve a steered
model](SERVING.md#serve-a-steered-model).

Every family that `AutoCausalLm` loads supports this, except Muse Glimmer.
`AutoCausalConfig::supports_cached_hooks` reports it per family. Muse Glimmer returns
`Error::BackendCapability` and offers the stateless `forward_with_hooks`.

## Insert your own processing

A model can run your computation in two ways. An edit lasts as long as its
`Hooks`; use it to try something. An added layer belongs to the model: its
parameters train, save, and move with it, its activations are hook points, and
it runs in every complete pass. In every family that `AutoCausalLm` loads, except Muse
Glimmer, it also runs while the model generates text with its cache.

### Edit with a module of your own

An edit can borrow an ordinary Burn module:

<!-- doctest-context experiment-adapter
use burn::{nn::Linear, tensor::backend::Backend};
use transformers::intervention::{Hooks, Layer};

/// Owns the adapter, as the workbench's `ExperimentModel` does.
struct Experiment<B: Backend> {
    adapter: Linear<B>,
}

fn fragment<B: Backend>(experiment: &Experiment<B>) {
    let mut hooks = Hooks::<B>::new();
    __FRAGMENT__
}
-->
<!-- doctest experiment-adapter -->
```rust
hooks.edit(Layer::decoder(0).residual_post(), |hidden| {
    hidden.clone() + experiment.adapter.forward(hidden) * 0.1
});
```

Own the backbone and adapter together in a struct with `#[derive(Module)]`, as
the workbench does. This registers the adapter for parameter traversal,
checkpointing, and optimization; the temporary closure only executes it.
Hooks do not detach edit results; gradient connectivity follows your callback's
operations and replacement tensors. Use `capture_with_grad` for a differentiable
patch, or to read the gradient of a loss at that activation
([below](#gradients-at-an-activation)). [Training examples](TRAINING.md) validate actual optimizer updates,
learning, freezing, and model/optimizer record round trips. Keep a shared weight
in one registered owner when optimizing; duplicate parameter fields do not
remain tied under Burn 0.21 optimizers.

### Add layers to a loaded model

Sparse autoencoders, transcoders, adapters, and new mixers are layers that you
want to keep. Implement `TokenLayer` for a module that treats every token on its
own (a complete first layer is at the top of the Rust documentation of
`transformers::extension`):

<!-- doctest-context transcoder-layer
use burn::{
    module::Module,
    nn::Linear,
    tensor::{Tensor, activation::relu, backend::Backend},
};
use transformers::{
    Result,
    extension::{LayerStep, TokenLayer},
    intervention::{Axis, Layer, Point, PointInfo},
};

__FRAGMENT__
-->
<!-- doctest transcoder-layer -->
```rust
/// Computes an MLP's output from its input through sparse features.
#[derive(Module, Debug)]
struct Transcoder<B: Backend> {
    encoder: Linear<B>,
    decoder: Linear<B>,
}

/// The features, `[batch, token, feature]`, of the transcoder at `layer`.
fn features(layer: Layer) -> Point<3> {
    layer.point("features", [Axis::Batch, Axis::Token, Axis::Channel])
}

impl<B: Backend> TokenLayer for Transcoder<B> {
    type Backend = B;

    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        vec![features(layer).info()]
    }

    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let active = relu(self.encoder.forward(hidden));
        let active = step.apply(features(step.layer()), active)?; // hooks act here
        Ok(self.decoder.forward(active))
    }
}
```

Then wrap the model in `ExtendedModel` and give the layer its place. The returned
address names the layer's points:

<!-- doctest-context extended-model
use burn::{module::ModuleDisplay, tensor::backend::Backend};
use transformers::{
    CausalGenerationRequest, HookedCausalLanguageModel, Result,
    extension::{ExtendedModel, TokenLayer},
    generation::generate_causal_with_hooks,
    intervention::{Axis, Hooks, Layer, Point},
};

fn features(layer: Layer) -> Point<3> {
    layer.point("features", [Axis::Batch, Axis::Token, Axis::Channel])
}

fn fragment<B: Backend, M, T>(
    model: M,
    transcoder: T,
    request: CausalGenerationRequest<B>,
) -> Result<()>
where
    M: HookedCausalLanguageModel<B> + ModuleDisplay,
    T: TokenLayer<Backend = B>,
{
    __FRAGMENT__
    println!("{:?}", output.sequences[0].token_ids);
    Ok(())
}
-->
<!-- doctest extended-model -->
```rust
let mut model = ExtendedModel::new(model);
let address = model.replace(Layer::decoder(1).mlp(), transcoder)?;

let mut hooks = Hooks::new();
hooks.edit(features(address).channels(7..8), |feature| feature.full_like(40.0));
let output = generate_causal_with_hooks(&model, request, &mut hooks)?;
```

| Method | The layer runs | Typical use |
| --- | --- | --- |
| `insert(point, layer)` | after any `[batch, token, channel]` activation; the model reads its result | sparse autoencoder, adapter, learned steering |
| `replace(component, layer)` | instead of an attention, an MLP, or a block | transcoder, another mixer |
| `wrap(component, layer)` | around one, which it runs itself with `step.original(input)` | adding a transcoder's error back, gating, comparison |

What works depends on the family of the model:

| Model | Layers run in | You can |
| --- | --- | --- |
| Llama family, Gemma, Qwen3-MoE, Qwen3.5, gpt-oss, DeepSeek, Nemotron-H | complete, staged, and cached passes | insert, replace, wrap |
| `ModularCausalLm`, composed from a spec | complete and staged passes | insert, replace, wrap |
| Muse Glimmer, GPT-2, GPT-NeoX | complete and staged passes | insert |
| `ModularSeq2SeqLm`, composed from a spec | complete passes, in both stacks | insert, replace, wrap |
| T5 | complete passes, in both stacks | insert |
| `T5Encoder`, an encoder alone | complete and staged passes | insert |

`HookedModel::components()` lists what can be replaced or wrapped:
`Layer::attention()`, `Layer::mlp()`, and `Layer::block()` of every block, and
`Layer::cross()`, the cross attention, in the decoder of a `ModularSeq2SeqLm`. A
recurrent mixer has the address of the attention whose place it takes. A block of
Nemotron-H has either a mixer or an MLP, and lists that one.

Text is generated in cached passes, so with a layer only the models in the first row
generate any. An extended `AutoCausalLm` of Muse Glimmer refuses to create a decode
state (`Error::BackendCapability`) once it has a layer, and an extended
`MuseGlimmerForCausalLm` does not implement `CausalLanguageModel` at all. An extended
encoder-decoder model has no `Seq2SeqLanguageModel` and no beam search yet.

Good to know when you write a layer:

- **Earlier tokens.** A layer that looks at them implements `SequenceLayer` and
  names the state that carries them from one cached pass to the next. Its Rust
  documentation has a complete recurrence. `extension::AttentionLayer` is a ready
  attention with optional rotary positions and, in a decoder, a sliding window.
  `KeyValueState` keeps the keys and values of an attention with a kernel of your
  own.
- **Padding.** The states of padding may hold anything, zeros included, and the
  library zeroes your result there. A layer that combines tokens reads the mask
  from `step.valid()` and sets padding to zero before it adds tokens up. A weight of
  zero is not enough: a state divided by its norm is undefined at a state of zero, and
  `0 · NaN` is NaN. `step.original` and `KeyValueState` take care of that themselves.
  If such a layer trains, keep the norm away from zero, because the gradient of a zero
  norm is not a number.
- **Adding a dimension.** Turn a `[batch, token]` mask into `[batch, token, 1]`
  with `operations::insert_axis`. Burn 0.21's own `unsqueeze_dim` can read wrong
  elements on a GPU, without an error, when the last dimension is one, as in every
  pass with one new token.
- **Measurements.** Give a value that your result does not depend on to
  `step.observe`: hooks can read it, and an edit, which would change nothing, is an
  error.
- **Catalog.** Points inside a replaced computation leave the catalog, and the
  layer's own join it. Those of a wrapping layer are listed after the points of the
  computation that it runs, whenever it emits them.
- **Several kinds of layers.** One extended model holds layers of one type. For more,
  derive `Module` for an enum of them, or extend the extended model again.
- **Connections.** A layer gets the activation at its own place. Two hooks can carry
  a tensor from a point of one layer to a point of a later one in the same pass, as a
  cross-layer transcoder needs; `transformers::extension` shows how.
- **Switching off.** Give the layer a field `#[module(skip)] on: bool` and set it
  through `model.layers_mut()`; every address stays. An inserted layer that is off
  returns its input. A layer in the place of a computation needs the original one for
  that: add it with `wrap` instead of `replace`, call `step.original(input)` in every
  pass, and return its result when the layer is off. A layer that emits no points while
  it is off lists none then either, so that the catalog stays right.

And when you use the model:

- `loaded.map_model(ExtendedModel::new)` extends a loaded checkpoint and keeps its
  tokenizer and generation defaults.
- To train only the added layers, freeze the rest with
  `model.map_model(|model| model.no_grad())`
  ([training guide](TRAINING.md#own-parameters-borrow-them-in-hooks)).
- `model.set_layer(address, layer)` puts another layer in the place of an added one,
  whose address stays, and returns the old one. The new layer may be a copy of model
  weights: like a layer that joins the model, it gets parameters of its own. One that
  you assign through `model.layers_mut()` does not.
- A saved record holds parameters, but neither the places of the layers nor their
  `#[module(skip)]` fields. Add the same layers at the same places in the same order,
  then call `model.load_layers(record)`; layers of equal shapes in another order load
  without an error and compute something else. `model.added_layers()` lists the places;
  store it as text beside the record to compare them. In a training program, save and
  load the layers of the model that trains, not of its `valid()` form
  ([why](TRAINING.md#evaluation-and-records)).

[added_layers.rs](examples/added_layers.rs) trains a transcoder on captured
activations, puts it in the MLP's place, clamps a feature during generation, and
wraps the MLP to measure one feature's effect on the unchanged model.

## Gradients at an activation

Attribution patching and similar methods need `∂loss/∂activation`. Register the
capture with `capture_with_grad`, run the model on an `Autodiff` backend, and
ask for the gradient after `backward()`. No parameter needs to require
gradients:

<!-- doctest-context activation-gradient
use burn::tensor::{Tensor, backend::AutodiffBackend};
use transformers::{
    CausalLmInput, CausalLmOutput, ForwardOptions, Result, architecture::HookedModel,
    intervention::{Hooks, Layer},
};

fn fragment<B: AutodiffBackend, M>(
    model: &M,
    clean: CausalLmInput<B>,
    difference: Tensor<B::InnerBackend, 3>,
) -> Result<()>
where
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>>,
{
    __FRAGMENT__
    Ok(())
}
-->
<!-- doctest activation-gradient -->
```rust
let mut hooks = Hooks::<B>::new();
let saved = hooks.capture_with_grad(Layer::decoder(0).residual_post());
let output = model.forward_with_hooks(clean, &ForwardOptions::default(), &mut hooks)?;
let gradients = output.logits.sum().backward();
let gradient = hooks.gradient(&saved, &gradients)?; // [batch, token, hidden]
// First-order effect of moving every activation by `difference`, per token.
let effect = (gradient * difference).sum_dim(2);
println!("{effect}");
```

The gradient belongs to the capture's place in the order of actions: before or
after an edit makes a difference. It also works over the passes of a
generation, where it flows through the cached keys and values to earlier
tokens. Where an edit has no effect the gradient is zero: at padding, and at
attention links from a query to keys that it may not attend to. Burn frees a
graph after its first `backward()`; use one loss per run.
Burn 0.21 cannot differentiate through packed Q4/Q8 weights. Load such a model on the
inner backend, replace them with `training::unpack_weights(model, DType::F32)?`, and
lift the result with `from_inner`.

## Find the right point

`HookedModel::activation_points(&model)?` returns the catalog for the
execution path you are about to run (a concrete family type's inherent
`activation_points()` returns the same list without a `Result`): each
`PointInfo` has a stable name and its axes in tensor order. Generic tools capture any listed point with `Hooks::capture_dynamic`, or
recover a typed point with `Point::<D>::try_from(info)?`. Requesting a point
the catalog does not list fails before computation.

| Address | Tensor meaning |
| --- | --- |
| `Stack::Encoder.embedding()` / `Stack::Decoder.final_norm()` | Embedded or final normalized `[batch, token, channel]` states. `.final_norm_scale()` is that norm's divisor. |
| `Layer::encoder(i)` / `Layer::decoder(i)` | Stack and zero-based block index. |
| `.residual_pre()` / `.residual_mid()` / `.residual_post()` | Residual before the block / between its attention and its MLP / after the complete block. |
| `.attention_input()` / `.attention_output()` | Mixer input after any pre-normalization / output before residual addition. `.mixer_input()` / `.mixer_output()` are the same points under a name that also fits recurrent mixers. |
| `.mlp_input()` / `.mlp_output()` | Feed-forward input / output before residual addition. |
| `.mlp_pre_activation()` / `.mlp_activation()` | Dense projection before / after its nonlinearity. In gated MLPs these expose the gate branch **before multiplication**. |
| `.mlp_content()` / `.mlp_neurons()` | The other branch of a gated MLP / the value of every neuron, which the output matrix reads. In a gated MLP that is the product of both branches. |
| `.attention_norm_scale()` / `.mlp_norm_scale()` | `[batch, token, 1]` in F32: the number by which the norm before a branch divides the token. `.attention_post_norm_scale()` and `.mlp_post_norm_scale()` belong to norms after a branch, as in Gemma and OLMo 2. |
| `.self_attention().query()` / `.key()` / `.value()` | `[batch, head, token, channel]`; Q/K after the model's position and normalization transforms. K/V keep native heads under grouped-query attention and use expanded heads for MLA. |
| `.self_attention().query_input()` / `.key_input()` / `.value_input()` | `[batch, head, token, channel]`: the hidden state that each head reads for its queries, keys, or values. |
| `.self_attention().head_context()` | Per-query-head context before the output gate and output projection. |
| `.self_attention().head_output()` | `[batch, head, token, channel]`: what each head adds to the attention's output, in residual width. |
| `.self_attention().scores()` / `.pattern()` | `[batch, head, query, key]`; scaled and soft-capped scores before bias/masking / effective softmax weights. F32 in F16 and BF16 models, [except with the eager graph](#attention-scores-patterns-and-sinks). |
| `.router_logits()`, `.expert_ids()`, `.router_weights()`, `.expert_neurons()`, `.expert_outputs()`, `.routed_output()`, `.shared_output()` | The router and the experts of a sparse layer, explained [below](#read-and-change-experts). |
| `.recurrence()` | What each token writes into the state of a recurrent mixer, lets decay, and reads, explained [below](#look-inside-a-recurrent-mixer). |

Decoder cross-attention uses `.cross_attention()` and the corresponding
`cross_attention_input/output()` points. Select with `.token(i)`, `.head(i)`,
`.batch(i)`, `.tokens(start..end)`, `.channels(start..end)`, or
`.slice(axis, start..end)`; any range may be open, as in `.tokens(4..)`.
Attention matrices use `.query_token(i)` or `.tokens(range)` for queries and
`.key_token(i)` or `.keys(range)` for keys.
For example, on a full-attention layer, ablate one head before its output projection:

<!-- doctest hooks -->
```rust
hooks.edit(Layer::decoder(0).self_attention().head_context().head(0), |x| {
    x.zeros_like()
});
```

The inputs of single heads and the divisors of the norms cut a block into parts that
can be changed one at a time:

- An edit at `query_input().head(3)` changes what head 3 compares and leaves every
  other head alone. Path patching needs this: which head would behave differently if it
  alone had read the other prompt?
- A norm is linear except for its divisor. Write a captured divisor back with
  `hooks.replace(layer.attention_norm_scale(), divisor)`, and an edit of the residual
  acts linearly on what the attention reads.

`PointInfo::size(axis)` tells how many heads, neurons, or channels a listed point has,
before any run, where the model knows it.

Catalogs omit what an execution path cannot expose faithfully. Family specifics:

| Family | Notes on its catalog |
| --- | --- |
| Llama family, Gemma | Every point of the table above that their blocks have. Gemma's embedding point is the `sqrt(d)`-scaled residual, and its `attention.output`/`mlp.output` follow the post-sublayer norms. |
| gpt-oss | Like the Llama family, with `attention.sink_probability` after the pattern. Every block exposes its [router and experts](#read-and-change-experts) in place of the neuron points (`mlp.pre_activation`, `mlp.activation`, `mlp.content`, and `mlp.neurons`). |
| Qwen3-MoE | Like the Llama family; sparse blocks expose the [router and experts](#read-and-change-experts) in place of the neuron points. `Qwen3MoeModel` is a headless backbone with its own staged execution. |
| Qwen3.5 / Qwen3.8 | Like the Llama family; a DeltaNet block exposes its [recurrence](#look-inside-a-recurrent-mixer) in place of the `self_attention()` points. The text backbone and individual blocks are public. |
| DeepSeek-V2 and V3 | Like the Llama family, with MLA's `kv_latent` (and `query_latent` for low-rank-query checkpoints). `key` and `value` are the expanded ones of every head. Sparse blocks expose the [router and experts](#read-and-change-experts) in place of the neuron points. In a complete pass, only a request for scores or patterns makes a layer evaluate one full score plane. |
| Muse Glimmer | Q/K/V, head context, `attention.gate_logits`, `attention.gate`, and the sandwich `post_attention_norm`/`post_feedforward_norm` points; no scores or pattern, because its exact path dispatches backend kernels. |
| Nemotron-H | A block has one part behind one norm, and the points of that part: a Mamba-2 mixer with its [recurrence](#look-inside-a-recurrent-mixer), an attention, a dense MLP, or a [router and experts](#read-and-change-experts). |
| T5, GPT-2, GPT-NeoX | The full point set above, with encoder and cross-attention points for T5. GPT-NeoX has no router, so it answers `router_logits` and `auxiliary_losses` requests with empty diagnostics. |
| Custom modular models | Attention and dense feed-forwards expose every point of the table above, MLA its own points as in DeepSeek-V2, and sparse experts, DeltaNet, and Mamba-2 their full points; differential attention has the points of every query head: scores and patterns are those of each of a pair's two maps, and the context of a head is its half of the pair's normalized result. `attention.output` and `mlp.output` are what the residual receives, after a norm that follows the branch. |

`residual.mid`, the norms' divisors, the inputs and outputs of single heads, and
`mlp.content` and `mlp.neurons` are still missing in Muse Glimmer, T5, GPT-2, and
GPT-NeoX. There, a head's `head_context` times its output matrix
([below](#read-weights-and-logits)) is its output, if the attention has no output gate.

With padding, the points of T5's decoder and of every family that `AutoCausalLm` loads,
except Muse Glimmer, carry validity masks: padded entries read as zero before observers
run and stay zero after edits, so an edit cannot revive a padded token or leak it
into a valid query. T5 padded decoder hooks use the original rectangular token
indices, even with left padding or holes; logical positions follow valid-token
order. In other models padded keys are excluded from attention, but padded
activations are not guaranteed to be zero; select valid tokens explicitly. The
IDs, neurons, and outputs of experts and the points of a recurrence read zero at
padding in every model.

### Attention scores, patterns, and sinks

Fused attention kernels never expose scores or patterns, so requesting either
makes that layer form both matrices, for that call only. They grow with the square
of the text; provide the memory or select short sequences. Standalone attention,
composed models, GPT-2, GPT-NeoX, and the families that `AutoCausalLm` loads, except
Muse Glimmer, do this by themselves.

In F16 and BF16 models, attention is evaluated in F32, and only its output is rounded
to the dtype of the model, as in PyTorch's `scaled_dot_product_attention`. Scores and
patterns are therefore F32 there (`AttentionPrecisionMode::matrix_dtype`), and an edit
has to return F32.

`AttentionPrecisionMode::EagerFp32Softmax` instead runs the eager graph of
Transformers, with and without hooks. It rounds the scores and the pattern to the dtype
of the model. In F16 a score beyond 65,504 then overflows, as it does in Transformers:
the published Pythia-160m returns NaN with it. Muse Glimmer runs this graph in F16 and
BF16, and T5 lists scores and patterns only in that mode so far. Custom models, the Llama
family, Gemma, gpt-oss, GPT-2, and GPT-NeoX expose
`with_attention_precision` (GPT-2 and GPT-NeoX also `set_attention_precision`);
standalone attention uses `GroupedQueryAttentionConfig::with_precision_mode`, and the
attention modules of T5, Nemotron-H, and the Qwen families have a public
`precision_mode` field. For a loaded `AutoCausalLm`, take the concrete variant from
`loaded.into_model()` first. Check the resulting catalog.

<!-- doctest-context modular-model
use burn::tensor::backend::Backend;
use transformers::models::custom::ModularCausalLm;

fn fragment<B: Backend>(model: ModularCausalLm<B>) {
    __FRAGMENT__
}
-->
<!-- doctest modular-model -->
```rust
use transformers::attention::AttentionPrecisionMode;
let model = model.with_attention_precision(AttentionPrecisionMode::EagerFp32Softmax);
```

Q/K/V and head-context hooks preserve the configured attention dispatch. A pass that
forms the matrices and one that does not agree up to the rounding of F32 sums; compare
an intervention with a clean run that captures the same points if that matters.
Gemma's scores are soft-capped before masking, as in the reference.

With learned attention sinks (gpt-oss), each softmax row includes one sink
logit that is dropped afterwards, so an emitted pattern row sums to
`1 - p_sink`. The derived, read-only point `AttentionPoints::sink_probability`
(`[batch, head, query]`) exposes `p_sink = 1 - sum_k pattern`. gpt-oss, composed
models, and grouped-query attention with sinks that you call yourself list and emit it;
your own attention does so with `Hooks::apply_sink_probability`. Edit the pattern, not
the sink probability, to change the computation.

### Read and change experts

A mixture-of-experts layer runs `K` of its `E` experts for each token. A token
therefore has `K` slots, ordered from the best score down. gpt-oss, Qwen3-MoE,
DeepSeek-V2 and V3, Nemotron-H, and composed models name them alike:

| Address | Axes | Meaning |
| --- | --- | --- |
| `.router_logits()` | `[batch, token, expert]` | The router's scores, before softmax or sigmoid. An edit changes which experts run. |
| `.expert_ids()` | `[batch, token, expert_slot]` | Which expert each slot runs, as F32 numbers. Read-only, because the scores decide it. |
| `.router_weights()` | `[batch, token, expert_slot]` | The mixture weight of each slot. |
| `.expert_neurons()` | `[batch, token, expert_slot, channel]` | What the output projection of the slot's expert reads: gate times content. |
| `.expert_outputs()` | `[batch, token, expert_slot, channel]` | What the slot adds to the layer's output: its weight times the output of its expert. |
| `.routed_output()`, `.shared_output()` | `[batch, token, channel]` | The sum over the slots, and what the shared experts add. Only layers with shared experts have them. |

Which experts did the last prompt use, and how much did each of them add?

<!-- doctest hooked-model -->
```rust
use transformers::intervention::{Hooks, Layer};

let layer = Layer::decoder(0);
let mut hooks = Hooks::<B>::new();
let ids = hooks.capture(layer.expert_ids());
let outputs = hooks.capture(layer.expert_outputs());
model.forward_with_hooks(input.clone(), &options, &mut hooks)?;
let sizes = hooks.get(&outputs)?.powi_scalar(2).sum_dim(3).sqrt();
println!("experts: {}\nadded lengths: {sizes}", hooks.get(&ids)?);
```

Select a slot with `Axis::EXPERT_SLOT`, and an expert among the scores with
`Axis::EXPERT`. An expert has another slot at every token, so an experiment on one
expert first looks for it in the IDs:

<!-- doctest hooked-model -->
```rust
use std::cell::RefCell;
use transformers::{
    intervention::{Axis, Hooks, Layer},
    operations::insert_axis,
};

let layer = Layer::decoder(3);
let chosen = RefCell::new(None);
let mut hooks = Hooks::<B>::new();
// Remove the second best expert of token 4.
let second = layer.expert_outputs().token(4).slice(Axis::EXPERT_SLOT, 1..2);
hooks.edit(second, |output| output.zeros_like());

// Remove what expert 5 adds, wherever it runs. The others keep their weights.
hooks.observe(layer.expert_ids(), |ids| *chosen.borrow_mut() = Some(ids));
hooks.edit(layer.expert_outputs(), |outputs| {
    let ids = chosen.borrow().clone().expect("a layer emits its IDs first");
    let removed = insert_axis::<_, 3, 4, _>(ids.equal_elem(5.0), 3);
    let shape = outputs.dims();
    outputs.mask_fill(removed.expand(shape), 0.0)
});

// Let every token of the next layer choose another expert than 5 instead.
let score = Layer::decoder(4).router_logits().slice(Axis::EXPERT, 5..6);
hooks.edit(score, |score| score - 1e4);
let output = model.forward_with_hooks(input.clone(), &options, &mut hooks)?;
```

DeepSeek-V3 and Nemotron-H rank `sigmoid(score) + bias`, with a fixed bias for each
expert that stays out of its weight. A very low score gives an expert the weight zero
there, but its bias may still win it a slot.

An edited slot moves the output of the layer by exactly the difference of its edit.
The four-dimensional tensors exist only when something asks for them, and hold
`K` times the numbers of a dense MLP. At padding, the IDs, neurons, and outputs read
zero and take no edit. Zero is also the ID of an expert, so tell padding by the mask
of your input. With a latent width, as in some Nemotron-H models, `expert_outputs`
lie in that width, before the projection that the experts share.

### Look inside a recurrent mixer

Gated DeltaNet (Qwen3.5) and Mamba-2 (Nemotron-H) do not keep the keys and values
of earlier tokens. They keep one matrix `S` per head. Each token lets it decay,
writes into it, and reads from it, and `Layer::decoder(i).recurrence()` names these
steps:

| Address | Axes | Gated DeltaNet | Mamba-2 |
| --- | --- | --- | --- |
| `.decay()` | `[batch, head, token]` | `d` in `S' = d S` | the same, `d = exp(dt A)` |
| `.query()`, `.key()` | `[batch, head, token, channel]` | `q`, `k`, normalized | |
| `.write()`, `.read()` | `[batch, group, token, state]` | | `B`, `C`, shared by a group of heads |
| `.value()` | `[batch, head, token, channel]` | `v` | `x` |
| `.write_strength()` | `[batch, head, token]` | `beta` in `S = S' + k (beta (v - k^T S'))^T` | |
| `.time_step()` | `[batch, head, token]` | | `dt` in `S = S' + dt x B^T` |
| `.head_output()` | `[batch, head, token, channel]` | `y = q^T S / sqrt(d_k)` | `y = S C + D x` |
| `.output_gate()` | `[batch, head, token, channel]` | the factor after the norm of `y` | the factor before the norm |

What a token wrote is multiplied by the decay of every later token, so the decays
tell how far each head looks back. (In Gated DeltaNet a later token also replaces
what it finds under its own key.) Edits decide what the state holds:

<!-- doctest hooks -->
```rust
let state = Layer::decoder(0).recurrence();
// How much of its memory does each head keep at each token?
let decays = hooks.capture(state.decay());

// Token 7 and later ones find nothing of the tokens before 7 in the state.
hooks.edit(state.decay().token(7), |decay| decay.zeros_like());

// Token 3 leaves the state as it found it (Gated DeltaNet).
hooks.edit(state.write_strength().token(3), |strength| strength.zeros_like());
hooks.edit(state.decay().token(3), |decay| decay.ones_like());
// The same in Mamba-2, in another layer.
let mamba = Layer::decoder(1).recurrence();
hooks.edit(mamba.time_step().token(3), |step| step.zeros_like());
```

| Edit of a token | Effect |
| --- | --- |
| `write_strength = 0`; in Mamba-2 `write = 0` | It writes nothing. The state still decays. |
| `decay = 1` | Nothing in the state fades at this token. |
| `decay = 0` | Everything before the token is gone from the state. |
| both `write_strength = 0` and `decay = 1`; in Mamba-2 `time_step = 0` | The state passes the token as if it was not there. |

A short causal convolution runs before the recurrence. Queries, keys, values, writes,
and reads lie behind it; the decay, the write strength, the time step, and the output
gate depend on their own token alone. A token that an edit keeps out of the state still
reaches the next few tokens through that convolution.

The points look the same whether the mixer runs token by token or in chunks. Padding
reads zero at all of them and takes no edit. Capturing them changes no bit of the
output. An edit of a decay may change the last bits of other tokens too, because
the mixer then multiplies decays where it otherwise adds their logarithms;
`capture_with_grad` counts as such an edit.

## Read weights and logits

Activations show what a model computes for one prompt. Its weights show what it does
in every prompt: which direction a head reads, and which tokens a neuron promotes.
`ModelWeights` returns them by their role, in one layout for all families, for models
composed from specs, and for loaded checkpoints. Hidden states are rows, so a matrix
stands on their right, `y = x W`, and has the shape `[input, output]`:

| Call | Returns |
| --- | --- |
| `readout()` | A `Readout`: the final norm and the vocabulary head, computed as the model does |
| `attention_weights(layer.self_attention())` | `query`, `key`, `value` `[head, channel, width]`, `output` `[head, width, channel]`, and the biases. `ov(head)` multiplies out what a head copies, `qk(head)` what it compares |
| `mlp_weights(layer)` | `input` and `gate` `[channel, neuron]`, `output` `[neuron, channel]`, and the biases |
| `experts(layer)` | The router's matrix, and the MLP matrices of each expert |
| `norms(layer.mlp())`, `final_norm(stack)` | The norms around a branch, and the one after the last block |
| `embedding_matrix(stack)`, `position_matrix(stack)` | The embedding of every token as the first block reads it, and learned positions |

Matrices include attached adapters, and those of a packed model are unpacked. A call
for something that a model does not have, such as the MLP of a sparse layer, is an
error that names it.

A readout turns any state of the residual stream into logits, and also a single part
of it:

<!-- doctest-context readout
use burn::tensor::backend::Backend;
use transformers::{
    CausalLmInput, ForwardOptions, Result,
    architecture::{HookedModel, ModelWeights},
    intervention::{Hooks, Layer, Stack},
    operations::insert_axis,
};

fn fragment<B: Backend, M>(model: &M, input: CausalLmInput<B>, yes: usize, no: usize) -> Result<()>
where
    M: HookedModel<B, Input = CausalLmInput<B>> + ModelWeights<B>,
{
    let options = ForwardOptions::default();
    __FRAGMENT__
    println!("{:?} {:?}", early.dims(), effects.dims());
    Ok(())
}
-->
<!-- doctest readout -->
```rust
let layer = Layer::decoder(1);
let mut hooks = Hooks::new();
let residual = hooks.capture(layer.residual_post());
let heads = hooks.capture(layer.self_attention().head_output());
let divisor = hooks.capture(Stack::Decoder.final_norm_scale());
model.forward_with_hooks(input, &options, &mut hooks)?;
let readout = model.readout()?;

// Logit lens: what would the model predict if it stopped after this block?
let early = readout.logit_lens(hooks.get(&residual)?)?; // [batch, token, vocabulary]

// Direct logit attribution: what does each head add to the logits of two answers?
let effects = readout.token_logits(
    hooks.get(&heads)?,                   // [batch, head, token, channel]
    insert_axis(hooks.get(&divisor)?, 1), // [batch, 1, token, 1]
    &[yes, no],
)?; // [batch, head, token, answer]
```

The attribution is exact, not an estimate. The last residual state is the sum of the
embedding and of everything that heads and MLPs add, and the way from there to the
logits is linear once the divisor of the final norm is given. All parts and
`readout.constant_logits()` therefore add up to the model's logits, or to what a soft
cap reads. In a family with norms after its branches, such as Gemma, first pass a
head's output through `model.norms(layer.attention())?.output`. The output bias that
some attentions have (`attention_weights(..)?.output_bias`) belongs to no head; treat it
like one more head output.

[logit_attribution.rs](examples/logit_attribution.rs) does this for a complete model
and checks the sum. It then splits the strongest head by the tokens it reads from, and
the strongest MLP into its neurons.

SmolLM-135M, for example, prefers " Mary" to " John" by 4.88 logits after "When Mary and
John went to the store, John gave a drink to". Head 2 of block 23 adds 1.62 of them. Most
of that comes from the second " John", to which it pays nearly half of its attention: the
head lowers the name that it reads. With the names swapped it does the same to " Mary".

## Run in stages

Execution stages make a prefix and a replacement task head explicit:

<!-- doctest-context staged-encoder
use burn::{nn::Linear, tensor::backend::Backend};
use transformers::{CausalLmInput, Result, architecture::StagedModel};

fn fragment<B: Backend, E: StagedModel<B>>(
    encoder: &E,
    input: CausalLmInput<B>,
    adapter: &Linear<B>,
    classifier: &Linear<B>,
) -> Result<()> {
    __FRAGMENT__
    Ok(())
}
-->
<!-- doctest staged-encoder -->
```rust
let mut state = encoder.embed(input)?;
state = encoder.run_layers(state, 0..1)?;
state.hidden = state.hidden.clone() + adapter.forward(state.hidden);
state = encoder.run_layers(state, 1..3)?;
state = encoder.normalize(state)?;
let predictions = classifier.forward(state.hidden);
```

`HiddenState` carries positions, padding, the next layer index, the evaluated
rotary context, and whether final normalization has happened. Running a range
never adds embeddings or final normalization. Ranges must continue from
`next_layer`; normalized states cannot resume. You may normalize a prefix
deliberately, for a new task head or a logit lens. Each `_with_hooks` call is its own hook scope
whose catalog covers only that stage; use one `Hooks` collection per stage.

`embed` validates the input once, and each `run_layers` call validates the
context once rather than per block. If you edit `state.context` fields
directly, call `state.context.validate(shape, &device)` before resuming.
`ExecutionContext::contiguous(batch, tokens, &device)` builds an unpadded
context, and `with_encoder` attaches an encoder context. Staged Llama-family
and Gemma states reject an evaluated context beyond
`max_position_embeddings`, which would otherwise select different rotary
tables.

Custom seq2seq models provide `encoder_stages()` and `decoder_stages(encoder)`
views that implement `StagedModel`, plus the original `embed_encoder`,
`run_encoder_layers`, `normalize_encoder`, and decoder methods. Pass a
normalized encoder state's `into_encoder_context()?` to the decoder to
preserve source positions and padding. T5 provides staged execution through
its owned `T5Encoder` (`T5ForConditionalGeneration::into_encoder`). State
carries execution metadata, not parameters or decode caches.

## Change attention and use another task head

Change attention through the context before running the relevant stages:

<!-- doctest-context staged-state
use burn::tensor::{Bool, Tensor, backend::Backend};
use transformers::{experiment::HiddenState, intervention::Layer};

fn fragment<B: Backend>(mut state: HiddenState<B>, allowed: Tensor<B, 4, Bool>) {
    __FRAGMENT__
}
-->
<!-- doctest staged-state -->
```rust
use transformers::experiment::AttentionPolicy;

state.context = state.context
    .with_attention(AttentionPolicy::bidirectional())
    .with_layer_attention(Layer::encoder(1), AttentionPolicy::custom(allowed));
```

`allowed` has axes `[batch, head, query, key]`, with singleton broadcasting.
Here **true means allowed**; padding stays independent. Add `.with_bias(bias)`
for an additive score bias, or `.with_allowed(allowed)` to restrict a causal
policy. A layer override takes precedence over the pass default. Cross-attention
has separate `with_cross_attention` and `with_layer_cross_attention` settings.
Absent overrides preserve the original architecture's conventions. An explicit
policy replaces a layer's structural rule entirely, sliding window and
chunked-local connectivity included, while padding still applies.

Which families honor policies: attention layers of the Llama family, Gemma,
gpt-oss, Qwen, DeepSeek, Muse, Nemotron-H, T5, and custom models do (MLA and
Muse layers with an override evaluate one full score plane). Recurrent mixers
(DeltaNet, Mamba-2) reject non-default policies before callbacks run; dense
and MoE blocks mix no tokens and ignore them. Staged GPT-2 and GPT-NeoX reject
attention policies. A [layer of your own](#add-layers-to-a-loaded-model) can have a
policy too, in every family: give `with_layer_attention` the address that `insert`,
`replace`, or `wrap` returned. `AttentionLayer` honors it, and any other layer reads it
with `LayerStep::attention_policy`.

Custom full-attention models support `forward_bidirectional` and
`forward_bidirectional_with_hooks`. Padding remains excluded; future tokens
become visible. For classification or another task, `forward_hidden` and
`forward_hidden_bidirectional` return normalized states without computing
vocabulary logits; pool them and apply your own head. Both have `_with_hooks`
variants. T5 and custom seq2seq models provide `encode_with_hooks` for encoder
states.

For an unpadded batch, a custom sentiment head can use mean pooling:

<!-- doctest-context modular-classifier
use burn::{nn::Linear, tensor::backend::Backend};
use transformers::{CausalLmInput, Result, models::custom::ModularCausalLm};

fn fragment<B: Backend>(
    model: &ModularCausalLm<B>,
    input: CausalLmInput<B>,
    classifier: &Linear<B>,
) -> Result<()> {
    __FRAGMENT__
    Ok(())
}
-->
<!-- doctest modular-classifier -->
```rust
let hidden = model.forward_hidden_bidirectional(input)?;
let pooled = hidden.mean_dim(1).squeeze_dim::<2>(1);
let class_logits = classifier.forward(pooled);
```

For padded batches, exclude padded positions from the pooling sum and divisor.

Pattern edits may produce unnormalized or negative weights. Causal/padding
exclusions are reapplied after each edit, before subsequent captures. To expose
future tokens, change the attention policy. At the shared `attend_with_hooks`
boundary, `causal` and the explicit mask control visibility; Boolean attention
masks mean **true = excluded**, while model token masks mean **true = valid**.

For fundamental attention changes, `attend_with_pattern` accepts a structural
transformation before consumer pattern hooks. The
[Clock and Pizza model](examples/mechanistic/clock_and_pizza/model.rs) uses
`alpha * softmax(scores) + (1 - alpha) * ones`; its Pizza rows deliberately sum
to two. Its clean reference therefore tests the changed computation itself.

For long eager contexts, `GroupedQueryAttention::attend_bounded` runs exact
attention in query chunks whose score planes stay below a configured element
bound. Keys start at absolute position zero, and it accepts no additive bias
or hooks. On autodiff backends, whose tape keeps every chunk, the policy
evaluates as one unbounded call with the same values
(`AttentionExecutionPolicy::effective_on`), as in Muse and DeepSeek. Structural masks for your own kernels come from
`AttentionConnectivity::exclusion_mask` with a `MaskGeometry`; give the
geometry `with_key_start(n)` when a cache has dropped the first `n` keys, so
chunk and window boundaries stay absolute.

## Edit a recipe and choose which weights to reuse

`T5EncoderRecipe::from_config(config)?` preserves T5's normalization,
relative-position bias, feed-forward convention, and ordering. Edit
`recipe.layers[i].attention_heads`, `.head_dim`, or `.feed_forward_width`, and
resize the layer vector before `init`. An unchanged recipe preserves the shared
relative-bias graph. A new head count needs a compatible bias table; the recipe
reuses the earliest compatible table or initializes one explicitly.

Construct a new architecture before transferring existing parameters:

<!-- doctest-context transfer
use burn::{module::Module, tensor::backend::Backend};
use transformers::Result;

fn fragment<B: Backend, S: Module<B>, T: Module<B>>(pretrained: S, new_encoder: T) -> Result<()> {
    __FRAGMENT__
    Ok(())
}
-->
<!-- doctest transfer -->
```rust
use transformers::transfer::{ShapeChangePolicy, TransferPlan};

let (encoder, report) = TransferPlan::new()
    .copy_prefix("shared", "shared")
    .copy_prefix("encoder", "encoder")
    .on_shape_change(ShapeChangePolicy::Reinitialize)
    .apply(&pretrained, &new_encoder)?;
```

The default shape policy rejects mismatches. Reinitialization keeps the target's
existing initialization; explicit transformation callbacks can instead change
selected weights. Reports list reused, transformed, omitted, and newly initialized
parameters, plus preserved ties and deliberate untying. Validation completes
before the cloned result changes; source and target stay intact. Copies preserve
target trainability and start a fresh gradient graph. Dtype/device changes are
explicit transformations.

Copying one source parameter to several targets (fan-out, for example to
duplicate a layer) creates independent parameters that train separately;
`TiePolicy::Preserve` keeps only ties that already exist in the source, and
fanning out a member of such a tie is an error. `transfer::parameters(&model)`
discovers module paths, including packed quantized and rank-zero parameters
(`ParameterInfo::is_transferable()` tells which can be copied); a plan fails
only if it selects one that cannot.

For Qwen, `Qwen3_5BackboneRecipe::from_local_config(path)?.prefix(count)?` reads
the architecture without loading weights. `init_random` and `load_pretrained`
are distinct operations. The latter streams selected checkpoint tensors and
reports omitted blocks and the discarded vocabulary head; it does not first
construct the entire pretrained model. See the prefix example for load options.

## Compose with compressed latent attention

The shared `transformers::mla::MultiLatentAttention` module works in self-attention
and cross-attention, with independent query/source lengths, optional rotary
positions, additive bias, and causal or bidirectional visibility. It is also
available through custom `MixerSpec::Mla` recipes. Run the complete
[MLA encoder-decoder example](examples/mla_encoder_decoder.rs):

```sh
cargo run --release --locked --example mla_encoder_decoder
```

`kv_latent()` selects normalized compressed source states **before** expansion
into keys and values. For an initialized MLA module, edit those states directly:

<!-- doctest-context mla-cross-attention
use burn::{nn::Linear, tensor::{Tensor, backend::Backend}};
use transformers::{Result, intervention::{Hooks, Layer}, mla::MultiLatentAttention};

fn fragment<B: Backend>(
    mla: &MultiLatentAttention<B>,
    adapter: &Linear<B>,
    query: Tensor<B, 3>,
    encoder_states: Tensor<B, 3>,
) -> Result<()> {
    __FRAGMENT__
    Ok(())
}
-->
<!-- doctest mla-cross-attention -->
```rust
let points = Layer::decoder(0).cross_attention();
let mut hooks = Hooks::<B>::new();
hooks.edit(points.kv_latent(), |states| {
    states.clone() + adapter.forward(states) * 0.1
});
let output = hooks.run(mla.activation_points(points), |hooks| {
    let projection = mla.project_with_hooks(query, encoder_states, points, hooks)?;
    mla.attend_with_hooks(projection, None, None, false, points, hooks)
})?;
```

Here token selections on `kv_latent()` index **source** tokens. The optional
`query_latent()` point belongs to projection and exists only when a query
bottleneck is configured. `projection_points()` and `attention_points()` expose
the individual stages' catalogs; `activation_points()` combines both. MLA's
explicit reference graph already exposes scores and patterns with F32 softmax;
no additional precision switch is required. It materializes expanded K/V and
the full attention matrix. The example owns its adapter as a registered module.

While DeepSeek generates text, its cache holds latents. An edited `kv_latent` is stored
as you edited it, and later tokens read it. An edited `key` or `value`, or an edited
`key_input` or `value_input` of single heads, has no latent. From that pass on the decode
state also holds the keys and values of all heads of that layer, about nine times the
memory of its latents in DeepSeek-V2-Lite, and `DeepseekV2DecodeState::expanded_layers`
lists such layers. A capture alone never does this, except one that keeps gradients. The
state remembers the calls with such an edit, not the tokens that it reached: the layer
returns to its latents when a reset, a truncation, a rollback, a new order of the rows, or
another text in a row leaves no token of these calls. A
[copied row](SERVING.md#decode-states-that-can-be-copied-and-saved) takes its edits along.
Only `DecodeState::save` refuses a state with such a layer, because a file holds latents.

## Build your own architecture

`DecoderSpec` (causal stacks) and `Seq2SeqSpec` (encoder-decoder) describe a
topology as serializable data; `ModularCausalLm` and `ModularSeq2SeqLm` build
it on any backend. Validation translates every block into the same shared
runtime configuration that construction uses, so a spec that validates builds,
and errors name the exact field (for example
`layers[3].mixer.attention.options.attention_sinks`).
The [README](README.md#4-build-your-own-model) shows a complete small spec.

Each block chooses its own mixer, feed-forward, normalization (`Rms`, optionally
zero-centered, or `Layer`), placement (`Pre`, `Post`, or `Sandwich`), and
positions:

| Choice | Spec |
| --- | --- |
| Grouped-query attention | `MixerSpec::Attention` (compact) or `MixerSpec::AttentionWithOptions` with `AttentionOptions`: global, sliding-window, or chunked-local `connectivity`; explicit `score_scale`; `logit_softcap`; learned `attention_sinks` (not combinable with a soft cap); per-projection `projection_bias`; per-head or full-width `query_key_norm_scope`; sigmoid or SiLU output gate. |
| Multi-head latent attention | `MixerSpec::Mla`, with its own score scale and connectivity. |
| Differential attention | `MixerSpec::DifferentialAttention`: paired heads `A_i - lambda A_(i+H/2)` with RoPE or no positions. |
| Recurrent mixers | `MixerSpec::DeltaNet` (Gated DeltaNet); `MixerSpec::Mamba2`, executed by the shared Mamba-2 kernel with Hugging Face `Mamba2Config` defaults for settings the spec does not carry and a group-wise gated norm (the `mamba_ssm` convention). Both are causal only. |
| Positions | `PositionEncodingSpec::Rope` with `RopeScaling::{None, Linear, DynamicNtk, Yarn, Llama3, LongRope, Proportional}`, `T5RelativeBias`, or `None`. |
| Feed-forward | `Dense` (gated), `Ungated`, `ClampedSwiGlu`, `MixtureOfExperts` (with a `RoutingPolicy`: softmax or sigmoid scoring, top-k before or after scoring, group-limited selection, correction bias; plus shared experts, a shared-expert gate, and expert biases), `ClampedMixtureOfExperts` (gpt-oss's clamped SwiGLU routed and shared experts; `experts.activation` must be `silu`), or `None` for attention-only blocks. |
| Embedding and readout | `DecoderSpec::embedding_scale` multiplies token embeddings by a dtype-rounded scalar (Gemma's `sqrt(d)`), and `DecoderSpec::final_logit_softcap` caps logits at `c · tanh(z / c)` (Gemma 2); an encoder stack rejects a cap. |
| Cross-attention | `Seq2SeqSpec::cross_attention_options` sets its score scale, soft cap, sinks, and biases. |

Bidirectional encoder stacks reject sliding windows and recurrent mixers.
`ResidualTopology::Gated` stays reserved and is rejected at construction: no
shipped family or pinned reference defines a gated residual, so its semantics
would be invented, and executing it would add parameters to the stable block
record layout. The `architecture::spec` documentation's "Not expressible"
table lists the family mechanisms a spec cannot describe (Muse Glimmer's
scale-free embedding norm and bounded logit map, GPT-2 absolute positions,
GPT-NeoX parallel residuals, OLMo 2 output-only norms, and MTP heads), and the
Gemma 2 and gpt-oss modular parity tests show specs reproducing those
families block for block. Both models implement `HookedModel` and
`StagedModel` (seq2seq through its stage views).
Initialize from scratch with a depth-scaled policy (see
[initialization](TRAINING.md#initialize-deliberately)):

<!-- doctest-context modular-spec
use burn::tensor::backend::Backend;
use transformers::{Result, architecture::DecoderSpec, models::custom::ModularCausalLm};

fn fragment<B: Backend>(spec: DecoderSpec, device: B::Device) -> Result<()> {
    __FRAGMENT__
    Ok(())
}
-->
<!-- doctest modular-spec -->
```rust
let policy = spec.scaled_init_policy(0.02);
let model = ModularCausalLm::<B>::init_with(spec, &policy, &device)?;
```

Modular decoding is a correctness-oriented reference path: attention layers
cache their token history and recompute, and recurrent mixers replay their
history. Family runtimes keep the optimized native KV, latent, ring, and
recurrent caches used for performance work. The modular decode state accepts
inactive and never-started rows as exact-zero no-ops (such a row is evaluated
over one uncommitted history slot), so `generate_causal` with
`prefill_chunk_size` works on left-padded batches.

## Extend the computation

This section is about models that you compose yourself. To change a loaded one,
[add layers to it](#add-layers-to-a-loaded-model).

Implement `HiddenTransform<B>` on an ordinary `#[derive(Module)]` type to define
your own sequence mixer or feed-forward computation. `ResidualBlock` composes
the two with explicit normalization, including `without_normalization`.
`WidthAdapter` owns input/output linear projections around an inner module:
`WidthAdapter::new(block, 8, 12, 6, &device)?` maps eight channels into a
twelve-channel block and returns six. These projections participate in Burn
parameter traversal, records, and gradients. The custom composition example
shows the entire forward path and a mixer with no attention operation.

`GroupedQueryAttention` used directly as a `HiddenTransform` is position-free
(NoPE): it reads padding and the attention policy from the context, never its
positions. Wrap it in `experiment::RotaryAttention` to rotate queries and keys
by the context's positions, with any RoPE scaling; dynamic NTK and LongRoPE
select their tables from the context's evaluated length. `ResidualBlock::run`
and `run_with_hooks` validate the context once, inside the hook scope.

In your own module, declare additional typed points and list them in its catalog:

<!-- doctest-context custom-point
use burn::{nn::Linear, tensor::{Tensor, backend::Backend}};
use transformers::{Result, intervention::Hooks};

fn fragment<B: Backend>(hidden: Tensor<B, 2>, readout: &Linear<B>) -> Result<()> {
    let mut hooks = Hooks::<B>::new();
    __FRAGMENT__
    Ok(())
}
-->
<!-- doctest custom-point -->
```rust
use transformers::intervention::{Axis, Point};

let point = Point::custom("probe.bottleneck", [Axis::Batch, Axis::Channel]);
let output = hooks.run(vec![point.info()], |hooks| {
    let hidden = hooks.apply(point, hidden)?;
    Ok(readout.forward(hidden))
})?;
```

Use one outer `run` scope and emit points with `apply` inside submodules; nested
scopes are rejected. Custom attention or other processing can be ordinary Rust
and Burn tensor operations, as in the grokking model. Hooks do not require a
graph language or checkpoint naming convention.

An `ExtendedModel` runs added layers in your model as well, once the model implements
`HookedModel` and its input `architecture::MaskedInput`. That trait tells the layers
which slots hold a token and, if the caller chose any, the positions of the tokens;
`CausalLmInput` and `Seq2SeqInput` implement it. To let layers replace or wrap a
computation, surround it with `Hooks::around` and list it in
`HookedModel::components`.

### Cached decoding for your own modules

A model of your own keeps its cache as it likes, and takes hooks in cached passes
by four rules: run every call inside `Hooks::run_pass`, emit keys and values
before storing them, surround each attention with `Hooks::with_keys`, and keep the
new cache only when the call has succeeded. The Rust documentation of
`Hooks::run_pass` shows them in one complete example with a padded batch.

Family runtimes share one cache protocol, available to your own models through
`cache::TensorDecodeState`. One cached forward step:

1. creates a `step(token_counts)` write set after any lifecycle call
   (reset, reorder, truncate, transactions); a step is rejected as stale if
   anything else moves the cursors before it is published;
2. per attention layer, builds one read plan per cache group (or, for full
   storage, writes the new keys ahead with `write_kv_ahead` and reads through
   them with `read_kv_through`), and masks invalid slots with the segment's
   `exclusion_mask` and `masked_values`;
3. records each layer's new state with the `push_*` methods;
4. publishes everything at once with `publish_step`, which checks that every
   layer and active row was written exactly once and either advances all
   lengths or changes nothing readable.

Ring groups (sliding windows), single-plane latent groups (MLA), recurrent
groups, and speculative transactions use the same steps. The `cache` module
documentation states the invariants in full.

Between steps, a state can be forked, its rows can be copied and emptied, and
it can be saved to a file: see
[decode states that can be copied and saved](SERVING.md#decode-states-that-can-be-copied-and-saved).
A model that uses this type as its `State` can also
[serve many requests at once](SERVING.md#serve-a-model-of-your-own).

### Custom generation loops

`generate_causal` covers ordinary sampling. For your own decode loop,
`TokenHistory` tracks per-row token counts incrementally and
`LogitsProcessor::process_with_history` applies penalties, bias, and filters
exactly as the coordinator does; `process_with_prompt_lengths` does the same
from host token rows with an explicit prompt boundary. `generation::speculative`
provides the lossless acceptance rule (`SpeculativeVerifier`), the accepted
prefix arithmetic, and `prompt_lookup_draft` for draft-model-free speculation.

## Current boundaries

Muse Glimmer, T5, GPT-2, GPT-NeoX, and composed models run hooks and added layers in
stateless passes over the complete text, not while they generate it with a cache, and
the first four let a layer neither replace nor wrap a computation
([by family](#add-layers-to-a-loaded-model)). Changed
bidirectional computation requires a fresh full-sequence execution. Recurrent
architectures keep their explicit capability restrictions. Inside a Nemotron-H transaction, multi-token steps
follow token-by-token decode semantics, which can differ from a multi-token
prefill outside one where the reference clamps prefill time steps.

Half-precision runs follow the references' numerics, including their range.
gemma-3-4b-it (and its 12B and 27B siblings) overflows F16 in Transformers
too: the residual addition after block 5's MLP at the BOS position exceeds
F16's `65,504`, and every logit after it is NaN. The crate therefore refuses
to load Gemma 3 in F16 by default (`CheckpointError::RangeHazard`); use BF16
or F32 instead. An experiment that needs the faithful F16 graph, to study the
overflow, run a truncated stack whose blocks stay in range (gemma-3-4b-it's
blocks 0 to 4 are finite), or test an intervention that keeps activations
finite, opts in explicitly:

```rust
use transformers::checkpoint::{DTypePolicy, LoadOptions, RangeHazardPolicy, TensorDType};

let options = transformers::AutoLoadOptions {
    checkpoint: LoadOptions {
        dtype_policy: DTypePolicy::Cast(TensorDType::F16),
        range_hazards: RangeHazardPolicy::Accept,
        ..LoadOptions::default()
    },
    ..transformers::AutoLoadOptions::default()
};
assert_eq!(options.checkpoint.range_hazards, RangeHazardPolicy::Accept);
```

Pass these options to `AutoCausalLm::load_local`. The loaded graph is the
reference's, so expect non-finite logits from the full stack. In 28 of
gemma-3-4b-it's 34 blocks the residual already exceeds F16's range between the
attention and MLP additions (`Layer::residual_mid()`). A T5-style clamp at all
points except that one, which did not exist when we measured it, gives finite
logits but moves positions after BOS by up to `19.7` (official BF16: `0.75`): a
different model.

The v0.2 interfaces passed their [recorded validation](acceptance/measurements/v0_2-interface-validation-20260910-retry/README.md).
The v0.3 [training contract](TRAINING.md) identifies gradient, mode, record,
and precision boundaries. The package version and advertised checkpoint support
remain v0.1 until release qualification.
