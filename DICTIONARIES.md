# Sparse dictionaries

Sparse autoencoders and transcoders write an activation as a sum of a few
learned directions out of many thousands. This library loads published ones
from local files, runs them inside its models, and trains new ones. All of
them are ordinary Burn modules. The equations, axes, and dtypes are in the
documentation of `transformers::dictionary`.

Start with [sparse_dictionary.rs](examples/sparse_dictionary.rs). Without files
it trains a small model and a dictionary for it, then reports active features
and the loss recovered when the dictionary replaces the activation:

```sh
cargo run --release --locked --features autodiff --example sparse_dictionary
```

<!-- Maintainers: `python3 scripts/check_release.py --gate guides` compiles
every Rust block in this guide. A fragment names the hidden context it compiles
in with a `doctest NAME` comment directly above its fence; the matching
`doctest-context NAME` comment, beside the fragment that first uses it, holds
that context with `__FRAGMENT__` where the fragment goes. -->

## Read features

Load a model and a dictionary, and attach one to the other:

```rust
use burn::tensor::backend::Backend;
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalLmInput, ForwardOptions, HookedModel, Result,
    dictionary::load::{self, DictionaryLoadOptions},
    intervention::Hooks,
};

fn strongest_features<B: Backend>(input: CausalLmInput<B>, device: &B::Device) -> Result<()> {
    let model = AutoCausalLm::<B>::load_local("models/gemma-2-2b", &AutoLoadOptions::default(), device)?;
    let published = load::dictionary::<B>(
        "models/gemma-scope-2b-pt-res/layer_12/width_16k/average_l0_82/params.npz",
        &DictionaryLoadOptions::default(),
        device,
    )?;
    let attached = published.attach(&model)?;

    let mut hooks = Hooks::new();
    let captured = attached.capture(&mut hooks);
    model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;
    let features = captured.features(&hooks)?; // active features only, on the host
    for active in features.top(0, 5, 10) {
        // The ten strongest of token 5 in row 0.
        println!("feature {}: {:.2}", active.feature, active.value);
    }
    Ok(())
}
```

The dictionary's files name the activation on which it was trained. `attach`
finds the equal activation of your model, or explains why there is none. Check
`published.model` yourself: a dictionary fits only the model it was trained on.

Nothing is downloaded. Fetch files with the publisher's folder names, which
for Gemma Scope are the only statement of the activation and the layer:

```sh
hf download google/gemma-scope-2b-pt-res --include "layer_12/width_16k/average_l0_82/*" --local-dir models/gemma-scope-2b-pt-res
```

## Change the model through features

An attached dictionary registers actions in a hook scope, like
[any other intervention](EXPERIMENTS.md). With features `f`, edited features
`f'`, and `decode(f) = b + Σ_j f_j d_j`:

| method | activation `y` becomes |
| --- | --- |
| `capture` | `y`; read inputs, features, and error statistics after the run |
| `replace` with edits | `decode(f')`: the dictionary stands in for the activation |
| `edit` with edits | `y + decode(f') − decode(f)`: what the dictionary misses is kept |
| `ablate(j)`, `steer(j, strength)` | `edit` with one feature removed, or `strength` added to it |
| `zero` | `0` |

An edit is `FeatureEdit::ablate(j)`, `scale(j, factor)`, `set(j, value)`, or
`add(j, value)`. `edit` corresponds to SAELens' `use_error_term=True`. Without
edits it changes nothing at all, so any difference in the output is the effect
of the features you named.

<!-- doctest-context attached
use burn::tensor::backend::Backend;
use transformers::{
    CausalLmInput, CausalLmOutput, ForwardOptions, HookedModel, Result,
    dictionary::{AttachedDictionary, load::LoadedDictionary},
};

fn fragment<B: Backend, M>(
    model: &M,
    input: CausalLmInput<B>,
    attached: AttachedDictionary<'_, B, LoadedDictionary<B>>,
    loss_of: impl Fn(CausalLmOutput<B>) -> Result<f64>,
) -> Result<()>
where
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>>,
{
    __FRAGMENT__
    Ok(())
}
-->
<!-- doctest attached -->
```rust
use transformers::{dictionary::FeatureEdit, intervention::Hooks};

let mut hooks = Hooks::new();
attached.edit(&mut hooks, &[FeatureEdit::ablate(4_021), FeatureEdit::scale(77, 5.0)])?;
let changed = model.forward_with_hooks(input.clone(), &ForwardOptions::default(), &mut hooks)?;

// How much of the model's own loss survives the replacement?
let loss = attached.spliced_loss(|hooks| {
    loss_of(model.forward_with_hooks(input.clone(), &ForwardOptions::default(), hooks)?)
})?;
println!("{:?} of the loss recovered", loss.recovered());
```

`spliced_loss` runs the model three times: unchanged, with the activation
replaced, and with it set to zero. `recovered` is
`(zeroed − replaced) / (zeroed − unchanged)`.

A transcoder predicts one activation from another, usually an MLP's output
from its input; `replace` then takes the MLP's place. A cross-layer transcoder
is attached to all layers at once:

<!-- doctest-context cross-layer
use burn::tensor::backend::Backend;
use transformers::{
    CausalLmInput, CausalLmOutput, ForwardOptions, HookedModel, Result,
    dictionary::BlockLayouts,
};

fn fragment<B: Backend, M>(model: &M, input: CausalLmInput<B>, device: &B::Device) -> Result<()>
where
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>> + BlockLayouts,
{
    __FRAGMENT__
    Ok(())
}
-->
<!-- doctest cross-layer -->
```rust
use transformers::{
    dictionary::{FeatureEdit, LayerFeatureEdit, load::{self, DictionaryLoadOptions}},
    intervention::Hooks,
};

let options = DictionaryLoadOptions::default();
let published = load::circuit_tracer_cross_layer::<B>("models/clt-llama-3.2-1b-524k", &options, device)?;
let attached = published.attach(model)?;
let mut hooks = Hooks::new();
let edit = LayerFeatureEdit { layer: 3, edit: FeatureEdit::ablate(1_234) };
attached.edit(&mut hooks, &[edit])?; // changes the MLP outputs of layers 3 and later
let changed = model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;
```

Several dictionaries can share one scope, registered in any order. The model
computes one activation after the other, and each dictionary reads what the
actions at earlier places left: a transcoder sees every edit of its source, as
the MLP in its place would. At one activation, actions run in the order of
their registration, so `capture` returns the original values if it comes before
`edit`, and the edited ones if it comes after.

## While the model generates

The same actions work in `generate_causal_with_hooks`
([rules](EXPERIMENTS.md#steer-and-read-generated-text)). Each model call holds
a part of the text only, but features depend on one token alone, so the result
is that of one pass over the complete text:

<!-- doctest-context generation
use burn::tensor::backend::Backend;
use transformers::{
    CausalGenerationRequest, Result, TokenMask, architecture::HookedCausalLanguageModel,
    dictionary::{AttachedDictionary, load::LoadedDictionary},
    generation::generate_causal_with_hooks, intervention::Hooks,
};

fn fragment<B: Backend, M: HookedCausalLanguageModel<B>>(
    model: &M,
    request: CausalGenerationRequest<B>,
    beginning_of_text: i64,
    attached: AttachedDictionary<'_, B, LoadedDictionary<B>>,
) -> Result<()> {
    __FRAGMENT__
    Ok(())
}
-->
<!-- doctest generation -->
```rust
// Every token but the one that begins the text; padding often has the same ID.
let mask = TokenMask::new(request.prompt.token_ids.clone().not_equal_elem(beginning_of_text));
let attached = attached.with_prompt_mask(mask);

let mut hooks = Hooks::new();
attached.steer(&mut hooks, 4_021, 60.0)?;
let captured = attached.capture(&mut hooks);
let output = generate_causal_with_hooks(model, request, &mut hooks)?;
let features = captured.features(&hooks)?; // [batch, columns processed, features]
```

`with_prompt_mask` covers the columns of the prompt, padding included; all
generated tokens are in scope. The mask of `with_mask` belongs to one model
call and is refused by the next. In a batch, a row that has ended reads zero
from there on: give `captured.with_mask` a mask of the complete text to leave
those columns out.

## Padding and the first token

`attached.with_mask(mask)` limits a dictionary to the tokens that a
`TokenMask` includes. All others have no active features, do not count in any
average, and keep the activation that the model gave them. Pass the input's
own mask for a padded batch. Otherwise padding is encoded and counted like any
other token, and `replace` writes into it in models that do not clear it
themselves.

Consider excluding the first token in the same way. In many models its
activation is an outlier ([Sun et al. 2024](https://arxiv.org/abs/2402.17762))
that would dominate every average: at `blocks.15.hook_resid_pre` of SmolLM-135M
its norm is 31,739, against a median of 250 for later tokens of a short text. Gemma
Scope was trained without the beginning-of-sequence token. SAELens trains with
it by default, but leaves it out when it evaluates a dictionary.

Begin the text as in training. SAELens settings say whether sequences started
with the beginning-of-sequence token (`prepend_bos`). GPT-2's tokenizer does
not add one; write `<|endoftext|>` at the start of the text.

A token whose activation contains NaN, for example after an F16 overflow,
never gets ordinary-looking values: its features and reconstruction are NaN,
and rules that rank features return an error that names it.

## Where a dictionary attaches

Published names follow [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)
or the modules of Hugging Face Transformers. `L` is the layer. circuit-tracer
adds `mlp.hook_in` and `mlp.hook_out` to TransformerLens' models, and SAELens
the first of them. SAELens files give a module without `.output`, as in
`model.layers.11`, and mean its output:

| hook, `blocks.L.…` | Hugging Face, `layers.L.…` | this library |
| --- | --- | --- |
| `hook_resid_pre` | `input` | `residual_pre` |
| `hook_resid_mid` | | `residual_pre + attention_output` |
| `hook_resid_post` | `output` | `residual_post` |
| | `self_attn.input`, `input_layernorm.output` | `attention_input` |
| `attn.hook_z` | `self_attn.o_proj.input` | all heads of `head_context`, side by side |
| `hook_attn_out` | | `attention_output`, if it is what the residual stream receives |
| | `self_attn.output` | `attention_output`, if it is the module's own output |
| `hook_mlp_in` | | the residual stream that the MLP's normalization reads |
| `ln2.hook_normalized` | | the same, normalized without the learned gain |
| `mlp.hook_in` | `mlp.input`, `pre_feedforward_layernorm.output` | `mlp_input` |
| `mlp.hook_pre` | | `mlp_pre_activation` |
| `mlp.hook_post` | | `mlp_activation`, for an MLP with one branch |
| `hook_mlp_out` | `post_feedforward_layernorm.output` | `mlp_output`, if it is what the residual stream receives |
| `mlp.hook_out` | `mlp.output` | `mlp_output`, if it is the module's own output |
| `hook_embed` | `embed_tokens.output` | the stack's `embedding` |

The conditions depend on the model. Every causal family of the library states
the structure of its blocks (`BlockLayouts`), and a test checks each statement
against the equations behind the names:

| family | outputs reach the residual stream | MLP reads | without an equal activation |
| --- | --- | --- | --- |
| Llama, Mistral, Qwen2, Qwen3, SmolLM3 | as emitted | RMSNorm | `mlp.hook_post` |
| OLMo 2 | normalized, then emitted | the residual stream | `mlp.hook_post`, `mlp.output`, `self_attn.output`, `ln2.hook_normalized` |
| Gemma 2, Gemma 3 | normalized, then emitted | RMSNorm | `mlp.hook_post`, `mlp.output`, `self_attn.output`, `embed_tokens.output` |
| gpt-oss, Qwen3-MoE, DeepSeek-V2 and V3 | as emitted | RMSNorm | `mlp.hook_pre` and `mlp.hook_post`; in dense layers only the latter |
| Qwen3.5 | as emitted | RMSNorm | `mlp.hook_post`, `attn.hook_z` |
| Muse Glimmer | normalized after they are emitted | RMSNorm | `mlp.hook_post`, `attn.hook_z`, `embed_tokens.output`, `hook_attn_out`, `hook_mlp_out`, `hook_resid_mid`, `hook_mlp_in`, `ln2.hook_normalized` |
| Nemotron-H | as emitted | RMSNorm | `hook_resid_mid`, all names of the sublayer that a block does not have, `attn.hook_z` of Mamba blocks, `mlp.hook_pre` and `mlp.hook_post` of expert blocks |
| GPT-2 | as emitted | LayerNorm | `hook_embed`, `ln2.hook_normalized` |
| Pythia (GPT-NeoX) | as emitted, in parallel | LayerNorm | `hook_resid_mid`, `ln2.hook_normalized` |

A gated MLP multiplies two hidden vectors, and `mlp.hook_post` means their
product. Published names do not resolve to it yet; that is why `mlp.hook_post`
exists only for GPT-2, Pythia, and Nemotron-H. But composed models and every other
family except Muse Glimmer emit the product in their dense MLPs, as
`Layer::decoder(L).mlp_neurons()`; attach to that point directly, as below. Expert
layers have `expert_neurons()` instead. `ln2.hook_normalized` of a LayerNorm depends on
whether TransformerLens folded the learned weights, which few files say. Muse
Glimmer's own points `decoder.layers.L.post_attention_norm` and
`decoder.layers.L.post_feedforward_norm` hold what the residual stream
receives; attach to them directly.

To attach to an activation of your choice, skip the names:

<!-- doctest attached -->
```rust
use transformers::{dictionary::{FeatureActivation, SparseAutoencoderConfig}, intervention::Layer};

let config = SparseAutoencoderConfig::new(768, 16_384, FeatureActivation::Relu);
let dictionary = config.init::<B>(&Default::default())?;
let attached = AttachedDictionary::new(&dictionary, Layer::decoder(8).residual_post());
```

For a model composed from a `DecoderSpec`, pass the specification to `attach`.
For a model of your own, implement `BlockLayouts`, or pass one `BlockLayout` if
all blocks are alike. T5 and other encoder-decoder models do not state their
structure; select their activations as above, for example
`Layer::encoder(8).residual_post()`.

## Formats

`load::dictionary` recognizes the files of a single dictionary; each format
also has a function of its own.

| function in `dictionary::load` | files | reference code |
| --- | --- | --- |
| `saelens` | `cfg.json`, `sae_weights.safetensors` | [SAELens](https://github.com/decoderesearch/SAELens) `a8a5e609` (6.59.1), and the layouts before version 6 |
| `gemma_scope` | `params.npz` | the same |
| `gemma_scope_2` | `config.json`, `params.safetensors` | the same |
| `gemma_scope_2_cross_layer` | `config.json`, `params_layer_L.safetensors` | [circuit-tracer](https://github.com/safety-research/circuit-tracer) `61bb62fe` |
| `sparsify` | `cfg.json`, `sae.safetensors` | [sparsify](https://github.com/EleutherAI/sparsify) `05050374` (1.3.5) |
| `llama_scope` | `hyperparams.json`, `checkpoints/final.safetensors` | [Language-Model-SAEs](https://github.com/OpenMOSS/Language-Model-SAEs) `4ec6f0aa` |
| `circuit_tracer` | `config.yaml`, `layer_L.safetensors` | [circuit-tracer](https://github.com/safety-research/circuit-tracer) `61bb62fe` |
| `circuit_tracer_cross_layer` | `config.yaml`, `W_enc_L.safetensors`, `W_dec_L.safetensors` | the same |

The loaders check every setting, name, shape, and dtype before they read a
tensor, and refuse what they do not know. SAELens itself ignores unknown
settings and replaces activation functions it has dropped by ReLU, so a file
that loads there can be refused here. The settings are returned in
`published.settings`. Look there too for the notes that publishers of SAELens
files may add under `metadata`: the loader does not check them.

Files are not trusted. Nothing in them is executed, and sizes are checked
before memory is allocated. A compressed `.npz` file whose arrays take more
than 64 MiB and more than 16 times its size is refused, because a megabyte of
zeros can expand to a gigabyte.

What has been checked:

- For each format, small random dictionaries agree with an independent PyTorch
  implementation of the reference equations
  ([generator](scripts/generate_dictionary_goldens.py),
  [test](tests/sparse_dictionary_goldens.rs)).
- 49 configuration files of published dictionaries are read, or refused, as
  intended ([list](tests/fixtures/published_dictionary_configs.json)).
- The names, shapes, and dtypes in 148 published weight files pass the
  loaders' checks, except for one file that is refused as intended
  ([list](tests/fixtures/published_dictionary_weights.json)). Only their
  headers were read.
- In a small GPT-NeoX model, processing the weights as TransformerLens does
  changes the activations as described below, and an adapted dictionary has the
  same effect in the unprocessed model
  ([test](tests/sparse_dictionary_models.rs)).
- On a CUDA GPU (RTX 3090) and on Metal (Apple M3 Max) all formats, operations,
  and gradients, and dictionaries inside a small model, agree with the CPU
  within the precision of their matrix products
  ([record](RELEASE_GATES.md#checks-added-since-v01)).
- One published dictionary has been run with its weights, in F32 on the CPU:
  `blocks.8.hook_resid_pre` of
  [jbloom/GPT2-Small-SAEs-Reformatted](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted),
  with GPT-2. On short texts, its features, explained variance, and losses agree
  with an independent PyTorch calculation to within one unit of the last printed
  digit. In the five excerpts on
  [Neuronpedia](https://www.neuronpedia.org/gpt2-small/8-res-jb) that we could
  compare from their first token on, the feature values agree to two decimals.
  The [book](book/src/sparse-dictionaries.md#use-a-published-one) shows the
  commands, the output, and the comparison.

No other published weights have been run. That includes all files of Gemma
Scope, `sparsify`, Llama Scope, and circuit-tracer. Before you rely on a
dictionary, compare a few feature values or its explained variance with the
publisher's. `ReconstructionStatistics` computes the explained variance as
`1 − Σ‖x − x̂‖² / Σ‖x − mean(x)‖²` over all tokens in scope. Early SAELens
statistics use another measure: the training code of
[January 2024](https://github.com/decoderesearch/SAELens/blob/98e4f1bb416b33d49bef1acc676cc3b1e9ed6441/sae_training/train_sae_on_language_model.py#L170-L172)
divides each token's error by `‖x‖²` and then averages over tokens, which
usually gives a higher value. For the dictionary above, 127 tokens of English
text give 81.4 % by the first measure and 91.1 % by the second. Its publisher
reports 92.57 %, probably by the second.

Refused with an explanation: crosscoders, SAELens' `abstopk`, `temporal`,
`befond`, and `matching_pursuit` architectures, its `covariance_whitening` and
`tanh-relu`, circuit-tracer sets with a TopK rule (its variant keeps negative
values), and folders that only link to other repositories.

### What a file may not say

`DictionaryLoadOptions` has a field for each fact that a loader cannot know:

- **`dtype`**. By default parameters have the dtype in which the publisher's
  code computes, or else the stored one. circuit-tracer and Llama Scope files
  are BF16; request `DTypePolicy::Cast(TensorDType::F32)` for accuracy or for
  a backend without BF16.
- **`input_scale`**. SAELens dictionaries with `normalize_activations:
  expected_average_only_in` were trained on `s · x` with one constant
  `s = √d / mean(‖x‖₂)`. The files do not contain it. SAELens' registry
  ([pretrained_saes.yaml](https://github.com/decoderesearch/SAELens/blob/a8a5e60999d8bb702c5d4b6aa4c32ae12330b356/sae_lens/pretrained_saes.yaml))
  lists it as `norm_scaling_factor` for some of them. For the others compute
  it from a few thousand tokens of similar text, as below.
- **`center_channels`**. TransformerLens can subtract the channel mean from
  everything a LayerNorm model writes to its residual stream
  (`center_writing_weights`). That does not change the model's output, but the
  activations, and a dictionary trained on them needs
  `center_channels: Some(true)`. SAELens did so by default before version
  3.19.2 (September 2024). The loader therefore asks about every file that
  requests it, and about files of unknown or older versions that do not
  mention it. Answer `true` if SAELens trained the dictionary on a model with
  LayerNorm, such as GPT-2 or Pythia. Its registry lists `gpt2-small-res-jb`,
  the feature-splitting variants, and `gpt2-small-mlp-tm` as centered. Answer
  `false` for a model with RMS normalization, such as Gemma, Llama, or
  Mistral, and if other software trained the dictionary. There is no question
  where it makes no difference: at head outputs, at activations inside the
  MLP, and with `normalize_activations: layer_norm`. Skip transcoders cannot
  be loaded with `true`, because their skip connection would need the centered
  activation too.
- **`kind`**. Only for `sparsify` files older than February 2025 without the
  configuration of their training run.

<!-- doctest-context mean-norm
use burn::tensor::backend::Backend;
use transformers::{
    CausalLmInput, CausalLmOutput, ForwardOptions, HookedModel, Result,
};

fn fragment<B: Backend, M>(model: &M, input: CausalLmInput<B>) -> Result<()>
where
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>>,
{
    __FRAGMENT__
    Ok(())
}
-->
<!-- doctest mean-norm -->
```rust
use transformers::intervention::{Hooks, Layer};

let mut hooks = Hooks::new();
let captured = hooks.capture(Layer::decoder(8).residual_post());
model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;
let activation = hooks.get(&captured)?; // [batch, token, channel]
let width = activation.dims()[2] as f64;
let norms = activation.square().sum_dim(2).sqrt();
let input_scale = width.sqrt() / f64::from(norms.mean().into_data().iter::<f32>().next().unwrap());
```

SAELens before version 3.19.2 also moved the value biases out of the head
outputs (`fold_value_biases`), so `attach` refuses its `attn.hook_z`
dictionaries. You can attach them yourself. If the model has value biases, as
GPT-2 and Pythia do, first add them, all heads side by side, to the
dictionary's `decoder.bias`. This is exact for dictionaries that subtract
`b_dec` from their input, as those of SAELens do by default.

<!-- doctest-context heads
use burn::tensor::backend::Backend;
use transformers::{
    Result,
    dictionary::{AttachedDictionary, BlockLayouts, load::PublishedDictionary},
};

fn fragment<B: Backend>(model: &impl BlockLayouts, published: PublishedDictionary<B>) -> Result<()> {
    __FRAGMENT__
    Ok(())
}
-->
<!-- doctest heads -->
```rust
use transformers::dictionary::PublishedSite;

let heads = model.published_site(PublishedSite::AttentionHeads { layer: 8, head: None })?;
let attached = AttachedDictionary::new(&published.dictionary, heads);
```

Some files are wrong, and SAELens corrects them only in its registry, under
`config_overrides`. The one that matters here is `mistral-7b-res-wg`: write
`"normalize_activations": "constant_norm_rescale"` into its `cfg.json`.

### Python pickles and other names

`.pt`, `.pth`, and `.bin` files can run code when they are opened, so they are
refused. This concerns dictionaries from Goodfire, Qwen Scope, and
`dictionary_learning`. Convert them once, with a PyTorch that loads weights
only:

```python
import torch
from safetensors.torch import save_file

tensors = torch.load("sae.pt", map_location="cpu", weights_only=True)
tensors = tensors.get("state_dict", tensors)
save_file({name: tensor.contiguous() for name, tensor in tensors.items()}, "my-dictionary/model.safetensors")
```

Then state the equation as a configuration, and the stored names as a mapping.
For `f = max(x W + b, 0)` and `x̂ = f D + b'` stored as two PyTorch linear
layers:

```rust,no_run
use burn::backend::Flex;
use transformers::{
    checkpoint::{CheckpointManifest, LoadOptions, MappingPlan, build_load_plan, execute_local_load_plan},
    dictionary::{FeatureActivation, InputPolicy, SparseAutoencoderConfig},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = SparseAutoencoderConfig::new(4_096, 65_536, FeatureActivation::Relu)
        .with_input(InputPolicy::default()); // the decoder bias is not subtracted from x
    let mut dictionary = config.init::<Flex>(&Default::default())?;

    let options = LoadOptions::default();
    let manifest = CheckpointManifest::discover("my-dictionary", &options)?;
    let mut names = MappingPlan::new();
    names
        .transpose_2d("encoder_linear.weight", "encoder.weight")
        .map("encoder_linear.bias", "encoder.bias")
        .transpose_2d("decoder_linear.weight", "decoder.weight")
        .map("decoder_linear.bias", "decoder.bias");
    let plan = build_load_plan(&manifest, &config.expected_tensors(), &names, &options)?;
    execute_local_load_plan(&manifest, &plan, &mut dictionary)?;
    Ok(())
}
```

## Train a dictionary

A dictionary is trained on captured activations. `loss` returns the objective
of its activation rule, for any Burn optimizer:

<!-- doctest-context train
use burn::tensor::{Tensor, backend::AutodiffBackend};
use transformers::{Result, TokenMask};

fn fragment<B: AutodiffBackend>(activation: Tensor<B, 3>, mask: TokenMask<B>, device: &B::Device) -> Result<()> {
    __FRAGMENT__
    Ok(())
}
-->
<!-- doctest train -->
```rust
use burn::optim::{AdamConfig, GradientsParams, Optimizer};
use transformers::dictionary::{FeatureActivation, SparseAutoencoderConfig};

let config = SparseAutoencoderConfig::new(768, 16_384, FeatureActivation::TopK { k: 32 });
let mut dictionary = config.init::<B>(device)?;
let mut adam = AdamConfig::new().init();

// For every batch of activations, [batch, token, channel]:
let loss = dictionary.loss(activation, Some(&mask), 0.0)?;
let gradients = GradientsParams::from_grads(loss.total.backward(), &dictionary);
dictionary = adam.step(1e-3, dictionary, gradients);
```

| rule | what makes the features sparse |
| --- | --- |
| `Relu`, `Gated` | the third argument of `loss`: the weight of the activations' sum, each scaled by its decoder norm |
| `JumpRelu { bandwidth }` | the same argument: the weight of the number of active features |
| `TopK { k }`, `GroupMax { groups }` | the rule itself; the weight must be zero |
| `BatchTopK { k }` | the rule itself, with `k` features per token on average |

A BatchTopK dictionary decides by a fixed threshold after training. Update it
after every step with
`dictionary.update_batch_threshold(loss.smallest_kept, 0.01)?`.

`loss` does not revive dead features and does not change its weights over
time. Do that in your training loop; `firing_counts` of the sparse features
shows which ones are dead. A Burn record holds only the parameters. Store
`dictionary.config()`, which can be serialized, beside it.

For another activation rule or architecture, write your own module and
implement `ActivationDictionary` for it; the trait's documentation has an
example. It is then captured, replaced, and edited like the built-in ones.

## Cost

In F32, 16,384 features for 2,304 channels (Gemma 2 2B) take 302 MB, and 2^20
features for 3,584 channels (Gemma 2 9B) take 30 GB. The dense features of one
token take 64 KiB and 4 MiB. Only `encode`, `forward`, and `loss` create them
for the whole batch. Everything that an attached dictionary does splits the
batch into pieces of at most 2^26 dense values, or one token, and keeps the
active features.

`edit`, `steer`, `ablate`, and `read_features` evaluate only the features that
you name, whatever the size of the dictionary, unless the rule has to compare
all of them (`TopK`, `GroupMax`).

The table shows the peak memory of a process that loads a dictionary of the
first size (JumpReLU, random weights) and then does one thing with 8,192
tokens, measured in F32 with Flex on Linux (x86-64):

| what the process does after loading | peak memory |
| --- | --- |
| nothing | 459 MB |
| ablate one feature | 459 MB |
| list the active features (`encode_sparse`) | 1,015 MB |
| reconstruct the activation | 1,034 MB |
| keep all dense features (`encode`) | 1,467 MB |

Parameters are never copied after loading, which itself needs a second copy of
one matrix at a time. The third and the fourth row hold one piece of 268 MB
about 2¼ times: before the activation rule, after it, and as a mask.
`tests/sparse_dictionary_memory.rs` repeats the measurement.
