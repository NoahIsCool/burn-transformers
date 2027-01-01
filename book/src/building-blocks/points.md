# Activation points

A *point* is the address of an intermediate tensor. Points have stable names and carry
their number of axes in their type. A point that several model families have is called the
same in all of them.

![One block with its activation points: the residual stream on the left, attention and feed-forward branches to the right.](../images/block.svg)

## Writing an address

Start from a layer or a stack, then name the tensor:

```rust
use transformers::intervention::{Axis, Layer, Stack};

let block = Layer::decoder(3);

let residual = block.residual_post();                // [batch, token, channel]
let pattern = block.self_attention().pattern();      // [batch, head, query, key]
let activation = block.mlp_activation();             // [batch, token, neuron] (gated MLP: the gate)
let embedding = Stack::Decoder.embedding();          // [batch, token, channel]
let final_state = Stack::Decoder.final_norm();       // [batch, token, channel]

// Narrow any of them to the part you need.
let one_vector = residual.token(4);                  // [batch, 1, channel]
let one_head = pattern.head(2);                      // [batch, 1, query, key]
let one_row = block.self_attention().pattern().query_token(9);
let ten_of_them = activation.token(4).channels(10..20);
let from_the_third = embedding.tokens(2..);          // open ranges work everywhere
let to_the_start = pattern.keys(..1);                // what every query reads from token 0
let any_axis = residual.slice(Axis::Channel, 0..8);
```

Indices start at zero. Encoder blocks use `Layer::encoder(i)`, and decoder blocks
of an encoder-decoder also have `.cross_attention()`.

These points exist in every model family, with the exceptions named below the table. A block
shows those of the parts it has:

| Point | What it holds |
| --- | --- |
| `residual_pre()`, `residual_post()` | The residual stream before and after the whole block |
| `attention_input()`, `attention_output()` | What attention receives, and what it returns |
| `mixer_input()`, `mixer_output()` | The same two points, named for blocks without attention |
| `.query()`, `.key()`, `.value()` | Per-head projections, after rotary positions and Q/K norms |
| `.scores()`, `.pattern()` | Scores before masking and the softmax, and the probabilities after both |
| `.head_context()` | Each head's result, before the heads are mixed |
| `mlp_input()`, `mlp_output()` | What the feed-forward layer receives, and what it returns |
| `mlp_pre_activation()`, `mlp_activation()` | Neurons before and after the nonlinearity. In a gated feed-forward layer, such as SwiGLU, only the gate |

Muse Glimmer has no `.scores()` or `.pattern()`, and some checkpoints list these two only
after [a setting](./attention.md#reading-scores-and-patterns). Differential attention has none
of the points per head. [Recurrent layers](#inside-recurrent-layers) have others instead, and
[expert layers](#inside-expert-layers) have others than the two for neurons.

With grouped-query attention, `.key()` and `.value()` have fewer heads than `.query()`,
and each of them serves several query heads. `.value().head(2)` is then not the value of
attention head 2. To change one attention head, use `.head_context()` or `.pattern()`.

The block adds both outputs to the residual stream. A decoder block of an
encoder-decoder also adds `cross_attention_output()`. Some models normalize an output
first. In Gemma and OLMo 2 checkpoints and with `NormPlacement::Sandwich` you capture it
after that step, so it is exactly the amount added. In Muse Glimmer you capture it before.
What that model adds is in two points of its own, which its catalog lists as
`post_attention_norm` and `post_feedforward_norm`. With `NormPlacement::Post` the block
normalizes the whole sum instead.

Latent attention adds `kv_latent()`, and also `query_latent()` if it compresses the
queries.

## Finer points

**Checkpoints of the Llama family and Gemma, and models built from a spec,** show more of a
block. No other family has these points so far:

| Point | What it holds |
| --- | --- |
| `residual_mid()` | The residual stream after attention, before the next part of the block |
| `.query_input()`, `.key_input()`, `.value_input()` | The state that each head reads, `[batch, head, token, channel]`. An edit changes what one head reads and leaves the others alone |
| `.head_output()` | What each head adds to the attention's output, `[batch, head, token, channel]`, as wide as the residual stream |
| `mlp_neurons()` | The value of every neuron, which the output matrix reads |
| `mlp_content()` | In a gated layer, what the gate multiplies: `mlp_activation()` times `mlp_content()` is `mlp_neurons()` |
| `attention_norm_scale()`, `mlp_norm_scale()` | The number by which the normalization before attention, or before the feed-forward layer, divides each token, `[batch, token, 1]` |
| `Stack::Decoder.final_norm_scale()` | The same number for the last normalization |

A block has only those that fit its parts. Latent attention, differential attention, and
recurrent layers have none of the four points per head. A block with nothing after its
attention has no `residual_mid()`. Attention with a gate on its output adds `.output_gate()`.
A decoder block with cross-attention adds `residual_mid_cross()`, the residual stream after
the cross-attention, and `cross_attention_norm_scale()`, the divisor of the normalization
before it.

Some blocks normalize what attention or the feed-forward layer returns. The divisor of that
step is `attention_post_norm_scale()` or `mlp_post_norm_scale()`. Gemma and blocks with
`NormPlacement::Sandwich` have these in addition to the two in the table. OLMo 2 has only
these, because it has no normalization before either part. With `NormPlacement::Post`, the two
divisors in the table belong to the normalized sums.

The heads' outputs add up to what attention computes, except for the bias of the output
matrix, if it has one. In Gemma, OLMo 2, and with `NormPlacement::Sandwich`, the block
normalizes that sum before it becomes `attention_output()`. `.key_input()` and
`.value_input()` have as many heads as `.key()`, so an edit there reaches every query head
that shares the key head.

These points answer questions that whole layers cannot:

- **Which neuron?** In a gated layer, `mlp_activation()` is only one of two factors. Read and
  clamp neurons at `mlp_neurons()`.
- **Which head reads what?** [Change what one head reads](./hooks.md#change-one-path-at-a-time).
- **Which part wrote the answer?** With `.head_output()` and the last divisor, you can split a
  prediction into what each head added to it directly: [Direct logit attribution](../checkpoints/logit-attribution.md).

## Inside expert layers

A mixture-of-experts layer has many small feed-forward layers, the *experts*, and a *router*
that picks a few of them for each token. If it picks two, every token has two *slots*, in the
order in which the router ranks the experts. That is the best score first, except in DeepSeek-V3,
Nemotron-H, and blocks of a spec whose `RoutingPolicy` sets `correction_bias`. These add a fixed
bias for each expert before they rank. Qwen3-MoE, gpt-oss, DeepSeek-V2 and V3, Nemotron-H, and
models built from a spec name the points alike:

| Point | Axes | What it holds |
| --- | --- | --- |
| `router_logits()` | `[batch, token, expert]` | The score of every expert. An edit changes which experts run |
| `expert_ids()` | `[batch, token, slot]` | Which expert runs in each slot, as a floating-point number (`.int()` makes it an index). Read-only |
| `router_weights()` | `[batch, token, slot]` | How much the expert in each slot counts |
| `expert_neurons()` | `[batch, token, slot, neuron]` | The neurons of that expert |
| `expert_outputs()` | `[batch, token, slot, channel]` | What that expert adds: its weight times its output |
| `routed_output()`, `shared_output()` | `[batch, token, channel]` | The sum over the slots, and what the *shared* experts add, which run for every token. Only in layers that have shared experts |

Which experts ran, and how much did each of them add?

```rust
# use burn::tensor::backend::Backend;
# use transformers::{
#     CausalLmInput, CausalLmOutput, ForwardOptions, Result, architecture::HookedModel,
#     intervention::{Hooks, Layer},
# };
/// Prints the experts of one layer and the length of what each of them added.
fn experts<B: Backend, M>(model: &M, input: CausalLmInput<B>, layer: Layer) -> Result<()>
where
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>>,
{
    let mut hooks = Hooks::new();
    let ids = hooks.capture(layer.expert_ids());
    let outputs = hooks.capture(layer.expert_outputs());
    model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;
    let lengths = hooks.get(&outputs)?.powi_scalar(2).sum_dim(3).sqrt();
    println!("experts: {}\nlengths: {lengths}", hooks.get(&ids)?);
    Ok(())
}
```

Select a slot with `.slice(Axis::EXPERT_SLOT, 1..2)`, and an expert among the scores with
`.slice(Axis::EXPERT, 5..6)`. To remove one expert wherever it runs, look for it in
`expert_ids()` first, because it may sit in another slot at the next token. The
[activation guide](https://github.com/NoahIsCool/burn-transformers/blob/main/EXPERIMENTS.md#read-and-change-experts)
has the code.

Know these limits:

- **Complete passes only.** Hooks see the experts of a checkpoint when the model reads a whole
  text, not while it [generates with a cache](./generation.md#generate-with-hooks).
- **`expert_ids()` takes no edit**, because the scores decide. Edit `router_logits()` instead.
- **A very low score does not always keep an expert out.** With the fixed bias of DeepSeek-V3
  and Nemotron-H, such an expert may still fill a slot, but then with a weight of practically
  zero.
- **Padding reads zero** in the IDs, the neurons, and the outputs. Zero is also the ID of an
  expert, so tell padding by your mask.
- **Some Nemotron-H models run their experts in a narrower space.** `expert_outputs()` are
  then narrower than the residual stream, and a matrix that all experts share widens their sum.

## Inside recurrent layers

Gated DeltaNet (in Qwen3.5) and Mamba-2 (in Nemotron-H) do not look back at earlier tokens.
Each head keeps one matrix, the *state*. Every token lets the state fade, writes into it, and
reads from it. `Layer::decoder(i).recurrence()` has a point for each step, in these two
families and in models built from a spec:

| Point | Axes | What it holds |
| --- | --- | --- |
| `.decay()` | `[batch, head, token]` | The share of the state that is kept at a token |
| `.value()` | `[batch, head, token, channel]` | What the token has to store |
| `.head_output()` | `[batch, head, token, channel]` | What the head reads from the state. In Mamba-2 it also contains a share of the token's own value |
| `.output_gate()` | `[batch, head, token, channel]` | The factor that gates the head's output |
| `.query()`, `.key()` | `[batch, head, token, channel]` | Gated DeltaNet only: where the token reads, and where it writes |
| `.write_strength()` | `[batch, head, token]` | Gated DeltaNet only: how strongly it writes |
| `.read()`, `.write()` | `[batch, group, token, state]` | Mamba-2 only: the same two addresses, each shared by a group of heads |
| `.time_step()` | `[batch, head, token]` | Mamba-2 only: sets both how much fades and how strongly the token writes |

An edit of what a token writes, or of how much fades, acts on all later tokens, because they
read the same state:

```rust
# use burn::tensor::backend::Backend;
# use transformers::intervention::{Hooks, Layer};
# fn forget<B: Backend>(hooks: &mut Hooks<'_, B>) {
let state = Layer::decoder(0).recurrence();

// At token 7, the state loses everything that earlier tokens wrote.
hooks.edit(state.decay().token(7), |x| x.zeros_like());

// Gated DeltaNet: the state passes token 3 as if it was not there.
hooks.edit(state.write_strength().token(3), |x| x.zeros_like());
hooks.edit(state.decay().token(3), |x| x.ones_like());

// Mamba-2, here in another block: the same with one edit.
let mamba = Layer::decoder(1).recurrence();
hooks.edit(mamba.time_step().token(3), |x| x.zeros_like());
# }
```

Know these limits:

- **Complete passes only**, as for experts.
- **The state is not the only way from token to token.** A short convolution in front of it
  mixes each token with the last few. A token that you keep out of the state still reaches the
  next few tokens that way.
- **Not on the CubeCL CPU backend** (the `cpu` feature) in Burn 0.21: hooks at `.decay()`,
  `.write_strength()`, and `.time_step()` can return wrong values there, or crash the program
  on x86-64. Flex, the default CPU backend, does not have this defect.

<details>
<summary>Coming from TransformerLens?</summary>

| TransformerLens | Here |
| --- | --- |
| `hook_resid_pre`, `hook_resid_post` | `residual_pre()`, `residual_post()` |
| `hook_attn_out`, `hook_mlp_out` | `attention_output()`, `mlp_output()` |
| `hook_rot_q`, `hook_rot_k` (GPT-2: `hook_q`, `hook_k`), `hook_v` | `.query()`, `.key()`, `.value()` |
| `hook_attn_scores`, `hook_pattern` | `.scores()`, `.pattern()` |
| `hook_z` | `.head_context()` |
| `hook_result` | `.head_output()` |
| `hook_resid_mid` | `residual_mid()` |
| `mlp.hook_pre`, `mlp.hook_post` | `mlp_pre_activation()`, `mlp_neurons()` |
| `ln1.hook_scale`, `ln2.hook_scale`, `ln_final.hook_scale` | `attention_norm_scale()`, `mlp_norm_scale()`, `Stack::Decoder.final_norm_scale()` |
| `ln1_post.hook_scale`, `ln2_post.hook_scale` (OLMo 2: `ln1.hook_scale`, `ln2.hook_scale`) | `attention_post_norm_scale()`, `mlp_post_norm_scale()` |
| `run_with_cache` | [Cache everything](./hooks.md#cache-everything) |
| `run_with_hooks` | `forward_with_hooks` |
| `stop_at_layer` | `run_layers(state, 0..k)` in a [staged run](./stages.md) |

These differences matter when you compare numbers:

- Tensors split by head have the axes `[batch, head, token, channel]`, with the head
  before the token.
- `.scores()` come before the mask. TransformerLens applies it before
  `hook_attn_scores`.
- `.head_output()`, `residual_mid()`, `mlp_neurons()`, and the divisors are
  [finer points](#finer-points), which not every family has. Elsewhere:
  - In a feed-forward layer without a gate, as in GPT-2 and GPT-NeoX, `hook_post` is
    `mlp_activation()`. In a gated layer, `mlp_activation()` is the gate alone.
  - In a pre-norm block that runs attention first, `hook_resid_mid` is `residual_pre()` plus
    `attention_output()`. A [sparse dictionary](../sparse-dictionaries.md) can still be attached
    there, by the TransformerLens name.
- `.query_input()`, `.key_input()`, and `.value_input()` come after the normalization.
  `hook_q_input`, `hook_k_input`, and `hook_v_input` come before it.
- This library keeps the checkpoint's weights. So does TransformerLens 4, until you
  call `enable_compatibility_mode()`. That call changes the weights, as
  `HookedTransformer.from_pretrained` did in version 3 and older. It moves the residual
  stream of GPT-2 and Pythia and the logits of most models. In an older version,
  compare with `from_pretrained_no_processing`.
- TransformerLens puts a start token before the text for most models. Compare the
  token IDs first.

</details>

## Asking the model

Not every model has every point. A block without a feed-forward layer has no
neurons, and some checkpoints offer attention patterns only after you change a setting.
Ask for the catalog instead of guessing:

```rust
# use burn::tensor::backend::Backend;
use transformers::{Result, architecture::HookedModel};

fn list_points<B: Backend, M: HookedModel<B>>(model: &M) -> Result<()> {
    for point in model.activation_points()? {
        println!("{} {:?}", point.name, point.axes);
    }
    Ok(())
}
```

A hook on a point that is not in the catalog fails before the model runs. You
never get an empty result by mistake.

Two methods tell more about an entry:

- **`point.size(Axis::Head)`** is the number of heads, before any run. `Axis::Channel` gives the
  number of neurons or channels in the same way. The Llama family, Gemma, and models built from a
  spec state these sizes for the residual stream, for attention other than latent attention, and
  for feed-forward layers without experts. Otherwise the result is `None`.
- **`point.is_read_only()`** is true for `expert_ids()` and for the
  [sink probability](./attention.md#patterns-of-a-loaded-checkpoint), which you can capture but
  not edit. Leave such points out when you edit every point of a catalog.

> **`.pattern()` missing?** gpt-oss, Qwen3.5, Qwen3-MoE, Nemotron-H, and T5 need the setting
> described under [Attention](./attention.md#patterns-of-a-loaded-checkpoint). GPT-2 and
> GPT-NeoX start with it and lose the pattern if you switch them to `BackendDefault`. Muse
> Glimmer, differential attention, DeltaNet, and Mamba-2 never offer a pattern.

The [activation guide](https://github.com/NoahIsCool/burn-transformers/blob/main/EXPERIMENTS.md#find-the-right-point)
lists the differences between model families.
