# Building blocks

Each page here covers one part of the library and can be read on its own.

| To do this | Read |
| --- | --- |
| Pick a CPU or GPU, and the Cargo features you need | [Backends and features](./backends.md) |
| Pad a batch, choose which logits come back | [Inputs, masks, and outputs](./inputs.md) |
| Find the address of an activation | [Activation points](./points.md) |
| Read or change activations during a run | [Hooks](./hooks.md) |
| Stop between blocks, change the state, and continue | [Staged execution](./stages.md) |
| Read patterns, or change who may attend to whom | [Attention](./attention.md) |
| Describe a new architecture | [Specifications](./specs.md) |
| Write your own mixer or feed-forward layer | [Custom modules](./custom-modules.md) |
| Start from sensible random weights | [Initialization](./initialization.md) |
| Copy weights between different models | [Weight transfer](./transfer.md) |
| Generate text, or control the cache yourself | [Generation and caches](./generation.md) |

## Two traits hold it together

| Trait | What it gives you | Good for |
| --- | --- | --- |
| `HookedModel` | A list of activation points, and a full forward pass with hooks attached | Reading and changing activations |
| `StagedModel` | The same pass cut into `embed`, `run_layers`, and `normalize` | Moving states between runs, custom heads |

Every causal model that you load or build from a spec implements both, so an
experiment written against the traits compiles for all of them. Whether it runs
depends on the model. [Ask it](./points.md#asking-the-model) which activation points
it has. Some models also limit [staged runs](./stages.md) and
[who may attend](./attention.md#changing-who-may-attend). For a model that you write
yourself, [implement the traits](./custom-modules.md#a-complete-model).

A third trait, `HookedCausalLanguageModel`, runs the same hooks
[while text is generated](./generation.md#generate-with-hooks). So far, only checkpoints
of the Llama family and Gemma support it.
