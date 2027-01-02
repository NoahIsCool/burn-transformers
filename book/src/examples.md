# Examples

All examples live in
[`examples/`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/README.md)
and run from a clone of the repository. Put `cargo run --release --locked` in
front of each command.

## Learn the library

These need no download and run on a CPU in seconds to a few minutes.

| Example | What it shows | Arguments |
| --- | --- | --- |
| [guide](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/guide/main.rs) | The project behind the [Basic workflow](./basic-workflow/index.md): train, inspect, ablate, patch, probe, generate | `--features autodiff --example guide` |
| [compare_mixers](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/compare_mixers.rs) | [The same task with five kinds of attention](./comparing-architectures.md) | `--features autodiff --example compare_mixers` |
| [activation_workbench](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/activation_workbench.rs) | Capture, ablate, and restore activations, insert an adapter, run one experiment on three model families, and steer a model while it generates | `--example activation_workbench` |
| [attention_head_attribution](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/attention_head_attribution.rs) | Split the logits of a one-layer model exactly into one share for the input and one for each head | `--example attention_head_attribution` |
| [custom_composition](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/custom_composition.rs) | [Your own sequence mixer](./building-blocks/custom-modules.md) and blocks of different widths | `--features autodiff --example custom_composition -- --train` |
| [added_layers](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/added_layers.rs) | [A layer of your own in a model](./building-blocks/added-layers.md): a transcoder learns an MLP, takes its place, and lets you change one feature while the model generates token IDs. The model has random weights | `--features autodiff --example added_layers` |
| [sparse_dictionary](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/sparse_dictionary.rs) | [Take an activation apart into features](./sparse-dictionaries.md), then remove one | `--features autodiff --example sparse_dictionary` |
| [t5_classifier](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/t5_classifier.rs) | An edited T5 encoder with an adapter and a classification head | `--features autodiff --example t5_classifier -- --train` |
| [mla_encoder_decoder](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/mla_encoder_decoder.rs) | Latent attention in an encoder-decoder, with edits to the compressed states | `--features autodiff --example mla_encoder_decoder -- --train` |
| [qwen_prefix](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/qwen_prefix.rs) | The first blocks of a Qwen3.5 model with a new head, on random weights. Use `MODEL_DIR 4` instead of `--random` to load four blocks of a Qwen3.5 checkpoint | `--example qwen_prefix -- --random` |
| [train_qwen_adapter](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/train_qwen_adapter.rs) | [Train an adapter of your own in a hook](./fine-tuning.md#one-owner-for-everything), inside a frozen model with random weights. Add `-- --model-dir MODEL_DIR` to use a Qwen3.5 checkpoint | `--features autodiff --example train_qwen_adapter` |
| [lora_train](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/lora_train.rs) | [Train a LoRA adapter](./fine-tuning.md#lora-adapters) in a frozen model. On random weights it only shows that training works. Add `-- MODEL_DIR ADAPTER_DIR` to teach a checkpoint one sentence and save the adapter; its blocks need `q_proj` and `v_proj`, as in the Llama family and Gemma | `--features autodiff,tokenizers --example lora_train` |
| [burn_training](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/burn_training.rs) | Burn's own `Learner`, with metrics and checkpoints | `--features train --example burn_training` |

## Use a checkpoint

Nothing is downloaded. `MODEL_DIR` stands for a checkpoint folder. `MODEL` can also be a GGUF
file, and in `llama_generate`, `gemma_generate`, and `continuous_batching` the name of a model
in the Hugging Face cache ([Working with checkpoints](./checkpoints/index.md)).

| Example | What it shows | Arguments |
| --- | --- | --- |
| [llama_generate](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/llama_generate.rs) | Load, tokenize, and generate | `--features tokenizers --example llama_generate -- MODEL` |
| [gemma_generate](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/gemma_generate.rs) | The same for Gemma 2 and 3, whose sliding-window blocks keep a smaller cache | `--features tokenizers --example gemma_generate -- MODEL` |
| [continuous_batching](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/continuous_batching.rs) | [Answer eight prompts at the same time](./serving.md), and compare tokens and time with one after the other | `--features tokenizers --example continuous_batching -- MODEL` |
| [logit_lens](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/logit_lens.rs) | [Watch a prediction form](./checkpoints/logit-lens.md) | `--features tokenizers --example logit_lens -- MODEL` |
| [logit_attribution](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/logit_attribution.rs) | [Which heads, MLPs, and neurons favor one answer](./checkpoints/logit-attribution.md), for the Llama family and Gemma only. Each answer must be a single token. Without arguments it runs on random weights | `--features tokenizers --example logit_attribution -- MODEL_DIR "When Mary and John went to the store, John gave a drink to" " Mary" " John"` |
| [activation_patching](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/activation_patching.rs) | [Find where a model keeps a fact](./checkpoints/patching.md) | `--features tokenizers --example activation_patching -- MODEL` |
| [steering](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/steering.rs) | [Push generated text in a direction](./checkpoints/steering.md), for every family that `AutoCausalLm` loads except Muse Glimmer | `--features tokenizers --example steering -- MODEL` |
| [lora](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/lora.rs) | [Use a LoRA adapter](./fine-tuning.md#lora-adapters) switched off, on, merged, and for one row of a batch. `ADAPTER_DIR` is a folder from PEFT, the Python library for adapters, or from `lora_train`. Not for GPT-2 and Pythia | `--features tokenizers --example lora -- MODEL ADAPTER_DIR` |
| [flan_t5_small](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/flan_t5_small.rs) | [Translate with beam search](./checkpoints/index.md#encoder-decoder-models) | `--features tokenizers --example flan_t5_small -- MODEL_DIR` |
| [qwen35_chat](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/qwen35_chat.rs) | A streaming chat reply from Qwen3.5 on an Apple GPU | `--no-default-features --features std,metal,chat-templates --example qwen35_chat -- MODEL_DIR` |
| [gguf_inspect](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/gguf_inspect.rs) | What a GGUF file holds and what the library would assume, without loading the weights | `--example gguf_inspect -- MODEL.gguf` |

## Reproduce a paper

Longer studies with recorded protocols and results. Each guide says what was
reproduced and what was not.

| Study | Paper |
| --- | --- |
| [Grokking modular addition](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/mechanistic/grokking_training/README.md), trained from scratch | [Nanda et al., 2023](https://arxiv.org/abs/2301.05217) |
| [Its Fourier circuit](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/mechanistic/grokking.md) in the authors' published model | the same |
| [The Clock and the Pizza](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/mechanistic/clock_and_pizza_training/README.md) | [Zhong et al., 2023](https://arxiv.org/abs/2306.17844) |
| [Tuned Lens](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/mechanistic/tuned_lens_training/README.md) | [Belrose et al., 2023](https://arxiv.org/abs/2303.08112) |
| [Greater-Than in GPT-2](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/mechanistic/greater_than/README.md) | [Hanna et al., 2023](https://arxiv.org/abs/2305.00586) |
