# Examples

All examples live in
[`examples/`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/README.md)
and run from a clone of the repository. Put `cargo run --release --locked` in
front of each command.

## Learn the library

These need no download and run on a CPU in seconds to a few minutes.

| Example | What it shows | Arguments |
| --- | --- | --- |
| [guide](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/guide/main.rs) | The project behind the [Basic workflow](./basic-workflow/README.md): train, inspect, ablate, patch, probe, generate | `--features autodiff --example guide` |
| [compare_mixers](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/compare_mixers.rs) | [The same task with five kinds of attention](./comparing-architectures.md) | `--features autodiff --example compare_mixers` |
| [activation_workbench](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/activation_workbench.rs) | Every kind of capture and edit, and one experiment on three model families | `--example activation_workbench` |
| [custom_composition](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/custom_composition.rs) | [Your own sequence mixer](./building-blocks/custom-modules.md) and blocks of different widths | `--features autodiff --example custom_composition -- --train` |
| [t5_classifier](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/t5_classifier.rs) | An edited T5 encoder with an adapter and a classification head | `--features autodiff --example t5_classifier -- --train` |
| [mla_encoder_decoder](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/mla_encoder_decoder.rs) | Latent attention in an encoder-decoder, with edits to the compressed states | `--features autodiff --example mla_encoder_decoder -- --train` |
| [burn_training](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/burn_training.rs) | Burn's own `Learner`, with metrics and checkpoints | `--features train --example burn_training` |

## Use a checkpoint

These take a local model directory ([Working with checkpoints](./checkpoints/README.md)).

| Example | What it shows | Arguments |
| --- | --- | --- |
| [llama_generate](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/llama_generate.rs) | Load, tokenize, and generate | `--features tokenizers --example llama_generate -- MODEL_DIR` |
| [logit_lens](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/logit_lens.rs) | [Watch a prediction form](./checkpoints/logit-lens.md) | `--features tokenizers --example logit_lens -- MODEL_DIR` |
| [steering](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/steering.rs) | [Push generated text in a direction](./checkpoints/steering.md) | `--features tokenizers --example steering -- MODEL_DIR` |
| [flan_t5_small](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/flan_t5_small.rs) | Translation with beam search | see the file |
| [qwen35_chat](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/qwen35_chat.rs) | A streaming chat reply on Metal | see the file |
| [train_qwen_adapter](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/train_qwen_adapter.rs) | [Train an adapter inside a frozen model](./fine-tuning.md) | `--features autodiff --example train_qwen_adapter` |

## Reproduce a paper

Longer studies with recorded protocols and results. Each guide says what was
reproduced and what was not.

| Study | Paper |
| --- | --- |
| [Grokking modular addition](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/mechanistic/grokking_training/README.md) | [Nanda et al., 2023](https://arxiv.org/abs/2301.05217) |
| [The Clock and the Pizza](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/mechanistic/clock_and_pizza_training/README.md) | [Zhong et al., 2023](https://arxiv.org/abs/2306.17844) |
| [Tuned Lens](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/mechanistic/tuned_lens_training/README.md) | [Belrose et al., 2023](https://arxiv.org/abs/2303.08112) |
| [Greater-Than in GPT-2](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/mechanistic/greater_than_training/README.md) | [Hanna et al., 2023](https://arxiv.org/abs/2305.00586) |
