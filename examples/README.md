# Transformer experiments: train, inspect, and change

Start with a short Rust example, then change its architecture, activation
selection, or inserted module. Models and learned additions remain ordinary
Burn `Module` values. Read the [activation guide](../EXPERIMENTS.md) and
[training guide](../TRAINING.md) for the shared interface and training contracts.

## Follow the guide

[guide](guide/main.rs) is the project behind the book's
[Basic Workflow](../book/src/basic-workflow/index.md):
train a two-block transformer on repeated sequences, then find, test, and use the
induction heads it learned. It needs no download and takes under a minute.

```sh
cargo run --release --locked --features autodiff --example guide
```

| Example | What it shows | Run with |
| --- | --- | --- |
| [Guide](guide/main.rs) | Data, model, training loop, attention patterns, ablation, patching, probes, records, and generation. | `--features autodiff --example guide` |
| [Compare mixers](compare_mixers.rs) | Swap one `MixerSpec` and train each variant on the same task (two to three minutes). | `--features autodiff --example compare_mixers` |
| [Logit lens](logit_lens.rs) | Read a prediction after every block of any local checkpoint that `AutoCausalLm` loads (not GPT-2 or Pythia). | `--features tokenizers --example logit_lens -- MODEL` |
| [Activation patching](activation_patching.rs) | Find the block and token that decide an answer, on the same checkpoints. | `--features tokenizers --example activation_patching -- MODEL` |
| [Steering](steering.rs) | Build a contrastive steering vector and generate with it, on any checkpoint that `AutoCausalLm` loads except Muse Glimmer. | `--features tokenizers --example steering -- MODEL` |

In the last three rows, `MODEL` is a checkpoint folder or a `.gguf` file, not the name of a
cached model.

## Start small

These examples require no downloads and train on Flex CPU. The tasks are
synthetic integration checks, not pretrained-model quality benchmarks.

| Example | Change you can make | Run with |
| --- | --- | --- |
| [T5 classifier](t5_classifier.rs) | Per-layer heads/MLP widths, an inserted adapter, and a classification head. | `--features autodiff --example t5_classifier -- --train` |
| [Custom composition](custom_composition.rs) | Replace attention with a sequence mixer and connect different widths. | `--features autodiff --example custom_composition -- --train` |
| [MLA encoder-decoder](mla_encoder_decoder.rs) | Edit compressed cross-attention activations and use bidirectional inputs. | `--features autodiff --example mla_encoder_decoder -- --train` |
| [Frozen Qwen adapter](train_qwen_adapter.rs) | Train inserted processing through later frozen blocks; add an intermediate loss. | `--features autodiff --example train_qwen_adapter` |
| [Low-rank adapter](lora_train.rs) | Choose the modules and the rank of a LoRA adapter, train it in a frozen model, and save it for PEFT. | `--features autodiff,tokenizers --example lora_train` |
| [Sparse dictionary](sparse_dictionary.rs) | Train a sparse autoencoder on an activation and splice it in; or load a [published one](../DICTIONARIES.md) for a local model. | `--features autodiff --example sparse_dictionary` |
| [Native Burn Learner](burn_training.rs) | Use Burn's own training framework, dropout, metrics, and checkpointer. | `--features train --example burn_training` |

Prefix each row's arguments with `cargo run --release --locked`, for example:

```sh
cargo run --release --locked --features autodiff --example t5_classifier -- --train
```

The T5, composition, and MLA examples also retain their original untrained
forward demonstrations: omit `-- --train`. Their [training guide](training/README.md)
describes the held-out tasks, gradients, and reload controls. The
[Qwen guide](training/qwen_adapter.md) also covers loading a real local prefix;
its eight-example fixture measures training accuracy only.

For an introduction to tensor selection, intervention, and layers of your own:

```sh
cargo run --release --locked --example activation_workbench
cargo run --release --locked --features tokenizers --example logit_attribution
cargo run --release --locked --features autodiff --example added_layers
cargo run --release --locked --example qwen_prefix -- --random
```

[activation_workbench.rs](activation_workbench.rs) captures selected neurons,
ablates and restores them, inserts an adapter, and allows future tokens through
attention. It then runs one family-generic experiment, written once against
the `HookedModel` and `StagedModel` traits (an activation cache of every point,
a residual ablation, and staged clean-to-corrupted patching), on a modular
decoder, GPT-2, and a Llama-family model selected by `AutoCausalLm`. Last, it
steers the Llama-family model while that model generates text with its cache.
[logit_attribution.rs](logit_attribution.rs) splits the logits of two answers into
the parts of every head and MLP, checks that they add up to the model's own, and then
splits the strongest head by its source tokens and the strongest MLP into its neurons.
Give it a local checkpoint, a prompt, and two answers for a real case.
[added_layers.rs](added_layers.rs) trains a transcoder on an MLP's captured
inputs and outputs, puts it in the MLP's place, clamps one of its features while
the model generates text, and then runs both to measure the effect of one feature
on the unchanged model.
[qwen_prefix.rs](qwen_prefix.rs) demonstrates block selection and optional
local weight loading. Their random task outputs are not learned results.

## 1. Grokking: train, then find the circuit

**Paper:** Nanda et al., [Progress measures for grokking via mechanistic
interpretability](https://arxiv.org/abs/2301.05217).

[grokking_train.rs](grokking_train.rs) trains a one-block transformer from random
weights on modular addition. The full fixed protocol runs 40,000 AdamW updates,
records training and held-out curves, saves model/optimizer checkpoints, and
then preserves, removes, and restores the learned Fourier components through
public hooks. It needs no model or dataset download.

```sh
# Ten CPU updates check execution; they do not establish grokking.
cargo run --release --locked --features autodiff --example grokking_train -- --steps 10 --output target/mechanistic/grokking-smoke

# Full experiment on Apple Silicon; omit metal/backend for the slower CPU run.
cargo run --release --locked --features autodiff,metal --example grokking_train -- --backend metal --output target/mechanistic/grokking-training-metal-seed0
```

The measured full run took about 6.6 minutes after compilation. It showed a
prolonged train/test gap before both accuracies reached 100%. Final full-domain
accuracy was 100% with the selected subspace, 9.60% after removing it, and 100%
after restoration. This is one seeded realization, with learned frequencies
and diagnostic differences reported explicitly.

Read the [training protocol, learning curve, and results](mechanistic/grokking_training/README.md).
The separate [published-checkpoint analysis](mechanistic/grokking.md) retains its
reproduction of Table 1's ten numbers; it is a numerical reference, not evidence
that the repository trained those published weights.

## 2. Clock and Pizza: change attention itself

**Paper:** Zhong et al., [The Clock and the Pizza](https://arxiv.org/abs/2306.17844v2).

[clock_and_pizza_train.rs](clock_and_pizza_train.rs) trains addition modulo 59
using unmasked attention with `A′ = alpha*A + (1-alpha)*J`, where `J` contains
ones. Train both `alpha=0` and `alpha=1` from random weights, then inspect
embedding circles, distance dependence, and gradient symmetry.

```sh
cargo run --release --locked --features autodiff,metal --example clock_and_pizza_train -- --paper --backend metal --alpha 0 --output target/mechanistic/clock_and_pizza_training/alpha0-paper
cargo run --release --locked --features autodiff,metal --example clock_and_pizza_train -- --paper --backend metal --alpha 1 --output target/mechanistic/clock_and_pizza_training/alpha1-paper
```

Each condition uses 20,000 full-batch updates. A five-update `--smoke` mode checks
execution only. The [training guide and measured geometry](mechanistic/clock_and_pizza_training/README.md)
report the actual learned algorithms; an attention setting alone does not prove
that a particular mechanism emerged. Both measured runs reached 100% held-out
accuracy in about four minutes each, but neither passed the paper's strict
circularity threshold. These runs establish task learning and diagnostic access,
not reproduction of the representative circular mechanisms. The
[released-model analysis](mechanistic/clock_and_pizza/README.md)
retains Table 2 parity and its documented published accuracy discrepancy.

## 3. Tuned Lens: learn intermediate readouts

**Paper:** Belrose et al., [Eliciting Latent Predictions from Transformers with
the Tuned Lens](https://arxiv.org/abs/2303.08112v4).

[tuned_lens_train.rs](tuned_lens_train.rs) initializes new affine translators at
identity and trains them against frozen Pythia-160M predictions. It uses three
preselected stages, disjoint training/held-out documents, the full vocabulary,
and native SGD with momentum. The pretrained readout remains frozen while
propagating gradients to each translator.

```sh
python3 examples/mechanistic/tuned_lens/prepare.py
cargo run --release --locked --features autodiff,tokenizers --example tuned_lens_train
```

All three newly trained translators improved held-out KL and next-token loss
under the fixed small protocol; training took about a minute on the recorded
CPU host. Preparation downloads roughly 781 MB once and needs the
[Python packages of the inference guide](mechanistic/tuned_lens/README.md#run-on-a-cpu).
Read the
[training guide and results](mechanistic/tuned_lens_training/README.md) for its
short-context/data-budget adaptations and independent gradient/update checks.
[tuned_lens.rs](tuned_lens.rs) remains an analysis of the released translators.

## 4. Greater-Than: learn a replacement inside GPT-2

**Paper:** Hanna et al., [How does GPT-2 compute greater-than?](https://arxiv.org/abs/2305.00586).

The original paper analyzes an already trained model. [greater_than_train.rs](greater_than_train.rs)
adds a **new distillation extension**: train a small module to replace a late
MLP activation while later GPT-2 blocks and the readout remain frozen. Clean
intermediate features explicitly supply the year information removed from the
corrupted prompt. This is not GPT-2 pretraining or the paper's own training method.

```sh
python3 examples/mechanistic/greater_than/prepare.py --checkpoint models/gpt2
cargo run --release --locked --features autodiff --example greater_than_train
```

The [preparation guide](mechanistic/greater_than/README.md#prepare-and-run-locally) shows
how to install the Python packages and download the pinned GPT-2 files. The
[training protocol and results](mechanistic/greater_than_training/README.md)
define the development/held-out split, teacher, optimizer budget, controls, and
recovery metrics. The [original activation-patching study](mechanistic/greater_than/README.md)
remains available as the published-mechanism comparison on 194 fixed prompt pairs.
In the recorded run, held-out teacher-to-student KL was 0.5622 nats for an untrained
student and 0.0500 nats for the trained one, about 91% less, with unchanged backbone
weights and an exact resumed update. The student recovered much of the teacher patch's
effect, without matching the clean model's full greater-than behavior. How much it
recovers [depends on the random start](mechanistic/greater_than_training/README.md#the-random-start-matters).

## An exact attention identity

[attention_head_attribution.rs](attention_head_attribution.rs) numerically
reproduces the independent/additive-head decomposition in Elhage et al.'s
[Transformer Circuits framework](https://transformer-circuits.pub/2021/framework/index.html#architecture-attn-independent).
It checks reconstruction, ablation, restoration, and future-token visibility:

```sh
cargo run --release --locked --example attention_head_attribution
```

This algebraic identity needs no training. Fixed weights make its numerical
answer transparent; it does not claim discovery of a learned circuit.

## Evidence and inference references

Each study preserves its protocol, successful and failed controls, source/artifact
hashes, and numerical claim boundaries. Short smoke runs check code; full training
and held-out measurements establish the separately stated empirical results.
The [historical v0.2 validation](../acceptance/measurements/v0_2-interface-validation-20260910-retry/README.md)
records the ten original examples at their earlier source snapshot.
The [v0.3 validation](../acceptance/measurements/v0_3-training-validation-20260910/README.md)
adds native training checks, the eleven inexpensive example executions, and
both compiler profiles. Longer scientific runs retain their individual evidence.

The published crate carries every study's programs, protocols, fixtures, and
tests, but not its recorded outputs (`result.json` records, figures, and
captured `evidence/` and `results/` runs) or the measurement campaign
directories linked above: those exist only in the Git repository, where every
link here resolves. From the crate, rerun a study and point its plot script at
the new output (see [`scripts/package_contents.py`](../scripts/package_contents.py)).

### When a rerun prints other numbers

The analyses of released models repeat the results in their guides, except that the
Tuned Lens values move by up to 0.000005. The small errors that the Tuned Lens and
Greater-Than analyses report against their reference programs can change as well.

A training is more sensitive: each update starts from the result of the one before, so
a small change of rounding can grow. The four trainings were recorded on 2026-09-10, and
two speed-ups of 2026-10-15 round differently:

- Commit `a83750e` adds up the terms inside each loss of `transformers::training` in
  another order. It changes the Clock and Pizza runs.
- Commit `a1f29ff` turned on the SIMD and parallel kernels of the Flex CPU backend. It
  changes the Tuned Lens and Greater-Than runs.

Neither touches the Grokking run, which uses Burn's own loss on the GPU. Reruns with the
code of commit `f05357c`, on 2026-12-24 and an Apple M3 Max:

| Training | Recorded | Rerun |
| --- | --- | --- |
| Grokking: held-out accuracy | 100% | 100%, and identical losses and accuracies at all 89 recorded steps |
| Clock and Pizza, `alpha` 0 and 1: held-out accuracy | 100%, 100% | 100%, 99.86% |
| Clock and Pizza: held-out cross entropy | 0.00006, 0.00038 | 0.00011, 0.00497 |
| Clock and Pizza: distance irrelevance `q` | 0.863, 0.982 | 0.916, 0.965 |
| Clock and Pizza: input-gradient symmetricity | 0.993, 0.242 | 0.993, 0.115 |
| Clock and Pizza: circularity of the first four principal components | 0.439, 0.924 | 0.688, 0.728 |
| Tuned Lens: held-out KL at stages 0, 6, and 11 | 6.2389, 2.3840, 0.4365 | 6.2391, 2.3839, 0.4366 |
| Greater-Than: held-out KL of the trained student | 0.0500 | 0.0486 |

The built-in checks of all reruns passed. With only the first change undone, the `alpha` 1
run repeats all 201 recorded measurements exactly. With both undone, the held-out KL of
the Tuned Lens and Greater-Than runs is within 0.0001 of the record. (September's own
source, built today, leaves the same small difference for Tuned Lens, so that part does
not come from the library.) Rounding alone moves the circularity this much, so one run
says little about it.

The Greater-Than program has changed since that commit. Its training now starts from other
random weights and ends at 0.0503
([why](mechanistic/greater_than_training/README.md#the-random-start-matters)).

Other processors round differently too. On an Intel Core i9-10900KF with Linux, the held-out
KL values of the Tuned Lens and Greater-Than trainings are within 0.0005 of those on the M3
Max. The analyses of released models print the same values there to within 0.000005, apart
from the small errors that they report.

## Load a checkpoint and generate

These programs read a local checkpoint; none downloads anything. The first three
take a folder, a `.gguf` file, or the name of a model that is already in the
Hugging Face cache, such as `google/gemma-2-2b-it`.

| Example | Checkpoints | Run with |
| --- | --- | --- |
| [llama_generate.rs](llama_generate.rs) | Any `llama`, `mistral`, `qwen2`, `qwen3`, `smollm3`, or `olmo2` checkpoint | `--features tokenizers --example llama_generate -- MODEL ["PROMPT"] [MAX_NEW_TOKENS]` |
| [gemma_generate.rs](gemma_generate.rs) | Gemma 2, Gemma 3 text, or the text tower of multimodal Gemma 3 | `--features tokenizers --example gemma_generate -- MODEL ["PROMPT"] [MAX_NEW_TOKENS]` |
| [continuous_batching.rs](continuous_batching.rs) | Any decoder-only checkpoint that `AutoCausalLm` loads (not GPT-2 or Pythia); answers eight prompts one by one and then together with the [serving engine](../SERVING.md#the-engine-in-your-own-program) | `--features tokenizers --example continuous_batching -- MODEL [MAX_NEW_TOKENS] [SLOTS]` |
| [lora.rs](lora.rs) | A folder or `.gguf` file of any causal family that `AutoCausalLm` loads (not GPT-2 or Pythia), with a PEFT adapter; compares the adapter off, on, merged, and for one row of a batch | `--features tokenizers --example lora -- MODEL ADAPTER_DIR ["PROMPT"] [MAX_NEW_TOKENS]` |
| [flan_t5_small.rs](flan_t5_small.rs) | The pinned FLAN-T5-small revision; cache-aware four-beam translation | `--no-default-features --features std,flex,tokenizers --example flan_t5_small -- MODEL_DIR "PROMPT"` |
| [qwen35_chat.rs](qwen35_chat.rs) | The pinned Qwen3.5-0.8B revision on Metal; chat-template rendering | see [the Qwen profile](../QWEN3_5_0_8B_RELEASE.md) |
| [gguf_inspect.rs](gguf_inspect.rs) | Any GGUF file; lists its metadata, its tensors, and what an import would assume, without loading it | `--example gguf_inspect -- MODEL.gguf` |

Prefix each row with `cargo run --release --locked`. The Llama, Gemma, adapter,
and batching examples require the `tokenizers` feature, cast weights to F32, and
run on the Flex CPU backend. The smallest Gemma 3, `google/gemma-3-270m`, needs
about 2.5 GB of memory, and Gemma 3 4B about 16 GiB. Both sample by default, as
their `generation_config.json` asks. Follow each example's feature and artifact
requirements. Training compatibility does not extend checkpoint support claims;
the [model status page](../ARCHITECTURE_COMPATIBILITY.md) records which
checkpoints are validated.
