# Supported models

This project separates three statements that are easy to confuse:

| Word | Meaning |
| --- | --- |
| **Implemented** | The code exists and passes tests on tiny models. |
| **Experimentally validated** | A real checkpoint, or a tiny one made with the original library, matched the original implementation under recorded conditions. For some large checkpoints only internal consistency was checked. |
| **Supported** | One exact checkpoint passed every acceptance gate on a named backend and dtype. |

## Supported

| Checkpoint | Backend and dtype |
| --- | --- |
| Qwen3.5-0.8B (text only) | Metal, F16 |
| FLAN-T5-small | Flex, F32 and Metal, F32 |

Both were qualified on an Apple M3 Max at fixed revisions listed in
[SUPPORT.md](https://github.com/NoahIsCool/burn-transformers/blob/main/SUPPORT.md#checkpoint-support).

## Experimental

| Family | `model_type` in `config.json` |
| --- | --- |
| Llama, Mistral, Qwen2, Qwen3, SmolLM3, OLMo 2 | `llama`, `mistral`, `qwen2`, `qwen3`, `smollm3`, `olmo2` |
| Gemma 2 and 3 (text) | `gemma2`, `gemma3_text`, `gemma3` |
| Other Qwen3.5 and Qwen3.8 checkpoints, except mixture-of-experts ones | `qwen3_5` (with `qwen3_5_text` inside `text_config`) |
| Qwen3-MoE | `qwen3_moe` |
| gpt-oss | `gpt_oss` |
| DeepSeek-V2, DeepSeek-V3, Moonlight | `deepseek_v2`, `deepseek_v3` |
| Nemotron-H | `nemotron_h` |
| Muse Glimmer (text) | `muse_glimmer` (with `muse_glimmer_text` inside `text_config`) |
| Other T5 checkpoints | `t5` |

`AutoCausalLm` loads all of these except T5, which uses `AutoSeq2SeqLm`. GPT-2 and
GPT-NeoX (Pythia) exist as study models without cached generation and are
[loaded through their own types](./checkpoints/index.md#gpt-2-and-pythia).

"Experimental" covers a wide range, from full agreement with the original on real
weights to tests on tiny models only. Mistral, OLMo 2, and Gemma 2, for example, have no
recorded comparison with the original implementation on real weights. The
[model status page](https://github.com/NoahIsCool/burn-transformers/blob/main/ARCHITECTURE_COMPATIBILITY.md)
says which applies to each checkpoint and links the evidence. On
[NVIDIA GPUs](./building-blocks/backends.md#nvidia-gpus) there are first recorded runs
but no supported checkpoint. Nothing has run on AMD GPUs.

DeepSeek-V3 and Moonlight have run only as tiny models. The published files of
DeepSeek-V3, V3.1, and R1 store their weights in FP8, which the loader does not read yet.
Moonlight comes without a `tokenizer.json`, so you pass token IDs instead of text.

If a result matters, compare a few logits with the original implementation first.

### GGUF files

`AutoCausalLm` loads these families from
[GGUF files](./checkpoints/index.md#gguf-files) too. All of it is experimental. Most files
hold rounded weights, so a result for a published model does not carry over to its GGUF
file.

## Not available

Vision and audio, AWQ and GPTQ files, computing with the packed weights of a GGUF file,
multi-GPU execution, and a server.
