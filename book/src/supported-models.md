# Supported models

This project separates three statements that are easy to confuse:

| Word | Meaning |
| --- | --- |
| **Implemented** | The code exists and passes tests on tiny models. |
| **Experimentally validated** | Real weights were loaded and compared with the original implementation, or checked for internal consistency, under recorded conditions. |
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
| Other Qwen3.5 and Qwen3.8 checkpoints | `qwen3_5_text` |
| Qwen3-MoE | `qwen3_moe` |
| gpt-oss | `gpt_oss` |
| DeepSeek-V2 | `deepseek_v2` |
| Nemotron-H | `nemotron_h` |
| Muse Glimmer (text) | `muse_glimmer_text` |
| Other T5 checkpoints | `t5` |

`AutoCausalLm` loads all of these except T5, which uses `AutoSeq2SeqLm`. GPT-2 and
GPT-NeoX (Pythia) exist as study models without cached generation and are created
through their own types.

"Experimental" covers a wide range, from full agreement with the original on real
weights to a successful load. The
[model status page](https://github.com/NoahIsCool/burn-transformers/blob/main/ARCHITECTURE_COMPATIBILITY.md)
says which applies to each checkpoint and links the evidence. No checkpoint has been
validated on CUDA or ROCm.

If a result matters, compare a few logits with the original implementation first.

## Not planned

Vision and audio, GGUF, AWQ, GPTQ, multi-GPU execution, and a server.
