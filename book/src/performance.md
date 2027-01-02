# Performance and precision

## First steps

1. **Build with `--release`.** Nothing else on this page comes close.
2. **Keep only the logits you need.** `LogitsSelection::Last` avoids computing the
   vocabulary for every token ([Inputs, masks, and outputs](./building-blocks/inputs.md#choosing-the-output)).
3. **Batch.** Rows of different lengths run together in one pass. The
   [serving engine](./serving.md) keeps a batch full while texts of different lengths end.
4. **Read back rarely.** On a GPU, one `into_scalar()` inside a loop can cost more
   than the computation.
5. **Turn off what you do not use.** With `EagerFp32Softmax`, every layer computes its
   full attention pattern, and so does a layer with a hook on `.scores()` or `.pattern()`.
   Use either only in the runs that need it.

## Memory

| Situation | What helps |
| --- | --- |
| Long prompt, loaded checkpoint, on Metal or CUDA, or with full attention patterns | `prefill_chunk_size: Some(256)` when generating |
| Capturing many activations | Select tokens or heads; use `observe` for statistics |
| Evaluating while training | `model.valid()`, so that no gradients are recorded |
| Large checkpoint | [16-bit weights](#choosing-a-number-format), or on Metal and CUDA [quantized weights](#quantized-weights), which the CPU backend expands to F32 |

## Choosing a number format

| Format | Use |
| --- | --- |
| F32 | Training, and any comparison where small differences matter ([less exact](./building-blocks/backends.md#nvidia-gpus) on NVIDIA GPUs from Ampere on) |
| BF16 | Half the memory, with the range of F32; with Burn 0.21 not available on Metal or on NVIDIA GPUs older than Ampere |
| F16 | Half the memory, for GPUs; numbers above 65,504 overflow. On a CPU, prefer F32, or BF16 if memory is short |

The dtype comes from the checkpoint unless you cast it while loading
([Loading](./checkpoints/index.md#loading)). Two kinds of files have defaults of their own:
[GGUF files](./checkpoints/index.md#gguf-files) mostly become F32, and
[FP8 matrices](./checkpoints/index.md#fp8-checkpoints) become BF16, which takes twice their
size in the file. Losses need F32 or F64 logits.

**F16 loses digits on ARM CPUs**, such as Apple's. A matrix product is a long sum, and there
the CPU backend keeps its running total in 16 bits. We measured the effect for this book on
January 1, 2027, on an Apple M3 Max, with two texts of 22 and 14 tokens: "The capital of France
is Paris. The capital of Italy is Rome, and the capital of Spain is Madrid." and "When Mary and
John went to the store, John gave a drink to". GPT-2's logits, which reach 191, differed from
F32 by up to:

| Device | F16 | BF16 |
| --- | --- | --- |
| CPU | 4.7 | 2.9 |
| Apple GPU | 0.38 | not available |

On the CPU, the most likely next token also changed at a few of the 36 positions: at 2 in F16
and at 3 in BF16. Other models and other texts give other numbers. To measure the effect of
a change, keep the format and the device the same in both runs. Otherwise you also measure
these differences.

Pythia-160M loses more in F16: the most likely next token changed at 33 of the 36 positions on
the CPU and at 5 on the GPU. So [load it in F32](./checkpoints/index.md#gpt-2-and-pythia).

The Gemma 3 checkpoints measured so far (4B, 12B, and 27B) overflow in F16, in the
original implementation too. The library therefore refuses to load any Gemma 3 model in
F16, unless you set `LoadOptions::range_hazards` to `RangeHazardPolicy::Accept`.

## Quantized weights

Qwen3.5, Qwen3-MoE, and Muse Glimmer can run inference with Q8 or Q4 weights. You
convert a local checkpoint once and load the result next to the original. Use the same
`DTypePolicy::Cast` both times: to F32, or on Metal to F16. The loader refuses a converted
file that was made with another type. The default does not work for most checkpoints,
because it gives BF16, and Q8 and Q4 weights do not run with BF16 activations. An
[FP8 checkpoint](./checkpoints/index.md#fp8-checkpoints) of these families converts in the same
way, but not one of DeepSeek-V3 or of a Qwen3 model without experts. This has been tested with one tiny
Qwen3-MoE, on the CPU. Read the
[quantization section](https://github.com/NoahIsCool/burn-transformers/blob/main/README.md#quantization)
first: only one Metal build configuration is certified, and no quantized profile is
advertised as supported. On NVIDIA GPUs, only Qwen3.5-0.8B has been run this way. Prefer
Q8 there: Q4 read the prompt about 90 times more slowly.

A [LoRA adapter](./fine-tuning.md#lora-adapters) can stay attached beside Q8 or Q4 weights.
You cannot merge it into them on a GPU, where they stay packed: the sum would have to be
rounded to 8 or 4 bits again. On GPUs, adapters beside packed weights have been tested only
with a tiny DeepSeek-V2, on Metal and on three NVIDIA GPUs.

## Measured numbers

[BENCHMARKS.md](https://github.com/NoahIsCool/burn-transformers/blob/main/BENCHMARKS.md)
records measurements with their protocol. Results from other hardware are not
predictions for yours.
