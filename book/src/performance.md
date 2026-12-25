# Performance and precision

## First steps

1. **Build with `--release`.** Nothing else on this page comes close.
2. **Keep only the logits you need.** `LogitsSelection::Last` avoids computing the
   vocabulary for every token ([Inputs, masks, and outputs](./building-blocks/inputs.md#choosing-the-output)).
3. **Batch.** Rows of different lengths run together in one pass.
4. **Read back rarely.** On a GPU, one `into_scalar()` inside a loop can cost more
   than the computation.
5. **Turn off what you do not use.** `EagerFp32Softmax` stores full attention
   patterns, and so does a hook on `.scores()` or `.pattern()` for its layer. Keep them
   to the runs in which you read patterns.

## Memory

| Situation | What helps |
| --- | --- |
| Long prompt, loaded checkpoint, on Metal or CUDA, or with `EagerFp32Softmax` | `prefill_chunk_size: Some(256)` when generating |
| Capturing many activations | Select tokens or heads; use `observe` for statistics |
| Evaluating while training | `model.valid()`, so that no gradients are recorded |
| Large checkpoint | 16-bit weights, or on Metal [quantized weights](#quantized-weights); the CPU backend expands those to F32 |

## Choosing a number format

| Format | Use |
| --- | --- |
| F32 | Training, and any comparison where small differences matter |
| BF16 | Half the memory, with the range of F32; not available on Metal with Burn 0.21 |
| F16 | Half the memory; numbers above 65,504 overflow |

The dtype comes from the checkpoint unless you cast it while loading
([Loading](./checkpoints/index.md#loading)). Losses need F32 or F64 logits.

The Gemma 3 checkpoints measured so far (4B, 12B, and 27B) overflow in F16, in the
original implementation too. The library therefore refuses to load any Gemma 3 model in
F16, unless you set `LoadOptions::range_hazards` to `RangeHazardPolicy::Accept`.

## Quantized weights

Qwen3.5, Qwen3-MoE, and Muse Glimmer can run inference with Q8 or Q4 weights. You
convert a local checkpoint once and load the result next to the original. Read the
[quantization section](https://github.com/NoahIsCool/burn-transformers/blob/main/README.md#quantization)
first: only one Metal build configuration is certified, and no quantized profile is
advertised as supported.

## Measured numbers

[BENCHMARKS.md](https://github.com/NoahIsCool/burn-transformers/blob/main/BENCHMARKS.md)
records measurements with their protocol. Results from other hardware are not
predictions for yours.
