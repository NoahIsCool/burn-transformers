// Writes the logits that llama.cpp computes after every token of a sequence.
//
// The output is the reference for `tests/gguf_artifacts.rs`: the number of
// tokens as a little-endian u32, the token IDs as i32, and then one row of F32
// logits per token.
//
// llama.cpp normally multiplies quantized weights by activations that it rounds
// to 8 bits. This program avoids that, so that the logits only differ from an
// exact F32 computation by rounding: ggml's BLAS backend decodes the weights to
// F32 if a batch has at least 32 tokens, provided that they stay in ordinary CPU
// memory. The key-value cache is F32 too. Give it at least 32 tokens.
//
// Written against llama.cpp f863e4313525bee97d44bd79749cb347f129d511. With a
// build in $L that has BLAS and static libraries, on macOS:
//
//     c++ -std=c++17 -O2 -I$L/include -I$L/ggml/include scripts/llama_cpp_logits.cpp \
//         $L/build/src/libllama.a $L/build/ggml/src/libggml.a \
//         $L/build/ggml/src/libggml-cpu.a $L/build/ggml/src/ggml-blas/libggml-blas.a \
//         $L/build/ggml/src/ggml-metal/libggml-metal.a $L/build/ggml/src/libggml-base.a \
//         -framework Accelerate -framework Foundation -framework Metal -framework MetalKit \
//         -o llama_cpp_logits
//     ./llama_cpp_logits MODEL.gguf OUTPUT TOKEN...

#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Smallest batch that ggml's BLAS backend takes.
static const size_t MINIMUM_TOKENS = 32;

// Reports a failure and ends the program.
static void fail(const char * what) {
    fprintf(stderr, "llama_cpp_logits: %s\n", what);
    exit(1);
}

int main(int argc, char ** argv) {
    if (argc < 3 + (int) MINIMUM_TOKENS) {
        fail("usage: llama_cpp_logits MODEL.gguf OUTPUT TOKEN... (at least 32 tokens)");
    }
    std::vector<llama_token> tokens;
    for (int i = 3; i < argc; ++i) {
        tokens.push_back(atoi(argv[i]));
    }
    const uint32_t count = tokens.size();

    llama_backend_init();
    // An empty list of devices leaves the CPU and BLAS.
    ggml_backend_dev_t devices[] = { nullptr };
    llama_model_params model_params = llama_model_default_params();
    model_params.devices         = devices;
    model_params.n_gpu_layers    = 0;
    model_params.use_extra_bufts = false; // no packed copies, which BLAS cannot read
    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) {
        fail("cannot load the model");
    }

    llama_context_params params = llama_context_default_params();
    params.n_ctx           = count;
    params.n_batch         = count;
    params.n_ubatch        = count;
    params.type_k          = GGML_TYPE_F32;
    params.type_v          = GGML_TYPE_F32;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.offload_kqv     = false;
    params.op_offload      = false;
    llama_context * context = llama_init_from_model(model, params);
    if (!context) {
        fail("cannot create the context");
    }

    llama_batch_ext * batch = llama_batch_ext_init(context);
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos position = i;
        if (index < 0 || !llama_batch_ext_set_pos(batch, index, &position)
                      || !llama_batch_ext_set_output_logits(batch, index, true)) {
            fail("cannot add a token");
        }
    }
    if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        fail("cannot evaluate the tokens");
    }

    FILE * file = fopen(argv[2], "wb");
    if (!file) {
        fail("cannot create the output");
    }
    const size_t vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model));
    bool written = fwrite(&count, sizeof(count), 1, file) == 1
                && fwrite(tokens.data(), sizeof(llama_token), count, file) == count;
    for (uint32_t i = 0; i < count; ++i) {
        const float * row = llama_get_logits_ith(context, i);
        written = written && row && fwrite(row, sizeof(float), vocabulary, file) == vocabulary;
    }
    if (fclose(file) != 0 || !written) {
        fail("cannot write the logits");
    }
    printf("%u tokens, %zu logits each\n", count, vocabulary);

    llama_batch_ext_free(batch);
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
