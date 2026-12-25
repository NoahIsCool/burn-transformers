//! Fuzz the import of GGUF models and tokenizers with damaged entries and tensors.
//!
//! No damage may cause a panic, and a model that loads must have used all
//! tensors of its file and must run.

#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    transformers_fuzz::gguf_imports::exercise(data);
});
