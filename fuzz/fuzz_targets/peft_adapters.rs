//! Fuzz PEFT adapter folders: options, tensor names, factors, and saving.
//!
//! The shared harness predicts from its own description whether a folder is accepted and
//! which factors, ranks and scales it holds.

#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    transformers_fuzz::peft_adapters::exercise(data);
});
