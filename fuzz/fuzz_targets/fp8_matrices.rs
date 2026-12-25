//! Fuzz checkpoints with FP8 matrices through discovery, planning, and execution.
//!
//! Loading must fail exactly when an independent statement of the format's rules says so,
//! and otherwise deliver the naive product of every code and its block's scale.

#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    transformers_fuzz::fp8_matrices::exercise(data);
});
