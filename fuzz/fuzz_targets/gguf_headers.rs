//! Fuzz GGUF headers, raw and written ones with damaged numbers.
//!
//! The library must agree with an independent parser about every accepted and
//! refused file and about everything that an accepted file contains.

#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    transformers_fuzz::gguf_headers::exercise(data);
});
