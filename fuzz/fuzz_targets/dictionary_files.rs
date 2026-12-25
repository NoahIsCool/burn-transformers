//! Fuzz the files of published sparse dictionaries.
//!
//! The shared harness damages one file of a golden dictionary in a disposable
//! directory and requires an error or a dictionary that evaluates.

#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    // Refusals are expected; the harness itself panics on anything else.
    let _ = transformers_fuzz::dictionary_files::exercise(data);
});
