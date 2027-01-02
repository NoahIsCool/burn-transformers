//! Fuzz damaged decode-state files.
//!
//! Loading must never panic, must leave the receiving state unchanged when it
//! rejects a file, and may only accept files that the official SafeTensors
//! parser accepts and that describe a state of the receiver's own geometry.

#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    transformers_fuzz::state_files::exercise(data);
});
