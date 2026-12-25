//! Import of GGUF files, the model format of llama.cpp.
//!
//! [`AutoCausalLm::load_local`](crate::AutoCausalLm::load_local) loads a GGUF
//! model like any other checkpoint: as the same type, with the same parameters
//! and activation points, and with a tokenizer.
//!
//! ```no_run
//! use burn::tensor::backend::Backend;
//! use transformers::{AutoCausalLm, AutoLoadOptions, LoadedModel, Result};
//!
//! fn load<B: Backend>(device: &B::Device) -> Result<LoadedModel<AutoCausalLm<B>>> {
//!     let options = AutoLoadOptions::default();
//!     let loaded = AutoCausalLm::load_local("model-Q4_K_M.gguf", &options, device)?;
//!     if let Some(origin) = &loaded.load_report().gguf {
//!         for storage in &origin.storage {
//!             println!("{} tensors in {}", storage.tensors, storage.tensor_type);
//!         }
//!     }
//!     Ok(loaded)
//! }
//! ```
//!
//! # What is imported
//!
//! **The configuration.** Metadata are translated to a `config.json` in the form
//! of the one that the file was converted from, which the family then parses and
//! validates:
//!
//! | `general.architecture` | Family |
//! | --- | --- |
//! | `llama` (Llama, Mistral, SmolLM, ...), `qwen2`, `qwen3`, `smollm3`, `olmo2` | [`models::llama`](crate::models::llama) |
//! | `qwen3moe` | [`models::qwen3_moe`](crate::models::qwen3_moe) |
//! | `gemma2`, `gemma3` | [`models::gemma`](crate::models::gemma) |
//! | `gpt-oss` | [`models::gpt_oss`](crate::models::gpt_oss) |
//! | `deepseek2` | [`models::deepseek_v2`](crate::models::deepseek_v2) |
//! | `qwen35` | [`models::qwen3_5`](crate::models::qwen3_5) |
//! | `nemotron_h`, `nemotron_h_moe` | [`models::nemotron_h`](crate::models::nemotron_h) |
//! | `muse-glimmer` | [`models::muse_glimmer`](crate::models::muse_glimmer) |
//!
//! **The weights.** Converters rename tensors, reorder rows, shift norms, and
//! join projections and experts. The import undoes all of that and serves the
//! original tensors to the strict load plan. Blocks are decoded exactly as ggml
//! decodes them: `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`, `q2_K` to `q6_K`,
//! `iq4_nl`, `iq4_xs`, and `mxfp4`, besides the plain `f16`, `bf16`, `f32`, and
//! `f64`. Under [`DTypePolicy::Auto`](super::DTypePolicy::Auto) weights keep the
//! half-precision type in which most of them are stored and are F32 otherwise.
//!
//! **The tokenizer** with the chat template, as `LocalTokenizer::from_gguf`
//! describes, and defaults for sampling.
//!
//! # What a file does not tell
//!
//! llama.cpp takes some settings of the original `config.json` for granted, so
//! its converter drops them. The import uses the same values:
//!
//! | Setting | Value | Architectures |
//! | --- | --- | --- |
//! | activation | `gelu_pytorch_tanh` for `gemma2` and `gemma3`, `relu2` for `nemotron_h` and `nemotron_h_moe`, else `silu` | all |
//! | sliding window | none | `llama` (for Mistral), `qwen2`, `qwen3`, `qwen3moe`, `smollm3` |
//! | global layers between sliding ones | every second, or every sixth for `gemma3` | `gemma2`, `gemma3`, `gpt-oss` |
//! | scaling of RoPE that llama.cpp does not have, such as dynamic NTK | none | all with RoPE |
//! | parameters of `YaRN`'s magnitude (`mscale`, `mscale_all_dim`) | unset; in `deepseek2` the former equals the latter | all with `YaRN` |
//! | `query_pre_attn_scalar` | the head width, or `hidden_size / num_attention_heads` at the depth of the 27B models | `gemma2`, `gemma3` |
//! | `use_bidirectional_attention` | no | `gemma2` |
//! | `norm_topk_prob` | yes | `qwen3moe` |
//! | `topk_method` with several groups of softmax experts | `group_limited_greedy` | `deepseek2` |
//! | `post_norm_eps` and `layer_rope_theta` | `1e-8`; one base for all sliding layers | `muse-glimmer` |
//!
//! Files of old converters can lack further entries. For each model
//! [`GgufRecord::assumed`](super::GgufRecord::assumed) lists the settings that
//! the file does not tell, with their values. An original that states another
//! value computes something else. For example, Mistral 7B v0.1 limits attention
//! to the last 4,096 tokens, and its import does not: from the 4,097th token on
//! their logits differ. To get what the original computes, load its `SafeTensors`
//! files. The converter for `gemma3` also cuts the rows of the embedding that
//! belong to no token, which makes the vocabulary of the model smaller.
//!
//! Generation also stops where it stops in llama.cpp. The end tokens are the
//! stated ones and every token whose text llama.cpp knows as an end of a turn
//! or of a text, such as `</s>` or `<|im_end|>`, while the original
//! configuration may name fewer.
//! [`AutoLoadOptions::generation`](crate::AutoLoadOptions::generation) replaces
//! them.
//!
//! # What is refused or left out
//!
//! - An entry or a tensor that the family cannot represent is an error: a model
//!   either computes what the file describes or does not load. Entries that are
//!   not used, such as licenses, are listed in
//!   [`GgufRecord::unused_metadata`](super::GgufRecord::unused_metadata).
//! - Other architectures, block types without a decoder here, adapters, and
//!   projectors for images are errors that name what is missing.
//! - Nothing stays packed: a model takes as much memory as its original in the
//!   same dtype, in F32 about seven times the size of a 4-bit file.
//! - Only `SafeTensors` checkpoints can be packed to a Burnpack
//!   ([`quantize_local_checkpoint_to_burnpack`](super::quantization::quantize_local_checkpoint_to_burnpack)).
//! - A `config.json` or `generation_config.json` next to the file is ignored.
//!
//! # Reading a file without loading it
//!
//! The format, the block types, and the conventions of the converters are
//! pinned to llama.cpp commit `f863e4313525bee97d44bd79749cb347f129d511`
//! (`ggml/src/gguf.cpp`, `ggml/src/ggml-quants.c`, `gguf-py/gguf`,
//! `conversion`, and `src`). Files are untrusted input: the header reader
//! bounds every count and length before it allocates, and payloads are read by
//! position, one tensor at a time.
//!
//! [`GgufModel::open`] reads the headers of a file or of a split model, so that
//! its metadata and tensors can be listed without loading it:
//!
//! ```no_run
//! use transformers::checkpoint::{ArtifactLimits, gguf::GgufModel};
//!
//! let model = GgufModel::open("model-Q4_K_M.gguf", &ArtifactLimits::default())?;
//! println!("{:?}", model.metadata().get("general.architecture"));
//! for tensor in model.tensors() {
//!     println!("{} {:?} {}", tensor.name, tensor.shape, tensor.tensor_type);
//! }
//! let norm = model.read_f32("output_norm.weight")?;
//! println!("{} values", norm.len());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod architecture;
mod decode;
mod error;
mod header;
mod import;
mod layout;
mod model;
mod placement;
mod source;
mod tensor_type;
#[cfg(test)]
pub(crate) mod test_support;
mod value;
mod vocabulary;

pub(crate) use architecture::shortest_decimal;
pub use error::GgufError;
pub use header::{GgufHeader, GgufMetadata, GgufTensor};
pub use import::GgufImport;
pub(crate) use import::discover;
pub use model::{GgufFile, GgufModel};
pub(crate) use model::{is_gguf_name, locate, only_model};
pub(crate) use source::GgufReader;
pub use tensor_type::GgufTensorType;
pub use value::{GgufArray, GgufString, GgufValue, GgufValueType};
#[cfg(feature = "tokenizers")]
pub(crate) use vocabulary::{BYTE_LEVEL, GEMMA_4, SENTENCE_PIECE, TokenKind, Vocabulary};
