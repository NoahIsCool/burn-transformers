//! Import of GGUF files, the model format of llama.cpp.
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
pub(crate) use vocabulary::{SENTENCE_PIECE, TokenKind, Vocabulary};
