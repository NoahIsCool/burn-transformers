//! The command line.

use std::{net::SocketAddr, path::PathBuf, time::Duration};

use clap::{Parser, ValueEnum};
use transformers::checkpoint::{DTypePolicy, TensorDType};

use crate::{Backend, ServerError};

/// Serve one local checkpoint with an OpenAI-compatible HTTP API.
///
/// The API has GET /v1/models, POST /v1/completions, and POST
/// /v1/chat/completions; GET /health and GET /metrics help to operate the
/// server. SERVING.md in the library's repository is the guide.
#[derive(Debug, Clone, PartialEq, Parser)]
#[command(name = "transformers-server", version)]
pub struct Options {
    /// Model folder, GGUF file, or name of a model in the Hugging Face cache.
    ///
    /// A folder has config.json, SafeTensors weights, and tokenizer.json. A
    /// GGUF file contains all of that itself. A name is `org/name`, or
    /// `org/name@revision`. Nothing is downloaded.
    #[arg(value_name = "MODEL")]
    pub model: PathBuf,

    /// Name of the model in requests and answers [default: that of the file,
    /// the repository in the Hugging Face cache, or the folder].
    #[arg(long, value_name = "NAME")]
    pub model_name: Option<String>,

    /// Address and port to listen on; port 0 chooses a free one.
    ///
    /// The default is reachable from this machine only. The server speaks
    /// plain HTTP: to serve other machines, set an API key and put a proxy
    /// with TLS in front.
    #[arg(long, value_name = "IP:PORT", default_value = "127.0.0.1:8080")]
    pub address: SocketAddr,

    /// Where to compute [default: the fastest backend in this build].
    #[arg(long, value_enum)]
    pub backend: Option<Backend>,

    /// Precision of the weights and the computation.
    #[arg(long, value_enum, default_value_t = Precision::F32)]
    pub dtype: Precision,

    /// Tokens one answer can use together with its prompt [default: 4096, or
    /// the model's limit if that is less].
    ///
    /// More than the model's limit is refused. Memory for this many tokens is
    /// reserved for every slot at the start.
    #[arg(long, value_name = "TOKENS")]
    pub context: Option<usize>,

    /// Answers that are computed at the same time.
    #[arg(long, value_name = "COUNT", default_value_t = 4)]
    pub slots: usize,

    /// Additional rows, so that some are free to keep prompts for reuse.
    ///
    /// Useful when all slots are usually busy, above all for models with
    /// recurrent layers or sliding windows: one for each system prompt or
    /// conversation to remember. Each costs as much memory as a slot.
    #[arg(long, value_name = "COUNT", default_value_t = 0)]
    pub spare_rows: usize,

    /// Answers that may wait for a slot before more are refused.
    #[arg(long, value_name = "COUNT", default_value_t = 64)]
    pub queue: usize,

    /// Most prompt tokens computed between two tokens of a running answer.
    ///
    /// More finishes long prompts sooner, fewer keeps running answers steady.
    /// At least 3.
    #[arg(long, value_name = "TOKENS", default_value_t = 512)]
    pub prompt_step: usize,

    /// Most new tokens that a request may ask for [default: what fits].
    #[arg(long, value_name = "TOKENS")]
    pub max_new_tokens: Option<usize>,

    /// Largest request body in bytes.
    #[arg(long, value_name = "BYTES", default_value_t = 4 << 20)]
    pub max_body: usize,

    /// Jinja file to use as the chat template instead of the checkpoint's.
    #[arg(long, value_name = "FILE")]
    pub chat_template: Option<PathBuf>,

    /// File with the key that clients must send as `Authorization: Bearer KEY`.
    ///
    /// The key can also come from the variable TRANSFORMERS_SERVER_API_KEY.
    /// Without either, everyone who can reach the address can use the server.
    #[arg(long, value_name = "FILE")]
    pub api_key_file: Option<PathBuf>,

    /// Seconds that running answers get to finish after a stop signal.
    #[arg(long, value_name = "SECONDS", default_value_t = 30)]
    pub grace: u64,

    /// Least important messages to log.
    #[arg(long, value_enum, value_name = "LEVEL", default_value_t = LogLevel::Info)]
    pub log: LogLevel,
}

impl Options {
    /// Refuses sizes that are of no use.
    ///
    /// The engine would refuse most of them, too, but only after the weights
    /// were read, and without the name of the flag.
    ///
    /// # Errors
    ///
    /// Returns an error that names the first flag whose value is too small.
    pub fn check(&self) -> Result<(), ServerError> {
        for (flag, value, least) in [
            ("--context", self.context.unwrap_or(1), 1),
            ("--slots", self.slots, 1),
            // A shorter part of a prompt could be a single token.
            ("--prompt-step", self.prompt_step, 3),
            ("--max-new-tokens", self.max_new_tokens.unwrap_or(1), 1),
            ("--max-body", self.max_body, 1),
        ] {
            if value < least {
                return Err(ServerError::Options(format!(
                    "{flag} must be at least {least}"
                )));
            }
        }
        Ok(())
    }

    /// Returns how long running answers get after a stop signal.
    pub const fn grace_period(&self) -> Duration {
        Duration::from_secs(self.grace)
    }
}

/// Precision of the weights and the computation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Precision {
    /// 32 bits, on every backend.
    F32,
    /// 16 bits with a small range; half the memory.
    F16,
    /// 16 bits with the range of 32; not on Metal, nor on NVIDIA GPUs before Ampere.
    Bf16,
    /// As the checkpoint stores it; `bf16` for one in FP8.
    Auto,
}

impl Precision {
    /// Returns the library's name for it.
    pub const fn policy(self) -> DTypePolicy {
        match self {
            Self::F32 => DTypePolicy::Cast(TensorDType::F32),
            Self::F16 => DTypePolicy::Cast(TensorDType::F16),
            Self::Bf16 => DTypePolicy::Cast(TensorDType::BF16),
            Self::Auto => DTypePolicy::Auto,
        }
    }
}

/// Importance of log messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum LogLevel {
    /// Failures only.
    Error,
    /// Also what is probably wrong.
    Warn,
    /// Also every request, without its content.
    Info,
    /// Also details for developers.
    Debug,
}

impl LogLevel {
    /// Returns the logging library's name for it.
    pub const fn filter(self) -> tracing::Level {
        match self {
            Self::Error => tracing::Level::ERROR,
            Self::Warn => tracing::Level::WARN,
            Self::Info => tracing::Level::INFO,
            Self::Debug => tracing::Level::DEBUG,
        }
    }
}

#[cfg(test)]
#[path = "options_tests.rs"]
mod tests;
