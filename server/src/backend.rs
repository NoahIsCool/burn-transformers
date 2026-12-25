//! Backends of this build, and the start of a model on one of them.
//!
//! Everything that depends on the backend's type is behind [`start`]: the
//! rest of the server sees a [`Client`] and a [`Model`].

use burn::tensor::backend::Backend as BurnBackend;
use clap::ValueEnum;
use transformers::serving::{Engine, EngineConfig};

use crate::{
    Options, ServerError,
    model::{self, Model},
    worker::{self, Client, Worker},
};

#[cfg(not(any(feature = "flex", feature = "metal", feature = "cuda")))]
compile_error!("the server needs at least one backend: enable `flex`, `metal`, or `cuda`");

/// Where a model is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Backend {
    /// NVIDIA GPUs.
    ///
    /// The first visible one is used; `CUDA_VISIBLE_DEVICES` selects another.
    #[cfg(feature = "cuda")]
    Cuda,
    /// Apple GPUs.
    #[cfg(feature = "metal")]
    Metal,
    /// The processor.
    ///
    /// `RAYON_NUM_THREADS` limits the number of threads.
    #[cfg(feature = "flex")]
    Flex,
}

/// Loads the model and starts its engine on the chosen backend.
///
/// # Errors
///
/// Returns an error for a model that cannot be loaded and for options that do
/// not fit it.
pub fn start(options: &Options) -> Result<(Client, Worker, Model), ServerError> {
    // The variants are listed from the fastest to the slowest.
    let backend = options
        .backend
        .or_else(|| Backend::value_variants().first().copied());
    let Some(backend) = backend else {
        return Err(ServerError::Options("this build has no backend".into()));
    };
    tracing::info!(?backend, model = %options.model.display(), "loading the model");
    match backend {
        #[cfg(feature = "cuda")]
        Backend::Cuda => start_on::<burn::backend::Cuda<f32, i32>>(options.clone()),
        #[cfg(feature = "metal")]
        Backend::Metal => start_on::<burn::backend::Metal<f32, i32>>(options.clone()),
        #[cfg(feature = "flex")]
        Backend::Flex => start_on::<burn::backend::Flex<f32, i32>>(options.clone()),
    }
}

/// Loads the model and starts its engine on the default device of `B`.
fn start_on<B: BurnBackend>(options: Options) -> Result<(Client, Worker, Model), ServerError> {
    worker::spawn(move || {
        let device = B::Device::default();
        let (weights, model) = model::load::<B>(&options, &device)?;
        let mut config = EngineConfig::new(model.vocabulary_size, model.context);
        config.slots = options.slots;
        config.spare_rows = options.spare_rows;
        config.queue = options.queue;
        config.prompt_tokens = options.prompt_step;
        let engine = Engine::new(Box::new(weights), config, &device).map_err(|source| {
            // The two numbers that decide how much memory it takes.
            let rows = options.slots.saturating_add(options.spare_rows);
            ServerError::Model {
                context: format!(
                    "cannot create an engine with {rows} rows of {} tokens",
                    model.context
                ),
                source,
            }
        })?;
        Ok((engine, model))
    })
}
