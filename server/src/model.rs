//! The model: weights for the engine, and the rest for the API.

use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use burn::tensor::backend::Backend;
use serde_json::Value;
use transformers::{
    AutoCausalLm, AutoLoadOptions, GenerationConfig, LocalTokenizer, ModelSourceMetadata,
    SamplingStrategy,
    checkpoint::{HubCache, LoadOptions},
    serving::DeviceWatch,
};

use crate::{Options, ServerError};

/// Context for models that allow at least this much, unless an option says more.
///
/// The memory of every slot is reserved at the start, and many models allow
/// far more tokens than anyone wants to pay for by default.
const DEFAULT_CONTEXT: usize = 4096;

/// Largest chat template file in bytes, as in the library.
const MAX_TEMPLATE_BYTES: u64 = 16 << 20;

/// What the API needs to know about the loaded model.
#[derive(Debug)]
pub struct Model {
    /// Name in requests and answers.
    pub name: String,
    /// Unix time in seconds at which it was loaded.
    pub created: u64,
    /// Turns text and conversations into tokens and back.
    pub tokenizer: LocalTokenizer,
    /// Settings for requests that bring none.
    pub defaults: GenerationConfig,
    /// Number of token IDs.
    pub vocabulary_size: usize,
    /// Tokens that one answer can use together with its prompt.
    pub context: usize,
    /// Most new tokens that a request may ask for.
    pub max_new_tokens: usize,
}

impl Model {
    /// Returns how many new tokens fit behind a prompt.
    ///
    /// The last new token needs no room, because nothing is computed from it.
    pub fn room(&self, prompt_tokens: usize) -> usize {
        self.context.saturating_add(1).saturating_sub(prompt_tokens)
    }
}

/// Loads the weights and the tokenizer of the model that the options name.
///
/// # Errors
///
/// Returns an error if there is no such model, if it is incomplete or not
/// supported, and for options that do not fit it.
pub fn load<B: Backend>(
    options: &Options,
    device: &B::Device,
) -> Result<(AutoCausalLm<B>, Model), ServerError> {
    let failed = |context: String| move |source| ServerError::Model { context, source };
    let path = locate(&options.model)?;
    let place = path.display();
    // Before the weights, which take long, so that a wrong path is known at once.
    let template = match &options.chat_template {
        Some(path) => Some((path.display(), read_template(path)?)),
        None => None,
    };
    let load_options = AutoLoadOptions {
        checkpoint: LoadOptions {
            dtype_policy: options.dtype.policy(),
            ..LoadOptions::default()
        },
        ..AutoLoadOptions::default()
    };
    let mut watch = DeviceWatch::<B>::start(device);
    let parts = AutoCausalLm::<B>::load_local(&path, &load_options, device)
        .and_then(|model| {
            // A GPU backend does not say by itself that the weights do not fit.
            watch.finish("take in the weights")?;
            Ok(model)
        })
        .map_err(failed(format!("cannot load the model in {place}")))?
        .into_named_parts();
    for (setting, value) in &parts.unsupported_generation_settings {
        tracing::warn!(%setting, %value, "the model's defaults ask for something this server does not do");
    }
    if let Some(gguf) = &parts.load_report.gguf {
        let assumed: Value = gguf.assumed.clone().into_iter().collect();
        tracing::info!(%assumed, "the GGUF file does not state all settings of its model");
    }
    let weights = parts.model;
    let vocabulary_size = weights.config().vocabulary_size();
    let mut tokenizer = parts.tokenizer.ok_or_else(|| {
        ServerError::Options(format!(
            "the model in {place} has no tokenizer (tokenizer.json, or the tokens of a GGUF file)"
        ))
    })?;
    tokenizer
        .validate_model_vocabulary(vocabulary_size)
        .map_err(failed(format!(
            "the tokenizer in {place} does not fit the model"
        )))?;
    if let Some((path, source)) = &template {
        tokenizer
            .set_chat_template("default", source)
            .map_err(failed(format!("cannot use the chat template {path}")))?;
    }
    let maximum = weights.config().maximum_positions();
    let context = options
        .context
        .unwrap_or_else(|| maximum.min(DEFAULT_CONTEXT));
    let model = Model {
        name: options
            .model_name
            .clone()
            .unwrap_or_else(|| default_name(&path, &parts.source)),
        created: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_secs()),
        defaults: with_tokenizer_end(parts.generation_defaults, &tokenizer),
        tokenizer,
        vocabulary_size,
        context,
        max_new_tokens: options.max_new_tokens.unwrap_or(usize::MAX),
    };
    tracing::info!(
        name = model.name,
        revision = parts.source.revision(),
        family = weights.config().model_type(),
        context,
        maximum,
        sampling = model.defaults.strategy == SamplingStrategy::Sample,
        chat = !model.tokenizer.metadata().chat_templates.is_empty(),
        "loaded the model"
    );
    Ok((weights, model))
}

/// Finds the model that the command line names.
///
/// That is a path, or `org/name` or `org/name@revision` in the Hugging Face
/// cache. Whatever exists as a path is not looked up there.
///
/// # Errors
///
/// Returns an error if the model is neither here nor there.
fn locate(model: &Path) -> Result<PathBuf, ServerError> {
    if model.exists() {
        return Ok(model.to_owned());
    }
    let name = model.to_string_lossy();
    let (repository, revision) = match name.split_once('@') {
        Some((repository, revision)) => (repository, Some(revision)),
        None => (&*name, None),
    };
    HubCache::from_env()
        .and_then(|cache| cache.snapshot(repository, revision))
        .map(|snapshot| snapshot.path().to_owned())
        .map_err(|source| ServerError::Model {
            context: format!(
                "there is no file or folder {name}, and no such model in the Hugging Face cache"
            ),
            source,
        })
}

/// Reads a chat template file of a sensible size.
fn read_template(path: &Path) -> Result<String, ServerError> {
    let failed = |source| ServerError::Io {
        context: format!("cannot read the chat template {}", path.display()),
        source,
    };
    if fs::metadata(path).map_err(failed)?.len() > MAX_TEMPLATE_BYTES {
        return Err(ServerError::Options(format!(
            "the chat template {} is larger than {MAX_TEMPLATE_BYTES} bytes",
            path.display()
        )));
    }
    fs::read_to_string(path).map_err(failed)
}

/// Names a model that was loaded from `path`.
///
/// A file names itself, because its folder or repository may hold several
/// variants of the model. The Hugging Face cache names its folders by commits,
/// so there the repository is the name.
fn default_name(path: &Path, source: &ModelSourceMetadata) -> String {
    let name = match source.repository() {
        _ if path.is_file() => path.file_stem(),
        Some(repository) => return repository.to_owned(),
        // The real path has a last part even if the folder was given as `.`.
        None => source.root().file_name(),
    };
    name.map_or_else(
        || "model".into(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// Lets the tokenizer's end-of-sequence token end an answer, too.
///
/// Some checkpoints name only the end of a document in
/// `generation_config.json`, while their chat template ends a turn with the
/// token that the tokenizer calls its end-of-sequence token.
fn with_tokenizer_end(
    mut defaults: GenerationConfig,
    tokenizer: &LocalTokenizer,
) -> GenerationConfig {
    if let Some(end) = &tokenizer.metadata().special_tokens.eos
        && !defaults.eos_token_ids.contains(&end.id)
    {
        defaults.eos_token_ids.push(end.id);
    }
    defaults
}

#[cfg(test)]
#[path = "model_tests.rs"]
mod tests;
