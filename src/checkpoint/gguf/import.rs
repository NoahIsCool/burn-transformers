//! Translation of a GGUF model back to the checkpoint that it was made from.
//!
//! [`GgufImport`] applies the rules of the model's architecture
//! (`architecture.rs`) to every stored tensor and collects, for each original
//! tensor, where its elements are. The result has the form of an ordinary
//! checkpoint inventory: original names, shapes, and dtypes. A family's strict
//! load plan therefore checks an import exactly as it checks a SafeTensors
//! checkpoint, and a missing or additional tensor is an error either way.
//!
//! # What the import checks itself
//!
//! Every stored tensor either has a rule, whose pieces cover all of it, or
//! keeps its GGUF name, which no family expects. The pieces that make up an
//! original tensor agree on its shape, lie inside it, start at different
//! places, and together have as many elements as it.
//!
//! # Dtypes
//!
//! An original tensor whose parts are all stored as the same plain
//! floating-point type keeps that dtype. Everything else is decoded to F32,
//! which holds the values of every block type exactly.

use std::{
    collections::{BTreeMap, BTreeSet, btree_map::Entry},
    fmt,
    path::{Path, PathBuf},
    sync::Arc,
};

use serde_json::{Map, Value, json};

use super::{
    GgufError, GgufModel, GgufTensor, GgufTensorType,
    architecture::{Architecture, Configured, Fields, Geometry, Piece, Stored, ValueChange},
    model::FileIdentity,
    placement::Placement,
    vocabulary::{Vocabulary, unread},
};
use crate::checkpoint::{
    ArtifactLimits, ArtifactSource, CheckpointError, CheckpointManifest, GgufRecord,
    GgufStorageRecord, Result, ShardInventory, TensorDType, TensorInventory,
};

/// Version of ggml's block layouts (`GGML_QNT_VERSION`).
const BLOCK_LAYOUT_VERSION: u64 = 2;

/// Largest number of original tensors of an import, whatever the caller allows.
///
/// A mixture stores one tensor for all experts of a block, and an expert may
/// take a few bytes of it. The original has tensors of its own for every
/// expert, and their names, shapes, and origins take about 1 kB each. Without
/// this bound a file of 100 MB could make the import use 10 GB. For
/// comparison, Kimi K2 has 384 experts of three matrices in each of 60 blocks,
/// which are 69,120 tensors.
const MAX_ORIGINAL_TENSORS: usize = 1 << 18;

/// Beginnings of entries that change what a model computes, whatever its
/// architecture, and what they describe.
const GLOBAL_FEATURES: [(&str, &str); 4] = [
    ("adapter.", "an adapter instead of a complete model"),
    (
        "prism.hadamard.",
        "weights that are multiplied by a Hadamard matrix",
    ),
    ("xielu.", "the xIELU activation"),
    ("lilicorr.", "a corrector for drafted tokens"),
];

/// Entries outside the architecture's own that are read for the file and the model.
const GLOBAL_USED: [&str; 7] = [
    "general.alignment",
    "general.architecture",
    "general.quantization_version",
    "general.type",
    "split.count",
    "split.no",
    "split.tensors.count",
];

/// Beginnings of the entries that are reported elsewhere if nothing reads them:
/// the defaults for sampling with those defaults, and the tokenizer's by
/// [`unread`].
const REPORTED_ELSEWHERE: [&str; 2] = ["general.sampling.", "tokenizer."];

/// A GGUF model in the form of the checkpoint that it was converted from.
///
/// Discovery stores it in [`ArtifactSource::Gguf`]. It holds the model's
/// configuration, which the file states as metadata, and knows how to assemble
/// each original tensor; [`crate::checkpoint::LocalShardSource`] reads them.
///
/// ```no_run
/// use transformers::checkpoint::{ArtifactLimits, gguf::{GgufImport, GgufModel}};
///
/// let limits = ArtifactLimits::default();
/// let model = GgufModel::open("model-Q4_K_M.gguf", &limits)?;
/// let import = GgufImport::new(&model, &limits)?;
/// println!("{}", import.config_json());
/// for (tensor, kind) in import.stored_tensors("model.layers.0.self_attn.q_proj.weight") {
///     println!("{tensor} is stored as {kind}");
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, PartialEq, Eq)]
pub struct GgufImport {
    /// Canonical folder that contains the files.
    root: PathBuf,
    /// Files in part order.
    files: Vec<FileIdentity>,
    /// Text of the model's `config.json`.
    config: String,
    /// Origin and storage of the weights.
    record: GgufRecord,
    /// Names of the stored tensors, which [`Part::stored`] indexes.
    stored: Vec<String>,
    /// How to assemble each original tensor.
    recipes: BTreeMap<String, Recipe>,
}

impl fmt::Debug for GgufImport {
    /// Summarizes the import instead of listing every tensor.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GgufImport")
            .field("root", &self.root)
            .field("record", &self.record)
            .field("tensors", &self.recipes.len())
            .finish_non_exhaustive()
    }
}

/// How one original tensor is assembled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Recipe {
    /// Row-major shape.
    pub(super) shape: Vec<u64>,
    /// Dtype in which it is served.
    pub(super) dtype: TensorDType,
    /// Change of the values that has to be undone.
    pub(super) change: ValueChange,
    /// Runs of blocks that contain its elements.
    pub(super) parts: Vec<Part>,
}

/// A run of blocks in a file and where its elements belong.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Part {
    /// Index of the stored tensor's name.
    pub(super) stored: usize,
    /// Index of the file.
    pub(super) file: usize,
    /// Position of the first block in the file.
    pub(super) position: u64,
    /// Type of the blocks.
    pub(super) tensor_type: GgufTensorType,
    /// Where the elements belong in the original tensor.
    pub(super) placement: Placement,
}

impl GgufImport {
    /// Translates the headers of `model`.
    ///
    /// Payloads are read only where a setting of the configuration is stored
    /// as a tensor, such as the frequencies of Llama 3's rotary embedding.
    ///
    /// # Errors
    ///
    /// Returns [`CheckpointError::Gguf`] when the architecture has no import
    /// rules, when the file states something that the family here cannot
    /// represent, or when metadata and tensors contradict each other.
    pub fn new(model: &GgufModel, limits: &ArtifactLimits) -> Result<Self> {
        let architecture = architecture(model)?;
        let mut unused = check_global_entries(model, architecture)?;
        let mut fields = Fields::new(model, architecture.name);
        let Configured {
            mut config,
            geometry,
        } = (architecture.configure)(&mut fields)?;
        let remarks = fields.finish()?;
        unused.extend(remarks.unused);
        let max_tensors = limits.max_tensors.min(MAX_ORIGINAL_TENSORS);
        check_count(geometry.experts, max_tensors)?;
        let vocabulary = Vocabulary::read(model)?;
        unused.extend(unread(model, vocabulary.as_ref()));
        unused.sort();
        add_token_ids(vocabulary, &mut config)?;
        let config = Value::Object(config);

        let mut assembly = Assembly {
            model,
            architecture,
            geometry,
            max_tensors,
            stored: Vec::new(),
            recipes: BTreeMap::new(),
            storage: BTreeMap::new(),
        };
        for (index, file) in model.files().iter().enumerate() {
            for tensor in file.header().tensors() {
                assembly.add(index, tensor)?;
            }
        }
        assembly.finish()?;

        let storage: Vec<_> = assembly
            .storage
            .iter()
            .map(|(kind, &(tensors, bytes, _))| GgufStorageRecord {
                tensor_type: kind.name().into(),
                tensors,
                bytes,
            })
            .collect();
        Ok(Self {
            root: model.root().to_path_buf(),
            files: model
                .files()
                .iter()
                .map(|file| file.identity.clone())
                .collect(),
            config: config.to_string(),
            record: GgufRecord {
                files: model
                    .files()
                    .iter()
                    .map(|file| file.relative_path().to_owned())
                    .collect(),
                version: model.files()[0].header().version(),
                architecture: architecture.name.into(),
                storage,
                weight_dtype: assembly.weight_dtype(),
                assumed: with_values(remarks.assumed, &config),
                unused_metadata: unused,
            },
            stored: assembly.stored,
            recipes: assembly.recipes,
        })
    }

    /// Returns the model's configuration as the text of a `config.json`.
    ///
    /// It has the form that Hugging Face publishes for the family, so the
    /// family's configuration type parses it.
    #[must_use]
    pub fn config_json(&self) -> &str {
        &self.config
    }

    /// Returns the origin of the weights and the types in which they are stored.
    #[must_use]
    pub const fn record(&self) -> &GgufRecord {
        &self.record
    }

    /// Lists the stored tensors that make up an original one, with their types.
    ///
    /// The list is empty when the model has no original tensor of that name.
    #[must_use]
    pub fn stored_tensors(&self, original: &str) -> Vec<(&str, GgufTensorType)> {
        self.recipes
            .get(original)
            .into_iter()
            .flat_map(|recipe| &recipe.parts)
            .map(|part| (self.stored[part.stored].as_str(), part.tensor_type))
            .collect()
    }

    /// Returns the canonical folder that contains the files.
    pub(super) fn root(&self) -> &Path {
        &self.root
    }

    /// Returns the files in part order.
    pub(super) fn files(&self) -> &[FileIdentity] {
        &self.files
    }

    /// Returns the name of a stored tensor.
    pub(super) fn stored_name(&self, part: &Part) -> &str {
        &self.stored[part.stored]
    }

    /// Returns how an original tensor is assembled.
    pub(super) fn recipe(&self, original: &str) -> Option<&Recipe> {
        self.recipes.get(original)
    }

    /// Describes the single tensor `original` of `model` without any rules.
    #[cfg(test)]
    pub(super) fn from_parts(model: &GgufModel, recipe: Recipe, part: Part) -> Self {
        let file = &model.files()[0];
        Self {
            root: model.root().to_path_buf(),
            files: vec![file.identity.clone()],
            config: String::new(),
            record: GgufRecord {
                files: vec![file.relative_path().to_owned()],
                version: file.header().version(),
                architecture: String::new(),
                storage: Vec::new(),
                weight_dtype: recipe.dtype,
                assumed: BTreeMap::new(),
                unused_metadata: Vec::new(),
            },
            stored: vec!["stored".to_owned()],
            recipes: BTreeMap::from([(
                "original".to_owned(),
                Recipe {
                    parts: vec![part],
                    ..recipe
                },
            )]),
        }
    }
}

/// Looks up the settings at the given paths of a configuration.
///
/// A path is a list of names joined by dots. A setting that the configuration
/// does not have is `null`, which is how a `config.json` spells an unset one.
fn with_values(paths: BTreeSet<String>, config: &Value) -> BTreeMap<String, Value> {
    let value = |path: &str| {
        let mut names = path.split('.');
        names.try_fold(config, |object, name| object.get(name))
    };
    paths
        .into_iter()
        .map(|path| {
            let value = value(&path).cloned().unwrap_or_default();
            (path, value)
        })
        .collect()
}

/// Refuses a number of original tensors that is too large.
fn check_count(tensors: u64, limit: usize) -> Result<()> {
    if tensors > limit as u64 {
        return Err(CheckpointError::LimitExceeded {
            kind: "original tensor",
            actual: tensors,
            limit: limit as u64,
        });
    }
    Ok(())
}

/// Finds the rules for the model's architecture.
fn architecture(model: &GgufModel) -> Result<&'static Architecture> {
    /// Names the architecture.
    const KEY: &str = "general.architecture";
    let value = model.metadata().get(KEY).ok_or_else(|| {
        model.error(GgufError::MissingMetadata {
            key: KEY.to_owned(),
        })
    })?;
    let name = value.as_str().ok_or_else(|| {
        model.error(GgufError::MetadataType {
            key: KEY.to_owned(),
            expected: "a UTF-8 string",
            found: value.value_type(),
        })
    })?;
    Architecture::named(name).ok_or_else(|| {
        model.error(GgufError::UnsupportedArchitecture {
            architecture: name.to_owned(),
            supported: Architecture::names(),
        })
    })
}

/// Checks the entries outside the architecture's own and returns the unused ones.
fn check_global_entries(model: &GgufModel, architecture: &Architecture) -> Result<Vec<String>> {
    /// Says whether the file is a model, an adapter, or something else.
    const KIND: &str = "general.type";
    /// Version of the block layouts.
    const LAYOUT: &str = "general.quantization_version";
    let unsupported = |reason: String| {
        model.error(GgufError::UnsupportedFeature {
            architecture: architecture.name.to_owned(),
            reason,
        })
    };
    let own = format!("{}.", architecture.name);
    let mut unused = Vec::new();
    for (key, value) in model.metadata().iter() {
        if let Some((_, feature)) = GLOBAL_FEATURES
            .iter()
            .find(|(prefix, _)| key.starts_with(prefix))
        {
            return Err(unsupported(format!("`{key}` describes {feature}")));
        }
        if key == KIND && value.as_str() != Some("model") {
            return Err(unsupported(format!(
                "`{KIND}` is {value:?}, so the file does not contain a complete model"
            )));
        }
        if key == LAYOUT && value.as_u64() != Some(BLOCK_LAYOUT_VERSION) {
            let blocks = model
                .tensors()
                .any(|tensor| tensor.tensor_type.block_elements() > 1);
            if blocks {
                return Err(unsupported(format!(
                    "`{LAYOUT}` is {value:?}, but this crate decodes the blocks of version \
                     {BLOCK_LAYOUT_VERSION}"
                )));
            }
        }
        let used = key.starts_with(&own)
            || GLOBAL_USED.contains(&key)
            || REPORTED_ELSEWHERE
                .iter()
                .any(|prefix| key.starts_with(prefix));
        if !used {
            unused.push(key.to_owned());
        }
    }
    Ok(unused)
}

/// Adds the special tokens to the configuration.
///
/// Families fill in the numbers of their published models for absent entries,
/// so a token that the file does not name is written as `null`.
fn add_token_ids(vocabulary: Option<Vocabulary>, config: &mut Map<String, Value>) -> Result<()> {
    let (mut beginning, mut ends, mut padding) = (None, Vec::new(), None);
    if let Some(vocabulary) = vocabulary {
        let rows = config.get("vocab_size").and_then(Value::as_u64);
        if rows != Some(vocabulary.len() as u64) {
            let rows = rows.unwrap_or(0);
            return Err(vocabulary.invalid(
                "tokens",
                format!(
                    "it lists {} tokens, but the token embedding has {rows} rows",
                    vocabulary.len()
                ),
            ));
        }
        beginning = vocabulary.beginning()?;
        ends = vocabulary.end_of_generation()?;
        padding = vocabulary.padding()?;
    }
    let ends = match ends[..] {
        [] => Value::Null,
        [only] => json!(only),
        _ => json!(ends),
    };
    config.insert("bos_token_id".into(), json!(beginning));
    config.insert("eos_token_id".into(), ends);
    config.insert("pad_token_id".into(), json!(padding));
    Ok(())
}

/// Applies the rules of an architecture to one stored tensor after another.
struct Assembly<'a> {
    /// Model whose tensors are assigned.
    model: &'a GgufModel,
    /// Rules to apply.
    architecture: &'static Architecture,
    /// Sizes that the rules use.
    geometry: Geometry,
    /// Largest number of original tensors.
    max_tensors: usize,
    /// Names of the tensors seen so far.
    stored: Vec<String>,
    /// Original tensors found so far.
    recipes: BTreeMap<String, Recipe>,
    /// Tensors, bytes, and elements stored in each type.
    storage: BTreeMap<GgufTensorType, (u64, u64, u64)>,
}

impl Assembly<'_> {
    /// Reports a stored tensor that does not fit the model.
    fn invalid(&self, tensor: &str, reason: impl Into<String>) -> CheckpointError {
        self.model.error(GgufError::InvalidTensor {
            tensor: tensor.to_owned(),
            reason: reason.into(),
        })
    }

    /// Assigns the elements of one stored tensor.
    fn add(&mut self, file: usize, tensor: &GgufTensor) -> Result<()> {
        let name = &tensor.name;
        let Some((rule, found)) = self.architecture.rule(&self.geometry, name) else {
            return self.keep(file, tensor);
        };
        if tensor.elements() == 0 {
            return Err(self.invalid(name, "it has no elements"));
        }
        if !tensor.tensor_type.decodes() {
            return Err(self.model.error(GgufError::UnsupportedTensorType {
                tensor: name.clone(),
                tensor_type: tensor.tensor_type,
                supported: GgufTensorType::decodable_names(),
            }));
        }
        let stored = Stored {
            shape: &tensor.shape,
            geometry: &self.geometry,
            original: rule.original,
            found,
        };
        let pieces = (rule.build)(&stored).map_err(|reason| self.invalid(name, reason))?;
        let assigned: u64 = pieces.iter().map(|piece| piece.placement.elements()).sum();
        if !pieces.is_empty() && assigned != tensor.elements() {
            return Err(self.invalid(
                name,
                format!("{assigned} of its {} elements are used", tensor.elements()),
            ));
        }
        let totals = self.storage.entry(tensor.tensor_type).or_default();
        totals.0 += 1;
        totals.1 += tensor.byte_len;
        totals.2 += tensor.elements();
        self.stored.push(name.clone());
        for piece in pieces {
            self.assign(file, tensor, piece)?;
        }
        Ok(())
    }

    /// Lists a tensor without a rule under its own name.
    ///
    /// The strict load plan then reports it. A name that a rule would produce
    /// is refused here, because the plan could not tell the two apart.
    fn keep(&mut self, file: usize, tensor: &GgufTensor) -> Result<()> {
        if self.architecture.produces(&tensor.name) {
            return Err(self.invalid(
                &tensor.name,
                "GGUF files do not store tensors under their original names",
            ));
        }
        let placement = Placement::contiguous(0, tensor.elements())
            .ok_or_else(|| self.invalid(&tensor.name, "it is too large"))?;
        self.stored.push(tensor.name.clone());
        self.assign(
            file,
            tensor,
            Piece {
                name: tensor.name.clone(),
                shape: tensor.shape.clone(),
                change: ValueChange::None,
                begin: 0,
                placement,
            },
        )
    }

    /// Adds one piece of the stored tensor named last to its original tensor.
    fn assign(&mut self, file: usize, tensor: &GgufTensor, piece: Piece) -> Result<()> {
        let kind = tensor.tensor_type;
        let elements = piece.placement.elements();
        let inside = piece
            .begin
            .checked_add(elements)
            .is_some_and(|end| end <= tensor.elements());
        let whole = |position: u64| position.is_multiple_of(kind.block_elements());
        if !inside || !whole(piece.begin) || !whole(elements) {
            return Err(self.invalid(
                &tensor.name,
                format!(
                    "its part for `{}` does not consist of whole {kind} blocks",
                    piece.name
                ),
            ));
        }
        let part = Part {
            stored: self.stored.len() - 1,
            file,
            position: tensor.file_offset + piece.begin / kind.block_elements() * kind.block_bytes(),
            tensor_type: kind,
            placement: piece.placement,
        };
        if !self.recipes.contains_key(&piece.name) {
            check_count(self.recipes.len() as u64 + 1, self.max_tensors)?;
        }
        let conflict = match self.recipes.entry(piece.name) {
            Entry::Vacant(entry) => {
                entry.insert(Recipe {
                    shape: piece.shape,
                    dtype: TensorDType::F32,
                    change: piece.change,
                    parts: vec![part],
                });
                return Ok(());
            }
            Entry::Occupied(mut entry) => {
                let recipe = entry.get_mut();
                let start = part.placement.offset();
                if recipe.shape != piece.shape || recipe.change != piece.change {
                    format!(
                        "it makes `{}` a {:?} tensor, but `{}` a {:?} tensor",
                        entry.key(),
                        piece.shape,
                        self.stored[entry.get().parts[0].stored],
                        entry.get().shape
                    )
                } else if let Some(other) = recipe
                    .parts
                    .iter()
                    .find(|other| other.placement.offset() == start)
                {
                    let other = other.stored;
                    format!(
                        "it contains the same part of `{}` as `{}`",
                        entry.key(),
                        self.stored[other]
                    )
                } else {
                    recipe.parts.push(part);
                    return Ok(());
                }
            }
        };
        Err(self.invalid(&tensor.name, conflict))
    }

    /// Checks that every original tensor is complete and chooses its dtype.
    fn finish(&mut self) -> Result<()> {
        let mut recipes = std::mem::take(&mut self.recipes);
        for (name, recipe) in &mut recipes {
            let elements = recipe
                .shape
                .iter()
                .try_fold(1_u64, |product, &extent| product.checked_mul(extent));
            let covered = recipe
                .parts
                .iter()
                .map(|part| part.placement.elements())
                .sum::<u64>();
            let inside = |elements| {
                recipe
                    .parts
                    .iter()
                    .all(|part| part.placement.end() <= elements)
            };
            if elements != Some(covered) || !inside(covered) {
                return Err(self.invalid(
                    name,
                    format!(
                        "the file contains {covered} elements of this {:?} tensor",
                        recipe.shape
                    ),
                ));
            }
            let mut kinds = recipe
                .parts
                .iter()
                .map(|part| plain_dtype(part.tensor_type));
            let first = kinds.next().flatten();
            if let Some(dtype) = first
                && recipe.change == ValueChange::None
                && kinds.all(|kind| kind == first)
            {
                recipe.dtype = dtype;
            }
        }
        self.recipes = recipes;
        Ok(())
    }

    /// Returns the dtype in which most of the weights are stored, or F32.
    ///
    /// Only a half-precision type that holds more than half of all elements
    /// counts. Blocks are decoded, and F32 is the dtype that keeps their exact
    /// values.
    fn weight_dtype(&self) -> TensorDType {
        let all: u64 = self
            .storage
            .values()
            .map(|&(_, _, elements)| elements)
            .sum();
        self.storage
            .iter()
            .find(|(_, (_, _, elements))| *elements > all / 2)
            .and_then(|(&kind, _)| match kind {
                GgufTensorType::F16 | GgufTensorType::BF16 => plain_dtype(kind),
                _ => None,
            })
            .unwrap_or(TensorDType::F32)
    }
}

/// Returns the dtype of a plain floating-point type.
const fn plain_dtype(kind: GgufTensorType) -> Option<TensorDType> {
    match kind {
        GgufTensorType::F32 => Some(TensorDType::F32),
        GgufTensorType::F16 => Some(TensorDType::F16),
        GgufTensorType::BF16 => Some(TensorDType::BF16),
        GgufTensorType::F64 => Some(TensorDType::F64),
        _ => None,
    }
}

/// Reads the headers of a GGUF model and lists its original tensors.
///
/// The inventory describes the tensors as a SafeTensors checkpoint would: each
/// file is a shard, and the offsets are those that its tensors would have if
/// they were stored one after the other in the served dtypes. They determine
/// the order in which tensors are read, which is that of the file.
pub(crate) fn discover(
    root: &Path,
    relative_path: &str,
    limits: &ArtifactLimits,
) -> Result<CheckpointManifest> {
    let model = GgufModel::open_in(root, relative_path, limits)?;
    let import = GgufImport::new(&model, limits)?;
    let overflow = CheckpointError::ArithmeticOverflow {
        context: "summing the sizes of imported GGUF tensors",
    };

    let mut order: Vec<_> = import.recipes.iter().collect();
    order.sort_by_key(|(_, recipe)| {
        let first = &recipe.parts[0];
        (first.file, first.position)
    });
    let mut shards: Vec<_> = model
        .files()
        .iter()
        .map(|file| ShardInventory {
            relative_path: file.relative_path().to_owned(),
            path: file.path().to_path_buf(),
            file_bytes: file.header().file_bytes(),
            header_bytes: file.header().header_bytes(),
            data_bytes: 0,
            metadata: BTreeMap::new(),
            tensors: BTreeMap::new(),
        })
        .collect();
    let mut tensors = BTreeMap::new();
    let mut tensor_bytes = 0_u64;
    for (name, recipe) in order {
        let shard = &mut shards[recipe.parts[0].file];
        let byte_len = recipe.dtype.tensor_storage_bytes(&recipe.shape)?;
        let (Some(end), Some(total)) = (
            shard.data_bytes.checked_add(byte_len),
            tensor_bytes.checked_add(byte_len),
        ) else {
            return Err(overflow);
        };
        let tensor = TensorInventory {
            name: name.clone(),
            shard: shard.relative_path.clone(),
            shape: recipe.shape.clone(),
            dtype: recipe.dtype,
            data_offsets: [shard.data_bytes, end],
            byte_len,
        };
        (shard.data_bytes, tensor_bytes) = (end, total);
        shard.tensors.insert(name.clone(), tensor.clone());
        tensors.insert(name.clone(), tensor);
    }
    let artifact_bytes = shards
        .iter()
        .try_fold(0_u64, |sum, shard| sum.checked_add(shard.file_bytes))
        .ok_or(overflow)?;
    Ok(CheckpointManifest {
        root: root.to_path_buf(),
        source: ArtifactSource::Gguf {
            relative_path: relative_path.to_owned(),
            import: Arc::new(import),
        },
        shards,
        tensors,
        index_aliases: Vec::new(),
        index_alias_size_accounting: None,
        indexed_tensor_bytes: tensor_bytes,
        tensor_bytes,
        artifact_bytes,
        fp8_block_size: None,
    })
}

#[cfg(test)]
#[path = "import_tests.rs"]
mod tests;
