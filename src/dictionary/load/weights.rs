//! The one path from tensor files into dictionaries.
//!
//! Every format describes its files by an [`Assignment`]: which stored tensor
//! becomes which parameter, and which ones are only needed as numbers while
//! loading. [`install`] then checks names, shapes, and dtypes of *all*
//! tensors before it reads any payload, and streams them into a lazily
//! initialized module one at a time. Nothing in a file is ignored: a tensor
//! without a place is an error.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

use burn::tensor::TensorData;

use crate::{
    Error, Result,
    checkpoint::{
        ArtifactLimits, ArtifactSelection, CheckpointManifest, DTypePolicy, ExpectedTensor,
        LoadOptions, LoadPlan, LocalShardSource, MappingPlan, TensorDType, TensorSink,
        build_load_plan, execute_load_plan,
    },
};

use super::{
    folder_file, npz::NpzArchive, parameters::DictionaryParameterError, settings::artifact,
};

/// Prefix of planned targets that are kept on the host.
const HOST: &str = "host.";
/// Prefix of planned targets that are dropped.
const UNUSED: &str = "unused.";

// Files.

/// One tensor file whose header was checked.
#[derive(Debug)]
pub(super) enum TensorFile {
    /// SafeTensors.
    SafeTensors(
        /// Inventory from the header.
        CheckpointManifest,
    ),
    /// NumPy archive.
    Npz(
        /// Inventory and the open file.
        NpzArchive,
    ),
}

impl TensorFile {
    /// Reads the header of the SafeTensors file `name` in `folder`.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing, malformed, or oversized file, and for
    /// a link that leads out of the folder.
    pub(super) fn safetensors(folder: &Path, name: &str, limits: &ArtifactLimits) -> Result<Self> {
        folder_file(folder, name)?;
        let folder = std::path::absolute(folder).map_err(|source| Error::io(folder, source))?;
        let root = containing_root(&folder);
        let path = folder.join(name);
        let relative = path
            .strip_prefix(root)
            .ok()
            .and_then(Path::to_str)
            .ok_or_else(|| artifact(&path, "the path is not UTF-8 text"))?;
        let options = LoadOptions {
            artifact: ArtifactSelection::Single(relative.to_owned()),
            limits: limits.clone(),
            ..LoadOptions::default()
        };
        Ok(Self::SafeTensors(CheckpointManifest::discover(
            root, &options,
        )?))
    }

    /// Reads the directory and the array headers of a NumPy archive.
    ///
    /// # Errors
    ///
    /// As [`NpzArchive::open`].
    pub(super) fn npz(path: &Path, limits: &ArtifactLimits) -> Result<Self> {
        NpzArchive::open(path, limits).map(Self::Npz)
    }

    /// Inventory of all tensors.
    const fn manifest(&self) -> &CheckpointManifest {
        match self {
            Self::SafeTensors(manifest) => manifest,
            Self::Npz(archive) => archive.manifest(),
        }
    }

    /// The file, for messages.
    fn path(&self) -> PathBuf {
        let manifest = self.manifest();
        let shard = manifest.shards.first();
        shard.map_or_else(|| manifest.root.clone(), |shard| shard.path.clone())
    }

    /// Error about this file.
    pub(super) fn error(&self, reason: impl Into<String>) -> Error {
        artifact(&self.path(), reason)
    }

    /// Whether a tensor is stored.
    pub(super) fn contains(&self, name: &str) -> bool {
        self.manifest().tensors.contains_key(name)
    }

    /// Extents of a stored tensor with `D` axes.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is missing or has another number of
    /// axes.
    pub(super) fn dims<const D: usize>(&self, name: &str) -> Result<[usize; D]> {
        let tensor = self
            .manifest()
            .tensor(name)
            .ok_or_else(|| self.error(format!("tensor `{name}` is missing")))?;
        let dims: Option<Vec<_>> = tensor
            .shape
            .iter()
            .map(|extent| usize::try_from(*extent).ok())
            .collect();
        dims.and_then(|dims| dims.try_into().ok()).ok_or_else(|| {
            self.error(format!(
                "tensor `{name}` must have {D} axes, found shape {:?}",
                tensor.shape
            ))
        })
    }

    /// Checks that exactly the tensors `wanted` are stored.
    fn require_names(&self, wanted: &BTreeSet<String>) -> Result<()> {
        let stored = &self.manifest().tensors;
        let missing = quoted(wanted.iter().filter(|name| !stored.contains_key(*name)));
        let unknown = quoted(stored.keys().filter(|name| !wanted.contains(*name)));
        let problems: Vec<_> = [
            missing.map(|names| format!("missing tensors {names}")),
            unknown.map(|names| format!("unknown tensors {names}")),
        ]
        .into_iter()
        .flatten()
        .collect();
        if problems.is_empty() {
            return Ok(());
        }
        Err(self.error(problems.join("; ")))
    }
}

/// Names in backquotes, or `None` if there are none.
fn quoted<'a>(names: impl Iterator<Item = &'a String>) -> Option<String> {
    let names: Vec<_> = names.map(|name| format!("`{name}`")).collect();
    (!names.is_empty()).then(|| names.join(", "))
}

/// Directory that a file of `folder` must stay inside after resolving links.
///
/// Usually that is the folder itself. The Hugging Face cache, however, stores
/// `models--ORGANIZATION--NAME/snapshots/REVISION/…` as links into
/// `models--ORGANIZATION--NAME/blobs`, so there it is the repository's cache
/// directory.
fn containing_root(folder: &Path) -> &Path {
    folder
        .ancestors()
        .find(|ancestor| {
            let name = ancestor.file_name().and_then(|name| name.to_str());
            name.is_some_and(|name| name.starts_with("models--")) && ancestor.join("blobs").is_dir()
        })
        .unwrap_or(folder)
}

// Assignment.

/// Where every tensor of one file goes.
#[derive(Debug, Default)]
pub(super) struct Assignment {
    /// Stored names in use.
    sources: BTreeSet<String>,
    /// Parameters that this file provides.
    parameters: BTreeSet<String>,
    /// The same assignment for the planner.
    mapping: MappingPlan,
    /// Planned targets that are not parameters.
    auxiliary: Vec<ExpectedTensor>,
}

impl Assignment {
    /// Records that `source` provides the parameter `target`.
    fn provide(&mut self, source: &str, target: &str) {
        self.sources.insert(source.to_owned());
        self.parameters.insert(target.to_owned());
    }

    /// Installs `source` as it is.
    pub(super) fn copy(&mut self, source: &str, target: &str) {
        self.provide(source, target);
        self.mapping.map(source, target);
    }

    /// Installs the transpose of the matrix `source`.
    pub(super) fn transpose(&mut self, source: &str, target: &str) {
        self.provide(source, target);
        self.mapping.transpose_2d(source, target);
    }

    /// Installs `source[:, skipped.., :]` and drops the rest of the tensor.
    ///
    /// `shape` is the shape of the complete tensor.
    pub(super) fn copy_tail(
        &mut self,
        source: &str,
        target: &str,
        shape: [usize; 3],
        skipped: usize,
    ) {
        if skipped == 0 {
            return self.copy(source, target);
        }
        self.provide(source, target);
        let [first, second, third] = shape.map(|extent| extent as u64);
        let skipped = skipped as u64;
        let unused = format!("{UNUSED}{source}");
        self.auxiliary
            .push(ExpectedTensor::new(&unused, [first, skipped, third]));
        self.mapping.split(
            source,
            1,
            [
                (unused, skipped),
                (target.to_owned(), second.saturating_sub(skipped)),
            ],
        );
    }

    /// Reads `source`, which must have the given shape, to the host.
    pub(super) fn read<const D: usize>(&mut self, source: &str, shape: [usize; D]) {
        let target = format!("{HOST}{source}");
        self.mapping.map(source, &target);
        self.sources.insert(source.to_owned());
        let shape = shape.map(|extent| extent as u64);
        self.auxiliary.push(ExpectedTensor::new(target, shape));
    }
}

/// Values of the tensors that were read to the host, by stored name.
#[derive(Debug, Default)]
pub(super) struct HostTensors(
    /// Elements in row-major order.
    BTreeMap<String, Vec<f64>>,
);

impl HostTensors {
    /// Takes a tensor, if the assignment asked for it.
    pub(super) fn take(&mut self, name: &str) -> Option<Vec<f64>> {
        self.0.remove(name)
    }
}

// Installation.

/// Loads all `files` into `module` and the host.
///
/// `expected` lists the parameters of `module` that the files must provide,
/// and `dtype` decides about conversions.
///
/// # Errors
///
/// Returns an error for a missing or unassigned tensor, another shape,
/// parameters that would have different dtypes, and corrupt data. Everything
/// but the last is found before the first tensor is read.
pub(super) fn install<S: TensorSink<Error = DictionaryParameterError>>(
    files: Vec<(TensorFile, Assignment)>,
    expected: Vec<ExpectedTensor>,
    dtype: DTypePolicy,
    limits: &ArtifactLimits,
    module: &mut S,
) -> Result<HostTensors> {
    let options = LoadOptions {
        dtype_policy: dtype,
        limits: limits.clone(),
        ..LoadOptions::default()
    };
    let mut remaining = expected;
    let mut plans = Vec::with_capacity(files.len());
    for (file, assignment) in files {
        file.require_names(&assignment.sources)?;
        let (mut provided, rest): (Vec<_>, _) = remaining
            .into_iter()
            .partition(|tensor| assignment.parameters.contains(&tensor.name));
        remaining = rest;
        provided.extend(assignment.auxiliary);
        let plan = build_load_plan(file.manifest(), &provided, &assignment.mapping, &options)?;
        plans.push((file, plan));
    }
    if let Some(tensor) = remaining.first() {
        return Err(Error::configuration(
            "dictionary.parameters",
            format!("the files provide no `{}`", tensor.name),
        ));
    }
    require_one_float_dtype(&plans)?;
    #[cfg(test)]
    super::test_support::stop_if_only_checking()?;
    let mut sink = Sink {
        module,
        host: HostTensors::default(),
    };
    for (file, plan) in plans {
        match file {
            TensorFile::SafeTensors(manifest) => {
                execute_load_plan(&plan, &mut LocalShardSource::new(&manifest), &mut sink)
            }
            TensorFile::Npz(mut archive) => execute_load_plan(&plan, &mut archive, &mut sink),
        }
        .map_err(Error::checkpoint_execution)?;
    }
    Ok(sink.host)
}

/// Checks that all parameters will have one dtype that Burn can compute in.
///
/// Mixed dtypes would fail in the first matrix product, with a panic instead
/// of an explanation.
fn require_one_float_dtype(plans: &[(TensorFile, LoadPlan)]) -> Result<()> {
    let mut first: Option<(&str, TensorDType)> = None;
    for (file, plan) in plans {
        let parameters = plan.tensors.iter().filter(|tensor| {
            !tensor.target.starts_with(HOST) && !tensor.target.starts_with(UNUSED)
        });
        for tensor in parameters {
            let (source, dtype) = (tensor.sources[0].name.as_str(), tensor.dtype);
            if !dtype.is_castable_float() {
                return Err(file.error(format!(
                    "tensor `{source}` has dtype {dtype}; dictionaries need F16, BF16, F32, or F64"
                )));
            }
            let (other, common) = *first.get_or_insert((source, dtype));
            if dtype != common {
                return Err(file.error(format!(
                    "tensor `{source}` has dtype {dtype}, but `{other}` has {common}; choose one for all with `DTypePolicy::Cast`"
                )));
            }
        }
    }
    Ok(())
}

/// Splits planned tensors between a module and the host.
struct Sink<'a, S> {
    /// Receives parameters.
    module: &'a mut S,
    /// Receives numbers that a loader needs itself.
    host: HostTensors,
}

impl<S: TensorSink<Error = DictionaryParameterError>> TensorSink for Sink<'_, S> {
    /// Error of the module.
    type Error = DictionaryParameterError;

    /// Installs a parameter, keeps a host tensor, or drops an unused one.
    fn write_tensor(
        &mut self,
        target: &str,
        data: TensorData,
    ) -> std::result::Result<(), Self::Error> {
        if let Some(name) = target.strip_prefix(HOST) {
            self.host.0.insert(name.to_owned(), data.iter().collect());
            return Ok(());
        }
        if target.starts_with(UNUSED) {
            return Ok(());
        }
        self.module.write_tensor(target, data)
    }

    /// Passes an alias on; no format defines one.
    fn alias_tensor(
        &mut self,
        target: &str,
        source_target: &str,
    ) -> std::result::Result<(), Self::Error> {
        self.module.alias_tensor(target, source_target)
    }
}

#[cfg(test)]
#[path = "weights_tests.rs"]
mod tests;
