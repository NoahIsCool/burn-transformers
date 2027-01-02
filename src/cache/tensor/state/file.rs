//! Saving a decode state to a file and loading it back.
//!
//! The container (header, bounds, atomic replacement) is
//! [`state_file`](crate::cache::state_file); this module decides what a
//! [`TensorDecodeState`] puts into it.
//!
//! # What is stored
//!
//! For every row `b` with `L_b > 0` tokens, and only its used part:
//!
//! * per attention layer and plane, the retained positions
//!   `[L_b - k_b, L_b)` in chronological order as `[heads, k_b, dim]`, with
//!   `k_b = min(L_b, W)` for a ring of width `W` and `k_b = L_b` otherwise;
//! * per recurrent layer, the terminal matrix `[heads, rows, columns]` and
//!   convolution state `[channels, width]`.
//!
//! Names are `main.kv.<group>.<layer>.keys.<row>` (`values`, or `latent` for a
//! latent group) and `main.recurrent.<group>.<layer>.matrix.<row>`
//! (`convolution`); the auxiliary bank's begin with `mtp`. Storage in
//! chronological order is independent of where a ring's slots happen to be;
//! the ring layout itself (mode and width) is part of the geometry.
//!
//! # What must agree
//!
//! A file loads only into a state with the same rows, capacity, cache groups,
//! storage modes, widths, and dtypes ([`StateGeometry`]), written under the
//! same model identity. To continue a saved row elsewhere, load the file into
//! a state of its own geometry and [copy the rows](TensorDecodeState::copy_rows).
//! Staging buffers hold nothing outside a transaction and may differ.
//!
//! # Exactness and atomicity
//!
//! Bytes are stored as they are, so a loaded state continues exactly like the
//! saved one. Loading first reads and validates the whole file into tensors of
//! its own and only then replaces the state's contents; until that point, which
//! cannot fail, the state is unchanged. This needs room for the used part of
//! the cache a second time.

use std::{
    io::{Read, Seek, Write},
    path::Path,
};

use burn::tensor::{BasicOps, Tensor, TensorData, backend::Backend};
use safetensors::Dtype;
use serde::{Deserialize, Serialize};

use crate::cache::lengths::LengthLedger;
use crate::cache::state_file::{
    StateFile, StateFileError, StateFileResult, StoredTensor, header_limit, load_from_path,
    require_equal_geometry, save_atomically, stored_dtype, write_state_file,
};
use crate::cache::tensor::kv::{KvCacheReadSegment, PreparedNativeKvWrite, visible_count};
use crate::cache::tensor::recurrent::PreparedRecurrentStateWrite;

use super::{
    KvCacheStorage, NativeKvCache, RecurrentStateCache, SequenceLengths, StepBank, TensorCacheBank,
    TensorCacheError, TensorDecodeState,
};

/// Name of this state type in the file's description.
const KIND: &str = "tensor-decode-state";

/// Operation named by errors of a load.
const LOAD: &str = "load the state";

/// Everything a receiving state needs to know about a saved one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StateDescription {
    /// Allocation that both states must share.
    geometry: StateGeometry,
    /// Committed tokens of each row in the main bank.
    lengths: Vec<usize>,
    /// Committed tokens of each row in the MTP bank, when there is one.
    mtp_lengths: Option<Vec<usize>>,
}

impl StateDescription {
    /// Returns whether any row of the main bank holds a token.
    pub(crate) fn holds_tokens(&self) -> bool {
        self.lengths.iter().any(|&length| length > 0)
    }
}

/// Rows, capacity, and cache groups of a state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StateGeometry {
    /// Allocated rows.
    rows: usize,
    /// Tokens each row can hold.
    capacity: usize,
    /// Groups of the main bank.
    main: BankGeometry,
    /// Groups of the MTP bank, when there is one.
    mtp: Option<BankGeometry>,
}

/// Cache groups of one bank in model order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BankGeometry {
    /// Attention groups.
    kv: Vec<KvGeometry>,
    /// Recurrent groups.
    recurrent: Vec<RecurrentGeometry>,
}

/// Geometry of one attention group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct KvGeometry {
    /// Layers of the group.
    layers: usize,
    /// Key/value heads, or one for latents.
    heads: usize,
    /// Channels per head, or the latent width.
    width: usize,
    /// Whether the group stores one latent instead of keys and values.
    latent: bool,
    /// Placement of positions in time slots.
    storage: StorageName,
    /// Ring width `W`; absent for full storage.
    window: Option<usize>,
    /// Element type of every plane.
    dtype: Dtype,
}

/// Geometry of one recurrent group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RecurrentGeometry {
    /// Layers of the group.
    layers: usize,
    /// Heads, rows, and columns of a layer's matrices.
    matrix: [usize; 3],
    /// Channels and width of a layer's convolution state.
    convolution: [usize; 2],
    /// Element type of the matrices.
    matrix_dtype: Dtype,
    /// Element type of the convolution states.
    convolution_dtype: Dtype,
}

/// File spelling of a [`KvCacheStorage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum StorageName {
    /// [`KvCacheStorage::Full`].
    Full,
    /// [`KvCacheStorage::SlidingRing`].
    SlidingRing,
    /// [`KvCacheStorage::MirroredSlidingRing`].
    MirroredSlidingRing,
}

impl From<KvCacheStorage> for StorageName {
    /// Names a storage mode.
    fn from(storage: KvCacheStorage) -> Self {
        match storage {
            KvCacheStorage::Full => Self::Full,
            KvCacheStorage::SlidingRing => Self::SlidingRing,
            KvCacheStorage::MirroredSlidingRing => Self::MirroredSlidingRing,
        }
    }
}

/// Cache contents that one stored tensor holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Contents {
    /// One plane of the retained positions of an attention layer's row.
    ///
    /// All planes of a layer's row follow each other in the plan.
    Plane {
        /// Keys or latents (0), or values (1).
        plane: usize,
        /// Planes per layer of this group.
        planes: usize,
        /// First retained position `L_b - k_b`.
        start: usize,
        /// Committed length `L_b`.
        length: usize,
    },
    /// Terminal matrices of a recurrent layer's row; its convolution state follows.
    Matrix,
    /// Convolution state of a recurrent layer's row.
    Convolution,
}

/// Place of one stored tensor in the decode state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Source {
    /// Bank of the group.
    bank: StepBank,
    /// Group within the bank's attention or recurrent groups.
    group: usize,
    /// Layer within the group.
    layer: usize,
    /// Allocated row.
    row: usize,
    /// What the tensor holds.
    contents: Contents,
}

/// The exact tensors of a saved state, in the order they are planned.
#[derive(Debug)]
pub(crate) struct StatePlan {
    /// Names, types, and shapes.
    tensors: Vec<StoredTensor>,
    /// Place of each tensor in the state.
    sources: Vec<Source>,
}

impl StatePlan {
    /// Returns the tensors' names, types, and shapes.
    pub(crate) fn tensors(&self) -> &[StoredTensor] {
        &self.tensors
    }

    /// Plans the tensors of every row of one bank that holds tokens.
    fn add_bank<B: Backend>(
        &mut self,
        bank: StepBank,
        allocation: &TensorCacheBank<B>,
        lengths: &[usize],
    ) {
        let prefix = match bank {
            StepBank::Main => "main",
            StepBank::Mtp => "mtp",
        };
        let used = || {
            let rows = lengths.iter().copied().enumerate();
            rows.filter(|&(_, length)| length > 0)
        };
        for (group, cache) in allocation.native_kv.iter().enumerate() {
            let spec = cache.spec();
            let names: &[&str] = if spec.is_latent() {
                &["latent"]
            } else {
                &["keys", "values"]
            };
            for layer in 0..spec.layers() {
                for (row, length) in used() {
                    let retained = visible_count(length, cache.ring_width());
                    let shape = [spec.key_value_heads(), retained, spec.head_dimension()];
                    for (plane, name) in names.iter().enumerate() {
                        self.tensors.push(StoredTensor::new(
                            format!("{prefix}.kv.{group}.{layer}.{name}.{row}"),
                            spec.dtype(),
                            shape.to_vec(),
                        ));
                        self.sources.push(Source {
                            bank,
                            group,
                            layer,
                            row,
                            contents: Contents::Plane {
                                plane,
                                planes: names.len(),
                                start: length - retained,
                                length,
                            },
                        });
                    }
                }
            }
        }
        for (group, cache) in allocation.recurrent.iter().enumerate() {
            let spec = cache.spec();
            let [_, heads, rows, columns] = spec.matrix_shape(1);
            let [_, channels, width] = spec.convolution_shape(1);
            for layer in 0..spec.layers() {
                for (row, _) in used() {
                    for (name, dtype, shape, contents) in [
                        (
                            "matrix",
                            spec.matrix_dtype(),
                            vec![heads, rows, columns],
                            Contents::Matrix,
                        ),
                        (
                            "convolution",
                            spec.convolution_dtype(),
                            vec![channels, width],
                            Contents::Convolution,
                        ),
                    ] {
                        self.tensors.push(StoredTensor::new(
                            format!("{prefix}.recurrent.{group}.{layer}.{name}.{row}"),
                            dtype,
                            shape,
                        ));
                        self.sources.push(Source {
                            bank,
                            group,
                            layer,
                            row,
                            contents,
                        });
                    }
                }
            }
        }
    }
}

/// Contents of a file on the state's device, validated and ready to be published.
#[derive(Debug)]
pub(crate) struct PreparedLoad<B: Backend> {
    /// Tensors of the main bank.
    main: BankContents<B>,
    /// Lengths of the main bank.
    lengths: LengthLedger,
    /// Tensors and lengths of the MTP bank, when there is one.
    mtp: Option<(BankContents<B>, LengthLedger)>,
}

/// Prepared writes of one bank; each names its group.
#[derive(Debug)]
struct BankContents<B: Backend> {
    /// Rows of attention layers.
    kv: Vec<(usize, PreparedNativeKvWrite<B>)>,
    /// Rows of recurrent layers.
    recurrent: Vec<(usize, PreparedRecurrentStateWrite<B>)>,
}

impl<B: Backend> BankContents<B> {
    /// Creates contents without any row.
    const fn new() -> Self {
        Self {
            kv: Vec::new(),
            recurrent: Vec::new(),
        }
    }
}

impl<B: Backend> TensorDecodeState<B> {
    /// Saves the used part of every row to a SafeTensors file at `path`.
    ///
    /// `identity` names the exact model whose cache this is, for example
    /// repository, revision, and weight format; [`load`](Self::load) requires
    /// the same string. An existing file is replaced only when the new one is
    /// complete.
    ///
    /// The file is as confidential as the text it was computed from, but it
    /// gets the permissions of any new file, even where it replaces one with
    /// stricter permissions.
    ///
    /// ```
    /// use burn::{backend::Flex, tensor::DType};
    /// use transformers::cache::{
    ///     CacheConfig, KvCacheStorage, NativeKvCacheSpec, TensorDecodeState,
    /// };
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let new_state = || -> Result<_, Box<dyn std::error::Error>> {
    ///     let config = CacheConfig::new(2, 128)?;
    ///     let mut state = TensorDecodeState::<Flex>::with_config(config, &Default::default());
    ///     let spec = NativeKvCacheSpec::new(4, 2, 16, KvCacheStorage::Full, DType::F32)?;
    ///     state.main_mut().add_native_kv(spec)?;
    ///     Ok(state)
    /// };
    /// let path = std::env::temp_dir().join(format!("doc-state-{}", std::process::id()));
    /// let state = new_state()?;
    /// state.save(&path, "example/model@main, F32")?;
    ///
    /// let mut restored = new_state()?;
    /// restored.load(&path, "example/model@main, F32")?;
    /// assert_eq!(restored.lengths(), state.lengths());
    /// assert!(restored.load(&path, "example/model@v2, F32").is_err());
    /// # std::fs::remove_file(path)?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error during a transaction, on a narrowed focus, for an
    /// empty identity, for a dtype without a SafeTensors equivalent, and for
    /// any failing file operation.
    pub fn save(&self, path: impl AsRef<Path>, identity: &str) -> Result<(), StateFileError> {
        save_atomically(path.as_ref(), |writer| self.write_to(writer, identity))
    }

    /// Replaces the contents of every row by those saved at `path`.
    ///
    /// The file is not trusted: see [`StateFileError`] for what is rejected.
    /// On error the state is unchanged.
    ///
    /// # Errors
    ///
    /// Returns an error during a transaction, on a narrowed focus, for a file
    /// that another model, geometry, dtype, or format version wrote, and for
    /// unreadable or malformed bytes.
    pub fn load(&mut self, path: impl AsRef<Path>, identity: &str) -> Result<(), StateFileError> {
        load_from_path(path.as_ref(), |file| self.read_from(file, identity))
    }

    /// Writes the bytes of [`save`](Self::save) to any writer.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`save`](Self::save); the bytes written before an
    /// error are useless.
    pub fn write_to(&self, writer: impl Write, identity: &str) -> Result<(), StateFileError> {
        let description = self.describe()?;
        let plan = self.plan_file(&description);
        write_state_file(
            writer,
            KIND,
            identity,
            &description,
            plan.tensors(),
            |index| self.stored_data(&plan, index),
        )
    }

    /// Loads the bytes of [`write_to`](Self::write_to) from any seekable reader.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`load`](Self::load); on error the state is
    /// unchanged.
    pub fn read_from(
        &mut self,
        reader: impl Read + Seek,
        identity: &str,
    ) -> Result<(), StateFileError> {
        let mut file = StateFile::open(reader, KIND, identity, self.header_limit())?;
        let description: StateDescription = file.description()?;
        self.require_loadable(&description)?;
        let plan = self.plan_file(&description);
        file.expect_exactly(plan.tensors())?;
        let prepared = self.prepare_load(&plan, &description, |tensor| file.read(tensor))?;
        self.publish_load(prepared);
        Ok(())
    }

    /// Describes this state's geometry and committed lengths.
    ///
    /// # Errors
    ///
    /// Returns an error when the state is not whole and settled, or has a
    /// dtype that no file can hold.
    pub(crate) fn describe(&self) -> StateFileResult<StateDescription> {
        self.ensure_whole_state("save the state")?;
        Ok(StateDescription {
            geometry: self.geometry()?,
            lengths: self.metadata.lengths().to_vec(),
            mtp_lengths: self
                .mtp_metadata
                .as_ref()
                .map(|metadata| metadata.lengths().to_vec()),
        })
    }

    /// Bounds the header of any file that this state could load.
    pub(crate) fn header_limit(&self) -> u64 {
        let banks = || [Some(&self.main), self.mtp.as_ref()].into_iter().flatten();
        let per_row: usize = banks()
            .map(|bank| {
                let kv = bank.native_kv.iter().map(NativeKvCache::spec);
                let recurrent = bank.recurrent.iter().map(RecurrentStateCache::spec);
                kv.map(|spec| spec.layers() * spec.plane_count())
                    .chain(recurrent.map(|spec| 2 * spec.layers()))
                    .sum::<usize>()
            })
            .sum();
        let groups = banks()
            .map(|bank| bank.native_kv.len() + bank.recurrent.len())
            .sum();
        let rows = self.main.batch_size();
        header_limit(per_row.saturating_mul(rows), rows, groups)
    }

    /// Checks that this state can be replaced by the described one.
    ///
    /// The geometries must be equal and the described lengths representable.
    ///
    /// # Errors
    ///
    /// Returns an error during a transaction or on a narrowed focus, and one
    /// naming the first difference, or the first length that is missing or
    /// exceeds the capacity.
    pub(crate) fn require_loadable(&self, described: &StateDescription) -> StateFileResult<()> {
        self.ensure_whole_state(LOAD)?;
        require_equal_geometry(&self.geometry()?, &described.geometry)?;
        let check = |metadata: &SequenceLengths, lengths: &[usize], bank: &str| {
            metadata
                .plan_replace(lengths, LOAD)
                .map(drop)
                .map_err(|error| {
                    StateFileError::malformed(format!("invalid {bank} lengths: {error}"))
                })
        };
        check(&self.metadata, &described.lengths, "main")?;
        match (&self.mtp_metadata, &described.mtp_lengths) {
            (Some(metadata), Some(lengths)) => check(metadata, lengths, "MTP"),
            (None, None) => Ok(()),
            _ => Err(StateFileError::malformed(
                "MTP lengths must be present exactly when the state has an MTP bank",
            )),
        }
    }

    /// Lists the tensors that a state of this geometry stores for the described lengths.
    pub(crate) fn plan_file(&self, described: &StateDescription) -> StatePlan {
        let mut plan = StatePlan {
            tensors: Vec::new(),
            sources: Vec::new(),
        };
        plan.add_bank(StepBank::Main, &self.main, &described.lengths);
        if let (Some(bank), Some(lengths)) = (&self.mtp, &described.mtp_lengths) {
            plan.add_bank(StepBank::Mtp, bank, lengths);
        }
        plan
    }

    /// Reads the contents of one planned tensor of this state from the device.
    ///
    /// # Errors
    ///
    /// Returns an error when the backend cannot read the tensor.
    pub(crate) fn stored_data(
        &self,
        plan: &StatePlan,
        index: usize,
    ) -> StateFileResult<TensorData> {
        let Source {
            bank,
            group,
            layer,
            row,
            contents,
        } = plan.sources[index];
        let tensor = &plan.tensors[index];
        let bank = self.bank(bank)?;
        match contents {
            Contents::Plane { plane, length, .. } => {
                let group = bank.native_kv(group)?;
                let read = group.read_sequence(layer, row, length)?;
                let slices: Vec<Tensor<B, 4>> = read
                    .segments()
                    .iter()
                    .map(|segment| plane_of(segment, plane).clone())
                    .collect();
                host_data(tensor, Tensor::cat(slices, 2).squeeze_dim::<3>(0))
            }
            Contents::Matrix => {
                let (matrix, _) = bank.recurrent(group)?.batch_state(layer)?;
                host_data(tensor, matrix.clone().narrow(0, row, 1).squeeze_dim::<3>(0))
            }
            Contents::Convolution => {
                let (_, convolution) = bank.recurrent(group)?.batch_state(layer)?;
                host_data(
                    tensor,
                    convolution.clone().narrow(0, row, 1).squeeze_dim::<2>(0),
                )
            }
        }
    }

    /// Uploads every planned tensor and prepares its write; changes nothing.
    ///
    /// `described` must have passed [`require_loadable`](Self::require_loadable)
    /// and `plan` must be [its plan](Self::plan_file).
    ///
    /// # Errors
    ///
    /// Returns the errors of `read` and, for an inconsistent plan, of the cache
    /// groups' own validation.
    pub(crate) fn prepare_load(
        &self,
        plan: &StatePlan,
        described: &StateDescription,
        mut read: impl FnMut(&StoredTensor) -> StateFileResult<TensorData>,
    ) -> StateFileResult<PreparedLoad<B>> {
        let mut main = BankContents::new();
        let mut mtp = BankContents::new();
        // The planes of one layer's row are adjacent, and so are its two recurrent tensors.
        let mut planes: Vec<Tensor<B, 4>> = Vec::with_capacity(2);
        for (tensor, source) in plan.tensors.iter().zip(&plan.sources) {
            let data = read(tensor)?;
            let options = (&self.device, data.dtype);
            let (layer, row) = (source.layer, source.row);
            let bank = self.bank(source.bank)?;
            let contents = match source.bank {
                StepBank::Main => &mut main,
                StepBank::Mtp => &mut mtp,
            };
            match source.contents {
                Contents::Plane {
                    planes: count,
                    start,
                    ..
                } => {
                    planes.push(Tensor::<B, 3>::from_data(data, options).unsqueeze_dim(0));
                    if planes.len() == count {
                        let write = bank.native_kv(source.group)?.prepare_planes_write(
                            layer,
                            row,
                            start,
                            core::mem::take(&mut planes),
                        )?;
                        contents.kv.push((source.group, write));
                    }
                }
                Contents::Matrix => {
                    planes.push(Tensor::<B, 3>::from_data(data, options).unsqueeze_dim(0));
                }
                Contents::Convolution => {
                    let convolution = Tensor::<B, 2>::from_data(data, options).unsqueeze_dim(0);
                    let matrix = planes.pop().ok_or_else(|| {
                        StateFileError::malformed(format!("`{}` has no matrix", tensor.name()))
                    })?;
                    let write = bank.recurrent(source.group)?.prepare_sequence_state(
                        layer,
                        row,
                        matrix,
                        convolution,
                    )?;
                    contents.recurrent.push((source.group, write));
                }
            }
        }
        let ledger = |metadata: &SequenceLengths, lengths: &[usize]| {
            metadata
                .plan_replace(lengths, LOAD)
                .map_err(TensorCacheError::from)
        };
        Ok(PreparedLoad {
            main,
            lengths: ledger(&self.metadata, &described.lengths)?,
            mtp: match (&self.mtp_metadata, &described.mtp_lengths) {
                (Some(metadata), Some(lengths)) => Some((mtp, ledger(metadata, lengths)?)),
                _ => None,
            },
        })
    }

    /// Replaces the state's contents by a load that this state prepared; cannot fail.
    ///
    /// Afterwards the state's bytes are those of a new state that received
    /// only the loaded rows. Outstanding steps and read plans are stale.
    pub(crate) fn publish_load(&mut self, load: PreparedLoad<B>) {
        self.main.replace_contents(load.main);
        self.metadata.publish(load.lengths);
        if let (Some((contents, lengths)), Some(bank), Some(metadata)) =
            (load.mtp, &mut self.mtp, &mut self.mtp_metadata)
        {
            bank.replace_contents(contents);
            metadata.publish(lengths);
        }
        self.versions.bump_all();
        self.sync_history_locks();
    }

    /// Borrows one bank.
    fn bank(&self, bank: StepBank) -> Result<&TensorCacheBank<B>, TensorCacheError> {
        match bank {
            StepBank::Main => Ok(&self.main),
            StepBank::Mtp => self.mtp.as_ref().ok_or(TensorCacheError::MtpNotEnabled),
        }
    }

    /// Describes the allocation of this state.
    fn geometry(&self) -> StateFileResult<StateGeometry> {
        Ok(StateGeometry {
            rows: self.main.batch_size(),
            capacity: self.capacity(),
            main: bank_geometry(&self.main)?,
            mtp: self.mtp.as_ref().map(bank_geometry).transpose()?,
        })
    }
}

impl<B: Backend> TensorCacheBank<B> {
    /// Zeroes every tensor and applies prepared rows.
    fn replace_contents(&mut self, contents: BankContents<B>) {
        self.reset();
        for (group, write) in contents.kv {
            self.native_kv[group].apply_prepared_writes(vec![write]);
        }
        for (group, write) in contents.recurrent {
            self.recurrent[group].apply_prepared_state_writes(vec![write]);
        }
    }
}

/// Describes the cache groups of one bank.
fn bank_geometry<B: Backend>(bank: &TensorCacheBank<B>) -> StateFileResult<BankGeometry> {
    let kv = bank.native_kv.iter().map(|group| {
        let spec = group.spec();
        Ok(KvGeometry {
            layers: spec.layers(),
            heads: spec.key_value_heads(),
            width: spec.head_dimension(),
            latent: spec.is_latent(),
            storage: spec.storage().into(),
            window: group.ring_width(),
            dtype: stored_dtype(spec.dtype())?,
        })
    });
    let recurrent = bank.recurrent.iter().map(|group| {
        let spec = group.spec();
        let [_, matrix @ ..] = spec.matrix_shape(1);
        let [_, convolution @ ..] = spec.convolution_shape(1);
        Ok(RecurrentGeometry {
            layers: spec.layers(),
            matrix,
            convolution,
            matrix_dtype: stored_dtype(spec.matrix_dtype())?,
            convolution_dtype: stored_dtype(spec.convolution_dtype())?,
        })
    });
    Ok(BankGeometry {
        kv: kv.collect::<StateFileResult<_>>()?,
        recurrent: recurrent.collect::<StateFileResult<_>>()?,
    })
}

/// Selects keys (or latents) or values of a chronological slice.
const fn plane_of<B: Backend>(segment: &KvCacheReadSegment<B>, plane: usize) -> &Tensor<B, 4> {
    if plane == 0 {
        segment.keys()
    } else {
        segment.values()
    }
}

/// Transfers one planned tensor to the host.
///
/// # Errors
///
/// Returns an error naming the tensor when the backend cannot read it.
pub(crate) fn host_data<B: Backend, const D: usize, K: BasicOps<B>>(
    planned: &StoredTensor,
    tensor: Tensor<B, D, K>,
) -> StateFileResult<TensorData> {
    tensor
        .try_into_data()
        .map_err(|error| StateFileError::Device {
            tensor: planned.name().to_owned(),
            reason: format!("{error:?}"),
        })
}

#[cfg(test)]
#[path = "file_tests.rs"]
mod tests;
