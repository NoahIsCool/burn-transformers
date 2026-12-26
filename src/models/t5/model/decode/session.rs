//! T5 rows as sessions: copying and saving them together with their source.
//!
//! A row of a [`T5DecodeState`] is more than its decoder self-attention
//! history. Every step also attends over the encoder output that the first
//! prefill bound to the row, through keys and values projected from it once.
//! A copied row therefore takes that source along, and a state file stores it
//! next to the decoder cache.
//!
//! One state binds one rectangle `[batch, source tokens, d_model]`, which
//! gives the rules for copies between two states:
//!
//! * both bound: the source lengths, the presence of a source mask, and the
//!   retained encoder diagnostics must agree, and each copied row replaces the
//!   destination row's source;
//! * only the source state bound: every row must be replaced, because a row
//!   left out would have no encoder output to attend over;
//! * the source state unbound: its rows are empty, so the destination rows
//!   are emptied and keep the source they had, as after
//!   [`clear_rows`](crate::DecodeState::clear_rows).
//!
//! # File contents
//!
//! In addition to the decoder cache (see
//! [`TensorDecodeState::save`](crate::cache::TensorDecodeState::save)):
//! `source.hidden_state` `[batch, S, d_model]`, `source.token_mask`
//! `[batch, S]` as `0`/`1` integers when a mask was given, and for each
//! decoder layer `source.<layer>.keys` and `source.<layer>.values`
//! `[batch, heads, S, d_kv]`. The optional encoder diagnostics (hidden states
//! and attention weights of the encoder's layers), which decoding only echoes
//! back to the caller, are not stored: after a load they are absent.

use std::{
    io::{Read, Seek, Write},
    path::Path,
};

use burn::tensor::{DType, Tensor, TensorData, backend::Backend};
use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    architecture::{EncoderOutput, TokenMask, bool_tensor_from_values},
    cache::{
        RowCopy, StateDescription, StateFileError, host_data,
        state_file::{
            StateFile, StateFileResult, StoredTensor, header_limit, load_from_path,
            save_atomically, write_state_file,
        },
    },
    operations,
};

use super::{T5CrossAttentionCache, T5DecodeState};

/// Name of this state type in the file's description.
const KIND: &str = "t5-decode-state";

/// Everything a receiving state needs to know about a saved one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct T5StateDescription {
    /// Decoder self-attention cache.
    decoder: StateDescription,
    /// Bound encoder output, when a prefill has succeeded.
    source: Option<SourceGeometry>,
}

/// Shape of a bound encoder output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceGeometry {
    /// Source tokens per row, padding included.
    tokens: usize,
    /// Encoder width `d_model`.
    width: usize,
    /// Whether the encoder output came with a token mask.
    masked: bool,
}

/// One stored tensor of the encoder binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceTensor {
    /// Final encoder states.
    HiddenState,
    /// Validity of the source tokens.
    TokenMask,
    /// Projected keys of a decoder layer.
    Keys(
        /// Decoder layer.
        usize,
    ),
    /// Projected values of a decoder layer.
    Values(
        /// Decoder layer.
        usize,
    ),
}

impl<B: Backend> T5DecodeState<B> {
    /// Copies rows with their sources; see the module documentation for the rules.
    pub(super) fn copy_bound_rows(&mut self, source: &Self, copies: &[RowCopy]) -> Result<()> {
        let bound = match (&self.cross, &source.cross) {
            (_, None) => None,
            (Some(own), Some(other)) => {
                if let Some(difference) = own.difference(other) {
                    return Err(Error::Cache(format!(
                        "T5 rows can only be copied between states with equal encoder bindings: {difference}"
                    )));
                }
                None
            }
            (None, Some(other)) => {
                let rows = source_of_every_row(copies, self.tensors.allocated_rows())
                    .ok_or_else(|| {
                        Error::Cache(
                            "copying T5 rows into a state without encoder output must replace every row"
                                .into(),
                        )
                    })?;
                // The shared state reports rows that do not exist.
                let exist = rows
                    .iter()
                    .all(|&row| row < source.tensors.allocated_rows());
                exist.then(|| other.reordered(&rows)).transpose()?
            }
        };
        self.tensors.copy_rows(&source.tensors, copies)?;
        match (&mut self.cross, &source.cross) {
            (Some(own), Some(other)) => own.copy_rows(other, copies),
            (own @ None, _) => *own = bound,
            (Some(_), None) => {}
        }
        Ok(())
    }

    /// Copies rows with their sources inside this state.
    pub(super) fn copy_bound_rows_within(&mut self, copies: &[RowCopy]) -> Result<()> {
        let rows = self.tensors.allocated_rows();
        let mut indices: Vec<usize> = (0..rows).collect();
        for copy in copies {
            if let Some(index) = indices.get_mut(copy.destination()) {
                *index = copy.source();
            }
        }
        // Shortening rows in place leaves every source where it is, and the
        // shared state reports rows that do not exist.
        let moves = indices.iter().enumerate().any(|(row, &from)| row != from);
        let exist = indices.iter().all(|&row| row < rows);
        let moved = match &self.cross {
            Some(cross) if moves && exist => Some(cross.reordered(&indices)?),
            _ => None,
        };
        self.tensors.copy_rows_within(copies)?;
        if moved.is_some() {
            self.cross = moved;
        }
        Ok(())
    }

    /// Saves the decoder cache and the encoder binding to `path`.
    pub(super) fn save_file(&self, path: &Path, identity: &str) -> StateFileResult<()> {
        save_atomically(path, |writer| self.write_file(writer, identity))
    }

    /// Restores the decoder cache and the encoder binding from `path`.
    pub(super) fn load_file(&mut self, path: &Path, identity: &str) -> StateFileResult<()> {
        load_from_path(path, |file| self.read_file(file, identity))
    }

    /// Writes the bytes of a state file.
    fn write_file(&self, writer: impl Write, identity: &str) -> StateFileResult<()> {
        let described = T5StateDescription {
            decoder: self.tensors.describe()?,
            source: self.cross.as_ref().map(T5CrossAttentionCache::geometry),
        };
        let plan = self.tensors.plan_file(&described.decoder);
        let source = self.plan_source(described.source);
        let mut tensors = plan.tensors().to_vec();
        tensors.extend(source.iter().map(|(tensor, _)| tensor.clone()));
        write_state_file(
            writer,
            KIND,
            identity,
            &described,
            &tensors,
            |index| match index.checked_sub(plan.tensors().len()) {
                None => self.tensors.stored_data(&plan, index),
                Some(index) => {
                    let (tensor, contents) = &source[index];
                    let cross = self.cross.as_ref().ok_or_else(|| {
                        StateFileError::malformed("an unbound state has no source tensors")
                    })?;
                    cross.stored_data(tensor, *contents)
                }
            },
        )
    }

    /// Loads the bytes of a state file; on error the state is unchanged.
    fn read_file(&mut self, reader: impl Read + Seek, identity: &str) -> StateFileResult<()> {
        let source_tensors = 2 + 2 * self.self_spec.layers();
        let limit = self
            .tensors
            .header_limit()
            .saturating_add(header_limit(source_tensors, 0, 0));
        let mut file = StateFile::open(reader, KIND, identity, limit)?;
        let described: T5StateDescription = file.description()?;
        self.tensors.require_loadable(&described.decoder)?;
        match described.source {
            Some(source) if source.tokens == 0 || source.width == 0 => {
                return Err(StateFileError::malformed("the encoder output is empty"));
            }
            None if described.decoder.holds_tokens() => {
                return Err(StateFileError::malformed(
                    "a decoder row holds tokens without an encoder output",
                ));
            }
            _ => {}
        }
        let plan = self.tensors.plan_file(&described.decoder);
        let source = self.plan_source(described.source);
        let mut tensors = plan.tensors().to_vec();
        tensors.extend(source.iter().map(|(tensor, _)| tensor.clone()));
        file.expect_exactly(&tensors)?;
        let prepared = self
            .tensors
            .prepare_load(&plan, &described.decoder, |tensor| file.read(tensor))?;
        let cross = self.read_source(&source, |tensor| file.read(tensor))?;
        self.tensors.publish_load(prepared);
        self.cross = cross;
        Ok(())
    }

    /// Lists the tensors of an encoder binding of the given shape.
    fn plan_source(&self, source: Option<SourceGeometry>) -> Vec<(StoredTensor, SourceTensor)> {
        let Some(source) = source else {
            return Vec::new();
        };
        let rows = self.tensors.allocated_rows();
        let spec = self.self_spec;
        let mut tensors = vec![(
            StoredTensor::new(
                "source.hidden_state".into(),
                spec.dtype(),
                vec![rows, source.tokens, source.width],
            ),
            SourceTensor::HiddenState,
        )];
        if source.masked {
            tensors.push((
                StoredTensor::new(
                    "source.token_mask".into(),
                    DType::I32,
                    vec![rows, source.tokens],
                ),
                SourceTensor::TokenMask,
            ));
        }
        let shape = [
            rows,
            spec.key_value_heads(),
            source.tokens,
            spec.head_dimension(),
        ];
        for layer in 0..spec.layers() {
            for (name, contents) in [
                ("keys", SourceTensor::Keys(layer)),
                ("values", SourceTensor::Values(layer)),
            ] {
                tensors.push((
                    StoredTensor::new(
                        format!("source.{layer}.{name}"),
                        spec.dtype(),
                        shape.to_vec(),
                    ),
                    contents,
                ));
            }
        }
        tensors
    }

    /// Uploads the planned tensors of an encoder binding; changes nothing.
    fn read_source(
        &self,
        planned: &[(StoredTensor, SourceTensor)],
        mut read: impl FnMut(&StoredTensor) -> StateFileResult<TensorData>,
    ) -> StateFileResult<Option<T5CrossAttentionCache<B>>> {
        let device = self.tensors.device();
        let mut hidden_state = None;
        let mut token_mask = None;
        let mut keys = Vec::with_capacity(self.self_spec.layers());
        let mut values = Vec::with_capacity(self.self_spec.layers());
        for (tensor, contents) in planned {
            let data = read(tensor)?;
            let options = (device, data.dtype);
            match contents {
                SourceTensor::HiddenState => {
                    hidden_state = Some(Tensor::<B, 3>::from_data(data, options));
                }
                SourceTensor::TokenMask => {
                    token_mask = Some(mask_from_data(tensor, &data, device)?)
                }
                SourceTensor::Keys(_) => keys.push(Tensor::<B, 4>::from_data(data, options)),
                SourceTensor::Values(_) => values.push(Tensor::<B, 4>::from_data(data, options)),
            }
        }
        Ok(hidden_state.map(|hidden_state| T5CrossAttentionCache {
            encoder: EncoderOutput {
                hidden_state,
                token_mask,
                hidden_states: Vec::new(),
                attentions: Vec::new(),
            },
            keys,
            values,
        }))
    }
}

impl<B: Backend> T5CrossAttentionCache<B> {
    /// Describes the shape of this binding.
    fn geometry(&self) -> SourceGeometry {
        let [_, tokens, width] = self.encoder.hidden_state.dims();
        SourceGeometry {
            tokens,
            width,
            masked: self.encoder.token_mask.is_some(),
        }
    }

    /// Returns what keeps rows of `other` from replacing rows of this binding.
    fn difference(&self, other: &Self) -> Option<&'static str> {
        let row = |binding: &Self| {
            let [_, heads, _, width] = binding.keys.first().map_or([0; 4], Tensor::dims);
            (binding.layers(), heads, width)
        };
        let inner = |diagnostics: &[Tensor<B, 4>]| -> Vec<[usize; 3]> {
            let extents = diagnostics.iter().map(Tensor::dims);
            extents.map(|[_, a, b, c]| [a, b, c]).collect()
        };
        let (own, new) = (&self.encoder, &other.encoder);
        if self.source_sequence() != other.source_sequence() {
            Some("the source lengths differ")
        } else if self.geometry() != other.geometry() || row(self) != row(other) {
            Some("the encoder widths, masks, or decoder layers differ")
        } else if own.hidden_state.dtype() != new.hidden_state.dtype()
            || own.hidden_state.device() != new.hidden_state.device()
        {
            Some("the dtypes or devices differ")
        } else if own.hidden_states.len() != new.hidden_states.len()
            || inner(&own.attentions) != inner(&new.attentions)
        {
            Some("only one of them retains encoder diagnostics")
        } else {
            None
        }
    }

    /// Replaces rows by rows of a binding without a [`difference`](Self::difference).
    fn copy_rows(&mut self, other: &Self, copies: &[RowCopy]) {
        let (own, new) = (&mut self.encoder, &other.encoder);
        replace_rows(&mut own.hidden_state, &new.hidden_state, copies);
        if let (Some(mask), Some(other)) = (&mut own.token_mask, &new.token_mask) {
            // Integers instead of Booleans: see `select_bool_tensor`.
            let other = other.as_tensor().clone().int();
            let mut rows = mask.as_tensor().clone().int();
            for copy in copies {
                let row = other.clone().narrow(0, copy.source(), 1);
                let [_, tokens] = row.dims();
                let to = copy.destination();
                rows = rows.slice_assign([to..to + 1, 0..tokens], row);
            }
            *mask = TokenMask::new(rows.bool());
        }
        for (own, new) in own.hidden_states.iter_mut().zip(&new.hidden_states) {
            replace_rows(own, new, copies);
        }
        let planes = own.attentions.iter_mut().zip(&new.attentions);
        let keys = self.keys.iter_mut().zip(&other.keys);
        let values = self.values.iter_mut().zip(&other.values);
        for (own, new) in planes.chain(keys).chain(values) {
            replace_rows(own, new, copies);
        }
    }

    /// Reads one stored tensor from the device.
    fn stored_data(
        &self,
        planned: &StoredTensor,
        contents: SourceTensor,
    ) -> StateFileResult<TensorData> {
        match contents {
            SourceTensor::HiddenState => host_data(planned, self.encoder.hidden_state.clone()),
            SourceTensor::Keys(layer) => host_data(planned, self.keys[layer].clone()),
            SourceTensor::Values(layer) => host_data(planned, self.values[layer].clone()),
            SourceTensor::TokenMask => {
                let mask = self.encoder.token_mask.as_ref().ok_or_else(|| {
                    StateFileError::malformed("an unmasked encoder output has no token mask")
                })?;
                let data = host_data(planned, mask.as_tensor().clone().int())?;
                Ok(data.convert::<i32>())
            }
        }
    }
}

/// Replaces batch rows of `target` by rows of a tensor with the same other extents.
fn replace_rows<B: Backend, const D: usize>(
    target: &mut Tensor<B, D>,
    source: &Tensor<B, D>,
    copies: &[RowCopy],
) {
    for copy in copies {
        let mut region = target.dims().map(|extent| 0..extent);
        region[0] = copy.destination()..copy.destination() + 1;
        let row = source.clone().narrow(0, copy.source(), 1);
        operations::assign_region(target, region, row);
    }
}

/// Returns the source row of each of `rows` destination rows, or `None` when one is not replaced.
fn source_of_every_row(copies: &[RowCopy], rows: usize) -> Option<Vec<usize>> {
    let mut sources = vec![None; rows];
    for copy in copies {
        if let Some(source) = sources.get_mut(copy.destination()) {
            *source = Some(copy.source());
        }
    }
    sources.into_iter().collect()
}

/// Rebuilds a token mask from stored integers, each of which must be 0 or 1.
fn mask_from_data<B: Backend>(
    planned: &StoredTensor,
    data: &TensorData,
    device: &B::Device,
) -> StateFileResult<TokenMask<B>> {
    let invalid = || {
        StateFileError::malformed(format!(
            "tensor `{}` holds values other than 0 and 1",
            planned.name()
        ))
    };
    let values = data.as_slice::<i32>().map_err(|_| invalid())?;
    let values = values
        .iter()
        .map(|value| match value {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid()),
        })
        .collect::<StateFileResult<Vec<bool>>>()?;
    let shape = [data.shape[0], data.shape[1]];
    Ok(TokenMask::new(bool_tensor_from_values(
        values, shape, device,
    )))
}

#[cfg(test)]
#[path = "session_tests.rs"]
mod tests;
