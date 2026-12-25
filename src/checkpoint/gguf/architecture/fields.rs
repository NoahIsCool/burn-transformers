//! Accounted access to the metadata of one architecture.
//!
//! Every read marks its key. [`Fields::finish`] then refuses the model if an
//! entry of the architecture was never read, because such an entry describes a
//! feature that the import would otherwise drop.
//!
//! The opposite also occurs: the family has a setting that the file does not
//! state. If the tensors do not reveal it either, the rules name it with
//! [`Fields::assume`], and the report of the import lists it.

use std::collections::BTreeSet;

use crate::checkpoint::{
    CheckpointError, Result,
    gguf::{GgufArray, GgufError, GgufModel, GgufValue},
};

/// Largest count that an entry may state; llama.cpp keeps them in 32 bits.
///
/// Products of two counts and sums of a few such products fit in `u64`.
const MAX_COUNT: u64 = i32::MAX as u64;

/// Entries of any architecture that do not change what the model computes.
///
/// `rope.scaling.finetuned` is a remark about the training and
/// `tensor_data_layout` about the converter's source.
const WITHOUT_EFFECT: [&str; 2] = ["rope.scaling.finetuned", "tensor_data_layout"];

/// What the rules of an architecture noticed besides the configuration.
#[derive(Debug, Default, PartialEq, Eq)]
pub(in crate::checkpoint::gguf) struct Remarks {
    /// Full names of present entries that have no effect.
    pub(in crate::checkpoint::gguf) unused: Vec<String>,
    /// Settings of the configuration that the file leaves open.
    pub(in crate::checkpoint::gguf) assumed: BTreeSet<String>,
}

/// Reads metadata entries `<architecture>.<key>` and facts about tensors.
pub(in crate::checkpoint::gguf) struct Fields<'a> {
    /// Model whose headers are read.
    model: &'a GgufModel,
    /// Prefix of the keys.
    architecture: &'a str,
    /// Keys read so far, without the prefix.
    read: BTreeSet<String>,
    /// Entries without effect and settings that the file leaves open.
    remarks: Remarks,
}

impl<'a> Fields<'a> {
    /// Starts reading the entries of `architecture`.
    pub(in crate::checkpoint::gguf) fn new(model: &'a GgufModel, architecture: &'a str) -> Self {
        Self {
            model,
            architecture,
            read: BTreeSet::new(),
            remarks: Remarks::default(),
        }
    }

    /// Refuses unread entries and returns what else the rules noticed.
    pub(in crate::checkpoint::gguf) fn finish(mut self) -> Result<Remarks> {
        for key in WITHOUT_EFFECT {
            self.without_effect(key);
        }
        let prefix = format!("{}.", self.architecture);
        let unread: Vec<_> = self
            .model
            .metadata()
            .iter()
            .filter(|(key, _)| {
                key.strip_prefix(&prefix)
                    .is_some_and(|key| !self.read.contains(key))
            })
            .map(|(key, _)| format!("`{key}`"))
            .collect();
        if unread.is_empty() {
            return Ok(self.remarks);
        }
        Err(self.unsupported(format!(
            "this crate's model has no counterpart for the metadata {}",
            unread.join(", ")
        )))
    }

    /// Reports a feature that the family cannot represent.
    pub(super) fn unsupported(&self, reason: impl Into<String>) -> CheckpointError {
        self.model.error(GgufError::UnsupportedFeature {
            architecture: self.architecture.to_owned(),
            reason: reason.into(),
        })
    }

    /// Reports a value that contradicts the format or another part of the file.
    pub(super) fn invalid(&self, key: &str, reason: impl Into<String>) -> CheckpointError {
        self.model.error(GgufError::InvalidMetadata {
            key: self.full(key),
            reason: reason.into(),
        })
    }

    /// Returns the complete name of an entry.
    fn full(&self, key: &str) -> String {
        format!("{}.{key}", self.architecture)
    }

    /// Looks up an entry and marks it as read.
    fn value(&mut self, key: &str) -> Option<&'a GgufValue> {
        self.read.insert(key.to_owned());
        self.model.metadata().get(&self.full(key))
    }

    /// Reports an entry of the wrong type.
    fn mismatch(&self, key: &str, expected: &'static str, found: &GgufValue) -> CheckpointError {
        self.model.error(GgufError::MetadataType {
            key: self.full(key),
            expected,
            found: found.value_type(),
        })
    }

    /// Converts a stored integer to a count.
    fn to_count(&self, key: &str, value: &GgufValue) -> Result<u64> {
        /// What the format prescribes for counts.
        const EXPECTED: &str = "a non-negative integer";
        let count = value
            .as_u64()
            .ok_or_else(|| self.mismatch(key, EXPECTED, value))?;
        if count > MAX_COUNT {
            return Err(self.invalid(key, format!("{count} exceeds {MAX_COUNT}")));
        }
        Ok(count)
    }

    /// Marks an entry as read that does not change what the model computes.
    pub(super) fn without_effect(&mut self, key: &str) {
        if self.value(key).is_some() {
            self.remarks.unused.push(self.full(key));
        }
    }

    /// Records that the file does not tell a setting of the original model.
    ///
    /// `setting` is its path in `config.json`, with dots between the names. The
    /// configuration gives it the value with which llama.cpp runs the model.
    /// The report names both, because the original may have another value.
    pub(super) fn assume(&mut self, setting: impl Into<String>) {
        self.remarks.assumed.insert(setting.into());
    }

    /// Returns the value that the file states, or else assumes `default`.
    pub(super) fn or_assume<T>(
        &mut self,
        setting: impl Into<String>,
        stated: Option<T>,
        default: T,
    ) -> T {
        stated.unwrap_or_else(|| {
            self.assume(setting);
            default
        })
    }

    /// Withdraws the assumption about a setting that something else decides.
    pub(super) fn settle(&mut self, setting: &str) {
        self.remarks.assumed.remove(setting);
    }

    /// Reads a count that may be absent.
    pub(super) fn optional_count(&mut self, key: &str) -> Result<Option<u64>> {
        self.value(key)
            .map(|value| self.to_count(key, value))
            .transpose()
    }

    /// Reads a required count.
    pub(super) fn count(&mut self, key: &str) -> Result<u64> {
        let count = self.optional_count(key)?;
        self.required(key, count)
    }

    /// Reports an absent entry that the model needs.
    pub(super) fn required<T>(&self, key: &str, value: Option<T>) -> Result<T> {
        value.ok_or_else(|| {
            self.model.error(GgufError::MissingMetadata {
                key: self.full(key),
            })
        })
    }

    /// Reads a count per block: one number for all, or an array.
    pub(super) fn per_block(&mut self, key: &str, blocks: u64) -> Result<Option<Vec<u64>>> {
        let Some(value) = self.value(key) else {
            return Ok(None);
        };
        let Some(array) = value.as_array() else {
            let count = self.to_count(key, value)?;
            return Ok(Some(vec![count; blocks as usize]));
        };
        self.check_length(key, array, blocks)?;
        array
            .iter()
            .map(|value| self.to_count(key, &value))
            .collect::<Result<_>>()
            .map(Some)
    }

    /// Checks that a per-block array has one element for every block.
    fn check_length(&self, key: &str, array: &GgufArray, blocks: u64) -> Result<()> {
        if array.len() as u64 == blocks {
            return Ok(());
        }
        Err(self.invalid(
            key,
            format!(
                "it has {} elements, but there are {blocks} blocks",
                array.len()
            ),
        ))
    }

    /// Reads a count that must be the same in every block.
    pub(super) fn uniform_count(&mut self, key: &str, blocks: u64) -> Result<Option<u64>> {
        let Some(counts) = self.per_block(key, blocks)? else {
            return Ok(None);
        };
        let first = counts.first().copied().unwrap_or(0);
        if let Some(other) = counts.iter().find(|&&count| count != first) {
            return Err(self.unsupported(format!(
                "`{}` differs between blocks ({first} and {other})",
                self.full(key)
            )));
        }
        Ok(Some(first))
    }

    /// Reads a Boolean per block, where the array may also hold integers.
    pub(super) fn flags(&mut self, key: &str, blocks: u64) -> Result<Option<Vec<bool>>> {
        /// What the converters write.
        const EXPECTED: &str = "an array of Booleans";
        let Some(value) = self.value(key) else {
            return Ok(None);
        };
        let array = value
            .as_array()
            .ok_or_else(|| self.mismatch(key, EXPECTED, value))?;
        self.check_length(key, array, blocks)?;
        array
            .iter()
            .map(|element| {
                element
                    .as_bool()
                    .or_else(|| element.as_u64().map(|number| number != 0))
                    .ok_or_else(|| self.mismatch(key, EXPECTED, value))
            })
            .collect::<Result<_>>()
            .map(Some)
    }

    /// Reads a list of counts of any length.
    pub(super) fn counts(&mut self, key: &str) -> Result<Option<Vec<u64>>> {
        let Some(value) = self.value(key) else {
            return Ok(None);
        };
        let array = value
            .as_array()
            .ok_or_else(|| self.mismatch(key, "an array of integers", value))?;
        array
            .iter()
            .map(|value| self.to_count(key, &value))
            .collect::<Result<_>>()
            .map(Some)
    }

    /// Whether an entry is present and holds an array, without reading it.
    pub(super) fn is_array(&self, key: &str) -> bool {
        self.model
            .metadata()
            .get(&self.full(key))
            .is_some_and(|value| value.as_array().is_some())
    }

    /// Reads a finite number that may be absent.
    ///
    /// F32 entries become the shortest decimal that denotes them, which is the
    /// number that the original configuration states. As in llama.cpp, integers
    /// are errors.
    pub(super) fn optional_number(&mut self, key: &str) -> Result<Option<f64>> {
        let Some(value) = self.value(key) else {
            return Ok(None);
        };
        let number = match value {
            GgufValue::F32(value) => shortest_decimal(*value),
            value => value
                .as_f64()
                .ok_or_else(|| self.mismatch(key, "a floating-point number", value))?,
        };
        if !number.is_finite() {
            return Err(self.invalid(key, "the number is not finite"));
        }
        Ok(Some(number))
    }

    /// Reads a required finite number.
    pub(super) fn number(&mut self, key: &str) -> Result<f64> {
        let number = self.optional_number(key)?;
        self.required(key, number)
    }

    /// Reads a Boolean that may be absent.
    pub(super) fn optional_flag(&mut self, key: &str) -> Result<Option<bool>> {
        self.value(key)
            .map(|value| {
                value
                    .as_bool()
                    .ok_or_else(|| self.mismatch(key, "a Boolean", value))
            })
            .transpose()
    }

    /// Reads a text that may be absent.
    pub(super) fn optional_text(&mut self, key: &str) -> Result<Option<&'a str>> {
        self.value(key)
            .map(|value| {
                value
                    .as_str()
                    .ok_or_else(|| self.mismatch(key, "a UTF-8 string", value))
            })
            .transpose()
    }

    /// Accepts a count only if it is absent or has the one supported value.
    pub(super) fn only_count(&mut self, key: &str, supported: u64, feature: &str) -> Result<()> {
        match self.optional_count(key)? {
            Some(count) if count != supported => {
                Err(self.unsupported(format!("{feature} (`{}` is {count})", self.full(key))))
            }
            _ => Ok(()),
        }
    }

    /// Accepts a number only if it is absent or has the one supported value.
    pub(super) fn only_number(&mut self, key: &str, supported: f64, feature: &str) -> Result<()> {
        match self.optional_number(key)? {
            Some(number) if number != supported => {
                Err(self.unsupported(format!("{feature} (`{}` is {number})", self.full(key))))
            }
            _ => Ok(()),
        }
    }

    /// Whether the file contains a tensor.
    pub(super) fn has(&self, tensor: &str) -> bool {
        self.model.tensor(tensor).is_some()
    }

    /// Returns the row-major shape of a tensor that the model needs.
    pub(super) fn shape(&self, tensor: &str) -> Result<&'a [u64]> {
        self.model
            .tensor(tensor)
            .map(|tensor| &tensor.shape[..])
            .ok_or_else(|| {
                self.model.error(GgufError::InvalidTensor {
                    tensor: tensor.to_owned(),
                    reason: "the file does not contain it".into(),
                })
            })
    }

    /// Reads a small tensor whose values belong in the configuration.
    pub(super) fn values(&self, tensor: &str, elements: u64) -> Result<Vec<f32>> {
        let shape = self.shape(tensor)?;
        if shape != [elements] {
            return Err(self.model.error(GgufError::InvalidTensor {
                tensor: tensor.to_owned(),
                reason: format!("its shape is {shape:?}, expected [{elements}]"),
            }));
        }
        self.model.read_f32(tensor)
    }
}

/// Returns the number with the fewest decimal digits that reads back as `value`.
///
/// A converter rounds `0.00001` to F32. This recovers `0.00001` instead of the
/// F32 value written out in F64.
pub(crate) fn shortest_decimal(value: f32) -> f64 {
    value.to_string().parse().unwrap_or(f64::from(value))
}

#[cfg(test)]
#[path = "fields_tests.rs"]
mod tests;
