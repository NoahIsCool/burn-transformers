//! Saved state of a projection, compatible with records of Burn's `Linear`.
//!
//! Burn's recorders store a module as nested structs. JSON and named MessagePack
//! write field names; bincode writes values only, so its reader must learn from
//! the values themselves whether an adapter list follows. The stored form is:
//!
//! | projection | `weight.id` | fields |
//! |---|---|---|
//! | plain | parameter id | `weight`, `bias` |
//! | adapted | parameter id, then `+adapters` | `weight`, `bias`, `adapters` |
//!
//! Hence a plain projection is stored byte for byte like Burn's `Linear` by every
//! recorder. Files written with Burn's type load here, and plain files load
//! there. A reader that does not know adapters rejects the marked id (Burn panics
//! with "Invalid id.") rather than silently loading the base weights without them.

use core::{fmt, marker::PhantomData};

use burn::{
    module::Param,
    record::{ParamSerde, PrecisionSettings, Record},
    tensor::{Tensor, backend::Backend},
};
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{Error, MapAccess, SeqAccess, Visitor, value::MapAccessDeserializer},
};

use super::{LowRankRecord, LowRankRecordItem};

/// Suffix of the stored weight id when an adapter list follows the bias.
///
/// Parameter ids are BASE32 text without `+`, so no plain id ends like this.
const ADAPTED_ID_SUFFIX: &str = "+adapters";

/// Record of a [`Projection`](super::Projection), with matrices in their save layout.
///
/// A column-layout weight is stored transposed, `[output, input]`, as Burn's
/// `Linear` stores it. Adapter factors keep their `[input, rank]` and
/// `[rank, output]` orientation.
#[derive(Clone, Debug)]
pub struct ProjectionRecord<B: Backend> {
    /// Saved matrix.
    pub weight: Param<Tensor<B, 2>>,
    /// Saved bias, if the projection has one.
    pub bias: Option<Param<Tensor<B, 1>>>,
    /// Saved adapters, with their multipliers and names, in attachment order.
    pub adapters: Vec<LowRankRecord<B>>,
}

/// Stored bias of a projection record.
type BiasItem<B, S> = <Option<Param<Tensor<B, 1>>> as Record<B>>::Item<S>;

/// Stored weight: Burn's parameter item, whose id also tells whether adapters follow.
#[derive(Clone, Serialize, Deserialize)]
#[serde(bound = "")]
struct WeightItem<B: Backend, S: PrecisionSettings> {
    /// Parameter id, followed by [`ADAPTED_ID_SUFFIX`] in an adapted record.
    id: String,
    /// Matrix in its save layout.
    param: <Tensor<B, 2> as Record<B>>::Item<S>,
}

/// Serialized form of a [`ProjectionRecord`] at precision `S`.
///
/// Without adapters it is stored exactly like the item of Burn's `Linear`, and it
/// also reads such items. With adapters the stored weight id ends in `+adapters`
/// and the adapter list follows the bias, so that readers without adapter support
/// fail instead of ignoring them.
#[derive(Clone, Serialize)]
#[serde(bound = "")]
pub struct ProjectionRecordItem<B: Backend, S: PrecisionSettings> {
    /// Weight with its marked or unmarked id.
    weight: WeightItem<B, S>,
    /// Optional bias.
    bias: BiasItem<B, S>,
    /// Adapters; absent from the stored form when empty.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    adapters: Vec<LowRankRecordItem<B, S>>,
}

impl<B: Backend, S: PrecisionSettings> ProjectionRecordItem<B, S> {
    /// Requires the id's marker and the adapter list to tell the same story.
    fn checked<E: Error>(self) -> Result<Self, E> {
        if self.weight.id.ends_with(ADAPTED_ID_SUFFIX) == self.adapters.is_empty() {
            return Err(E::custom(
                "projection record is damaged: its weight id and its adapter list disagree about attached adapters",
            ));
        }
        Ok(self)
    }
}

/// Named-field form, in which an absent adapter list is visible as such.
#[derive(Deserialize)]
#[serde(bound = "")]
struct NamedFields<B: Backend, S: PrecisionSettings> {
    /// Weight with its marked or unmarked id.
    weight: WeightItem<B, S>,
    /// Optional bias.
    bias: BiasItem<B, S>,
    /// Adapters, empty when the field is absent.
    #[serde(default = "Vec::new")]
    adapters: Vec<LowRankRecordItem<B, S>>,
}

impl<'de, B: Backend, S: PrecisionSettings> Deserialize<'de> for ProjectionRecordItem<B, S> {
    /// Reads either stored form, with or without field names.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_struct(
            "ProjectionRecordItem",
            &["weight", "bias", "adapters"],
            ItemVisitor(PhantomData),
        )
    }
}

/// Reads a stored projection from named fields or from a bare sequence of values.
struct ItemVisitor<B, S>(
    /// Backend and precision of the item to build.
    PhantomData<(B, S)>,
);

impl<'de, B: Backend, S: PrecisionSettings> Visitor<'de> for ItemVisitor<B, S> {
    /// The complete, checked item.
    type Value = ProjectionRecordItem<B, S>;

    /// Describes the expected input for error messages.
    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a projection record: weight, bias and, if marked, adapters")
    }

    /// Reads named fields, of which only `adapters` may be absent.
    fn visit_map<A: MapAccess<'de>>(self, fields: A) -> Result<Self::Value, A::Error> {
        let NamedFields {
            weight,
            bias,
            adapters,
        } = NamedFields::deserialize(MapAccessDeserializer::new(fields))?;
        ProjectionRecordItem {
            weight,
            bias,
            adapters,
        }
        .checked()
    }

    /// Reads bare values: two for a plain record, three for a marked one.
    fn visit_seq<A: SeqAccess<'de>>(self, mut fields: A) -> Result<Self::Value, A::Error> {
        let missing = |index| A::Error::invalid_length(index, &"a complete projection record");
        let weight: WeightItem<B, S> = fields.next_element()?.ok_or_else(|| missing(0))?;
        let bias = fields.next_element()?.ok_or_else(|| missing(1))?;
        // Only a marked record stores a third value. Asking an unmarked one for it
        // would consume the beginning of whatever the file stores next.
        let adapters = if weight.id.ends_with(ADAPTED_ID_SUFFIX) {
            fields.next_element()?.ok_or_else(|| missing(2))?
        } else {
            Vec::new()
        };
        ProjectionRecordItem {
            weight,
            bias,
            adapters,
        }
        .checked()
    }
}

impl<B: Backend> Record<B> for ProjectionRecord<B> {
    /// Stored form, compatible with the item of Burn's `Linear`.
    type Item<S: PrecisionSettings> = ProjectionRecordItem<B, S>;

    /// Converts to the save layout at precision `S`, marking an adapted record's id.
    fn into_item<S: PrecisionSettings>(self) -> Self::Item<S> {
        let (id, weight, mapper) = self.weight.consume();
        let mut id = id.serialize();
        if !self.adapters.is_empty() {
            id.push_str(ADAPTED_ID_SUFFIX);
        }
        ProjectionRecordItem {
            weight: WeightItem {
                id,
                param: Record::<B>::into_item::<S>(mapper.on_save(weight)),
            },
            bias: Record::<B>::into_item::<S>(self.bias),
            adapters: Record::<B>::into_item::<S>(self.adapters),
        }
    }

    /// Uploads the stored values to `device` and removes the marker from the id.
    fn from_item<S: PrecisionSettings>(item: Self::Item<S>, device: &B::Device) -> Self {
        let WeightItem { id, param } = item.weight;
        let id = id.strip_suffix(ADAPTED_ID_SUFFIX).unwrap_or(&id).to_owned();
        Self {
            weight: Record::<B>::from_item::<S>(ParamSerde::new(id, param), device),
            bias: Record::<B>::from_item::<S>(item.bias, device),
            adapters: Record::<B>::from_item::<S>(item.adapters, device),
        }
    }
}

#[cfg(test)]
#[path = "record_tests.rs"]
mod tests;
