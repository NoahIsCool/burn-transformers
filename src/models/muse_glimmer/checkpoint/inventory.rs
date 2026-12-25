//! Ordered tensor inventory of a Muse-Glimmer checkpoint contract.
//!
//! The contract lists one entry per model parameter, and the loader accepts a
//! checkpoint only if it produces exactly those entries. [`inventory`] decides
//! which entries exist and in which order; [`super`] turns each one into
//! names, a shape, and a mapping.
//!
//! With `L` decoder layers and `b = 1` when the attention projections have
//! biases (else `0`), the list holds
//!
//! ```text
//! embedding + L · (4 norms + 5 projections + 4 b biases + 3 MLP matrices)
//!           + final norm + vocabulary head  =  3 + L (12 + 4 b)
//! ```
//!
//! entries: 627 for the released 52-layer model without biases. A tied model
//! lists its head too, but the entry reads the embedding's storage, so the
//! number of tensors a checkpoint must store is one smaller.
//!
//! # Verified properties
//!
//! Verus checks every function here in place through `verus/deepseek_muse.rs`
//! (see `verus/README.md`): for every depth, bias, and tie, the list is
//! exactly the embedding, each layer's tensors in layer order, the final
//! norm, and the head; its length is the closed form above; no entry occurs
//! twice; and only the head of a tied model reads another entry's storage.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Parameter tensor of one sandwich-normalized decoder layer.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LayerTensor {
    /// Norm before attention.
    InputNorm,
    /// Norm after attention.
    PostAttentionNorm,
    /// Norm before the MLP.
    PreFeedForwardNorm,
    /// Norm after the MLP.
    PostFeedForwardNorm,
    /// Query projection.
    Query,
    /// Key projection.
    Key,
    /// Value projection.
    Value,
    /// Output-gate projection, which never has a bias.
    Gate,
    /// Output projection.
    Output,
    /// Query bias.
    QueryBias,
    /// Key bias.
    KeyBias,
    /// Value bias.
    ValueBias,
    /// Output bias.
    OutputBias,
    /// SwiGLU gate matrix.
    MlpGate,
    /// SwiGLU value matrix.
    MlpUp,
    /// SwiGLU output matrix.
    MlpDown,
}

/// Storage that the vocabulary head reads.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HeadStorage {
    /// The head's own checkpoint tensor.
    Own,
    /// The token embedding of a tied model.
    Embedding,
}

/// One expected model parameter.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Entry {
    /// Token embedding.
    Embedding,
    /// Tensor of a decoder layer.
    Layer(
        /// Layer index.
        usize,
        /// Tensor of that layer.
        LayerTensor,
    ),
    /// Final norm.
    Norm,
    /// Vocabulary head.
    Head(
        /// Storage it reads.
        HeadStorage,
    ),
}

#[cfg(verus_keep_ghost)]
verus! {

/// Tensors of one decoder layer, in contract order.
pub(super) open spec fn layer_tensors(attention_bias: bool) -> Seq<LayerTensor> {
    seq![
        LayerTensor::InputNorm,
        LayerTensor::PostAttentionNorm,
        LayerTensor::PreFeedForwardNorm,
        LayerTensor::PostFeedForwardNorm,
        LayerTensor::Query,
        LayerTensor::Key,
        LayerTensor::Value,
        LayerTensor::Gate,
        LayerTensor::Output,
    ] + (if attention_bias {
        seq![
            LayerTensor::QueryBias,
            LayerTensor::KeyBias,
            LayerTensor::ValueBias,
            LayerTensor::OutputBias,
        ]
    } else {
        Seq::empty()
    }) + seq![LayerTensor::MlpGate, LayerTensor::MlpUp, LayerTensor::MlpDown]
}

/// Entries of the first `layers` decoder layers, in layer order.
pub(super) open spec fn decoder_entries(layers: int, attention_bias: bool) -> Seq<Entry>
    decreases layers,
{
    if layers <= 0 {
        Seq::empty()
    } else {
        decoder_entries(layers - 1, attention_bias) + layer_entries(layers - 1, attention_bias)
    }
}

/// Entries of decoder layer `layer`.
pub(super) open spec fn layer_entries(layer: int, attention_bias: bool) -> Seq<Entry> {
    layer_tensors(attention_bias).map_values(
        |tensor: LayerTensor| Entry::Layer(layer as usize, tensor),
    )
}

/// Storage that the head of a tied or untied model reads.
pub(super) open spec fn head_storage(tied: bool) -> HeadStorage {
    if tied {
        HeadStorage::Embedding
    } else {
        HeadStorage::Own
    }
}

/// The complete contract: embedding, decoder layers, final norm, head.
pub(super) open spec fn contract_entries(
    layers: int,
    attention_bias: bool,
    tied: bool,
) -> Seq<Entry> {
    seq![Entry::Embedding] + decoder_entries(layers, attention_bias) + seq![
        Entry::Norm,
        Entry::Head(head_storage(tied)),
    ]
}

/// Number of tensors of one decoder layer.
pub(super) open spec fn tensors_per_layer(attention_bias: bool) -> int {
    if attention_bias {
        16
    } else {
        12
    }
}

/// The decoder lists its per-layer count once per layer, never an entry
/// twice, and only entries of its own layers.
proof fn lemma_decoder_entries(layers: int, attention_bias: bool)
    requires
        0 <= layers <= usize::MAX,
    ensures
        decoder_entries(layers, attention_bias).len()
            == layers * tensors_per_layer(attention_bias),
        decoder_entries(layers, attention_bias).no_duplicates(),
        forall|i: int| 0 <= i < decoder_entries(layers, attention_bias).len() ==>
            (#[trigger] decoder_entries(layers, attention_bias)[i] matches Entry::Layer(layer, _)
                && layer < layers),
    decreases layers,
{
    if layers > 0 {
        let earlier = decoder_entries(layers - 1, attention_bias);
        let last = layer_entries(layers - 1, attention_bias);
        let all = decoder_entries(layers, attention_bias);
        lemma_decoder_entries(layers - 1, attention_bias);
        assert(last.len() == tensors_per_layer(attention_bias));
        assert(layers * tensors_per_layer(attention_bias) == (layers - 1) * tensors_per_layer(
            attention_bias,
        ) + tensors_per_layer(attention_bias)) by (nonlinear_arith);
        assert(all == earlier + last);
        assert forall|i: int, j: int| 0 <= i < j < all.len() implies all[i] != all[j] by {
            if i >= earlier.len() {
                assert(layer_tensors(attention_bias)[i - earlier.len()] != layer_tensors(
                    attention_bias,
                )[j - earlier.len()]);
            } else if j < earlier.len() {
                assert(earlier[i] != earlier[j]);
            } else {
                assert(all[i] == earlier[i]);
            }
        }
    }
}

} // verus!

/// Appends the tensors of decoder layer `layer` in contract order.
///
/// Proved: appends exactly the four norms, the five projections, the four
/// biases if configured, and the three MLP matrices.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    ensures
        final(entries)@ == old(entries)@ + layer_entries(layer as int, attention_bias),
))]
fn push_layer(entries: &mut Vec<Entry>, layer: usize, attention_bias: bool) {
    #[cfg(verus_keep_ghost)]
    proof_decl! { let ghost before = entries@; }
    entries.push(Entry::Layer(layer, LayerTensor::InputNorm));
    entries.push(Entry::Layer(layer, LayerTensor::PostAttentionNorm));
    entries.push(Entry::Layer(layer, LayerTensor::PreFeedForwardNorm));
    entries.push(Entry::Layer(layer, LayerTensor::PostFeedForwardNorm));
    entries.push(Entry::Layer(layer, LayerTensor::Query));
    entries.push(Entry::Layer(layer, LayerTensor::Key));
    entries.push(Entry::Layer(layer, LayerTensor::Value));
    entries.push(Entry::Layer(layer, LayerTensor::Gate));
    entries.push(Entry::Layer(layer, LayerTensor::Output));
    if attention_bias {
        entries.push(Entry::Layer(layer, LayerTensor::QueryBias));
        entries.push(Entry::Layer(layer, LayerTensor::KeyBias));
        entries.push(Entry::Layer(layer, LayerTensor::ValueBias));
        entries.push(Entry::Layer(layer, LayerTensor::OutputBias));
    }
    entries.push(Entry::Layer(layer, LayerTensor::MlpGate));
    entries.push(Entry::Layer(layer, LayerTensor::MlpUp));
    entries.push(Entry::Layer(layer, LayerTensor::MlpDown));
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(entries@ =~= before + layer_entries(layer as int, attention_bias));
    }
}

/// Lists every expected parameter of a model with `layers` decoder layers.
///
/// Proved: the list is `contract_entries` (embedding, layers in order, final
/// norm, head), holds `3 + L (12 + 4 b)` distinct entries, and exactly the
/// head of a tied model reads the embedding's storage.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(entries =>
    ensures
        entries@ == contract_entries(layers as int, attention_bias, tied),
        entries.len() == 3 + layers * tensors_per_layer(attention_bias),
        entries@.no_duplicates(),
        forall|i: int| 0 <= i < entries.len() ==>
            (#[trigger] entries@[i] == Entry::Head(HeadStorage::Embedding))
                == (tied && i == entries.len() - 1),
))]
pub(super) fn inventory(layers: usize, attention_bias: bool, tied: bool) -> Vec<Entry> {
    let mut entries: Vec<Entry> = Vec::new();
    entries.push(Entry::Embedding);
    let mut layer: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            layer <= layers,
            entries@ == seq![Entry::Embedding] + decoder_entries(layer as int, attention_bias),
        decreases layers - layer,
    ))]
    while layer < layers {
        push_layer(&mut entries, layer, attention_bias);
        layer += 1;
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(entries@ =~= seq![Entry::Embedding]
                + decoder_entries(layer as int, attention_bias));
        }
    }
    entries.push(Entry::Norm);
    entries.push(Entry::Head(if tied {
        HeadStorage::Embedding
    } else {
        HeadStorage::Own
    }));
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_decoder_entries(layers as int, attention_bias);
        assert(entries@ =~= contract_entries(layers as int, attention_bias, tied));
        let decoder = decoder_entries(layers as int, attention_bias);
        assert forall|i: int| 1 <= i <= decoder.len() implies #[trigger] entries@[i]
            == decoder[i - 1] by {}
        assert forall|i: int, j: int| 0 <= i < j < entries.len() implies entries@[i]
            != entries@[j] by {
            if 1 <= i && j <= decoder.len() {
                assert(decoder[i - 1] != decoder[j - 1]);
            }
        }
    }
    entries
}

#[cfg(test)]
#[path = "inventory_tests.rs"]
/// Listed entries against a direct nested-loop definition.
mod tests;
