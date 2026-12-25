//! Ordered tensor inventory of a DeepSeek-V2 or V3 checkpoint contract.
//!
//! The contract lists one entry per model parameter, and the loader accepts a
//! checkpoint only if it produces exactly those entries. [`inventory`] decides
//! which entries exist and in which order; [`super`] turns each one into
//! names, a shape, and a mapping. [`tensor_count`] returns the length of the
//! same list without building it, so validation can refuse a configuration
//! whose list would be absurdly long.
//!
//! With `L` layers of which `S` are sparse, `E` routed experts, `b = 1` when
//! the attention projections have biases, and `c = 1` when the router has a
//! correction bias, the list holds
//!
//! ```text
//! 3 + L (2 + q + 4 + 2 b) + S (1 + c + 3 E + 3) + (L - S) 3
//! ```
//!
//! entries: the embedding, final norm, and head; two norms, the query path
//! (`q = 1` matrix, or `3 + b` tensors through a low rank), and the latent
//! key/value and output projections of every layer; the router, `E` routed
//! experts, and the shared experts of a sparse layer; and one dense MLP of
//! every other layer. A tied model lists its head too, but the entry reads the
//! embedding's storage.
//!
//! # Verified properties
//!
//! Verus checks every function here in place through `verus/deepseek_muse.rs`
//! (see `verus/README.md`): for every schedule, expert count, query path,
//! bias, and tie, the list is exactly the one described above in layer order;
//! no entry occurs twice; only the head of a tied model reads another entry's
//! storage; and [`tensor_count`] is exactly the list's length, or `None` when
//! that exceeds `usize::MAX`.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::models::config::spec_moe_inventory;
use crate::models::config::{MoeInventory, moe_inventory};
#[cfg(verus_keep_ghost)]
use crate::models::deepseek_v2::plan::{sparse_count, sparse_spec};
use crate::models::deepseek_v2::plan::{sparse_layer, sparse_layer_count};

/// Counts and switches of a configuration that decide which tensors exist.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Topology {
    /// Decoder layers `L`.
    pub(super) layers: usize,
    /// First layer that may be sparse, `first_k_dense_replace`.
    pub(super) first_dense: usize,
    /// Sparse-layer period, `moe_layer_freq`.
    pub(super) frequency: usize,
    /// Routed experts `E` of a sparse layer.
    pub(super) experts: usize,
    /// Width of the low-rank query path, or `None` for one query matrix.
    pub(super) query_rank: Option<u64>,
    /// Whether the attention projections have biases.
    pub(super) attention_bias: bool,
    /// Whether the router has a selection-only correction bias (`noaux_tc`).
    pub(super) correction_bias: bool,
    /// Whether the vocabulary head shares the embedding's storage.
    pub(super) tied: bool,
}

/// Matrix of a bias-free SwiGLU network.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MlpMatrix {
    /// Gate matrix.
    Gate,
    /// Value matrix.
    Up,
    /// Output matrix.
    Down,
}

/// Parameter tensor of one decoder layer.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LayerTensor {
    /// Norm before attention.
    InputNorm,
    /// Norm before the MLP.
    PostAttentionNorm,
    /// Full-rank query projection.
    Query,
    /// Projection into the low-rank query space.
    QueryDown {
        /// Rank of the query path.
        rank: u64,
    },
    /// Bias of the projection into the low-rank query space.
    QueryDownBias {
        /// Rank of the query path.
        rank: u64,
    },
    /// Norm of the low-rank queries.
    QueryNorm {
        /// Rank of the query path.
        rank: u64,
    },
    /// Projection out of the low-rank query space.
    QueryUp {
        /// Rank of the query path.
        rank: u64,
    },
    /// Joint projection into the key/value latent and the rotary keys.
    KeyValueDown,
    /// Bias of the joint key/value projection.
    KeyValueDownBias,
    /// Norm of the key/value latent.
    KeyValueNorm,
    /// Expansion of the latent into content keys and values.
    KeyValueUp,
    /// Output projection.
    Output,
    /// Output bias.
    OutputBias,
    /// Router matrix of a sparse layer.
    Router,
    /// Selection-only router bias of a sparse layer.
    CorrectionBias,
    /// Matrix of one routed expert.
    Expert {
        /// Expert index.
        expert: usize,
        /// Matrix of that expert.
        matrix: MlpMatrix,
    },
    /// Matrix of the widened shared expert.
    Shared(
        /// Matrix of the network.
        MlpMatrix,
    ),
    /// Matrix of a dense layer's MLP.
    Dense(
        /// Matrix of the network.
        MlpMatrix,
    ),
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

/// `tensor` alone when `present`, else nothing.
pub(super) open spec fn optional(present: bool, tensor: LayerTensor) -> Seq<LayerTensor> {
    if present {
        seq![tensor]
    } else {
        Seq::empty()
    }
}

/// Norms and latent attention of every layer, in contract order.
pub(super) open spec fn attention_tensors(t: Topology) -> Seq<LayerTensor> {
    seq![LayerTensor::InputNorm, LayerTensor::PostAttentionNorm] + (match t.query_rank {
        None => seq![LayerTensor::Query],
        Some(rank) => seq![LayerTensor::QueryDown { rank }] + optional(
            t.attention_bias,
            LayerTensor::QueryDownBias { rank },
        ) + seq![LayerTensor::QueryNorm { rank }, LayerTensor::QueryUp { rank }],
    }) + seq![LayerTensor::KeyValueDown] + optional(
        t.attention_bias,
        LayerTensor::KeyValueDownBias,
    ) + seq![LayerTensor::KeyValueNorm, LayerTensor::KeyValueUp, LayerTensor::Output] + optional(
        t.attention_bias,
        LayerTensor::OutputBias,
    )
}

/// Matrices of one routed expert.
pub(super) open spec fn expert_matrices(expert: int) -> Seq<LayerTensor> {
    let expert = expert as usize;
    seq![
        LayerTensor::Expert { expert, matrix: MlpMatrix::Gate },
        LayerTensor::Expert { expert, matrix: MlpMatrix::Up },
        LayerTensor::Expert { expert, matrix: MlpMatrix::Down },
    ]
}

/// Matrices of the first `experts` routed experts, in expert order.
pub(super) open spec fn expert_tensors(experts: int) -> Seq<LayerTensor>
    decreases experts,
{
    if experts <= 0 {
        Seq::empty()
    } else {
        expert_tensors(experts - 1) + expert_matrices(experts - 1)
    }
}

/// Feed-forward tensors of a sparse or dense layer, in contract order.
pub(super) open spec fn feed_forward_tensors(t: Topology, sparse: bool) -> Seq<LayerTensor> {
    if sparse {
        seq![LayerTensor::Router] + optional(t.correction_bias, LayerTensor::CorrectionBias)
            + expert_tensors(t.experts as int) + seq![
            LayerTensor::Shared(MlpMatrix::Gate),
            LayerTensor::Shared(MlpMatrix::Up),
            LayerTensor::Shared(MlpMatrix::Down),
        ]
    } else {
        seq![
            LayerTensor::Dense(MlpMatrix::Gate),
            LayerTensor::Dense(MlpMatrix::Up),
            LayerTensor::Dense(MlpMatrix::Down),
        ]
    }
}

/// Layer `layer` of the schedule owns routed experts.
pub(super) open spec fn is_sparse(t: Topology, layer: int) -> bool {
    sparse_spec(layer, t.first_dense as int, t.frequency as int)
}

/// Tensors of decoder layer `layer`, in contract order.
pub(super) open spec fn layer_tensors(t: Topology, layer: int) -> Seq<LayerTensor> {
    attention_tensors(t) + feed_forward_tensors(t, is_sparse(t, layer))
}

/// `tensors` as entries of layer `layer`.
pub(super) open spec fn in_layer(layer: int, tensors: Seq<LayerTensor>) -> Seq<Entry> {
    tensors.map_values(|tensor: LayerTensor| Entry::Layer(layer as usize, tensor))
}

/// Entries of the first `layers` decoder layers, in layer order.
pub(super) open spec fn decoder_entries(t: Topology, layers: int) -> Seq<Entry>
    decreases layers,
{
    if layers <= 0 {
        Seq::empty()
    } else {
        decoder_entries(t, layers - 1) + in_layer(layers - 1, layer_tensors(t, layers - 1))
    }
}

/// The complete contract: embedding, decoder layers, final norm, head.
pub(super) open spec fn contract_entries(t: Topology) -> Seq<Entry> {
    seq![Entry::Embedding] + decoder_entries(t, t.layers as int) + seq![
        Entry::Norm,
        Entry::Head(if t.tied { HeadStorage::Embedding } else { HeadStorage::Own }),
    ]
}

/// Per-layer and per-expert terms of the count formula, `sparse_layers` of `layers` being sparse.
pub(super) open spec fn count_terms(t: Topology, layers: int, sparse_layers: int) -> int {
    layers * attention_tensors(t).len()
        + sparse_layers * (4 + optional(t.correction_bias, LayerTensor::CorrectionBias).len()
            + t.experts * 3)
        + (layers - sparse_layers) * 3
}

/// Experts list three matrices each, never one twice, and only their own.
proof fn lemma_expert_tensors(experts: int)
    requires
        0 <= experts <= usize::MAX,
    ensures
        expert_tensors(experts).len() == experts * 3,
        expert_tensors(experts).no_duplicates(),
        forall|i: int| 0 <= i < expert_tensors(experts).len() ==>
            (#[trigger] expert_tensors(experts)[i] matches LayerTensor::Expert { expert, .. }
                && expert < experts),
    decreases experts,
{
    if experts > 0 {
        let earlier = expert_tensors(experts - 1);
        let last = expert_matrices(experts - 1);
        let all = expert_tensors(experts);
        lemma_expert_tensors(experts - 1);
        assert(all == earlier + last);
        assert forall|i: int, j: int| 0 <= i < j < all.len() implies all[i] != all[j] by {
            if i >= earlier.len() {
                assert(last[i - earlier.len()] != last[j - earlier.len()]);
            } else if j < earlier.len() {
                assert(earlier[i] != earlier[j]);
            } else {
                assert(all[i] == earlier[i]);
            }
        }
    }
}

/// One layer's tensors have the length of the count formula and are distinct.
proof fn lemma_layer_tensors(t: Topology, layer: int)
    ensures
        layer_tensors(t, layer).len() == attention_tensors(t).len() + (if is_sparse(t, layer) {
            4 + optional(t.correction_bias, LayerTensor::CorrectionBias).len() + t.experts * 3
        } else {
            3
        }),
        layer_tensors(t, layer).no_duplicates(),
{
    lemma_expert_tensors(t.experts as int);
    let attention = attention_tensors(t);
    let forward = feed_forward_tensors(t, is_sparse(t, layer));
    let all = layer_tensors(t, layer);
    assert(attention.no_duplicates());
    if is_sparse(t, layer) {
        let head = seq![LayerTensor::Router] + optional(
            t.correction_bias,
            LayerTensor::CorrectionBias,
        );
        let experts = expert_tensors(t.experts as int);
        assert forall|i: int, j: int| 0 <= i < j < forward.len() implies forward[i]
            != forward[j] by {
            if head.len() <= i && j < head.len() + experts.len() {
                assert(experts[i - head.len()] != experts[j - head.len()]);
            } else if head.len() <= i < head.len() + experts.len() {
                assert(forward[i] == experts[i - head.len()]);
            } else if head.len() <= j < head.len() + experts.len() {
                assert(forward[j] == experts[j - head.len()]);
            }
        }
        assert forall|j: int| 0 <= j < forward.len() implies is_feed_forward(
            #[trigger] forward[j],
        ) by {
            if head.len() <= j < head.len() + experts.len() {
                assert(forward[j] == experts[j - head.len()]);
            }
        }
    }
    assert(forall|j: int| 0 <= j < forward.len() ==> is_feed_forward(#[trigger] forward[j]));
    assert(forall|i: int| 0 <= i < attention.len() ==> !is_feed_forward(#[trigger] attention[i]));
    assert forall|i: int, j: int| 0 <= i < j < all.len() implies all[i] != all[j] by {
        if j < attention.len() {
            assert(attention[i] != attention[j]);
        } else if i >= attention.len() {
            assert(forward[i - attention.len()] != forward[j - attention.len()]);
        } else {
            assert(all[i] == attention[i]);
            assert(all[j] == forward[j - attention.len()]);
        }
    }
}

/// `tensor` belongs to the feed-forward half of a layer.
spec fn is_feed_forward(tensor: LayerTensor) -> bool {
    tensor is Router || tensor is CorrectionBias || tensor is Expert || tensor is Shared
        || tensor is Dense
}

/// The decoder has the length of the count formula, lists no entry twice, and
/// lists only entries of its own layers.
proof fn lemma_decoder_entries(t: Topology, layers: int)
    requires
        0 <= layers <= usize::MAX,
    ensures
        decoder_entries(t, layers).len() == count_terms(
            t,
            layers,
            sparse_count(layers, t.first_dense as int, t.frequency as int),
        ),
        decoder_entries(t, layers).no_duplicates(),
        forall|i: int| 0 <= i < decoder_entries(t, layers).len() ==>
            (#[trigger] decoder_entries(t, layers)[i] matches Entry::Layer(layer, _)
                && layer < layers),
    decreases layers,
{
    if layers > 0 {
        let earlier = decoder_entries(t, layers - 1);
        let tensors = layer_tensors(t, layers - 1);
        let last = in_layer(layers - 1, tensors);
        let all = decoder_entries(t, layers);
        lemma_decoder_entries(t, layers - 1);
        lemma_layer_tensors(t, layers - 1);
        assert(all == earlier + last);
        assert forall|i: int, j: int| 0 <= i < j < all.len() implies all[i] != all[j] by {
            if i >= earlier.len() {
                assert(tensors[i - earlier.len()] != tensors[j - earlier.len()]);
            } else if j < earlier.len() {
                assert(earlier[i] != earlier[j]);
            } else {
                assert(all[i] == earlier[i]);
            }
        }
        let attention = attention_tensors(t).len() as int;
        let routed = 4 + optional(t.correction_bias, LayerTensor::CorrectionBias).len()
            + t.experts * 3;
        let before = sparse_count(layers - 1, t.first_dense as int, t.frequency as int);
        assert(layers * attention == (layers - 1) * attention + attention) by (nonlinear_arith);
        assert((before + 1) * routed == before * routed + routed) by (nonlinear_arith);
    } else {
        assert(count_terms(t, 0, 0) == 0) by {
            assert(0 * attention_tensors(t).len() == 0) by (nonlinear_arith);
        }
    }
}

} // verus!

/// Appends the norms and the latent attention tensors of decoder layer `layer`.
///
/// Proved: exactly `attention_tensors` in contract order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    ensures
        final(entries)@ == old(entries)@ + in_layer(layer as int, attention_tensors(*topology)),
))]
fn push_attention(entries: &mut Vec<Entry>, topology: &Topology, layer: usize) {
    #[cfg(verus_keep_ghost)]
    proof_decl! { let ghost before = entries@; }
    let bias = topology.attention_bias;
    entries.push(Entry::Layer(layer, LayerTensor::InputNorm));
    entries.push(Entry::Layer(layer, LayerTensor::PostAttentionNorm));
    match topology.query_rank {
        None => entries.push(Entry::Layer(layer, LayerTensor::Query)),
        Some(rank) => {
            entries.push(Entry::Layer(layer, LayerTensor::QueryDown { rank }));
            if bias {
                entries.push(Entry::Layer(layer, LayerTensor::QueryDownBias { rank }));
            }
            entries.push(Entry::Layer(layer, LayerTensor::QueryNorm { rank }));
            entries.push(Entry::Layer(layer, LayerTensor::QueryUp { rank }));
        }
    }
    entries.push(Entry::Layer(layer, LayerTensor::KeyValueDown));
    if bias {
        entries.push(Entry::Layer(layer, LayerTensor::KeyValueDownBias));
    }
    entries.push(Entry::Layer(layer, LayerTensor::KeyValueNorm));
    entries.push(Entry::Layer(layer, LayerTensor::KeyValueUp));
    entries.push(Entry::Layer(layer, LayerTensor::Output));
    if bias {
        entries.push(Entry::Layer(layer, LayerTensor::OutputBias));
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(entries@ =~= before + in_layer(layer as int, attention_tensors(*topology)));
    }
}

/// Appends the feed-forward tensors of decoder layer `layer`.
///
/// Proved: exactly `feed_forward_tensors` in contract order; a sparse layer
/// lists its router, every routed expert once and in order, and the shared
/// experts, and every other layer one dense MLP.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    ensures
        final(entries)@ == old(entries)@
            + in_layer(layer as int, feed_forward_tensors(*topology, sparse)),
))]
fn push_feed_forward(entries: &mut Vec<Entry>, topology: &Topology, layer: usize, sparse: bool) {
    #[cfg(verus_keep_ghost)]
    proof_decl! { let ghost before = entries@; }
    if sparse {
        entries.push(Entry::Layer(layer, LayerTensor::Router));
        if topology.correction_bias {
            entries.push(Entry::Layer(layer, LayerTensor::CorrectionBias));
        }
        #[cfg(verus_keep_ghost)]
        proof_decl! { let ghost routed = entries@; }
        let mut expert: usize = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                expert <= topology.experts,
                entries@ == routed + in_layer(layer as int, expert_tensors(expert as int)),
            decreases topology.experts - expert,
        ))]
        while expert < topology.experts {
            #[cfg(verus_keep_ghost)]
            proof_decl! { let ghost earlier = entries@; }
            let gate = MlpMatrix::Gate;
            let up = MlpMatrix::Up;
            let down = MlpMatrix::Down;
            entries.push(Entry::Layer(
                layer,
                LayerTensor::Expert {
                    expert,
                    matrix: gate,
                },
            ));
            entries.push(Entry::Layer(
                layer,
                LayerTensor::Expert { expert, matrix: up },
            ));
            entries.push(Entry::Layer(
                layer,
                LayerTensor::Expert {
                    expert,
                    matrix: down,
                },
            ));
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(entries@ =~= earlier
                    + in_layer(layer as int, expert_matrices(expert as int)));
                assert(entries@ =~= routed
                    + in_layer(layer as int, expert_tensors(expert + 1)));
            }
            expert += 1;
        }
        entries.push(Entry::Layer(layer, LayerTensor::Shared(MlpMatrix::Gate)));
        entries.push(Entry::Layer(layer, LayerTensor::Shared(MlpMatrix::Up)));
        entries.push(Entry::Layer(layer, LayerTensor::Shared(MlpMatrix::Down)));
    } else {
        entries.push(Entry::Layer(layer, LayerTensor::Dense(MlpMatrix::Gate)));
        entries.push(Entry::Layer(layer, LayerTensor::Dense(MlpMatrix::Up)));
        entries.push(Entry::Layer(layer, LayerTensor::Dense(MlpMatrix::Down)));
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(entries@ =~= before
            + in_layer(layer as int, feed_forward_tensors(*topology, sparse)));
    }
}

/// Lists every expected parameter of a model.
///
/// Proved: the list is `contract_entries` (embedding, layers in order, final
/// norm, head) with distinct entries, and exactly the head of a tied model
/// reads the embedding's storage.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(entries =>
    ensures
        entries@ == contract_entries(*topology),
        entries@.no_duplicates(),
        forall|i: int| 0 <= i < entries.len() ==>
            (#[trigger] entries@[i] == Entry::Head(HeadStorage::Embedding))
                == (topology.tied && i == entries.len() - 1),
))]
pub(super) fn inventory(topology: &Topology) -> Vec<Entry> {
    let mut entries: Vec<Entry> = Vec::new();
    entries.push(Entry::Embedding);
    let mut layer: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            layer <= topology.layers,
            entries@ == seq![Entry::Embedding] + decoder_entries(*topology, layer as int),
        decreases topology.layers - layer,
    ))]
    while layer < topology.layers {
        #[cfg(verus_keep_ghost)]
        proof_decl! { let ghost earlier = entries@; }
        let sparse = sparse_layer(layer, topology.first_dense, topology.frequency);
        push_attention(&mut entries, topology, layer);
        push_feed_forward(&mut entries, topology, layer, sparse);
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(entries@ =~= earlier
                + in_layer(layer as int, layer_tensors(*topology, layer as int)));
            assert(entries@ =~= seq![Entry::Embedding]
                + decoder_entries(*topology, layer + 1));
        }
        layer += 1;
    }
    entries.push(Entry::Norm);
    entries.push(Entry::Head(if topology.tied {
        HeadStorage::Embedding
    } else {
        HeadStorage::Own
    }));
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_decoder_entries(*topology, topology.layers as int);
        assert(entries@ =~= contract_entries(*topology));
        let decoder = decoder_entries(*topology, topology.layers as int);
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

/// Returns the length of [`inventory`] without building it, or `None` on overflow.
///
/// Proved: `Some(n)` exactly when the list holds `n` entries and `n` fits
/// `usize`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(count =>
    ensures
        match count {
            Some(count) => count == contract_entries(*topology).len(),
            None => contract_entries(*topology).len() > usize::MAX,
        },
))]
pub(super) fn tensor_count(topology: &Topology) -> Option<usize> {
    let bias = if topology.attention_bias { 1 } else { 0 };
    let correction = if topology.correction_bias { 1 } else { 0 };
    let query = if topology.query_rank.is_some() {
        3 + bias
    } else {
        1
    };
    let shape = MoeInventory {
        fixed: 3,
        layers: topology.layers,
        per_layer: 2 + query + 4 + 2 * bias,
        sparse_layers: sparse_layer_count(
            topology.layers,
            topology.first_dense,
            topology.frequency,
        ),
        per_sparse_layer: 1 + correction + 3,
        experts: topology.experts,
        per_expert: 3,
        per_dense_layer: 3,
    };
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_decoder_entries(*topology, topology.layers as int);
        assert(attention_tensors(*topology).len() == shape.per_layer);
        assert(contract_entries(*topology).len() == spec_moe_inventory(shape));
    }
    moe_inventory(shape)
}

#[cfg(test)]
#[path = "inventory_tests.rs"]
/// Listed entries and their count against a direct nested-loop definition.
mod tests;
