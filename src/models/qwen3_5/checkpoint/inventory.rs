//! Ordered tensor inventory of a Qwen3.5 checkpoint contract.
//!
//! The contract lists one entry per model parameter, and the loader accepts a
//! checkpoint only if it produces exactly those entries. [`inventory`] decides
//! which entries exist and in which order; [`super`] turns each one into
//! names, a shape, and a mapping.
//!
//! Every decoder layer holds two norms, a mixer, and three MLP matrices. The
//! mixer is either a Gated DeltaNet (9 tensors) or full attention
//! (`6 + 4 b` tensors, `b = 1` with projection biases). A loaded
//! multi-token-prediction stage of `M` full-attention layers adds its fusion
//! matrix and three norms in its own `mtp.` namespace. With `D` DeltaNet and
//! `F` full-attention layers the list therefore holds
//!
//! ```text
//! 3 + 14 D + (11 + 4 b) F                 base model
//!   + 4 + (11 + 4 b) M                    with a loaded MTP stage
//! ```
//!
//! entries: 321 or 336 for Qwen3.5-0.8B without or with its MTP layer, and at
//! most `7 + 15 (D + F + M)` for any configuration. A tied model lists its head
//! too, but the entry reads the embedding's storage.
//!
//! # Verified properties
//!
//! Verus checks every function here in place through `verus/qwen.rs` (see
//! `verus/README.md`): for every schedule, bias, tie, and MTP depth, the list
//! is exactly the embedding, each layer's tensors in layer order, the final
//! norm, the head, and then the MTP stage; its length is the closed form
//! above and within that bound; no entry occurs twice; an entry of the `mtp.`
//! namespace exists exactly when an MTP stage is loaded, so exempting that
//! namespace never hides an expected tensor; and only the head of a tied
//! model reads another entry's storage.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::models::qwen3_5::plan::{count_kind, lemma_count_extend};

/// Parameter tensor of one decoder layer.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LayerTensor {
    /// Norm before the mixer.
    InputNorm,
    /// DeltaNet log-decay `A_log` per value head.
    DeltaDecayLog,
    /// DeltaNet depthwise convolution over the joint Q/K/V channels.
    DeltaConvolution,
    /// DeltaNet step bias `dt_bias` per value head.
    DeltaStepBias,
    /// DeltaNet projection `in_proj_a`.
    DeltaInputA,
    /// DeltaNet projection `in_proj_b`.
    DeltaInputB,
    /// DeltaNet joint Q/K/V projection.
    DeltaQueryKeyValue,
    /// DeltaNet output-gate projection `in_proj_z`.
    DeltaGate,
    /// DeltaNet output norm.
    DeltaNorm,
    /// DeltaNet output projection.
    DeltaOutput,
    /// Attention query projection, including a fused output gate.
    Query,
    /// Attention key projection.
    Key,
    /// Attention value projection.
    Value,
    /// Attention output projection.
    Output,
    /// Query bias.
    QueryBias,
    /// Key bias.
    KeyBias,
    /// Value bias.
    ValueBias,
    /// Output bias.
    OutputBias,
    /// Per-head query norm.
    QueryNorm,
    /// Per-head key norm.
    KeyNorm,
    /// Norm before the MLP.
    PostAttentionNorm,
    /// SwiGLU gate matrix.
    MlpGate,
    /// SwiGLU value matrix.
    MlpUp,
    /// SwiGLU output matrix.
    MlpDown,
}

/// Stack of decoder layers, each with its own checkpoint namespace.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Stack {
    /// The base language model.
    Language,
    /// The multi-token-prediction stage below `mtp.`.
    Mtp,
}

/// Tensor that fuses the MTP stage's inputs or normalizes its output.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MtpTensor {
    /// Projection of the concatenated embedding and hidden state.
    Fusion,
    /// Norm of the embedding input.
    EmbeddingNorm,
    /// Norm of the hidden-state input.
    HiddenNorm,
    /// Final norm of the stage.
    Norm,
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
    Layer {
        /// Stack that the layer belongs to.
        stack: Stack,
        /// Layer index within its stack.
        layer: usize,
        /// Tensor of that layer.
        tensor: LayerTensor,
    },
    /// Final norm of the base model.
    Norm,
    /// Vocabulary head.
    Head(
        /// Storage it reads.
        HeadStorage,
    ),
    /// Tensor of the MTP stage outside its layers.
    Mtp(
        /// Tensor of the stage.
        MtpTensor,
    ),
}

#[cfg(verus_keep_ghost)]
verus! {

/// Gated DeltaNet mixer, in contract order.
pub(super) open spec fn delta_tensors() -> Seq<LayerTensor> {
    seq![
        LayerTensor::DeltaDecayLog,
        LayerTensor::DeltaConvolution,
        LayerTensor::DeltaStepBias,
        LayerTensor::DeltaInputA,
        LayerTensor::DeltaInputB,
        LayerTensor::DeltaQueryKeyValue,
        LayerTensor::DeltaGate,
        LayerTensor::DeltaNorm,
        LayerTensor::DeltaOutput,
    ]
}

/// Full-attention mixer, in contract order.
pub(super) open spec fn attention_tensors(attention_bias: bool) -> Seq<LayerTensor> {
    seq![LayerTensor::Query, LayerTensor::Key, LayerTensor::Value, LayerTensor::Output] + (
    if attention_bias {
        seq![
            LayerTensor::QueryBias,
            LayerTensor::KeyBias,
            LayerTensor::ValueBias,
            LayerTensor::OutputBias,
        ]
    } else {
        Seq::empty()
    }) + seq![LayerTensor::QueryNorm, LayerTensor::KeyNorm]
}

/// Tensors of one decoder layer, in contract order.
pub(super) open spec fn layer_tensors(
    full_attention: bool,
    attention_bias: bool,
) -> Seq<LayerTensor> {
    seq![LayerTensor::InputNorm] + (if full_attention {
        attention_tensors(attention_bias)
    } else {
        delta_tensors()
    }) + seq![
        LayerTensor::PostAttentionNorm,
        LayerTensor::MlpGate,
        LayerTensor::MlpUp,
        LayerTensor::MlpDown,
    ]
}

/// `tensors` as entries of layer `layer` of `stack`.
pub(super) open spec fn in_layer(
    stack: Stack,
    layer: int,
    tensors: Seq<LayerTensor>,
) -> Seq<Entry> {
    tensors.map_values(
        |tensor: LayerTensor| Entry::Layer { stack, layer: layer as usize, tensor },
    )
}

/// Entries of the first `layers` layers of a stack with schedule `full_attention`.
pub(super) open spec fn stack_entries(
    stack: Stack,
    full_attention: Seq<bool>,
    attention_bias: bool,
    layers: int,
) -> Seq<Entry>
    decreases layers,
{
    if layers <= 0 {
        Seq::empty()
    } else {
        stack_entries(stack, full_attention, attention_bias, layers - 1) + in_layer(
            stack,
            layers - 1,
            layer_tensors(full_attention[layers - 1], attention_bias),
        )
    }
}

/// Schedule of an MTP stage, whose layers all use full attention.
pub(super) open spec fn mtp_schedule(layers: int) -> Seq<bool> {
    Seq::new(layers as nat, |layer: int| true)
}

/// Entries of a loaded MTP stage: fusion, its three norms, then its layers.
pub(super) open spec fn mtp_entries(attention_bias: bool, layers: int) -> Seq<Entry> {
    seq![
        Entry::Mtp(MtpTensor::Fusion),
        Entry::Mtp(MtpTensor::EmbeddingNorm),
        Entry::Mtp(MtpTensor::HiddenNorm),
        Entry::Mtp(MtpTensor::Norm),
    ] + stack_entries(Stack::Mtp, mtp_schedule(layers), attention_bias, layers)
}

/// Entries of the base model: embedding, decoder layers, final norm, head.
pub(super) open spec fn language_entries(
    full_attention: Seq<bool>,
    attention_bias: bool,
    tied: bool,
) -> Seq<Entry> {
    seq![Entry::Embedding] + stack_entries(
        Stack::Language,
        full_attention,
        attention_bias,
        full_attention.len() as int,
    ) + seq![
        Entry::Norm,
        Entry::Head(if tied { HeadStorage::Embedding } else { HeadStorage::Own }),
    ]
}

/// The complete contract: the base model, then the MTP stage if it is loaded.
pub(super) open spec fn contract_entries(
    full_attention: Seq<bool>,
    attention_bias: bool,
    tied: bool,
    mtp_layers: Option<usize>,
) -> Seq<Entry> {
    language_entries(full_attention, attention_bias, tied) + (match mtp_layers {
        Some(layers) => mtp_entries(attention_bias, layers as int),
        None => Seq::empty(),
    })
}

/// Number of tensors of one full-attention layer.
pub(super) open spec fn tensors_per_attention_layer(attention_bias: bool) -> int {
    if attention_bias {
        15
    } else {
        11
    }
}

/// Number of tensors of a stack with schedule `full_attention`.
pub(super) open spec fn stack_length(full_attention: Seq<bool>, attention_bias: bool) -> int {
    14 * count_kind(full_attention, false)
        + tensors_per_attention_layer(attention_bias) * count_kind(full_attention, true)
}

/// The entry's checkpoint name lies below `mtp.`.
pub(super) open spec fn in_mtp_namespace(entry: Entry) -> bool {
    match entry {
        Entry::Layer { stack, .. } => stack is Mtp,
        Entry::Mtp(_) => true,
        _ => false,
    }
}

/// A stack has the documented length, lists no entry twice, and lists only
/// entries of its own layers.
proof fn lemma_stack_entries(
    stack: Stack,
    full_attention: Seq<bool>,
    attention_bias: bool,
    layers: int,
)
    requires
        0 <= layers <= full_attention.len(),
        full_attention.len() <= usize::MAX,
    ensures
        stack_entries(stack, full_attention, attention_bias, layers).len()
            == stack_length(full_attention.subrange(0, layers), attention_bias),
        stack_entries(stack, full_attention, attention_bias, layers).len() <= 15 * layers,
        stack_entries(stack, full_attention, attention_bias, layers).no_duplicates(),
        forall|i: int| 0 <= i < stack_entries(stack, full_attention, attention_bias, layers).len()
            ==> (#[trigger] stack_entries(stack, full_attention, attention_bias, layers)[i]
                matches Entry::Layer { stack: owner, layer, .. }
                && owner == stack && layer < layers),
    decreases layers,
{
    if layers > 0 {
        let earlier = stack_entries(stack, full_attention, attention_bias, layers - 1);
        let tensors = layer_tensors(full_attention[layers - 1], attention_bias);
        let last = in_layer(stack, layers - 1, tensors);
        let all = stack_entries(stack, full_attention, attention_bias, layers);
        lemma_stack_entries(stack, full_attention, attention_bias, layers - 1);
        lemma_count_extend(full_attention, layers - 1, true);
        lemma_count_extend(full_attention, layers - 1, false);
        assert(tensors.no_duplicates());
        assert(all == earlier + last);
        assert(tensors_per_attention_layer(attention_bias) * (count_kind(
            full_attention.subrange(0, layers - 1),
            true,
        ) + 1) == tensors_per_attention_layer(attention_bias) * count_kind(
            full_attention.subrange(0, layers - 1),
            true,
        ) + tensors_per_attention_layer(attention_bias)) by (nonlinear_arith);
        assert forall|i: int, j: int| 0 <= i < j < all.len() implies all[i] != all[j] by {
            if i >= earlier.len() {
                assert(tensors[i - earlier.len()] != tensors[j - earlier.len()]);
            } else if j < earlier.len() {
                assert(earlier[i] != earlier[j]);
            } else {
                assert(all[i] == earlier[i]);
            }
        }
    }
}

/// An MTP stage's schedule holds only full-attention layers.
proof fn lemma_mtp_schedule(layers: int)
    requires
        0 <= layers,
    ensures
        count_kind(mtp_schedule(layers), true) == layers,
        count_kind(mtp_schedule(layers), false) == 0,
    decreases layers,
{
    if layers > 0 {
        lemma_mtp_schedule(layers - 1);
        assert(mtp_schedule(layers).drop_last() =~= mtp_schedule(layers - 1));
    }
}

/// Length, distinctness, namespaces, and the tied head of the complete contract.
proof fn lemma_contract(
    full_attention: Seq<bool>,
    attention_bias: bool,
    tied: bool,
    mtp_layers: Option<usize>,
)
    requires
        full_attention.len() <= usize::MAX,
    ensures
        ({
            let entries = contract_entries(full_attention, attention_bias, tied, mtp_layers);
            &&& entries.len() == 3 + stack_length(full_attention, attention_bias) + (
            match mtp_layers {
                Some(layers) => 4 + tensors_per_attention_layer(attention_bias) * layers,
                None => 0,
            })
            &&& entries.len() <= 7 + 15 * (full_attention.len() + mtp_layers.unwrap_or(0))
            &&& entries.no_duplicates()
            &&& (exists|i: int| 0 <= i < entries.len() && in_mtp_namespace(#[trigger] entries[i]))
                == (mtp_layers is Some)
            &&& forall|i: int| 0 <= i < entries.len() ==>
                (#[trigger] entries[i] == Entry::Head(HeadStorage::Embedding))
                    == (tied && i == 2 + stack_length(full_attention, attention_bias))
        }),
{
    let entries = contract_entries(full_attention, attention_bias, tied, mtp_layers);
    let language = language_entries(full_attention, attention_bias, tied);
    let layers = full_attention.len() as int;
    let base = stack_entries(Stack::Language, full_attention, attention_bias, layers);
    lemma_stack_entries(Stack::Language, full_attention, attention_bias, layers);
    assert(full_attention.subrange(0, layers) =~= full_attention);
    assert(language.len() == 3 + base.len());
    assert forall|i: int| 1 <= i <= base.len() implies #[trigger] language[i] == base[i - 1] by {}
    assert forall|i: int, j: int| 0 <= i < j < language.len() implies language[i]
        != language[j] by {
        if 1 <= i && j <= base.len() {
            assert(base[i - 1] != base[j - 1]);
        }
    }
    assert forall|i: int| 0 <= i < language.len() implies !in_mtp_namespace(
        #[trigger] language[i],
    ) by {
        if 1 <= i <= base.len() {
            assert(language[i] == base[i - 1]);
        }
    }
    assert forall|i: int| 0 <= i < language.len() implies
        (#[trigger] language[i] == Entry::Head(HeadStorage::Embedding))
            == (tied && i == language.len() - 1) by {
        if 1 <= i <= base.len() {
            assert(language[i] == base[i - 1]);
        }
    }
    match mtp_layers {
        None => {
            assert(entries =~= language);
        },
        Some(depth) => {
            let stage = mtp_entries(attention_bias, depth as int);
            let stack = stack_entries(
                Stack::Mtp,
                mtp_schedule(depth as int),
                attention_bias,
                depth as int,
            );
            lemma_mtp_schedule(depth as int);
            lemma_stack_entries(
                Stack::Mtp,
                mtp_schedule(depth as int),
                attention_bias,
                depth as int,
            );
            assert(mtp_schedule(depth as int).subrange(0, depth as int)
                =~= mtp_schedule(depth as int));
            assert(stage.len() == 4 + stack.len());
            assert forall|i: int| 4 <= i < stage.len() implies #[trigger] stage[i]
                == stack[i - 4] by {}
            assert forall|i: int| 0 <= i < stage.len() implies in_mtp_namespace(
                #[trigger] stage[i],
            ) by {
                if 4 <= i {
                    assert(stage[i] == stack[i - 4]);
                }
            }
            assert forall|i: int, j: int| 0 <= i < j < stage.len() implies stage[i]
                != stage[j] by {
                if 4 <= i {
                    assert(stack[i - 4] != stack[j - 4]);
                } else if 4 <= j {
                    assert(stage[j] == stack[j - 4]);
                }
            }
            assert(entries == language + stage);
            assert forall|i: int| 0 <= i < language.len() implies #[trigger] entries[i]
                == language[i] by {}
            assert forall|i: int| language.len() <= i < entries.len() implies #[trigger] entries[i]
                == stage[i - language.len()] by {}
            assert(in_mtp_namespace(entries[language.len() as int]));
            assert forall|i: int, j: int| 0 <= i < j < entries.len() implies entries[i]
                != entries[j] by {
                if j < language.len() {
                    assert(language[i] != language[j]);
                } else if i >= language.len() {
                    assert(stage[i - language.len()] != stage[j - language.len()]);
                } else {
                    assert(!in_mtp_namespace(language[i]));
                    assert(in_mtp_namespace(stage[j - language.len()]));
                }
            }
            assert forall|i: int| 0 <= i < entries.len() implies
                (#[trigger] entries[i] == Entry::Head(HeadStorage::Embedding))
                    == (tied && i == 2 + stack_length(full_attention, attention_bias)) by {
                if i >= language.len() {
                    assert(in_mtp_namespace(stage[i - language.len()]));
                }
            }
        },
    }
}

} // verus!

/// Lists the tensors of one decoder layer.
///
/// Proved: exactly the input norm, the scheduled mixer, the second norm, and
/// the three MLP matrices, in contract order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(tensors =>
    ensures
        tensors@ == layer_tensors(full_attention, attention_bias),
))]
fn layer_list(full_attention: bool, attention_bias: bool) -> Vec<LayerTensor> {
    let mut tensors: Vec<LayerTensor> = Vec::new();
    tensors.push(LayerTensor::InputNorm);
    if full_attention {
        tensors.push(LayerTensor::Query);
        tensors.push(LayerTensor::Key);
        tensors.push(LayerTensor::Value);
        tensors.push(LayerTensor::Output);
        if attention_bias {
            tensors.push(LayerTensor::QueryBias);
            tensors.push(LayerTensor::KeyBias);
            tensors.push(LayerTensor::ValueBias);
            tensors.push(LayerTensor::OutputBias);
        }
        tensors.push(LayerTensor::QueryNorm);
        tensors.push(LayerTensor::KeyNorm);
    } else {
        tensors.push(LayerTensor::DeltaDecayLog);
        tensors.push(LayerTensor::DeltaConvolution);
        tensors.push(LayerTensor::DeltaStepBias);
        tensors.push(LayerTensor::DeltaInputA);
        tensors.push(LayerTensor::DeltaInputB);
        tensors.push(LayerTensor::DeltaQueryKeyValue);
        tensors.push(LayerTensor::DeltaGate);
        tensors.push(LayerTensor::DeltaNorm);
        tensors.push(LayerTensor::DeltaOutput);
    }
    tensors.push(LayerTensor::PostAttentionNorm);
    tensors.push(LayerTensor::MlpGate);
    tensors.push(LayerTensor::MlpUp);
    tensors.push(LayerTensor::MlpDown);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(tensors@ =~= layer_tensors(full_attention, attention_bias));
    }
    tensors
}

/// Appends `tensors` as entries of layer `layer` of `stack`.
///
/// Proved: appends one entry per tensor, in order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    ensures
        final(entries)@ == old(entries)@ + in_layer(stack, layer as int, tensors@),
))]
fn push_layer(entries: &mut Vec<Entry>, stack: Stack, layer: usize, tensors: &[LayerTensor]) {
    #[cfg(verus_keep_ghost)]
    proof_decl! { let ghost before = entries@; }
    let mut index: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= tensors.len(),
            entries@ == before
                + in_layer(stack, layer as int, tensors@.subrange(0, index as int)),
        decreases tensors.len() - index,
    ))]
    while index < tensors.len() {
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(tensors@.subrange(0, index + 1)
                =~= tensors@.subrange(0, index as int).push(tensors@[index as int]));
        }
        entries.push(Entry::Layer {
            stack,
            layer,
            tensor: tensors[index],
        });
        index += 1;
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(entries@ =~= before
                + in_layer(stack, layer as int, tensors@.subrange(0, index as int)));
        }
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(tensors@.subrange(0, tensors.len() as int) =~= tensors@);
    }
}

/// Appends a loaded MTP stage of `layers` layers.
///
/// Proved: appends exactly the fusion matrix, the three norms, and the
/// stage's full-attention layers in order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    ensures
        final(entries)@ == old(entries)@ + mtp_entries(attention_bias, layers as int),
))]
fn push_mtp(entries: &mut Vec<Entry>, attention_bias: bool, layers: usize) {
    #[cfg(verus_keep_ghost)]
    proof_decl! { let ghost before = entries@; }
    let attention = layer_list(true, attention_bias);
    entries.push(Entry::Mtp(MtpTensor::Fusion));
    entries.push(Entry::Mtp(MtpTensor::EmbeddingNorm));
    entries.push(Entry::Mtp(MtpTensor::HiddenNorm));
    entries.push(Entry::Mtp(MtpTensor::Norm));
    #[cfg(verus_keep_ghost)]
    proof_decl! { let ghost fused = entries@; }
    let mut layer: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            layer <= layers,
            attention@ == layer_tensors(true, attention_bias),
            entries@ == fused + stack_entries(
                Stack::Mtp, mtp_schedule(layers as int), attention_bias, layer as int),
        decreases layers - layer,
    ))]
    while layer < layers {
        push_layer(entries, Stack::Mtp, layer, attention.as_slice());
        layer += 1;
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(mtp_schedule(layers as int)[layer - 1]);
            assert(entries@ =~= fused + stack_entries(
                Stack::Mtp, mtp_schedule(layers as int), attention_bias, layer as int));
        }
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(entries@ =~= before + mtp_entries(attention_bias, layers as int));
    }
}

/// Lists every expected parameter of a model.
///
/// `full_attention` is the base model's layer schedule; `mtp_layers` is the
/// depth of a loaded MTP stage, or `None` when its tensors are not expected.
/// Proved: the list is `contract_entries` with distinct entries and the
/// documented length, at most 15 entries per layer and seven more; entries
/// below `mtp.` exist exactly for a loaded stage; and exactly the head of a
/// tied model reads the embedding's storage.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(entries =>
    ensures
        entries@ == contract_entries(full_attention@, attention_bias, tied, mtp_layers),
        entries.len() == 3 + stack_length(full_attention@, attention_bias)
            + (match mtp_layers {
                Some(layers) => 4 + tensors_per_attention_layer(attention_bias) * layers,
                None => 0,
            }),
        entries.len() <= 7 + 15 * (full_attention.len() + mtp_layers.unwrap_or(0)),
        entries@.no_duplicates(),
        (exists|i: int| 0 <= i < entries.len() && in_mtp_namespace(#[trigger] entries@[i]))
            == (mtp_layers is Some),
        forall|i: int| 0 <= i < entries.len() ==>
            (#[trigger] entries@[i] == Entry::Head(HeadStorage::Embedding))
                == (tied && i == 2 + stack_length(full_attention@, attention_bias)),
))]
pub(super) fn inventory(
    full_attention: &[bool],
    attention_bias: bool,
    tied: bool,
    mtp_layers: Option<usize>,
) -> Vec<Entry> {
    let attention = layer_list(true, attention_bias);
    let delta = layer_list(false, attention_bias);
    let mut entries: Vec<Entry> = Vec::new();
    entries.push(Entry::Embedding);
    let mut layer: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            layer <= full_attention.len(),
            attention@ == layer_tensors(true, attention_bias),
            delta@ == layer_tensors(false, attention_bias),
            entries@ == seq![Entry::Embedding] + stack_entries(
                Stack::Language, full_attention@, attention_bias, layer as int),
        decreases full_attention.len() - layer,
    ))]
    while layer < full_attention.len() {
        let tensors = if full_attention[layer] {
            &attention
        } else {
            &delta
        };
        push_layer(&mut entries, Stack::Language, layer, tensors.as_slice());
        layer += 1;
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(entries@ =~= seq![Entry::Embedding] + stack_entries(
                Stack::Language, full_attention@, attention_bias, layer as int));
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
        assert(entries@ =~= language_entries(full_attention@, attention_bias, tied));
    }
    if let Some(layers) = mtp_layers {
        push_mtp(&mut entries, attention_bias, layers);
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_contract(full_attention@, attention_bias, tied, mtp_layers);
        assert(entries@ =~= contract_entries(full_attention@, attention_bias, tied, mtp_layers));
    }
    entries
}

#[cfg(test)]
#[path = "inventory_tests.rs"]
/// Listed entries against a direct nested-loop definition.
mod tests;
