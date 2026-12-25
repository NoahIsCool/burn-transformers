//! Ordered tensor inventory of a T5 checkpoint contract.
//!
//! The contract lists one entry per model parameter, and the loader accepts a
//! checkpoint only if it produces exactly those entries. [`inventory`] decides
//! which entries exist and in which order; [`super`] turns each one into
//! names, a shape, and a mapping.
//!
//! Every block holds self-attention (four matrices and a norm) and a
//! feed-forward network (two matrices, or three with a gate, and a norm); a
//! decoder block adds cross-attention (four matrices and a norm). Block zero
//! of a stack also owns the relative-position table that its later blocks
//! reuse. With `g = 1` for gated networks, `E` encoder and `D` decoder blocks,
//! and `[p]` = 1 if `p` holds and 0 otherwise, the list holds
//!
//! ```text
//! 1                                shared embedding
//! E (8 + g) + [E > 0] + 1          encoder blocks and final norm
//! D (13 + g) + [D > 0] + 1         decoder blocks and final norm
//! 1                                vocabulary head
//! ```
//!
//! entries. A tied model lists its head too, but the entry reads the shared
//! embedding's storage.
//!
//! # Verified properties
//!
//! Verus checks every function here in place through `verus/t5_gpt.rs` (see
//! `verus/README.md`): for every pair of depths, gate, and tie, the list is
//! exactly the shared embedding, the encoder's blocks in order and its norm,
//! the decoder's blocks in order and its norm, and the head; its length is
//! the closed form above, hence larger than the number of blocks; no entry
//! occurs twice; each nonempty stack owns exactly one relative-position
//! table, in block zero; and only a tied head reads another entry's storage.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Transformer stack with its own checkpoint namespace.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Stack {
    /// Bidirectional encoder.
    Encoder,
    /// Causal decoder with cross-attention.
    Decoder,
}

/// Matrix of one attention module.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Projection {
    /// Query projection.
    Query,
    /// Key projection.
    Key,
    /// Value projection.
    Value,
    /// Output projection.
    Output,
}

/// Matrix of one feed-forward network.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FeedForwardMatrix {
    /// Input matrix `wi` of a dense network.
    Input,
    /// Nonlinear gate `wi_0` of a gated network.
    Gate,
    /// Linear value `wi_1` of a gated network.
    Value,
    /// Output matrix `wo`.
    Output,
}

/// Parameter tensor of one block.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BlockTensor {
    /// Self-attention matrix.
    SelfAttention(
        /// Which matrix.
        Projection,
    ),
    /// Relative-position table that the whole stack shares.
    RelativeBias,
    /// Norm before self-attention.
    SelfAttentionNorm,
    /// Cross-attention matrix.
    CrossAttention(
        /// Which matrix.
        Projection,
    ),
    /// Norm before cross-attention.
    CrossAttentionNorm,
    /// Feed-forward matrix.
    FeedForward(
        /// Which matrix.
        FeedForwardMatrix,
    ),
    /// Norm before the feed-forward network.
    FeedForwardNorm,
}

/// Storage that the vocabulary head reads.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HeadStorage {
    /// The head's own checkpoint tensor.
    Own,
    /// The shared token embedding of a tied model.
    Embedding,
}

/// One expected model parameter.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Entry {
    /// Token embedding that both stacks share.
    Embedding,
    /// Tensor of a block.
    Block {
        /// Stack that the block belongs to.
        stack: Stack,
        /// Block index within its stack.
        block: usize,
        /// Tensor of that block.
        tensor: BlockTensor,
    },
    /// Final norm of a stack.
    Norm(
        /// Which stack.
        Stack,
    ),
    /// Vocabulary head.
    Head(
        /// Storage it reads.
        HeadStorage,
    ),
}

#[cfg(verus_keep_ghost)]
verus! {

/// Tensors of one block, in contract order; `first` marks block zero.
pub(super) open spec fn block_tensors(stack: Stack, first: bool, gated: bool) -> Seq<BlockTensor> {
    seq![
        BlockTensor::SelfAttention(Projection::Query),
        BlockTensor::SelfAttention(Projection::Key),
        BlockTensor::SelfAttention(Projection::Value),
        BlockTensor::SelfAttention(Projection::Output),
    ] + (if first {
        seq![BlockTensor::RelativeBias]
    } else {
        Seq::empty()
    }) + seq![BlockTensor::SelfAttentionNorm] + (if stack is Decoder {
        seq![
            BlockTensor::CrossAttention(Projection::Query),
            BlockTensor::CrossAttention(Projection::Key),
            BlockTensor::CrossAttention(Projection::Value),
            BlockTensor::CrossAttention(Projection::Output),
            BlockTensor::CrossAttentionNorm,
        ]
    } else {
        Seq::empty()
    }) + (if gated {
        seq![
            BlockTensor::FeedForward(FeedForwardMatrix::Gate),
            BlockTensor::FeedForward(FeedForwardMatrix::Value),
        ]
    } else {
        seq![BlockTensor::FeedForward(FeedForwardMatrix::Input)]
    }) + seq![
        BlockTensor::FeedForward(FeedForwardMatrix::Output),
        BlockTensor::FeedForwardNorm,
    ]
}

/// `tensors` as entries of block `block` of `stack`.
pub(super) open spec fn in_block(stack: Stack, block: int, tensors: Seq<BlockTensor>) -> Seq<
    Entry,
> {
    tensors.map_values(
        |tensor: BlockTensor| Entry::Block { stack, block: block as usize, tensor },
    )
}

/// Entries of the first `blocks` blocks of a stack.
pub(super) open spec fn block_entries(stack: Stack, blocks: int, gated: bool) -> Seq<Entry>
    decreases blocks,
{
    if blocks <= 0 {
        Seq::empty()
    } else {
        block_entries(stack, blocks - 1, gated) + in_block(
            stack,
            blocks - 1,
            block_tensors(stack, blocks == 1, gated),
        )
    }
}

/// Entries of a whole stack: its blocks, then its final norm.
pub(super) open spec fn stack_entries(stack: Stack, blocks: int, gated: bool) -> Seq<Entry> {
    block_entries(stack, blocks, gated).push(Entry::Norm(stack))
}

/// The complete contract: embedding, encoder, decoder, head.
pub(super) open spec fn contract_entries(
    encoder_blocks: int,
    decoder_blocks: int,
    gated: bool,
    tied: bool,
) -> Seq<Entry> {
    seq![Entry::Embedding] + stack_entries(Stack::Encoder, encoder_blocks, gated)
        + stack_entries(Stack::Decoder, decoder_blocks, gated) + seq![
        Entry::Head(if tied { HeadStorage::Embedding } else { HeadStorage::Own }),
    ]
}

/// Number of tensors of a block that is not the first of its stack.
pub(super) open spec fn tensors_per_block(stack: Stack, gated: bool) -> int {
    (if stack is Decoder { 13int } else { 8int }) + if gated { 1int } else { 0int }
}

/// Number of entries of a whole stack.
pub(super) open spec fn stack_length(stack: Stack, blocks: int, gated: bool) -> int {
    blocks * tensors_per_block(stack, gated) + (if blocks > 0 { 1int } else { 0int }) + 1
}

/// The relative-position table of `stack`.
pub(super) open spec fn relative_bias(stack: Stack) -> Entry {
    Entry::Block { stack, block: 0, tensor: BlockTensor::RelativeBias }
}

/// One block lists distinct tensors, and a relative-position table exactly in
/// the first block of its stack.
proof fn lemma_block_tensors(stack: Stack, first: bool, gated: bool)
    ensures
        ({
            let tensors = block_tensors(stack, first, gated);
            &&& tensors.no_duplicates()
            &&& tensors.len() == tensors_per_block(stack, gated) + if first { 1int } else { 0int }
            &&& first ==> tensors[4] is RelativeBias
            &&& forall|i: int| 0 <= i < tensors.len() && #[trigger] tensors[i] is RelativeBias
                ==> first
        }),
{
}

/// The blocks of a stack have the documented length, list no entry twice, and
/// list only entries of their own blocks; block zero alone owns a table.
proof fn lemma_block_entries(stack: Stack, blocks: int, gated: bool)
    requires
        0 <= blocks <= usize::MAX,
    ensures
        block_entries(stack, blocks, gated).len() == stack_length(stack, blocks, gated) - 1,
        block_entries(stack, blocks, gated).no_duplicates(),
        forall|i: int| 0 <= i < block_entries(stack, blocks, gated).len()
            ==> (#[trigger] block_entries(stack, blocks, gated)[i]
                matches Entry::Block { stack: owner, block, tensor }
                && owner == stack && block < blocks
                && (tensor is RelativeBias ==> block == 0)),
        blocks > 0 ==> block_entries(stack, blocks, gated).contains(relative_bias(stack)),
    decreases blocks,
{
    hide(block_tensors);
    if blocks > 0 {
        let earlier = block_entries(stack, blocks - 1, gated);
        let tensors = block_tensors(stack, blocks == 1, gated);
        let last = in_block(stack, blocks - 1, tensors);
        let all = block_entries(stack, blocks, gated);
        lemma_block_entries(stack, blocks - 1, gated);
        lemma_block_tensors(stack, blocks == 1, gated);
        assert(all == earlier + last);
        assert(blocks * tensors_per_block(stack, gated) == (blocks - 1) * tensors_per_block(
            stack,
            gated,
        ) + tensors_per_block(stack, gated)) by (nonlinear_arith);
        assert forall|i: int, j: int| 0 <= i < j < all.len() implies all[i] != all[j] by {
            if i >= earlier.len() {
                assert(tensors[i - earlier.len()] != tensors[j - earlier.len()]);
            } else if j < earlier.len() {
                assert(earlier[i] != earlier[j]);
            } else {
                assert(all[i] == earlier[i]);
            }
        }
        if blocks == 1 {
            assert(all[4] == relative_bias(stack));
        } else {
            let table = choose|i: int| 0 <= i < earlier.len() && earlier[i] == relative_bias(stack);
            assert(all[table] == relative_bias(stack));
        }
    }
}

/// Every table in `entries` belongs to block zero of its stack.
pub(super) open spec fn tables_in_first_blocks(entries: Seq<Entry>) -> bool {
    forall|i: int| 0 <= i < entries.len() ==> (#[trigger] entries[i] matches Entry::Block {
        block,
        tensor,
        ..
    } ==> (tensor is RelativeBias ==> block == 0))
}

/// Length, distinctness, table owners, and the tied head of the complete contract.
proof fn lemma_contract(encoder_blocks: int, decoder_blocks: int, gated: bool, tied: bool)
    requires
        0 <= encoder_blocks <= usize::MAX,
        0 <= decoder_blocks <= usize::MAX,
    ensures
        ({
            let entries = contract_entries(encoder_blocks, decoder_blocks, gated, tied);
            &&& entries.len() == 2 + stack_length(Stack::Encoder, encoder_blocks, gated)
                + stack_length(Stack::Decoder, decoder_blocks, gated)
            &&& entries.no_duplicates()
            &&& tables_in_first_blocks(entries)
            &&& entries.contains(relative_bias(Stack::Encoder)) == (encoder_blocks > 0)
            &&& entries.contains(relative_bias(Stack::Decoder)) == (decoder_blocks > 0)
            &&& forall|i: int| 0 <= i < entries.len() ==>
                (#[trigger] entries[i] == Entry::Head(HeadStorage::Embedding))
                    == (tied && i == entries.len() - 1)
        }),
{
    let entries = contract_entries(encoder_blocks, decoder_blocks, gated, tied);
    let encoder = block_entries(Stack::Encoder, encoder_blocks, gated);
    let decoder = block_entries(Stack::Decoder, decoder_blocks, gated);
    lemma_block_entries(Stack::Encoder, encoder_blocks, gated);
    lemma_block_entries(Stack::Decoder, decoder_blocks, gated);
    let second = 2 + encoder.len() as int;
    let head = second + decoder.len() + 1;
    assert(entries.len() == head + 1);
    // Position of every entry: embedding, encoder, its norm, decoder, its norm, head.
    assert forall|i: int| 1 <= i <= encoder.len() implies #[trigger] entries[i]
        == encoder[i - 1] by {}
    assert(entries[second - 1] == Entry::Norm(Stack::Encoder));
    assert forall|i: int| second <= i < second + decoder.len() implies #[trigger] entries[i]
        == decoder[i - second] by {}
    assert(entries[head - 1] == Entry::Norm(Stack::Decoder));
    assert forall|i: int, j: int| 0 <= i < j < entries.len() implies entries[i] != entries[j] by {
        if 1 <= i && j <= encoder.len() {
            assert(encoder[i - 1] != encoder[j - 1]);
        } else if second <= i && j < second + decoder.len() {
            assert(decoder[i - second] != decoder[j - second]);
        }
    }
    if encoder_blocks > 0 {
        let table = choose|i: int|
            0 <= i < encoder.len() && encoder[i] == relative_bias(Stack::Encoder);
        assert(entries[table + 1] == relative_bias(Stack::Encoder));
    }
    if decoder_blocks > 0 {
        let table = choose|i: int|
            0 <= i < decoder.len() && decoder[i] == relative_bias(Stack::Decoder);
        assert(entries[table + second] == relative_bias(Stack::Decoder));
    }
}

} // verus!

/// Lists the tensors of one block.
///
/// Proved: exactly self-attention with its norm (and the relative-position
/// table in the first block of a stack), then in a decoder cross-attention
/// with its norm, then the feed-forward network with its norm.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(tensors =>
    ensures
        tensors@ == block_tensors(stack, first, gated),
))]
fn block_list(stack: Stack, first: bool, gated: bool) -> Vec<BlockTensor> {
    let mut tensors: Vec<BlockTensor> = vec![
        BlockTensor::SelfAttention(Projection::Query),
        BlockTensor::SelfAttention(Projection::Key),
        BlockTensor::SelfAttention(Projection::Value),
        BlockTensor::SelfAttention(Projection::Output),
    ];
    if first {
        tensors.push(BlockTensor::RelativeBias);
    }
    tensors.push(BlockTensor::SelfAttentionNorm);
    match stack {
        Stack::Encoder => {}
        Stack::Decoder => {
            tensors.push(BlockTensor::CrossAttention(Projection::Query));
            tensors.push(BlockTensor::CrossAttention(Projection::Key));
            tensors.push(BlockTensor::CrossAttention(Projection::Value));
            tensors.push(BlockTensor::CrossAttention(Projection::Output));
            tensors.push(BlockTensor::CrossAttentionNorm);
        }
    }
    if gated {
        tensors.push(BlockTensor::FeedForward(FeedForwardMatrix::Gate));
        tensors.push(BlockTensor::FeedForward(FeedForwardMatrix::Value));
    } else {
        tensors.push(BlockTensor::FeedForward(FeedForwardMatrix::Input));
    }
    tensors.push(BlockTensor::FeedForward(FeedForwardMatrix::Output));
    tensors.push(BlockTensor::FeedForwardNorm);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(tensors@ =~= block_tensors(stack, first, gated));
    }
    tensors
}

/// Appends `tensors` as entries of block `block` of `stack`.
///
/// Proved: appends one entry per tensor, in order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    ensures
        final(entries)@ == old(entries)@ + in_block(stack, block as int, tensors@),
))]
fn push_block(entries: &mut Vec<Entry>, stack: Stack, block: usize, tensors: &[BlockTensor]) {
    #[cfg(verus_keep_ghost)]
    proof_decl! { let ghost before = entries@; }
    let mut index: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= tensors.len(),
            entries@ == before
                + in_block(stack, block as int, tensors@.subrange(0, index as int)),
        decreases tensors.len() - index,
    ))]
    while index < tensors.len() {
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(tensors@.subrange(0, index + 1)
                =~= tensors@.subrange(0, index as int).push(tensors@[index as int]));
        }
        entries.push(Entry::Block {
            stack,
            block,
            tensor: tensors[index],
        });
        index += 1;
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(entries@ =~= before
                + in_block(stack, block as int, tensors@.subrange(0, index as int)));
        }
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(tensors@.subrange(0, tensors.len() as int) =~= tensors@);
    }
}

/// Appends a stack of `blocks` blocks and its final norm.
///
/// Proved: appends exactly the entries of `stack_entries`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    ensures
        final(entries)@ == old(entries)@ + stack_entries(stack, blocks as int, gated),
))]
fn push_stack(entries: &mut Vec<Entry>, stack: Stack, blocks: usize, gated: bool) {
    #[cfg(verus_keep_ghost)]
    proof_decl! { let ghost before = entries@; }
    let first = block_list(stack, true, gated);
    let later = block_list(stack, false, gated);
    let mut block: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            block <= blocks,
            first@ == block_tensors(stack, true, gated),
            later@ == block_tensors(stack, false, gated),
            entries@ == before + block_entries(stack, block as int, gated),
        decreases blocks - block,
    ))]
    while block < blocks {
        let tensors = if block == 0 { &first } else { &later };
        push_block(entries, stack, block, tensors.as_slice());
        block += 1;
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(entries@ =~= before + block_entries(stack, block as int, gated));
        }
    }
    entries.push(Entry::Norm(stack));
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(entries@ =~= before + stack_entries(stack, blocks as int, gated));
    }
}

/// Lists every expected parameter of a model.
///
/// Proved: the list is `contract_entries` with distinct entries and the
/// documented length, which exceeds the number of blocks; every nonempty
/// stack owns one relative-position table, in block zero; and exactly the
/// last entry of a tied model reads the embedding's storage.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(entries =>
    ensures
        entries@ == contract_entries(encoder_blocks as int, decoder_blocks as int, gated, tied),
        entries.len() == 2 + stack_length(Stack::Encoder, encoder_blocks as int, gated)
            + stack_length(Stack::Decoder, decoder_blocks as int, gated),
        entries.len() > encoder_blocks + decoder_blocks,
        entries@.no_duplicates(),
        tables_in_first_blocks(entries@),
        entries@.contains(relative_bias(Stack::Encoder)) == (encoder_blocks > 0),
        entries@.contains(relative_bias(Stack::Decoder)) == (decoder_blocks > 0),
        forall|i: int| 0 <= i < entries.len() ==>
            (#[trigger] entries@[i] == Entry::Head(HeadStorage::Embedding))
                == (tied && i == entries.len() - 1),
))]
pub(super) fn inventory(
    encoder_blocks: usize,
    decoder_blocks: usize,
    gated: bool,
    tied: bool,
) -> Vec<Entry> {
    let mut entries: Vec<Entry> = Vec::new();
    entries.push(Entry::Embedding);
    push_stack(&mut entries, Stack::Encoder, encoder_blocks, gated);
    push_stack(&mut entries, Stack::Decoder, decoder_blocks, gated);
    entries.push(Entry::Head(if tied {
        HeadStorage::Embedding
    } else {
        HeadStorage::Own
    }));
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_contract(encoder_blocks as int, decoder_blocks as int, gated, tied);
        assert(entries@ =~= contract_entries(
            encoder_blocks as int, decoder_blocks as int, gated, tied));
        assert(encoder_blocks * tensors_per_block(Stack::Encoder, gated) >= encoder_blocks)
            by (nonlinear_arith)
            requires tensors_per_block(Stack::Encoder, gated) >= 1, encoder_blocks >= 0;
        assert(decoder_blocks * tensors_per_block(Stack::Decoder, gated) >= decoder_blocks)
            by (nonlinear_arith)
            requires tensors_per_block(Stack::Decoder, gated) >= 1, decoder_blocks >= 0;
    }
    entries
}

#[cfg(test)]
#[path = "inventory_tests.rs"]
/// Listed entries against a direct nested-loop definition.
mod tests;
