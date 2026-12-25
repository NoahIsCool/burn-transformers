//! Which checkpoint layers the blocks of an edited backbone reuse.
//!
//! Every block of a recipe may name one checkpoint layer whose parameters it
//! takes over. The checkpoint's tensors are moved into the new model, not
//! copied, so each layer can serve one block only, and it must exist.
//! [`first_unusable_source`] finds the first block that breaks this rule. If
//! none does, distinct reusing blocks read distinct checkpoint layers.
//!
//! Verus checks the function in place through `verus/qwen.rs` (see
//! `verus/README.md`).

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
verus! {

/// Block `block` names a layer that does not exist or that an earlier block already took.
pub open spec fn unusable(sources: Seq<Option<usize>>, available: int, block: int) -> bool {
    match sources[block] {
        Some(source) => {
            ||| source >= available
            ||| sources.subrange(0, block).contains(Some(source))
        },
        None => false,
    }
}

/// Without an unusable source, reusing blocks read distinct, existing layers.
pub proof fn lemma_usable_sources_are_distinct(sources: Seq<Option<usize>>, available: int)
    requires
        forall|block: int| 0 <= block < sources.len() ==> !#[trigger] unusable(sources, available, block),
    ensures
        forall|block: int| 0 <= block < sources.len() ==> match #[trigger] sources[block] {
            Some(source) => source < available,
            None => true,
        },
        forall|i: int, j: int| 0 <= i < j < sources.len() && sources[i] is Some
            ==> #[trigger] sources[i] != #[trigger] sources[j],
{
    assert forall|block: int| 0 <= block < sources.len() implies match #[trigger] sources[block] {
        Some(source) => source < available,
        None => true,
    } by {
        assert(!unusable(sources, available, block));
    }
    assert forall|i: int, j: int| 0 <= i < j < sources.len() && sources[i] is Some implies
        #[trigger] sources[i] != #[trigger] sources[j] by {
        assert(!unusable(sources, available, j));
        assert(sources.subrange(0, j)[i] == sources[i]);
    }
}

} // verus!

/// Returns the first block whose source layer cannot be reused.
///
/// `sources[i]` is the checkpoint layer that block `i` reuses, if any, of
/// `available` layers. Proved: the first block whose layer is out of range or
/// already taken by an earlier block, and `None` exactly when there is none.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(found =>
    ensures
        match found {
            Some(block) => {
                &&& block < sources.len()
                &&& unusable(sources@, available as int, block as int)
                &&& forall|earlier: int| 0 <= earlier < block
                    ==> !#[trigger] unusable(sources@, available as int, earlier)
            },
            None => forall|block: int| 0 <= block < sources.len()
                ==> !#[trigger] unusable(sources@, available as int, block),
        },
))]
pub(super) fn first_unusable_source(sources: &[Option<usize>], available: usize) -> Option<usize> {
    let mut taken = vec![false; available];
    let mut block: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            block <= sources.len(),
            taken.len() == available,
            forall|earlier: int| 0 <= earlier < block
                ==> !#[trigger] unusable(sources@, available as int, earlier),
            forall|layer: int| 0 <= layer < available ==> #[trigger] taken@[layer]
                == sources@.subrange(0, block as int).contains(Some(layer as usize)),
        decreases sources.len() - block,
    ))]
    while block < sources.len() {
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost before = taken@;
            let ghost seen = sources@.subrange(0, block as int);
        }
        if let Some(source) = sources[block] {
            if source >= available || taken[source] {
                return Some(block);
            }
            taken[source] = true;
        }
        block += 1;
        #[cfg(verus_keep_ghost)]
        proof! {
            let next = sources@.subrange(0, block as int);
            assert(next =~= seen.push(sources@[block - 1]));
            assert forall|layer: int| 0 <= layer < available implies #[trigger] taken@[layer]
                == next.contains(Some(layer as usize)) by {
                let wanted = Some(layer as usize);
                if before[layer] {
                    let i = choose|i: int| 0 <= i < seen.len() && seen[i] == wanted;
                    assert(next[i] == wanted);
                }
                if sources@[block - 1] == wanted {
                    assert(next[block - 1] == wanted);
                }
                if next.contains(wanted) && sources@[block - 1] != wanted {
                    let i = choose|i: int| 0 <= i < next.len() && next[i] == wanted;
                    assert(seen[i] == wanted);
                }
            }
        }
    }
    None
}

#[cfg(test)]
#[path = "sources_tests.rs"]
/// Source checks against a set of the layers already taken.
mod tests;
