//! Layer overrides of a staged stack.
//!
//! A staged pass ([`StagedModel`](crate::architecture::StagedModel)) carries
//! attention overrides for single layers, each with the address of its layer.
//! An address names a stack and an index, so it can miss the executed stack of
//! `L` layers: it may name another stack, or an index of `L` or more. Such an
//! override would silently have no effect, so [`overridden_layers`] refuses
//! it, and otherwise marks the layers whose attention is overridden. Unmarked
//! layers keep the architecture's own connectivity and execution path.
//!
//! Verus checks the function in place through `verus/models.rs` (see
//! `verus/README.md`). A family passes each address as the index within its
//! own stack, or `None` for a layer of another stack.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
verus! {

/// `address` names a layer of a stack of `layers` layers.
pub open spec fn names_layer(address: Option<usize>, layers: int) -> bool {
    match address {
        Some(layer) => layer < layers,
        None => false,
    }
}

} // verus!

/// Marks the layers of a stack of `layers` layers that an override addresses.
///
/// Proved: `None` exactly when some address names no layer of the stack;
/// otherwise there is one mark per layer, set exactly when some address is
/// that layer.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(marked =>
    ensures
        match marked {
            Some(marked) => {
                &&& marked.len() == layers
                &&& forall|i: int| 0 <= i < addresses.len()
                    ==> #[trigger] names_layer(addresses@[i], layers as int)
                &&& forall|layer: int| 0 <= layer < layers
                    ==> #[trigger] marked@[layer] == addresses@.contains(Some(layer as usize))
            },
            None => exists|i: int| 0 <= i < addresses.len()
                && !#[trigger] names_layer(addresses@[i], layers as int),
        },
))]
pub(crate) fn overridden_layers(addresses: &[Option<usize>], layers: usize) -> Option<Vec<bool>> {
    let mut marked = vec![false; layers];
    let mut index: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= addresses.len(),
            marked.len() == layers,
            forall|i: int| 0 <= i < index
                ==> #[trigger] names_layer(addresses@[i], layers as int),
            forall|layer: int| 0 <= layer < layers ==> #[trigger] marked@[layer]
                == addresses@.subrange(0, index as int).contains(Some(layer as usize)),
        decreases addresses.len() - index,
    ))]
    while index < addresses.len() {
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost before = marked@;
            let ghost seen = addresses@.subrange(0, index as int);
        }
        let layer = match addresses[index] {
            Some(layer) => layer,
            None => {
                #[cfg(verus_keep_ghost)]
                proof! { assert(!names_layer(addresses@[index as int], layers as int)); }
                return None;
            }
        };
        if layer >= layers {
            #[cfg(verus_keep_ghost)]
            proof! { assert(!names_layer(addresses@[index as int], layers as int)); }
            return None;
        }
        marked[layer] = true;
        index += 1;
        #[cfg(verus_keep_ghost)]
        proof! {
            let next = addresses@.subrange(0, index as int);
            assert(next =~= seen.push(addresses@[index - 1]));
            assert forall|other: int| 0 <= other < layers implies #[trigger] marked@[other]
                == next.contains(Some(other as usize)) by {
                let wanted = Some(other as usize);
                if before[other] {
                    let i = choose|i: int| 0 <= i < seen.len() && seen[i] == wanted;
                    assert(next[i] == wanted);
                }
                if other == layer {
                    assert(next[index - 1] == wanted);
                }
                if next.contains(wanted) && other != layer {
                    let i = choose|i: int| 0 <= i < next.len() && next[i] == wanted;
                    assert(seen[i] == wanted);
                }
            }
        }
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(addresses@.subrange(0, index as int) =~= addresses@);
    }
    Some(marked)
}

#[cfg(test)]
#[path = "staging_tests.rs"]
/// Override marks against direct membership.
mod tests;
