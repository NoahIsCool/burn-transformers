//! Putting the terms of split projections back together as one module's update.
//!
//! The inverse of splitting an adapter (see [`super::layout`]): the parts of a fused
//! matrix have updates `s D_i U_i` with outputs in the columns `c_i`, and the module
//! needs one pair of factors.
//!
//! * If all parts still have the same `D`, as directly after attaching, the module's
//!   rank stays `r`: `D` is shared and `U` gets the columns of every part.
//! * Otherwise, for example after training the parts separately, the ranks add up:
//!   `D = [D_1 | … | D_n]`, and `U` has the rows of `U_i` below each other, each
//!   filled in the columns `c_i` and zero elsewhere. The product is the same sum of
//!   the parts, so nothing is approximated.
//!
//! Parts without a term contribute zeros. A stack of experts does this for every
//! expert and pads smaller ranks with zeros. Parts whose scales differ are the one
//! case that rounds: the ratio of the scales is multiplied into `U_i`.

use burn::tensor::{IndexingUpdateOp, Tensor, backend::Backend};

use super::{
    AdapterFactors, ExpertStack, ModulePart, ModuleTarget, StackAxes, attach::index_tensor,
};
use crate::{Error, Result, projection::LowRank};

/// One matrix's factors `D: [input, r]` and `U: [r, output]`.
struct Factors<B: Backend> {
    /// Down-projection.
    down: Tensor<B, 2>,
    /// Up-projection.
    up: Tensor<B, 2>,
}

/// Returns the factors and the scale of a module from the terms of its projections.
///
/// `terms` must not be empty.
///
/// # Errors
///
/// Returns an error if the comparison of the down-projections cannot be read.
pub(super) fn fuse<B: Backend>(
    target: &ModuleTarget,
    terms: &[(&ModulePart, LowRank<B>)],
) -> Result<(AdapterFactors<B>, f64)> {
    // One scale serves the module; the first one that is not zero loses nothing.
    let scale = terms
        .iter()
        .map(|(_, term)| term.scale)
        .find(|scale| *scale != 0.0)
        .unwrap_or(0.0);
    let Some(stack) = target.stack() else {
        let terms: Vec<_> = terms.iter().collect();
        let Factors { down, up } = join(target, &terms, scale)?;
        return Ok((AdapterFactors::Matrix { down, up }, scale));
    };
    let mut experts = Vec::with_capacity(stack.experts);
    for expert in 0..stack.experts {
        let terms: Vec<_> = terms
            .iter()
            .filter(|(part, _)| part.expert == expert)
            .collect();
        experts.push(if terms.is_empty() {
            None
        } else {
            Some(join(target, &terms, scale)?)
        });
    }
    Ok((stacked(target, stack, experts)?, scale))
}

/// Joins the terms of one matrix.
fn join<B: Backend>(
    target: &ModuleTarget,
    terms: &[&(&ModulePart, LowRank<B>)],
    scale: f64,
) -> Result<Factors<B>> {
    let output = target.output();
    // Rescaled only if a part had another scale than the module.
    let up = |term: &LowRank<B>| {
        let up = term.up.val();
        if term.scale == scale {
            up
        } else {
            up * (term.scale / scale)
        }
    };
    let scatter = |canvas: Tensor<B, 2>, part: &ModulePart, up: Tensor<B, 2>| {
        let columns = index_tensor(part.outputs.columns(), &canvas.device());
        canvas.select_assign(1, columns, up, IndexingUpdateOp::Add)
    };
    let canvas = |term: &LowRank<B>| {
        let up = term.up.val();
        Tensor::<B, 2>::zeros([term.rank(), output], (&up.device(), up.dtype()))
    };
    if let [(part, term)] = terms
        && part.outputs.consecutive_from() == Some(0)
        && part.outputs.count() == output
    {
        return Ok(Factors {
            down: term.down.val(),
            up: up(term),
        });
    }
    let (_, first) = terms[0];
    if same_down(terms)? {
        let joined = terms.iter().fold(canvas(first), |canvas, (part, term)| {
            scatter(canvas, part, up(term))
        });
        return Ok(Factors {
            down: first.down.val(),
            up: joined,
        });
    }
    let (downs, ups) = terms
        .iter()
        .map(|(part, term)| (term.down.val(), scatter(canvas(term), part, up(term))))
        .unzip();
    Ok(Factors {
        down: Tensor::cat(downs, 1),
        up: Tensor::cat(ups, 0),
    })
}

/// Returns whether all terms have the same down-projection, entry by entry.
fn same_down<B: Backend>(terms: &[&(&ModulePart, LowRank<B>)]) -> Result<bool> {
    let (_, first) = terms[0];
    if terms.iter().any(|(_, term)| term.rank() != first.rank()) {
        return Ok(false);
    }
    let reference = first.down.val();
    let flags: Vec<_> = terms[1..]
        .iter()
        .map(|(_, term)| term.down.val().equal(reference.clone()).all())
        .collect();
    if flags.is_empty() {
        return Ok(true);
    }
    let flags: Vec<bool> = Tensor::cat(flags, 0)
        .into_data()
        .convert::<bool>()
        .into_vec()
        .map_err(|_| {
            Error::BackendCapability("failed to compare the parts of a fused adapter".into())
        })?;
    Ok(flags.into_iter().all(|same| same))
}

/// Stacks the factors of every expert, padded with zeros to one rank.
fn stacked<B: Backend>(
    target: &ModuleTarget,
    ExpertStack { axes, .. }: ExpertStack,
    experts: Vec<Option<Factors<B>>>,
) -> Result<AdapterFactors<B>> {
    let reference = experts
        .iter()
        .flatten()
        .next()
        .map(|factors| (factors.up.device(), factors.up.dtype()))
        .ok_or_else(|| {
            Error::configuration("adapter.layout", "a stacked module has no adapted expert")
        })?;
    let (device, dtype) = reference;
    let rank = experts
        .iter()
        .flatten()
        .map(|factors| factors.up.dims()[0])
        .max()
        .unwrap_or(0);
    let zeros = |shape: [usize; 2]| Tensor::<B, 2>::zeros(shape, (&device, dtype));
    let (input, output) = (target.input(), target.output());
    let (downs, ups): (Vec<_>, Vec<_>) = experts
        .into_iter()
        .map(|factors| match factors {
            None => (zeros([input, rank]), zeros([rank, output])),
            Some(Factors { down, up }) => match rank - up.dims()[0] {
                0 => (down, up),
                missing => (
                    Tensor::cat(vec![down, zeros([input, missing])], 1),
                    Tensor::cat(vec![up, zeros([missing, output])], 0),
                ),
            },
        })
        .unzip();
    let transposed = |matrices: Vec<Tensor<B, 2>>| {
        matrices
            .into_iter()
            .map(Tensor::transpose)
            .collect::<Vec<_>>()
    };
    let (first, second) = match axes {
        StackAxes::InputOutput => (downs, ups),
        StackAxes::OutputInput => (transposed(ups), transposed(downs)),
    };
    Ok(AdapterFactors::Stacked {
        first: Tensor::stack(first, 0),
        second: Tensor::stack(second, 0),
    })
}

#[cfg(test)]
#[path = "fuse_tests.rs"]
mod tests;
