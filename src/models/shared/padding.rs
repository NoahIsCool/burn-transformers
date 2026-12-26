//! Padding of a complete pass and of its stages, as their hooks see it.

use burn::tensor::backend::Backend;

use crate::{
    Result, TokenMask,
    intervention::{Hooks, Padding, PointInfo, PointValidity},
};

/// Declares the padding of the points that an action reads.
///
/// `points` lists the catalog of the pass, whose axes say which entries belong to a
/// padded token, and for an attention matrix to a padded query or key. The other points
/// keep what the model computed: a mask costs time, makes attention materialize a matrix
/// that nobody reads, and would hand an added layer exact zeros. A malformed mask, or
/// one on another device than `device`, declares nothing, so that input validation
/// reports it inside the scope.
///
/// # Errors
///
/// Returns a configuration error for a point that does not run over the tokens of `mask`.
pub(crate) fn padding_validity<B: Backend>(
    points: impl FnOnce() -> Vec<PointInfo>,
    mask: Option<&TokenMask<B>>,
    device: &B::Device,
    hooks: &Hooks<'_, B>,
) -> Result<Vec<PointValidity<B>>> {
    let Some(mask) = mask.map(TokenMask::as_tensor) else {
        return Ok(Vec::new());
    };
    if hooks.is_empty() || mask.dims().contains(&0) || mask.device() != *device {
        return Ok(Vec::new());
    }
    let padding = Padding::new(mask.clone().int().bool());
    points()
        .into_iter()
        .filter(|point| hooks.is_requested(point.clone()))
        .map(|point| padding.validity(point))
        .collect()
}

/// Runs a stage of a complete pass, whose `points` read zero at the padding of `mask`.
///
/// Hooks then see in each stage what they see in the whole pass. `device` holds the model.
///
/// # Errors
///
/// Returns the errors of [`padding_validity`], of the hook scope, and of `forward`.
pub(crate) fn run_padded<'a, B: Backend, T>(
    points: Vec<PointInfo>,
    mask: Option<TokenMask<B>>,
    device: &B::Device,
    hooks: &mut Hooks<'a, B>,
    forward: impl FnOnce(&mut Hooks<'a, B>) -> Result<T>,
) -> Result<T> {
    let validity = padding_validity(|| points.clone(), mask.as_ref(), device, hooks)?;
    hooks.run_with_validity(points, validity, forward)
}
