//! Lazily created starting values of trainable dictionaries.
//!
//! Nothing is allocated until a parameter is first read. A loader that
//! replaces every parameter therefore never creates the random matrices,
//! which for a dictionary of a million features would cost gigabytes.

use std::sync::{Arc, OnceLock};

use burn::{
    module::{Param, ParamId},
    tensor::{Distribution, Shape, Tensor, backend::Backend},
};

use crate::operations;

/// Zero-initialized trainable parameter.
pub(super) fn zeros<B: Backend, const D: usize>(
    shape: [usize; D],
    device: &B::Device,
) -> Param<Tensor<B, D>> {
    constant(shape, 0.0, device)
}

/// Trainable parameter whose elements all start at `value`.
pub(super) fn constant<B: Backend, const D: usize>(
    shape: [usize; D],
    value: f64,
    device: &B::Device,
) -> Param<Tensor<B, D>> {
    lazy(shape, device, move |device| {
        Tensor::full(shape, value, device)
    })
}

/// Creates a parameter whose value `create` computes on first use.
fn lazy<B: Backend, const D: usize>(
    shape: [usize; D],
    device: &B::Device,
    create: impl Fn(&B::Device) -> Tensor<B, D> + Send + Sync + 'static,
) -> Param<Tensor<B, D>> {
    Param::uninitialized(
        ParamId::new(),
        move |device, require_grad| create(device).detach().set_require_grad(require_grad),
        device.clone(),
        true,
        Shape::from(shape),
    )
}

/// Random unit vectors from which a decoder and its transposed encoder both start.
///
/// Rows are independent and uniform on the unit sphere of `width` dimensions
/// (normalized Gaussian vectors). The two parameters share one draw: whichever
/// is read first computes it.
#[derive(Clone, Debug)]
pub(super) struct InitialDirections<B: Backend> {
    /// The draw, `[features, width]`, once one parameter needed it.
    rows: Arc<OnceLock<Tensor<B, 2>>>,
    /// Number of unit vectors.
    features: usize,
    /// Length of each vector.
    width: usize,
}

impl<B: Backend> InitialDirections<B> {
    /// Describes the draw without making it.
    pub(super) fn new(features: usize, width: usize) -> Self {
        Self {
            rows: Arc::new(OnceLock::new()),
            features,
            width,
        }
    }

    /// Computes the draw or returns the existing one.
    fn draw(&self, device: &B::Device) -> Tensor<B, 2> {
        self.rows
            .get_or_init(|| {
                let normal = Tensor::random(
                    [self.features, self.width],
                    Distribution::Normal(0.0, 1.0),
                    device,
                );
                // The smallest positive F16 keeps a (probability zero) zero row finite.
                let norm = normal.clone().square().sum_dim(1).sqrt().clamp_min(1e-7);
                normal / norm
            })
            .clone()
    }

    /// The vectors as decoder rows, `[features, width]`.
    pub(super) fn rows(&self, device: &B::Device) -> Param<Tensor<B, 2>> {
        let directions = self.clone();
        lazy([self.features, self.width], device, move |device| {
            directions.draw(device)
        })
    }

    /// The vectors as encoder columns, `[width, features]`.
    pub(super) fn columns(&self, device: &B::Device) -> Param<Tensor<B, 2>> {
        let directions = self.clone();
        lazy([self.width, self.features], device, move |device| {
            operations::contiguous_where_preferred(directions.draw(device).transpose())
        })
    }
}

#[cfg(test)]
#[path = "initialization_tests.rs"]
mod tests;
