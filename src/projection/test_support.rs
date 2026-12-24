//! Deterministic projections, adapters and visitors for tests here and in other modules.

use burn::{
    module::{Module, ModuleMapper, ModuleVisitor, Param},
    tensor::{DType, Tensor, TensorData, backend::Backend, bf16, f16},
};

use super::{LowRank, Projection};
use crate::checkpoint::quantization::{
    QuantizationGroupSize, SymmetricQuantization, WeightQuantizationConfig, quantize_tensor_data,
};

/// Dense `[rows, columns]` matrix whose row-major entries are `sin(0.731 i + salt)`.
pub(crate) fn matrix<B: Backend>(rows: usize, columns: usize, salt: f32) -> Tensor<B, 2> {
    let values: Vec<f32> = (0..rows * columns)
        .map(|index| (index as f32 * 0.731 + salt).sin())
        .collect();
    Tensor::from_data(
        TensorData::new(values, [rows, columns]),
        &Default::default(),
    )
}

/// Packed `[input, output]` weight, stored through the checkpoint's `[output, input]` layout.
pub(crate) fn packed<B: Backend>(
    input: usize,
    output: usize,
    scheme: SymmetricQuantization,
) -> Tensor<B, 2> {
    let values = matrix::<B>(output, input, 0.3).into_data();
    let quantized = quantize_tensor_data(
        &values,
        WeightQuantizationConfig {
            scheme,
            group_size: QuantizationGroupSize::new(32).expect("supported group"),
        },
    )
    .expect("reference quantization");
    Tensor::from_data(
        quantized.into_burn_qfloat_data().expect("Burn matrix"),
        &Default::default(),
    )
    .transpose()
}

/// Projection `input -> output` with reproducible parameters and no adapter.
pub(crate) fn plain<B: Backend>([input, output]: [usize; 2], bias: bool) -> Projection<B> {
    Projection::new(
        Param::from_tensor(matrix(input, output, 0.3)),
        bias.then(|| Param::from_tensor(matrix(1, output, 1.1).reshape([output]))),
    )
}

/// Rounds a number to the half-precision `dtype` on the host.
pub(super) fn rounded(value: f32, dtype: DType) -> f32 {
    match dtype {
        DType::F16 => f16::from_f32(value).to_f32(),
        DType::BF16 => bf16::from_f32(value).to_f32(),
        _ => panic!("{dtype:?} is no half-precision dtype"),
    }
}

/// Values of a tensor of any floating dtype, in F32 and row-major order.
pub(super) fn floats<B: Backend, const D: usize>(tensor: Tensor<B, D>) -> Vec<f32> {
    let data = tensor.cast(DType::F32).into_data();
    data.to_vec().expect("F32 values")
}

/// Adapter `input -> rank -> output` with reproducible factors; `salt` tells adapters apart.
pub(crate) fn adapter<B: Backend>(
    name: &str,
    [input, rank, output]: [usize; 3],
    scale: f64,
    salt: f32,
) -> LowRank<B> {
    LowRank::new(
        name,
        Param::from_tensor(matrix(input, rank, salt)),
        Param::from_tensor(matrix(rank, output, salt + 5.0)),
        scale,
    )
    .expect("fitting factors")
}

/// Casts every floating parameter, adapter factors included, to one dtype.
pub(crate) struct Cast(
    /// Dtype of every mapped parameter.
    pub(crate) DType,
);

impl<B: Backend> ModuleMapper<B> for Cast {
    /// Converts the value and keeps the parameter's identity.
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        param.map(|tensor| tensor.cast(self.0))
    }
}

/// Everything a visitor or mapper observes in a module, in order.
#[derive(Default)]
pub(super) struct Trace(
    /// One line per entered field, left field or parameter.
    pub(super) Vec<String>,
);

impl Trace {
    /// Events of one immutable visit.
    pub(super) fn visit<B: Backend, M: Module<B>>(module: &M) -> Vec<String> {
        let mut trace = Self::default();
        module.visit(&mut trace);
        trace.0
    }

    /// Events of one mapping pass.
    pub(super) fn map<B: Backend, M: Module<B>>(module: M) -> Vec<String> {
        let mut trace = Self::default();
        module.map(&mut trace);
        trace.0
    }
}

impl<B: Backend> ModuleVisitor<B> for Trace {
    /// Records an entered field with its container's name.
    fn enter_module(&mut self, name: &str, container: &str) {
        self.0.push(format!("enter {container}.{name}"));
    }

    /// Records a left field with its container's name.
    fn exit_module(&mut self, name: &str, container: &str) {
        self.0.push(format!("exit {container}.{name}"));
    }

    /// Records a parameter by identity.
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        self.0.push(format!("rank-{D} parameter {}", param.id));
    }
}

impl<B: Backend> ModuleMapper<B> for Trace {
    /// Records an entered field with its container's name.
    fn enter_module(&mut self, name: &str, container: &str) {
        self.0.push(format!("enter {container}.{name}"));
    }

    /// Records a left field with its container's name.
    fn exit_module(&mut self, name: &str, container: &str) {
        self.0.push(format!("exit {container}.{name}"));
    }

    /// Records a parameter by identity and returns it unchanged.
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        self.0.push(format!("rank-{D} parameter {}", param.id));
        param
    }
}
