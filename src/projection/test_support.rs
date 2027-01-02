//! Deterministic projections, adapters and visitors for tests here and in other modules.

use burn::{
    module::{Module, ModuleMapper, ModuleVisitor, Param},
    tensor::{
        DType, Tensor, TensorData,
        backend::Backend,
        bf16, f16,
        quantization::{QuantLevel, QuantScheme, QuantValue},
    },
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

/// Projection `input -> output` with reproducible parameters and no adapter.
pub(crate) fn plain<B: Backend>([input, output]: [usize; 2], bias: bool) -> Projection<B> {
    Projection::new(
        Param::from_tensor(matrix(input, output, 0.3)),
        bias.then(|| Param::from_tensor(matrix(1, output, 1.1).reshape([output]))),
    )
}

/// Packed projection `input -> output` without bias; `input` is a multiple of 32.
pub(crate) fn packed<B: Backend>(
    [input, output]: [usize; 2],
    scheme: SymmetricQuantization,
    salt: f32,
) -> Projection<B> {
    let values = matrix::<B>(output, input, salt).into_data();
    let config = WeightQuantizationConfig {
        scheme,
        group_size: QuantizationGroupSize::new(32).expect("a group size"),
    };
    let data = quantize_tensor_data(&values, config)
        .and_then(|data| data.into_burn_qfloat_data())
        .expect("packed numbers");
    let weight = Tensor::<B, 2>::from_data(data, &Default::default()).transpose();
    assert!(matches!(weight.dtype(), DType::QFloat(_)));
    Projection::new(Param::from_tensor(weight), None)
}

/// Packs a matrix to 8 bits with one scale per row, for any width up to 255.
///
/// The CPU backend accepts such blocks. GPUs store them in words of 32 bits, which the
/// widths of [`packed`] respect.
pub(crate) fn pack_rows<B: Backend, const D: usize>(matrix: Tensor<B, D>) -> Tensor<B, D> {
    let width = u8::try_from(matrix.dims()[D - 1]).expect("a small matrix");
    let scheme = QuantScheme::default()
        .with_value(QuantValue::Q8S)
        .with_level(QuantLevel::block([width]));
    matrix.quantize_dynamic(&scheme)
}

/// Packed projection on an autodiff backend, which has no operation that unpacks it.
#[cfg(feature = "autodiff")]
pub(crate) fn packed_on_autodiff(
    shape: [usize; 2],
) -> Projection<burn::backend::Autodiff<burn::backend::Flex<f32, i32>>> {
    use burn::tensor::TensorPrimitive;

    let inner = packed::<burn::backend::Flex<f32, i32>>(shape, SymmetricQuantization::Q8, 1.0);
    let TensorPrimitive::QFloat(inner) = inner.weight.val().into_primitive() else {
        panic!("the matrix is packed");
    };
    let weight = Tensor::from_primitive(TensorPrimitive::QFloat(inner));
    Projection::new(Param::from_tensor(weight), None)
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

/// Makes the last channel of every head `value` for each input: `W_c = 0` and `b_c = value`.
///
/// Queries and keys with such channels add `value^2` to every product `q . k`, exactly, and
/// so change no attention probability.
pub(crate) fn fix_last_channels<B: Backend>(
    projection: &mut Projection<B>,
    head_dim: usize,
    value: f32,
) {
    let outputs = projection.weight.dims()[1];
    let device = projection.weight.val().device();
    let channels = |others: f32, last: f32| {
        let head = [vec![others; head_dim - 1], vec![last]].concat();
        let values = head.repeat(outputs / head_dim);
        Tensor::<B, 1>::from_data(TensorData::new(values, [outputs]), &device)
    };
    let kept = channels(1.0, 0.0);
    let weight = projection.weight.clone();
    projection.weight = weight.map(|weight| weight * kept.clone().unsqueeze());
    let bias = projection.bias.take().expect("the projection has a bias");
    projection.bias = Some(bias.map(|bias| bias * kept.clone() + channels(0.0, value)));
}
