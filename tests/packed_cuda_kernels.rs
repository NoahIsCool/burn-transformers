//! Opt-in execution and value proof for Burn-native packed Q4/Q8 CUDA projections.
//!
//! The counterpart of `tests/packed_metal_kernels.rs`. Three questions decide
//! whether 4-bit and 8-bit weights really run packed on CUDA, and each has a
//! test here:
//!
//! * which kernels one projection launches (a packed product, never a
//!   whole-weight dequantization);
//! * whether [`linear`] returns the product with the independently dequantized
//!   weight, for every activation dtype and for one and several rows, over the
//!   projection shapes of Qwen3.5-0.8B;
//! * which of Burn 0.21's own multi-row products are wrong on CUDA, the reason
//!   why [`linear`] multiplies 4-bit weights row by row there. The test prints
//!   that table; it fails only if [`linear`]'s single-row products rest on a
//!   kernel that is itself wrong.
//!
//! The launch test reads CubeCL's `launch_inner` tracing spans, which exist
//! only when Burn's `tracing` feature is compiled in. This crate's
//! `kernel-tracing` feature selects Metal, so name the Burn feature directly,
//! and build without Burn's autotuner, whose candidates include kernels that
//! cannot read packed weights (`docs/upstream/07`):
//!
//! ```text
//! cargo test --release --no-default-features --features std,cuda,burn/tracing \
//!   --test packed_cuda_kernels -- --ignored --nocapture --test-threads 1
//! ```

#![cfg(feature = "cuda")]

#[path = "support/backend_numerics.rs"]
mod backend_numerics;
#[path = "support/kernel_trace.rs"]
mod kernel_trace;

use std::collections::BTreeMap;

use backend_numerics::MatmulPrecision;
use burn::{
    backend::Cuda,
    module::Param,
    nn::Linear,
    tensor::{
        DType, Tensor, TensorData,
        backend::{Backend, BackendTypes},
    },
};
use kernel_trace::{
    KernelLaunch, calibrated_dequantization_kernel_names, capture_kernel_launches,
    compact_kernel_id, packed_matmul_launches, whole_weight_dequantization_launches,
};
use transformers::{
    checkpoint::quantization::{
        QuantizationGroupSize, SymmetricQuantization, WeightQuantizationConfig,
        quantize_tensor_data,
    },
    operations::linear,
};

/// Device type of Burn's CUDA backend.
type Device = <Cuda as BackendTypes>::Device;

/// Consecutive weights of one row that share a scale.
const GROUP: usize = 64;

/// Rows of [`activations`] that differ; row `r` equals row `r mod 13`.
///
/// The period shares no factor with a kernel's tiles, whose sides are powers
/// of two, so a kernel that repeats, drops or swaps rows returns wrong values.
const DISTINCT_ROWS: usize = 13;

/// `[output, input]` shapes of the packed projections of Qwen3.5-0.8B, and one small square.
const SHAPES: [(usize, usize); 9] = [
    (64, 64),
    (16, 1024),
    (512, 1024),
    (1024, 2048),
    (1024, 3584),
    (2048, 1024),
    (3584, 1024),
    (4096, 1024),
    (6144, 1024),
];

/// Binary digits that the operands of a product keep, or `None` when the kernel multiplies them in F32.
fn operand_bits(dtype: DType, f32_products: MatmulPrecision) -> Option<i32> {
    match (dtype, f32_products) {
        (DType::F16, _) | (DType::F32, MatmulPrecision::Tf32) => Some(11),
        (DType::BF16, _) => Some(8),
        _ => None,
    }
}

/// Rounds `value` to `bits` significant binary digits, to nearest and ties to even.
fn round_to_bits(value: f64, bits: i32) -> f64 {
    if value == 0.0 {
        return 0.0;
    }
    let unit = 2.0_f64.powi(value.abs().log2().floor() as i32 + 1 - bits);
    (value / unit).round_ties_even() * unit
}

/// Probes how `device` multiplies F32 matrices, and lists the activation dtypes that it can multiply.
///
/// BF16 is missing on a GPU without BF16 tensor cores
/// ([`MatmulPrecision::cuda_half_products`]).
fn products(device: &Device) -> (MatmulPrecision, Vec<DType>) {
    let precision = MatmulPrecision::probe::<Cuda>(device);
    eprintln!("F32 matrix products on this device: {precision:?}");
    let dtypes = [&[DType::F32], precision.cuda_half_products()].concat();
    (precision, dtypes)
}

/// Exact products with a packed weight, and how far a correct kernel may be from each.
///
/// A packed weight stands for `w = q s` with an integer code `q` and the F32
/// scale `s` of its group. The activations `x` of these tests are exact in
/// every dtype. A kernel whose operands keep `p` binary digits cannot multiply
/// `w` itself: it uses `ŵ = round(q s)`, or `ŵ = round(q round(s))` when it
/// converts the scale first. Then it adds `n` terms in F32 and rounds the sum
/// to the output dtype with unit roundoff `u`. An output is therefore right if
/// it is within
///
/// ```text
/// max over both ŵ of |sum x (ŵ - w)|  +  n 2^-23 sum |x| |w|  +  u |y|
/// ```
///
/// of the exact `y = sum x w`. The second term allows one F32 unit in the last
/// place per addition, twice the error of rounding to nearest, because how tensor
/// cores round is not specified. A kernel that decodes in F32 satisfies the bound
/// as well.
struct Reference {
    /// Exact products of the [`DISTINCT_ROWS`] different rows, row-major `[rows, output]`.
    exact: Vec<f64>,
    /// Largest correct deviation from each exact product.
    limit: Vec<f64>,
}

impl Reference {
    /// Error of a kernel's output for the first rows of [`activations`], however many it holds.
    ///
    /// Both errors are infinite when a value is not finite.
    fn judge(&self, actual: &[f32]) -> Verdict {
        assert!(!actual.is_empty());
        if actual.iter().any(|value| !value.is_finite()) {
            return Verdict {
                relative: f64::INFINITY,
                share: f64::INFINITY,
            };
        }
        let scale = self.exact.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(scale > 0.0, "the reference product must not vanish");
        let mut verdict = Verdict {
            relative: 0.0,
            share: 0.0,
        };
        let references = self.exact.iter().zip(&self.limit).cycle();
        for (&actual, (&exact, &limit)) in actual.iter().zip(references) {
            let error = (f64::from(actual) - exact).abs();
            verdict.relative = verdict.relative.max(error / scale);
            verdict.share = verdict.share.max(error / limit);
        }
        verdict
    }
}

/// How far a kernel's output is from the exact products.
struct Verdict {
    /// Largest error relative to the largest exact magnitude.
    relative: f64,
    /// Largest error relative to the limit of its element; a correct kernel stays at or below one.
    share: f64,
}

/// One packed weight on the device with the same weight dequantized on the host.
struct PackedWeight {
    /// Burn quantized float tensor in the runtime `[input, output]` layout.
    packed: Tensor<Cuda, 2>,
    /// Row-major `[output, input]` values that the packed bytes stand for.
    dequantized: Vec<f32>,
    /// F32 scale of every [`GROUP`] consecutive values.
    scales: Vec<f32>,
    /// Width of the activations.
    input: usize,
}

impl PackedWeight {
    /// Quantizes a deterministic `[output, input]` matrix in groups of [`GROUP`] and uploads it.
    ///
    /// The values cycle through 127 levels, so neighbouring rows and columns
    /// differ and a kernel that repeats, drops, or shifts values cannot return
    /// the right product.
    fn new(scheme: SymmetricQuantization, output: usize, input: usize, device: &Device) -> Self {
        let values = (0..output * input)
            .map(|index| ((index % 127) as f32 - 63.0) / 64.0)
            .collect::<Vec<_>>();
        let quantized = quantize_tensor_data(
            &TensorData::new(values, [output, input]),
            WeightQuantizationConfig {
                scheme,
                group_size: QuantizationGroupSize::new(GROUP).expect("a supported group size"),
            },
        )
        .expect("the deterministic matrix quantizes");
        let dequantized = quantized
            .dequantize_f32()
            .expect("reference dequantization")
            .to_vec::<f32>()
            .expect("F32 reference data");
        let scales = quantized.scales().to_vec();
        let packed = Tensor::<Cuda, 2>::from_data(
            quantized
                .into_burn_qfloat_data()
                .expect("the matrix has a Burn-compatible packed representation"),
            device,
        )
        .transpose();
        assert!(matches!(packed.dtype(), DType::QFloat(_)));
        Self {
            packed,
            dequantized,
            scales,
            input,
        }
    }

    /// The projection module that a model would hold.
    fn projection(&self) -> Linear<Cuda> {
        Linear {
            weight: Param::from_tensor(self.packed.clone()),
            bias: None,
        }
    }

    /// Weight deviations `ŵ - w` of the two ways to decode into operands of `bits` binary digits.
    fn decode_errors(&self, bits: i32) -> [Vec<f64>; 2] {
        let error = |scale_first: bool| {
            self.dequantized
                .iter()
                .enumerate()
                .map(|(index, &weight)| {
                    let (weight, scale) =
                        (f64::from(weight), f64::from(self.scales[index / GROUP]));
                    let decoded = if scale_first {
                        (weight / scale).round() * round_to_bits(scale, bits)
                    } else {
                        weight
                    };
                    round_to_bits(decoded, bits) - weight
                })
                .collect()
        };
        [error(false), error(true)]
    }

    /// Computes the products in F64, with the limits of a correct kernel for `dtype` activations.
    fn reference(&self, dtype: DType, f32_products: MatmulPrecision) -> Reference {
        let decode_errors = operand_bits(dtype, f32_products)
            .map(|bits| self.decode_errors(bits).to_vec())
            .unwrap_or_default();
        let output_roundoff = match dtype {
            DType::F16 => 2.0_f64.powi(-11),
            DType::BF16 => 2.0_f64.powi(-8),
            _ => 2.0_f64.powi(-24),
        };
        let addition = self.input as f64 * 2.0_f64.powi(-23);
        let mut reference = Reference {
            exact: Vec::new(),
            limit: Vec::new(),
        };
        for row in activations(DISTINCT_ROWS, self.input).chunks_exact(self.input) {
            for (output, weights) in self.dequantized.chunks_exact(self.input).enumerate() {
                let (mut exact, mut magnitude) = (0.0_f64, 0.0_f64);
                for (&x, &w) in row.iter().zip(weights) {
                    let term = f64::from(x) * f64::from(w);
                    exact += term;
                    magnitude += term.abs();
                }
                let range = output * self.input..(output + 1) * self.input;
                let decoding = decode_errors
                    .iter()
                    .map(|errors| {
                        let sum: f64 = row
                            .iter()
                            .zip(&errors[range.clone()])
                            .map(|(&x, &error)| f64::from(x) * error)
                            .sum();
                        sum.abs()
                    })
                    .fold(0.0, f64::max);
                let before_rounding = decoding + addition * magnitude;
                reference.exact.push(exact);
                reference
                    .limit
                    .push(before_rounding + output_roundoff * (exact.abs() + before_rounding));
            }
        }
        reference
    }
}

/// Distinct activations `x[r, i] = ((7r + 3i) mod 13 - 6) / 8`, exact in F16 and BF16.
///
/// Row `r` equals row `r mod` [`DISTINCT_ROWS`].
fn activations(rows: usize, width: usize) -> Vec<f32> {
    (0..rows)
        .flat_map(|row| (0..width).map(move |i| (((7 * row + 3 * i) % 13) as f32 - 6.0) / 8.0))
        .collect()
}

/// Uploads `[rows, width]` activations and casts them to `dtype`.
fn upload(values: &[f32], width: usize, dtype: DType, device: &Device) -> Tensor<Cuda, 2> {
    let rows = values.len() / width;
    Tensor::<Cuda, 2>::from_data(TensorData::new(values.to_vec(), [rows, width]), device)
        .cast(dtype)
}

/// Reads a tensor back as F32 values in row-major order.
fn host(tensor: Tensor<Cuda, 2>) -> Vec<f32> {
    tensor
        .cast(DType::F32)
        .into_data()
        .to_vec::<f32>()
        .expect("a tensor cast to F32 is readable as F32")
}

/// Display name of a packing scheme, as CubeCL writes it into kernel identifiers.
fn marker(scheme: SymmetricQuantization) -> &'static str {
    match scheme {
        SymmetricQuantization::Q4 => "Q4S",
        SymmetricQuantization::Q8 => "Q8S",
    }
}

/// Tile kernel of the only packed product in a trace: `Cmma` stands for tensor cores.
///
/// Returns `untraced` when the build lacks `burn/tracing`.
fn tile_kernel(trace: &[KernelLaunch]) -> String {
    let [launch] = packed_matmul_launches(trace)[..] else {
        return "untraced".into();
    };
    compact_kernel_id(launch)
        .split("tile_matmul:")
        .nth(1)
        .and_then(|rest| rest.split([',', '{', '(']).next())
        .unwrap_or("other")
        .to_owned()
}

/// A projection launches packed products only, one per row for Q4, and never dequantizes the weight.
#[test]
#[ignore = "requires a CUDA GPU, the CUDA toolkit, and a build with burn/tracing"]
fn packed_q4_q8_matmul_launches_quantized_cuda_kernels() {
    let device = Device::default();
    let (_, dtypes) = products(&device);
    for scheme in [SymmetricQuantization::Q4, SymmetricQuantization::Q8] {
        let name = marker(scheme);
        let weight = PackedWeight::new(scheme, 64, 64, &device);
        let (_, calibration) = capture_kernel_launches(|| host(weight.packed.clone().dequantize()));
        let dequantizers = calibrated_dequantization_kernel_names(&calibration);
        assert!(
            !dequantizers.is_empty(),
            "no dequantization launch was traced: build with `--features std,cuda,burn/tracing`"
        );
        let projection = weight.projection();
        for &dtype in &dtypes {
            for rows in [1_usize, 3] {
                let input = upload(&activations(rows, 64), 64, dtype, &device);
                let (_, trace) = capture_kernel_launches(|| {
                    let output = linear(input, &projection).expect("packed projection dispatches");
                    Cuda::<f32, i32>::sync(&device).expect("packed projection synchronizes");
                    host(output)
                });
                let packed = packed_matmul_launches(&trace);
                let expected = if matches!(scheme, SymmetricQuantization::Q4) {
                    rows
                } else {
                    1
                };
                assert_eq!(
                    packed.len(),
                    expected,
                    "{name} with {rows} {dtype:?} rows must launch {expected} packed products; trace: {trace:#?}"
                );
                assert!(packed.iter().all(|launch| launch.id.contains(name)));
                let dequantized = whole_weight_dequantization_launches(&trace, &dequantizers);
                assert!(
                    dequantized.is_empty(),
                    "{name} with {rows} {dtype:?} rows dequantized the weight: {dequantized:#?}"
                );
                eprintln!(
                    "{name} {dtype:?} rows={rows}: packed launches={}, whole-weight dequantizations=0, kernel={}",
                    packed.len(),
                    compact_kernel_id(packed[0])
                );
            }
        }
        assert!(matches!(projection.weight.val().dtype(), DType::QFloat(_)));
    }
}

/// Packed projections are right at every Qwen3.5-0.8B shape ([`Reference`] states the limit).
#[test]
#[ignore = "requires a CUDA GPU and the CUDA toolkit"]
fn packed_cuda_projections_match_the_dequantized_weight() {
    let device = Device::default();
    let (precision, dtypes) = products(&device);
    for scheme in [SymmetricQuantization::Q4, SymmetricQuantization::Q8] {
        let name = marker(scheme);
        let (mut relative, mut share) = (0.0_f64, 0.0_f64);
        for (output, input) in SHAPES {
            let weight = PackedWeight::new(scheme, output, input, &device);
            let projection = weight.projection();
            for &dtype in &dtypes {
                let reference = weight.reference(dtype, precision);
                for rows in [1_usize, 3, 17, 33] {
                    let values = activations(rows, input);
                    let actual = host(
                        linear(upload(&values, input, dtype, &device), &projection)
                            .expect("packed projection"),
                    );
                    let verdict = reference.judge(&actual);
                    assert!(
                        verdict.share <= 1.0,
                        "{name} [{input}, {output}] with {rows} {dtype:?} rows: relative error {:.3e}, {:.2} times the limit of a correct kernel",
                        verdict.relative,
                        verdict.share
                    );
                    relative = relative.max(verdict.relative);
                    share = share.max(verdict.share);
                }
            }
        }
        eprintln!(
            "{name}: every shape, dtype and row count is right; largest relative error {relative:.3e}, largest share of a limit {share:.3}"
        );
    }
}

/// Prints which of Burn 0.21's own packed products are right on CUDA, and requires those that [`linear`] uses.
///
/// [`linear`] splits 4-bit products with several rows on every CubeCL backend,
/// because Burn's multi-row kernels were measured wrong on Metal. This table
/// shows what the same kernels do on CUDA. It pins only what [`linear`] relies
/// on: every single-row Q4 product and every Q8 product. The last lines of a
/// scheme name the tile kernels that Burn chose for several rows and say
/// whether any of these products was wrong; if none is, the split is not needed
/// on this device.
#[test]
#[ignore = "requires a CUDA GPU and the CUDA toolkit"]
fn burn_packed_products_on_cuda_are_right_where_linear_relies_on_them() {
    let device = Device::default();
    let (precision, dtypes) = products(&device);
    let mut relied_on_and_wrong = Vec::new();
    for scheme in [SymmetricQuantization::Q4, SymmetricQuantization::Q8] {
        let name = marker(scheme);
        let (mut products, mut wrong) = (0_usize, 0_usize);
        let mut kernels = BTreeMap::<String, usize>::new();
        for (output, input) in SHAPES {
            let weight = PackedWeight::new(scheme, output, input, &device);
            for &dtype in &dtypes {
                let mut line =
                    format!("{name} W[{input}, {output}] {dtype:?} raw matmul relative error:");
                let reference = weight.reference(dtype, precision);
                for rows in [1_usize, 2, 3, 4, 7, 8, 9, 16, 17, 32, 33, 64, 65, 128, 512] {
                    let values = activations(rows, input);
                    let activations = upload(&values, input, dtype, &device);
                    let (product, trace) =
                        capture_kernel_launches(|| host(activations.matmul(weight.packed.clone())));
                    let verdict = reference.judge(&product);
                    let right = verdict.share <= 1.0;
                    line += &format!(
                        " m={rows} {:.1e} {};",
                        verdict.relative,
                        if right { "ok" } else { "WRONG" }
                    );
                    if rows > 1 {
                        products += 1;
                        wrong += usize::from(!right);
                        let kernel = format!("{dtype:?} {}", tile_kernel(&trace));
                        *kernels.entry(kernel).or_default() += 1;
                    }
                    let relied_on = rows == 1 || matches!(scheme, SymmetricQuantization::Q8);
                    if relied_on && !right {
                        relied_on_and_wrong.push(format!(
                            "{name} W[{input}, {output}] {dtype:?} m={rows}: {:.3e}, {:.2} times the limit",
                            verdict.relative, verdict.share
                        ));
                    }
                }
                eprintln!("{line}");
            }
        }
        eprintln!("{name}: tile kernels of the raw products with several rows: {kernels:?}");
        eprintln!("{name}: {wrong} of {products} raw products with several rows are wrong");
    }
    assert!(
        relied_on_and_wrong.is_empty(),
        "`operations::linear` launches these products as they are, and they are wrong: {relied_on_and_wrong:#?}"
    );
}
