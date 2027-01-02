//! Opt-in checks that single operations behave as documented on CUDA.
//!
//! The half-precision gates compare whole models with an envelope of official
//! graphs. When a gate exceeds it, the first question is whether an operation
//! rounds more than it should. PyTorch evaluates an F16 or BF16 operation in
//! F32 and rounds the result once; these tests hold Burn's CUDA kernels, and
//! the crate's SiLU, RMS norm and attention on top of them, to that rule.
//!
//! Most checks are exact. For operands `a, b` of `q` significand bits, an F32
//! `a + b`, `a * b` or `a / b` rounded again to `q` bits equals the exact
//! result rounded once, because `24 >= 2 q + 2` for F16 (`q = 11`) and BF16
//! (`q = 8`). Matrix products and sums use multiples of `1/64`, whose exact
//! sums fit F32, so accumulation order cannot excuse a difference. Functions
//! that F32 itself only approximates (`exp`, SiLU, the norm) may round to the
//! neighbouring value when the exact result is almost halfway between two
//! ([`assert_rounded`] states how often).
//!
//! On a GPU without BF16 tensor cores (compute capability below 8.0) Burn 0.21
//! cannot multiply BF16 matrices (`docs/upstream/18`); the tests that need
//! such products say so and check F16 alone.
//!
//! One test is about F32: `docs/upstream/16` reports that Burn 0.21's CubeCL
//! maximum of a row of `-inf` is the lowest finite number, and the expert
//! router must stay total in spite of it.
//!
//! ```text
//! cargo test --release --features cuda --test cuda_operations \
//!   -- --ignored --nocapture --test-threads 1
//! ```

#![cfg(feature = "cuda")]

#[path = "support/backend_numerics.rs"]
mod backend_numerics;

use backend_numerics::MatmulPrecision;
use burn::{
    backend::{Cuda, Flex},
    module::Param,
    tensor::{
        DType, Tensor, TensorData,
        backend::{Backend, BackendTypes},
        bf16, f16,
        ops::AttentionModuleOptions,
    },
};
use transformers::{
    architecture::Activation,
    attention::{AttentionPrecisionMode, grouped_query_attention},
    feed_forward::apply_activation,
    moe::RouterConfig,
    normalization::RmsNormConfig,
};

/// Device type of Burn's CUDA backend.
type Device = <Cuda as BackendTypes>::Device;

/// The two half-precision dtypes that the crate executes on CUDA.
const HALVES: [DType; 2] = [DType::F16, DType::BF16];

/// Half dtypes in which `device` multiplies matrices ([`MatmulPrecision::cuda_half_products`]).
fn half_products(device: &Device) -> &'static [DType] {
    MatmulPrecision::probe::<Cuda>(device).cuda_half_products()
}

/// Rounds an F64 value once, to nearest even, to `dtype`, and returns it as F32.
fn round_once(value: f64, dtype: DType) -> f32 {
    match dtype {
        DType::F16 => f16::from_f64(value).to_f32(),
        DType::BF16 => bf16::from_f64(value).to_f32(),
        _ => panic!("{dtype:?} is not a half-precision dtype"),
    }
}

/// Unit roundoff of `dtype`: half the relative spacing of its normal numbers.
fn unit_roundoff(dtype: DType) -> f64 {
    match dtype {
        DType::F16 => 2.0_f64.powi(-11),
        DType::BF16 => 2.0_f64.powi(-8),
        _ => panic!("{dtype:?} is not a half-precision dtype"),
    }
}

/// Position of a half-precision value in the ordered list of its dtype's values.
fn rank(value: f32, dtype: DType) -> i32 {
    let bits = i32::from(match dtype {
        DType::F16 => f16::from_f32(value).to_bits(),
        _ => bf16::from_f32(value).to_bits(),
    });
    if bits >= 0x8000 { 0x8000 - bits } else { bits }
}

/// Uploads host values that are exact in `dtype`.
fn upload<const D: usize>(
    values: &[f32],
    shape: [usize; D],
    dtype: DType,
    device: &Device,
) -> Tensor<Cuda, D> {
    Tensor::<Cuda, D>::from_data(TensorData::new(values.to_vec(), shape), device).cast(dtype)
}

/// Reads a tensor back as F32 values.
fn host<const D: usize>(tensor: Tensor<Cuda, D>) -> Vec<f32> {
    tensor
        .cast(DType::F32)
        .into_data()
        .to_vec::<f32>()
        .expect("a tensor cast to F32 is readable as F32")
}

/// Asserts that every value equals the exact result rounded once.
fn assert_exact(name: &str, dtype: DType, actual: &[f32], exact: &[f64]) {
    assert_eq!(actual.len(), exact.len());
    let differing = actual
        .iter()
        .zip(exact)
        .filter(|&(&actual, &exact)| actual != round_once(exact, dtype))
        .collect::<Vec<_>>();
    eprintln!(
        "{dtype:?} {name}: {} of {} values differ from the exact result rounded once",
        differing.len(),
        actual.len()
    );
    assert!(
        differing.is_empty(),
        "{dtype:?} {name}: first differences (value, exact) {:?}",
        &differing[..differing.len().min(4)]
    );
}

/// Asserts that every value is the exact result rounded once, or its neighbour in a near-tie.
///
/// An F32 evaluation with a relative error of up to `2^-21` (eight F32 units)
/// can cross a rounding boundary only for exact results that close to it. Half
/// values are at least `2^-11` apart in relative terms, so at most a share of
/// `2 * 2^-21 / 2^-11 = 2^-9` of results spread evenly between them is
/// affected; the check allows `2^-8`.
fn assert_rounded(name: &str, dtype: DType, actual: &[f32], exact: &[f64]) {
    assert_eq!(actual.len(), exact.len());
    let distances = actual.iter().zip(exact).map(|(&actual, &exact)| {
        (rank(actual, dtype) - rank(round_once(exact, dtype), dtype)).abs()
    });
    let largest = distances.clone().max().unwrap_or(0);
    let neighbours = distances.filter(|&distance| distance > 0).count();
    eprintln!(
        "{dtype:?} {name}: {neighbours} of {} values are not the exact result rounded once; largest distance {largest} unit(s) in the last place",
        actual.len()
    );
    assert!(
        largest <= 1,
        "{dtype:?} {name} is off by {largest} units in the last place"
    );
    assert!(
        neighbours * 256 <= actual.len(),
        "{dtype:?} {name}: {neighbours} of {} values rounded to a neighbour",
        actual.len()
    );
}

/// Multiples of `1/64` in `[-1, 1]`, exact in both half dtypes.
fn grid(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|index| (((index * 37 + seed * 11) % 129) as f32 - 64.0) / 64.0)
        .collect()
}

/// Deterministic values spread evenly over `(-1, 1)` that use every significand bit of `dtype`.
fn spread(count: usize, seed: u64, dtype: DType) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            // Knuth's 64-bit linear congruential generator; the upper bits are used.
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = (state >> 11) as f64 / (1_u64 << 53) as f64;
            round_once(2.0 * unit - 1.0, dtype)
        })
        .collect()
}

/// Distance between neighbouring values of `dtype` around `value`.
fn spacing(value: f32, dtype: DType) -> f64 {
    let smallest = if dtype == DType::F16 { -24 } else { -133 };
    let exponent = f64::from(value).abs().log2().floor();
    (2.0 * unit_roundoff(dtype) * exponent.exp2()).max(2.0_f64.powi(smallest))
}

/// Every finite value of `dtype`, starting `offset` bit patterns into the list and wrapping around.
fn finite_values(dtype: DType, offset: u32) -> Vec<f32> {
    let values = (0..=u16::MAX)
        .map(|bits| match dtype {
            DType::F16 => f16::from_bits(bits).to_f32(),
            _ => bf16::from_bits(bits).to_f32(),
        })
        .filter(|value| value.is_finite())
        .collect::<Vec<_>>();
    let count = values.len();
    // An odd stride of the golden ratio pairs small with large magnitudes.
    (0..count)
        .map(|index| values[(index * 40_503 + offset as usize) % count])
        .collect()
}

/// Half-precision matrix products are F32 sums rounded once, for every kernel shape.
#[test]
#[ignore = "requires a CUDA GPU and the CUDA toolkit"]
fn cuda_half_matmul_is_an_f32_sum_rounded_once() {
    let device = Device::default();
    for &dtype in half_products(&device) {
        // 1 + 4096 * 2^-11 is 3 only if partial sums keep more bits than the dtype has.
        let mut left = vec![2.0_f32.powi(-11); 4097];
        left[0] = 1.0;
        let product = upload(&left, [1, 4097], dtype, &device).matmul(upload(
            &vec![1.0; 4097],
            [4097, 1],
            dtype,
            &device,
        ));
        assert_eq!(host(product), [3.0], "{dtype:?} partial sums lost terms");

        for (batch, rows, depth, columns) in [
            (1, 1, 256, 16),
            (1, 1, 576, 1536),
            (1, 3, 256, 40),
            (3, 5, 64, 5),
            (1, 16, 256, 16),
            (1, 33, 128, 70),
            (2, 64, 512, 64),
            (1, 128, 576, 1536),
        ] {
            let lhs = grid(batch * rows * depth, 1);
            let rhs = grid(batch * depth * columns, 2);
            let exact = (0..batch * rows * columns)
                .map(|index| {
                    let (matrix, cell) = (index / (rows * columns), index % (rows * columns));
                    let (row, column) = (cell / columns, cell % columns);
                    let sum = (0..depth)
                        .map(|inner| {
                            f64::from(lhs[(matrix * rows + row) * depth + inner])
                                * f64::from(rhs[(matrix * depth + inner) * columns + column])
                        })
                        .sum::<f64>();
                    assert_eq!(f64::from(sum as f32), sum, "{sum} is not exact in F32");
                    sum
                })
                .collect::<Vec<_>>();
            let product = upload(&lhs, [1, batch, rows, depth], dtype, &device).matmul(upload(
                &rhs,
                [1, batch, depth, columns],
                dtype,
                &device,
            ));
            assert_exact(
                &format!("[{batch}, {rows}, {depth}] x [{batch}, {depth}, {columns}]"),
                dtype,
                &host(product),
                &exact,
            );
        }
    }
}

/// Sums that do not fit F32 are off by F32 rounding errors alone, and the test prints how large those are.
///
/// A product adds its `n` terms in F32 in an order of its own, so the sum
/// before the last rounding is `y + δ`. One F32 unit in the last place per
/// addition bounds `|δ|` by `B = n 2^-23 S` with `S = sum |x| |w|`; rounding is
/// monotonic, so the output must lie between `round(y - B)` and `round(y + B)`.
///
/// The printed figure estimates `|δ|` itself. An output differs from `round(y)`
/// when a rounding boundary lies between `y` and `y + δ`, which holds for a
/// share `|δ| / spacing` of sums spread evenly between neighbouring
/// half-precision values. The count of differing outputs over the sum of
/// `2^-24 S / spacing` is therefore the mean `|δ|` in units of `2^-24 S`. A chain
/// of F32 additions on the host gives the figure to compare with. The products of
/// Burn 0.21 run on tensor cores, which are not a coarser accumulator: in F16 they
/// were measured at 0.21 to 0.40 units on an L40S and 0.12 to 0.19 on a V100,
/// where the chain has 0.27 to 0.28, and in BF16 at 0.07 to 0.19 on the L40S,
/// where it has 0.09 to 0.10.
#[test]
#[ignore = "requires a CUDA GPU and the CUDA toolkit"]
fn cuda_half_matmul_accumulates_like_f32() {
    let device = Device::default();
    for &dtype in half_products(&device) {
        for (rows, depth, columns) in [(1, 576, 49_152), (64, 576, 1536), (64, 1536, 576)] {
            let lhs = spread(rows * depth, 1, dtype);
            // `weights[c * depth + i]` is entry `[i, c]` of the right operand.
            let weights = spread(depth * columns, 2, dtype);
            let rhs = upload(&weights, [columns, depth], dtype, &device).transpose();
            let product = host(upload(&lhs, [rows, depth], dtype, &device).matmul(rhs));
            let (mut differing, mut per_unit, mut chain_error) = (0_usize, 0.0_f64, 0.0_f64);
            for (index, &actual) in product.iter().enumerate() {
                let (row, column) = (index / columns, index % columns);
                let (mut exact, mut magnitude, mut chain) = (0.0_f64, 0.0_f64, 0.0_f32);
                for (&x, &w) in lhs[row * depth..][..depth]
                    .iter()
                    .zip(&weights[column * depth..][..depth])
                {
                    // Two half-precision significands multiply exactly in F32.
                    chain += x * w;
                    exact += f64::from(x * w);
                    magnitude += f64::from((x * w).abs());
                }
                let bound = depth as f64 * 2.0_f64.powi(-23) * magnitude;
                let (low, high) = (
                    round_once(exact - bound, dtype),
                    round_once(exact + bound, dtype),
                );
                assert!(
                    (low..=high).contains(&actual),
                    "{dtype:?} output {index} is {actual}, outside [{low}, {high}] around the exact sum {exact}"
                );
                let (rounded, unit) = (round_once(exact, dtype), 2.0_f64.powi(-24) * magnitude);
                differing += usize::from(actual != rounded);
                per_unit += unit / spacing(rounded, dtype);
                chain_error += (f64::from(chain) - exact).abs() / unit;
            }
            eprintln!(
                "{dtype:?} [{rows}, {depth}] x [{depth}, {columns}]: {differing} of {} outputs are not the exact sum rounded once; mean accumulation error {:.2} units of 2^-24 sum |x||w|, a chain of F32 additions has {:.2}",
                product.len(),
                differing as f64 / per_unit,
                chain_error / product.len() as f64
            );
        }
    }
}

/// Elementwise arithmetic, casts and sums return the exact result rounded once.
#[test]
#[ignore = "requires a CUDA GPU and the CUDA toolkit"]
fn cuda_half_arithmetic_rounds_once() {
    let device = Device::default();
    for dtype in HALVES {
        let (a, b) = (finite_values(dtype, 0), finite_values(dtype, 12_345));
        let shape = [a.len()];
        let (left, right) = (
            upload(&a, shape, dtype, &device),
            upload(&b, shape, dtype, &device),
        );
        let exact = |function: fn(f64, f64) -> f64| {
            a.iter()
                .zip(&b)
                .map(|(&a, &b)| function(f64::from(a), f64::from(b)))
                .collect::<Vec<_>>()
        };
        assert_exact("round trip", dtype, &host(left.clone()), &exact(|a, _| a));
        assert_exact(
            "a + b",
            dtype,
            &host(left.clone() + right.clone()),
            &exact(|a, b| a + b),
        );
        assert_exact(
            "a - b",
            dtype,
            &host(left.clone() - right.clone()),
            &exact(|a, b| a - b),
        );
        assert_exact(
            "a * b",
            dtype,
            &host(left.clone() * right.clone()),
            &exact(|a, b| a * b),
        );

        // F32 values around the ties of the dtype must round to even.
        let ties = a
            .iter()
            .filter(|value| value.abs() >= 1e-3 && value.abs() <= 1e3)
            .flat_map(|&value| {
                let half_gap = value.abs() * unit_roundoff(dtype) as f32;
                [
                    value + half_gap,
                    value - half_gap / 2.0,
                    value + half_gap * 0.75,
                ]
            })
            .collect::<Vec<_>>();
        let cast =
            Tensor::<Cuda, 1>::from_data(TensorData::new(ties.clone(), [ties.len()]), &device)
                .cast(dtype);
        let exact = ties
            .iter()
            .map(|&value| f64::from(value))
            .collect::<Vec<_>>();
        assert_exact("cast from F32", dtype, &host(cast), &exact);

        let (rows, columns) = (64, 1000);
        let values = grid(rows * columns, 3);
        let sums = values
            .chunks_exact(columns)
            .map(|row| row.iter().map(|&value| f64::from(value)).sum())
            .collect::<Vec<f64>>();
        let reduced = upload(&values, [rows, columns], dtype, &device).sum_dim(1);
        assert_exact("sum over 1000 columns", dtype, &host(reduced), &sums);
    }
}

/// `exp`, SiLU and the RMS norm return the exact result rounded once, up to near-ties.
#[test]
#[ignore = "requires a CUDA GPU and the CUDA toolkit"]
fn cuda_half_functions_round_once() {
    let device = Device::default();
    for dtype in HALVES {
        let inputs = finite_values(dtype, 0)
            .into_iter()
            .filter(|value| value.abs() >= 1e-3 && value.abs() < 8.0)
            .collect::<Vec<_>>();
        let tensor = upload(&inputs, [inputs.len()], dtype, &device);
        let exact = |function: fn(f64) -> f64| {
            inputs
                .iter()
                .map(|&x| function(f64::from(x)))
                .collect::<Vec<_>>()
        };
        assert_rounded("exp", dtype, &host(tensor.clone().exp()), &exact(f64::exp));
        assert_rounded(
            "SiLU",
            dtype,
            &host(apply_activation(tensor, Activation::Silu)),
            &exact(|x| x / (1.0 + (-x).exp())),
        );

        // One wide value per row, as the residual stream of a first position has.
        let (rows, width) = (32, 576);
        let rounded = |value: f32| round_once(f64::from(value), dtype);
        let values = (0..rows * width)
            .map(|index| {
                let wide = if index % width == index / width {
                    900.0
                } else {
                    1.0
                };
                rounded(wide * (((index * 7_919) % 4_001) as f32 - 2_000.0) / 1_000.0)
            })
            .collect::<Vec<_>>();
        let scale = (0..width)
            .map(|index| rounded(0.5 + ((index * 37) % 101) as f32 / 100.0))
            .collect::<Vec<_>>();
        let mut norm = RmsNormConfig::new(width)
            .with_epsilon(1e-5)
            .init::<Cuda>(&device)
            .expect("a valid norm");
        norm.weight = Param::from_tensor(upload(&scale, [width], dtype, &device));
        let exact = values
            .chunks_exact(width)
            .flat_map(|row| {
                let mean = row.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / width as f64;
                let root = (mean + 1e-5).sqrt();
                row.iter()
                    .zip(&scale)
                    .map(|(&x, &w)| f64::from(x) / root * f64::from(w))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let output = norm.forward(upload(&values, [rows, width], dtype, &device));
        assert_rounded("RMS norm", dtype, &host(output), &exact);
    }
}

/// Default and F32-softmax attention stay within the error that their rounding steps allow.
///
/// With unit roundoff `u`, scores `s`, their maximum `m` and probabilities `p`,
/// three roundings (product, scale, scaled score) move a score by at most
/// `3 u |s|`, which moves a context by at most twice that times `sum p |v|`.
/// The F32-softmax graph adds one rounding of `p` and one of the context.
/// Burn's composed graph evaluates the softmax in the half dtype instead:
/// `s - m`, `exp`, the row sum and the quotient round once each. To first
/// order the relative errors, in units of `u sum p |v|`, are
///
/// ```text
/// F32 softmax:       6 max|s| + 2
/// Burn's composed:   6 max|s| + 2 max|s - m| + 5
/// ```
///
/// The default mode ran Burn's composed graph until January 2027 and is still held to
/// that bound here. It now evaluates attention in F32 and rounds only the context, so
/// its error is about one unit: at most 1.151 on an L40S, where TF32 rounds `p` as well,
/// and 0.945 on a V100.
///
/// The test asserts both bounds and prints the measured root-mean-square errors.
#[test]
#[ignore = "requires a CUDA GPU and the CUDA toolkit"]
fn cuda_half_attention_stays_within_its_rounding_steps() {
    let device = Device::default();
    let (heads, queries, keys, width) = (4, 8, 64, 64);
    let scale = 1.0 / (width as f64).sqrt();
    let options = AttentionModuleOptions {
        scale: None,
        softcap: None,
        is_causal: false,
    };
    for &dtype in half_products(&device) {
        let values = |count: usize, seed: usize, size: f32| {
            (0..count)
                .map(|index| {
                    let level = ((index * 7_919 + seed * 104_729) % 2_003) as f32 / 1_001.0 - 1.0;
                    round_once(f64::from(level * size), dtype)
                })
                .collect::<Vec<_>>()
        };
        let query = values(heads * queries * width, 1, 1.5);
        let key = values(heads * keys * width, 2, 1.5);
        let value = values(heads * keys * width, 3, 1.0);
        // Exact contexts with the terms that the two bounds need, per head and query.
        let rows = (0..heads * queries)
            .map(|row| {
                let head = row / queries;
                let q = &query[row * width..(row + 1) * width];
                let scores = (0..keys)
                    .map(|k| {
                        let start = (head * keys + k) * width;
                        q.iter()
                            .zip(&key[start..start + width])
                            .map(|(&q, &k)| f64::from(q) * f64::from(k))
                            .sum::<f64>()
                            * scale
                    })
                    .collect::<Vec<_>>();
                let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let minimum = scores.iter().copied().fold(f64::INFINITY, f64::min);
                let exponentials = scores
                    .iter()
                    .map(|s| (s - maximum).exp())
                    .collect::<Vec<_>>();
                let total = exponentials.iter().sum::<f64>();
                let context = (0..width)
                    .map(|column| {
                        let terms = (0..keys).map(|k| {
                            exponentials[k] / total
                                * f64::from(value[(head * keys + k) * width + column])
                        });
                        (terms.clone().sum::<f64>(), terms.map(f64::abs).sum::<f64>())
                    })
                    .collect::<Vec<_>>();
                (context, maximum.abs().max(minimum.abs()), maximum - minimum)
            })
            .collect::<Vec<_>>();
        for (name, mode) in [
            ("default", AttentionPrecisionMode::BackendDefault),
            ("F32 softmax", AttentionPrecisionMode::EagerFp32Softmax),
        ] {
            let context = grouped_query_attention(
                upload(&query, [1, heads, queries, width], dtype, &device),
                upload(&key, [1, heads, keys, width], dtype, &device),
                upload(&value, [1, heads, keys, width], dtype, &device),
                None,
                None,
                options,
                mode,
            )
            .expect("attention evaluates");
            let actual = host(context);
            let (mut squares, mut largest) = (0.0_f64, 0.0_f64);
            for (row, (exact, magnitude, spread)) in rows.iter().enumerate() {
                let steps = match mode {
                    AttentionPrecisionMode::BackendDefault => 6.0 * magnitude + 2.0 * spread + 5.0,
                    AttentionPrecisionMode::EagerFp32Softmax => 6.0 * magnitude + 2.0,
                };
                for (column, &(expected, weight)) in exact.iter().enumerate() {
                    let error = (f64::from(actual[row * width + column]) - expected).abs();
                    let units = error / (unit_roundoff(dtype) * weight);
                    squares += units * units;
                    largest = largest.max(units);
                    assert!(
                        units <= steps,
                        "{dtype:?} {name}: error of {units:.2} units at row {row}, column {column}, more than {steps:.2}"
                    );
                }
            }
            eprintln!(
                "{dtype:?} {name} attention: root-mean-square error {:.3}, largest {largest:.3} (units of u sum p|v|)",
                (squares / actual.len() as f64).sqrt()
            );
        }
    }
}

/// Expert IDs and non-finite flags of a router with six experts, two per token.
fn routed<B: Backend>(rows: &[[f32; 6]], device: &B::Device) -> (Vec<i32>, Vec<bool>) {
    let logits = Tensor::<B, 2>::from_data(
        TensorData::new(rows.concat(), [rows.len(), rows[0].len()]),
        device,
    );
    let decision = RouterConfig::new(rows[0].len(), 2)
        .route(logits, None)
        .expect("a valid router");
    let experts = decision.experts.into_data().convert::<i32>();
    let flags = decision.non_finite_tokens.into_data().convert::<bool>();
    (
        experts.to_vec::<i32>().expect("expert IDs are readable"),
        flags.to_vec::<bool>().expect("flags are readable"),
    )
}

/// Routing chooses distinct experts that exist, and Flex's ones, for rows without any finite score.
#[test]
#[ignore = "requires a CUDA GPU and the CUDA toolkit"]
fn cuda_routing_stays_total_for_non_finite_rows() {
    let device = Device::default();
    let infinity = f32::INFINITY;
    let maximum = Tensor::<Cuda, 2>::from_floats([[-infinity; 6]], &device).max_dim(1);
    eprintln!(
        "Burn's CUDA maximum of a row of -inf: {:?} (upstream report 16: {} instead of -inf)",
        host(maximum),
        f32::MIN
    );
    let rows = [
        [0.5, -1.0, 2.0, 2.0, 0.0, 1.0],
        [-infinity; 6],
        [f32::NAN; 6],
        [-infinity, -infinity, 1.0, -infinity, -infinity, -infinity],
        [f32::NAN, 0.0, 1.0, -infinity, 3.0, 3.0],
        [f32::MIN; 6],
    ];
    let (experts, flags) = routed::<Cuda>(&rows, &device);
    let expected = routed::<Flex>(&rows, &Default::default());
    eprintln!("CUDA experts {experts:?}, non-finite {flags:?}");
    let (pairs, rest) = experts.as_chunks::<2>();
    assert!(rest.is_empty(), "every row routes to two experts");
    for pair in pairs {
        assert!(pair.iter().all(|id| (0..6).contains(id)) && pair[0] != pair[1]);
    }
    assert_eq!((experts, flags), expected);
}
