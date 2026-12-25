//! Checks that [`super::deterministic_parameters`] ignores Burn's generator and keeps structure.

use burn::{
    backend::Flex,
    module::{Module, Param},
    nn::{Linear, LinearConfig},
    tensor::{DType, Distribution, Tensor, backend::Backend},
};

use super::deterministic_parameters;

/// CPU Flex backend with F32 activations and I32 indices.
type Cpu = Flex<f32, i32>;

/// A module whose two fields share one parameter identity, as a tied embedding does.
#[derive(Module, Debug)]
struct Tied<B: Backend> {
    /// The owning field.
    first: Param<Tensor<B, 2>>,
    /// The tied field: same identity as `first`.
    second: Param<Tensor<B, 2>>,
}

/// Reads every element of a parameter as host F32.
fn host<const D: usize>(param: &Param<Tensor<Cpu, D>>) -> Vec<f32> {
    param
        .val()
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap()
}

/// The same seed gives the same weights whatever Burn's generator holds; constants stay.
#[test]
fn weights_depend_on_the_seed_alone_and_constants_are_kept() {
    let device = Default::default();
    let build = |burn_seed| {
        Cpu::seed(&device, burn_seed);
        let linear: Linear<Cpu> = LinearConfig::new(4, 3).init(&device);
        // Burn's own draw differs with `burn_seed`; the mapped values must not.
        deterministic_parameters(linear, 7)
    };
    let (first, second) = (build(1), build(2));
    assert_eq!(host(&first.weight), host(&second.weight));
    let weights = host(&first.weight);
    let bound = (3.0f32 / 12.0).sqrt();
    assert!(weights.iter().all(|value| value.abs() <= bound));
    assert!(weights.windows(2).any(|pair| pair[0] != pair[1]));
    // Burn initializes the bias uniformly too, so it is replaced as well.
    let bias = first.bias.as_ref().unwrap();
    assert_eq!(host(bias), host(second.bias.as_ref().unwrap()));
    assert_ne!(
        host(&deterministic_parameters(build(1), 8).weight),
        weights,
        "another seed draws other weights"
    );

    let constant = Linear {
        weight: Param::from_tensor(Tensor::<Cpu, 2>::ones([4, 3], &device)),
        bias: None,
    };
    let kept = deterministic_parameters(constant, 7);
    assert!(host(&kept.weight).iter().all(|&value| value == 1.0));
}

/// Tied parameters receive one value; dtype and trainability are preserved.
#[test]
fn tied_parameters_agree_and_dtype_and_trainability_are_kept() {
    let device = Default::default();
    let shared = Param::from_tensor(Tensor::<Cpu, 2>::random(
        [3, 5],
        Distribution::Default,
        &device,
    ));
    let tied = Tied {
        first: shared.clone(),
        second: shared,
    };
    let mapped = deterministic_parameters(tied, 3);
    assert_eq!(mapped.first.id, mapped.second.id);
    assert_eq!(host(&mapped.first), host(&mapped.second));

    let half = Param::from_tensor(
        Tensor::<Cpu, 2>::random([2, 4], Distribution::Default, &device).cast(DType::F16),
    )
    .set_require_grad(false);
    let tied = Tied {
        first: half.clone(),
        second: half,
    };
    let mapped = deterministic_parameters(tied, 3);
    assert_eq!(mapped.first.val().dtype(), DType::F16);
    assert!(!mapped.first.val().is_require_grad());
}

/// A module of one-element vectors, as per-head parameters of a one-head layer are.
#[derive(Module, Debug)]
struct Scalars<B: Backend> {
    /// A zero fill, such as a bias.
    zero: Param<Tensor<B, 1>>,
    /// A unit fill, such as a norm scale or skip weight.
    one: Param<Tensor<B, 1>>,
    /// Any other value, which Burn may have drawn.
    other: Param<Tensor<B, 1>>,
}

/// A single element is kept only when it is exactly zero or one; any other is replaced.
#[test]
fn single_elements_are_replaced_unless_zero_or_one() {
    let device = Default::default();
    let scalars = |other: f32| {
        let vector =
            |value: f32| Param::from_tensor(Tensor::<Cpu, 1>::from_floats([value], &device));
        deterministic_parameters(
            Scalars {
                zero: vector(0.0),
                one: vector(1.0),
                other: vector(other),
            },
            7,
        )
    };
    let (first, second) = (scalars(0.25), scalars(2.5));
    assert_eq!(host(&first.zero), [0.0]);
    assert_eq!(host(&first.one), [1.0]);
    // Whatever value it started from, the replacement comes from the seed alone.
    assert_eq!(host(&first.other), host(&second.other));
    assert!(host(&first.other)[0] != 0.25 && host(&first.other)[0].abs() <= 1.0);
}

/// The stream is pinned: these values must equal the library helper's for the same seed and shape.
///
/// Integration and example tests choose seeds by measured margins, so a
/// change to the construction would silently move every chosen weight.
/// The library's `models::shared::test_support` tests pin the same values
/// for its construction; the two pins must change together.
#[test]
fn the_stream_is_pinned() {
    let device = Default::default();
    let weight = Param::from_tensor(Tensor::<Cpu, 2>::random(
        [2, 2],
        Distribution::Default,
        &device,
    ));
    let mapped = deterministic_parameters(Linear { weight, bias: None }, 7);
    assert_eq!(host(&mapped.weight), PINNED);
}

/// Values of a `[2, 2]` weight for seed 7, identical to the library helper's pin.
///
/// Each literal is the shortest decimal that round-trips to the recorded
/// F32, so the comparison is exact.
const PINNED: [f32; 4] = [0.15318744, -0.5272512, 0.50852245, 0.25228176];
