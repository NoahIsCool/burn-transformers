//! Tests of dictionary parameters as named checkpoint targets.

use burn::{
    module::{Module, ModuleVisitor, Param},
    tensor::{DType, Tensor},
};

use super::{super::test_support::device, *};
use crate::dictionary::{
    InputPolicy,
    test_support::{Cpu, every_rule},
};

/// Collects the shape of every parameter of a module.
#[derive(Default)]
struct Shapes(
    /// Shapes in visiting order.
    Vec<Vec<usize>>,
);

impl ModuleVisitor<Cpu> for Shapes {
    /// Records the declared shape without initializing the parameter.
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<Cpu, D>>) {
        self.0.push(param.lazy_shape().dims::<D>().to_vec());
    }
}

/// Shapes of all parameters, sorted.
fn shapes(module: &impl Module<Cpu>) -> Vec<Vec<usize>> {
    let mut shapes = Shapes::default();
    module.visit(&mut shapes);
    shapes.0.sort();
    shapes.0
}

/// Shapes of all expected tensors, sorted.
fn expected_shapes(tensors: &[ExpectedTensor]) -> Vec<Vec<usize>> {
    let mut shapes: Vec<Vec<usize>> = tensors
        .iter()
        .map(|tensor| tensor.shape.iter().map(|extent| *extent as usize).collect())
        .collect();
    shapes.sort();
    shapes
}

/// Offers a tensor of `value`s with the expected shape.
fn offer<S: TensorSink<Error = DictionaryParameterError>>(
    module: &mut S,
    tensor: &ExpectedTensor,
    value: f32,
) -> Installed {
    let shape: Vec<usize> = tensor.shape.iter().map(|extent| *extent as usize).collect();
    let data = TensorData::new(vec![value; shape.iter().product()], shape);
    module.write_tensor(&tensor.name, data)
}

/// Whether every parameter was replaced by its number in the list of expected tensors.
fn numbered<S>(mut module: S, tensors: &[ExpectedTensor]) -> S
where
    S: TensorSink<Error = DictionaryParameterError>,
{
    for (index, tensor) in tensors.iter().enumerate() {
        offer(&mut module, tensor, index as f32 + 1.0).unwrap();
    }
    module
}

/// Collects the first element of every parameter.
struct Numbers(
    /// First elements in visiting order, as integers.
    Vec<usize>,
);

impl ModuleVisitor<Cpu> for Numbers {
    /// Records the first element after checking that all elements are equal.
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<Cpu, D>>) {
        let data = param.val().cast(DType::F32).into_data();
        let first = data.iter::<f32>().next().unwrap();
        assert!(data.iter::<f32>().all(|value| value == first));
        self.0.push(first as usize);
    }
}

/// Asserts that `tensors` reached every parameter exactly once.
fn assert_all_reached(module: &impl Module<Cpu>, tensors: &[ExpectedTensor]) {
    let mut numbers = Numbers(Vec::new());
    module.visit(&mut numbers);
    numbers.0.sort_unstable();
    assert_eq!(numbers.0, (1..=tensors.len()).collect::<Vec<_>>());
}

/// For every rule, the expected tensors fill all parameters, each exactly once.
#[test]
fn every_parameter_of_an_autoencoder_has_a_name() {
    for activation in every_rule() {
        let config = SparseAutoencoderConfig {
            width: 5,
            features: 8,
            activation,
            input: InputPolicy::default(),
        };
        let module = config.init::<Cpu>(&device()).unwrap();
        let tensors = config.expected_tensors();
        assert_eq!(expected_shapes(&tensors), shapes(&module), "{activation:?}");
        assert_all_reached(&numbered(module, &tensors), &tensors);
    }
}

/// The same for transcoders with another output width, with and without a skip connection.
#[test]
fn every_parameter_of_a_transcoder_has_a_name() {
    for activation in every_rule() {
        for skip in [false, true] {
            let config = TranscoderConfig {
                input_width: 5,
                output_width: 3,
                features: 8,
                activation,
                input: InputPolicy::default(),
                skip,
            };
            let module = config.init::<Cpu>(&device()).unwrap();
            let tensors = config.expected_tensors();
            assert_eq!(expected_shapes(&tensors), shapes(&module), "{activation:?}");
            assert_all_reached(&numbered(module, &tensors), &tensors);
        }
    }
}

/// The same for all layers of a cross-layer transcoder.
#[test]
fn every_parameter_of_a_cross_layer_transcoder_has_a_name() {
    for (activation, skip) in [
        (FeatureActivation::Relu, false),
        (FeatureActivation::jump_relu(), true),
    ] {
        let config = CrossLayerTranscoderConfig {
            width: 5,
            layers: 3,
            features_per_layer: 7,
            activation,
            skip,
        };
        let module = config.init::<Cpu>(&device()).unwrap();
        let tensors = config.expected_tensors();
        assert_eq!(expected_shapes(&tensors), shapes(&module));
        assert_all_reached(&numbered(module, &tensors), &tensors);
    }
}

/// Unknown names, parameters of another rule, and aliases are errors.
#[test]
fn names_without_a_parameter_are_refused() {
    let config = TranscoderConfig {
        input_width: 2,
        output_width: 2,
        features: 4,
        activation: FeatureActivation::Relu,
        input: InputPolicy::default(),
        skip: false,
    };
    let mut transcoder = config.init::<Cpu>(&device()).unwrap();
    let mut autoencoder = SparseAutoencoderConfig {
        width: 2,
        features: 4,
        activation: FeatureActivation::Relu,
        input: InputPolicy::default(),
    }
    .init::<Cpu>(&device())
    .unwrap();
    let data = || TensorData::new(vec![0_f32; 4], [4]);
    // The rule has no threshold, and there is no skip connection.
    for name in [
        "skip",
        "weight",
        "encoder",
        "encoder.threshold",
        "encoder.magnitude_scale",
        "encoder.magnitude_bias",
        "encoder.other",
        "decoder.other",
        "decoder.threshold",
    ] {
        let unknown = Err(DictionaryParameterError::Unknown {
            target: name.to_owned(),
        });
        assert_eq!(transcoder.write_tensor(name, data()), unknown);
        assert_eq!(autoencoder.write_tensor(name, data()), unknown);
        assert_eq!(transcoder.alias_tensor(name, "encoder.bias"), unknown);
        assert_eq!(autoencoder.alias_tensor(name, "encoder.bias"), unknown);
    }
}

/// Names without a layer, with a layer past the end, or of a parameter the layer lacks are errors.
#[test]
fn names_of_layers_that_do_not_exist_are_refused() {
    let config = CrossLayerTranscoderConfig {
        width: 2,
        layers: 2,
        features_per_layer: 4,
        activation: FeatureActivation::Relu,
        skip: false,
    };
    let mut module = config.init::<Cpu>(&device()).unwrap();
    for name in [
        "encoder.bias",
        "layers.2.encoder.bias",
        "layers.x.encoder.bias",
        "layers.0",
        "layers.0.other",
        "layers.0.skip",
        "layers.0.encoder.threshold",
    ] {
        let data = TensorData::new(vec![0_f32; 4], [4]);
        let unknown = Err(DictionaryParameterError::Unknown {
            target: name.to_owned(),
        });
        assert_eq!(module.write_tensor(name, data), unknown);
        assert_eq!(module.alias_tensor(name, "layers.0.bias"), unknown);
    }
}

/// The parameter's own check is reported together with the name.
#[test]
fn a_tensor_of_another_shape_is_refused_with_its_name() {
    let config = SparseAutoencoderConfig::new(2, 4, FeatureActivation::Relu);
    let mut module = config.init::<Cpu>(&device()).unwrap();
    let error = module
        .write_tensor("encoder.bias", TensorData::new(vec![0_f32; 3], [3]))
        .unwrap_err();
    assert!(
        matches!(&error, DictionaryParameterError::Install { target, .. } if target == "encoder.bias")
    );
    assert!(error.to_string().starts_with("encoder.bias: "), "{error}");
}
