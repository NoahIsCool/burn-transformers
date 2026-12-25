//! Dictionary parameters as checkpoint targets.
//!
//! The configurations list the tensors that a dictionary needs, and the
//! modules accept them by name ([`TensorSink`]). The loaders of this crate use
//! both, and so can anyone with files in another layout.

use burn::{
    module::Param,
    tensor::{Tensor, TensorData, backend::Backend},
};

use crate::checkpoint::{
    ExpectedTensor, ParameterInstallError, TensorSink, install_float_parameter,
};

use super::super::{
    autoencoder::SparseAutoencoder,
    config::{
        CrossLayerTranscoderConfig, FeatureActivation, SparseAutoencoderConfig, TranscoderConfig,
    },
    cross_layer::CrossLayerTranscoder,
    decoder::FeatureDecoder,
    encoder::FeatureEncoder,
    transcoder::Transcoder,
};

/// Failure to install one tensor into a dictionary.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum DictionaryParameterError {
    /// The dictionary has no parameter of this name, or not with its activation rule.
    #[error("the dictionary has no parameter `{target}`")]
    Unknown {
        /// Requested name.
        target: String,
    },
    /// The parameter refused the tensor.
    #[error("{target}: {source}")]
    Install {
        /// Requested name.
        target: String,
        /// Violated requirement of the parameter.
        #[source]
        source: ParameterInstallError,
    },
}

/// Outcome of offering one tensor to a dictionary.
type Installed = Result<(), DictionaryParameterError>;

// Required tensors.

/// Expected tensor `prefix + name` with the given extents.
fn expected<const D: usize>(prefix: &str, name: &str, shape: [usize; D]) -> ExpectedTensor {
    ExpectedTensor::new(format!("{prefix}{name}"), shape.map(|extent| extent as u64))
}

/// Encoder tensors of a dictionary with `input` channels and `features` features.
fn encoder_tensors(
    prefix: &str,
    input: usize,
    features: usize,
    activation: FeatureActivation,
) -> Vec<ExpectedTensor> {
    let mut tensors = vec![
        expected(prefix, "encoder.weight", [input, features]),
        expected(prefix, "encoder.bias", [features]),
    ];
    match activation {
        FeatureActivation::JumpRelu { .. } => {
            tensors.push(expected(prefix, "encoder.threshold", [features]));
        }
        FeatureActivation::BatchTopK { .. } => {
            tensors.push(expected(prefix, "encoder.threshold", [1]));
        }
        FeatureActivation::Gated => {
            tensors.push(expected(prefix, "encoder.magnitude_scale", [features]));
            tensors.push(expected(prefix, "encoder.magnitude_bias", [features]));
        }
        _ => {}
    }
    tensors
}

/// Decoder tensors of a dictionary with `features` features and `output` channels.
fn decoder_tensors(features: usize, output: usize) -> [ExpectedTensor; 2] {
    [
        expected("", "decoder.weight", [features, output]),
        expected("", "decoder.bias", [output]),
    ]
}

impl SparseAutoencoderConfig {
    /// Names and shapes of the parameters, as targets of a [`MappingPlan`](crate::checkpoint::MappingPlan).
    ///
    /// They are `encoder.weight` `[width, features]`, `encoder.bias`,
    /// `decoder.weight` `[features, width]`, and `decoder.bias`. JumpReLU and
    /// BatchTopK add `encoder.threshold` (one value per feature, or one), and
    /// gated dictionaries `encoder.magnitude_scale` and
    /// `encoder.magnitude_bias`. All must have the same floating dtype.
    ///
    /// With them, the crate's checkpoint planner loads any SafeTensors file,
    /// whatever its own names are:
    ///
    /// ```no_run
    /// use burn::backend::Flex;
    /// use transformers::{
    ///     checkpoint::{
    ///         CheckpointManifest, LoadOptions, MappingPlan, build_load_plan,
    ///         execute_local_load_plan,
    ///     },
    ///     dictionary::{FeatureActivation, SparseAutoencoderConfig},
    /// };
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let config = SparseAutoencoderConfig::new(768, 24_576, FeatureActivation::Relu);
    /// let mut dictionary = config.init::<Flex>(&Default::default())?;
    ///
    /// let options = LoadOptions::default();
    /// let manifest = CheckpointManifest::discover("my-dictionary", &options)?;
    /// let mut names = MappingPlan::new();
    /// names
    ///     .transpose_2d("encoder_linear.weight", "encoder.weight")
    ///     .map("encoder_linear.bias", "encoder.bias")
    ///     .transpose_2d("decoder_linear.weight", "decoder.weight")
    ///     .map("decoder_linear.bias", "decoder.bias");
    /// let plan = build_load_plan(&manifest, &config.expected_tensors(), &names, &options)?;
    /// execute_local_load_plan(&manifest, &plan, &mut dictionary)?;
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        let mut tensors = encoder_tensors("", self.width, self.features, self.activation);
        tensors.extend(decoder_tensors(self.features, self.width));
        tensors
    }
}

impl TranscoderConfig {
    /// Names and shapes of the parameters.
    ///
    /// As [`SparseAutoencoderConfig::expected_tensors`], with the input width
    /// for the encoder, the output width for the decoder, and `skip`
    /// `[input, output]` for a transcoder with a skip connection.
    #[must_use]
    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        let mut tensors = encoder_tensors("", self.input_width, self.features, self.activation);
        tensors.extend(decoder_tensors(self.features, self.output_width));
        if self.skip {
            tensors.push(expected("", "skip", [self.input_width, self.output_width]));
        }
        tensors
    }
}

impl CrossLayerTranscoderConfig {
    /// Names and shapes of the parameters of all layers.
    ///
    /// Layer `L` has the encoder tensors of
    /// [`SparseAutoencoderConfig::expected_tensors`] with the prefix
    /// `layers.L.`, and `layers.L.decoder` `[features, layers − L, width]`,
    /// `layers.L.bias` `[width]`, and optionally `layers.L.skip`
    /// `[width, width]`.
    #[must_use]
    pub fn expected_tensors(&self) -> Vec<ExpectedTensor> {
        let (width, features) = (self.width, self.features_per_layer);
        (0..self.layers)
            .flat_map(|layer| {
                let prefix = format!("layers.{layer}.");
                let mut tensors = encoder_tensors(&prefix, width, features, self.activation);
                let targets = self.layers - layer;
                tensors.push(expected(&prefix, "decoder", [features, targets, width]));
                tensors.push(expected(&prefix, "bias", [width]));
                if self.skip {
                    tensors.push(expected(&prefix, "skip", [width, width]));
                }
                tensors
            })
            .collect()
    }
}

// Installation by name.

/// Offers `data` to a parameter that may not exist.
fn install<B: Backend, const D: usize>(
    target: &str,
    parameter: Option<&mut Param<Tensor<B, D>>>,
    data: TensorData,
) -> Installed {
    let parameter = parameter.ok_or_else(|| unknown(target))?;
    install_float_parameter(parameter, data).map_err(|source| DictionaryParameterError::Install {
        target: target.to_owned(),
        source,
    })
}

/// Error for a name without parameter.
fn unknown(target: &str) -> DictionaryParameterError {
    DictionaryParameterError::Unknown {
        target: target.to_owned(),
    }
}

/// Installs the encoder parameter `field`; errors name it `target`.
fn install_encoder<B: Backend>(
    encoder: &mut FeatureEncoder<B>,
    target: &str,
    field: &str,
    data: TensorData,
) -> Installed {
    match field {
        "weight" => install(target, Some(&mut encoder.weight), data),
        "bias" => install(target, Some(&mut encoder.bias), data),
        "threshold" => install(target, encoder.threshold.as_mut(), data),
        "magnitude_scale" => install(target, encoder.magnitude_scale.as_mut(), data),
        "magnitude_bias" => install(target, encoder.magnitude_bias.as_mut(), data),
        _ => Err(unknown(target)),
    }
}

/// Installs an encoder or decoder parameter of a dictionary with one output.
fn install_half<B: Backend>(
    encoder: &mut FeatureEncoder<B>,
    decoder: &mut FeatureDecoder<B>,
    target: &str,
    data: TensorData,
) -> Installed {
    match target.split_once('.') {
        Some(("encoder", field)) => install_encoder(encoder, target, field, data),
        Some(("decoder", "weight")) => install(target, Some(&mut decoder.weight), data),
        Some(("decoder", "bias")) => install(target, Some(&mut decoder.bias), data),
        _ => Err(unknown(target)),
    }
}

impl<B: Backend> TensorSink for SparseAutoencoder<B> {
    /// Unknown name or refused tensor.
    type Error = DictionaryParameterError;

    /// Installs a tensor named as in [`SparseAutoencoderConfig::expected_tensors`].
    fn write_tensor(&mut self, target: &str, data: TensorData) -> Installed {
        install_half(&mut self.encoder, &mut self.decoder, target, data)
    }

    /// Refuses aliases: no two parameters of a dictionary share storage.
    fn alias_tensor(&mut self, target: &str, _source_target: &str) -> Installed {
        Err(unknown(target))
    }
}

impl<B: Backend> TensorSink for Transcoder<B> {
    /// Unknown name or refused tensor.
    type Error = DictionaryParameterError;

    /// Installs a tensor named as in [`TranscoderConfig::expected_tensors`].
    fn write_tensor(&mut self, target: &str, data: TensorData) -> Installed {
        match target {
            "skip" => install(target, self.skip.as_mut(), data),
            _ => install_half(&mut self.encoder, &mut self.decoder, target, data),
        }
    }

    /// Refuses aliases: no two parameters of a transcoder share storage.
    fn alias_tensor(&mut self, target: &str, _source_target: &str) -> Installed {
        Err(unknown(target))
    }
}

impl<B: Backend> TensorSink for CrossLayerTranscoder<B> {
    /// Unknown name or refused tensor.
    type Error = DictionaryParameterError;

    /// Installs a tensor named as in [`CrossLayerTranscoderConfig::expected_tensors`].
    fn write_tensor(&mut self, target: &str, data: TensorData) -> Installed {
        let place = target
            .strip_prefix("layers.")
            .and_then(|rest| rest.split_once('.'))
            .and_then(|(layer, field)| Some((layer.parse::<usize>().ok()?, field)));
        let (layer, field) = place.ok_or_else(|| unknown(target))?;
        let source = self.layers.get_mut(layer).ok_or_else(|| unknown(target))?;
        match field {
            "decoder" => install(target, Some(&mut source.decoder), data),
            "bias" => install(target, Some(&mut source.bias), data),
            "skip" => install(target, source.skip.as_mut(), data),
            _ => match field.strip_prefix("encoder.") {
                Some(field) => install_encoder(&mut source.encoder, target, field, data),
                None => Err(unknown(target)),
            },
        }
    }

    /// Refuses aliases: no two parameters of a transcoder share storage.
    fn alias_tensor(&mut self, target: &str, _source_target: &str) -> Installed {
        Err(unknown(target))
    }
}

#[cfg(test)]
#[path = "parameters_tests.rs"]
mod tests;
