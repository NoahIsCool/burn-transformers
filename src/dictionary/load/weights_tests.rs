//! Tests of the path from tensor files into modules.

use burn::tensor::DType;
use safetensors::Dtype;

use super::{
    super::test_support::{Folder, Stored, defaults, refusal, tokens},
    *,
};
use crate::dictionary::{
    FeatureActivation, SparseAutoencoder, SparseAutoencoderConfig,
    test_support::{Cpu, values},
};

/// Dictionary size of these tests: two channels, three features.
fn config() -> SparseAutoencoderConfig {
    SparseAutoencoderConfig::new(2, 3, FeatureActivation::Relu)
}

/// Four tensors that fit [`config`], with the encoder stored transposed.
fn stored() -> Vec<Stored> {
    vec![
        Stored::new("enc", &[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        Stored::vector("enc_bias", &[0.5, 0.25, 0.125]),
        Stored::new("dec", &[3, 2], &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
        Stored::vector("dec_bias", &[-1.0, -2.0]),
    ]
}

/// The assignment of [`stored`].
fn names() -> Assignment {
    let mut names = Assignment::default();
    names.transpose("enc", "encoder.weight");
    names.copy("enc_bias", "encoder.bias");
    names.copy("dec", "decoder.weight");
    names.copy("dec_bias", "decoder.bias");
    names
}

/// Writes the tensors to a file and opens it.
fn file(tensors: &[Stored]) -> (Folder, TensorFile) {
    let folder = Folder::new("dictionary");
    folder.tensors("weights.safetensors", tensors);
    let file =
        TensorFile::safetensors(folder.path(), "weights.safetensors", &defaults().limits).unwrap();
    (folder, file)
}

/// Loads tensors into a dictionary of [`config`].
fn load(
    tensors: &[Stored],
    names: Assignment,
    dtype: DTypePolicy,
) -> Result<(SparseAutoencoder<Cpu>, HostTensors)> {
    let (_folder, file) = file(tensors);
    let mut module = config().init::<Cpu>(&Default::default())?;
    let host = install(
        vec![(file, names)],
        config().expected_tensors(),
        dtype,
        &defaults().limits,
        &mut module,
    )?;
    Ok((module, host))
}

/// Each stored tensor arrives in its parameter with the assigned orientation.
#[test]
fn tensors_are_copied_and_transposed() {
    let (module, _) = load(&stored(), names(), DTypePolicy::Auto).unwrap();
    assert_eq!(
        values(module.encoder.weight.val()),
        [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
    );
    assert_eq!(values(module.encoder.bias.val()), [0.5, 0.25, 0.125]);
    assert_eq!(
        values(module.decoder.weight.val()),
        [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    );
    assert_eq!(values(module.decoder.bias.val()), [-1.0, -2.0]);
}

/// Auxiliary tensors are returned as numbers, once, and never reach the module.
#[test]
fn numbers_for_the_loader_stay_on_the_host() {
    let mut tensors = stored();
    tensors.push(Stored::new("scalar", &[], &[0.75]).with_dtype(Dtype::F16));
    tensors.push(Stored::vector("factors", &[1.0, 2.0, 3.0]));
    let mut names = names();
    names.read("scalar", []);
    names.read("factors", [3]);
    let (_, mut host) = load(&tensors, names, DTypePolicy::Auto).unwrap();
    assert_eq!(host.take("scalar"), Some(vec![0.75]));
    assert_eq!(host.take("scalar"), None);
    assert_eq!(host.take("factors"), Some(vec![1.0, 2.0, 3.0]));
}

/// Auxiliary tensors are checked like parameters.
#[test]
fn a_host_tensor_of_another_shape_is_refused() {
    let mut tensors = stored();
    tensors.push(Stored::vector("factors", &[1.0, 2.0]));
    let mut names = names();
    names.read("factors", [3]);
    let message = refusal(load(&tensors, names, DTypePolicy::Auto));
    assert!(message.contains("factors"), "{message}");
}

/// One message names all differences between the file and the assignment.
#[test]
fn missing_and_unknown_tensors_are_both_listed() {
    let mut tensors = stored();
    tensors.remove(3);
    tensors.push(Stored::vector("extra", &[1.0]));
    let message = refusal(load(&tensors, names(), DTypePolicy::Auto));
    assert!(
        message.contains("missing tensors `dec_bias`; unknown tensors `extra`"),
        "{message}"
    );
}

/// A module is never left partly initialized with random values.
#[test]
fn a_parameter_that_no_file_provides_is_refused() {
    let mut tensors = stored();
    tensors.remove(3);
    let mut names = Assignment::default();
    names.transpose("enc", "encoder.weight");
    names.copy("enc_bias", "encoder.bias");
    names.copy("dec", "decoder.weight");
    let message = refusal(load(&tensors, names, DTypePolicy::Auto));
    assert!(
        message.contains("the files provide no `decoder.bias`"),
        "{message}"
    );
}

/// The plan names the parameter whose shape does not fit.
#[test]
fn a_tensor_of_another_shape_is_refused_before_anything_is_read() {
    let mut tensors = stored();
    tensors[1] = Stored::vector("enc_bias", &[0.5, 0.25]);
    let message = refusal(load(&tensors, names(), DTypePolicy::Auto));
    assert!(message.contains("encoder.bias"), "{message}");
}

/// Mixed dtypes need an explicit cast, and integers are refused.
#[test]
fn parameters_must_share_one_floating_dtype() {
    let mut tensors = stored();
    tensors[1].dtype = Dtype::F16;
    let message = refusal(load(&tensors, names(), DTypePolicy::Auto));
    assert!(
        message.contains("choose one for all with `DTypePolicy::Cast`"),
        "{message}"
    );
    let cast = DTypePolicy::Cast(TensorDType::F64);
    let (module, _) = load(&tensors, names(), cast).unwrap();
    assert_eq!(module.encoder.bias.val().dtype(), DType::F64);
    assert_eq!(module.decoder.weight.val().dtype(), DType::F64);

    let mut tensors = stored();
    for tensor in &mut tensors {
        tensor.dtype = Dtype::I64;
    }
    let message = refusal(load(&tensors, names(), DTypePolicy::Auto));
    assert!(
        message.contains("dictionaries need F16, BF16, F32, or F64"),
        "{message}"
    );
}

/// Decoder vectors for earlier layers are dropped, the others keep their order.
#[test]
fn the_end_of_an_axis_can_be_installed_alone() {
    let whole: Vec<f64> = (0..12).map(f64::from).collect();
    let config = crate::dictionary::CrossLayerTranscoderConfig {
        width: 2,
        layers: 1,
        features_per_layer: 2,
        activation: FeatureActivation::Relu,
        skip: false,
    };
    // Files with the same tensor names, of which two contain decoder vectors to drop.
    for skipped in [0, 1, 2] {
        let mut module = config.init::<Cpu>(&Default::default()).unwrap();
        let shape = [2, 1 + skipped, 2];
        let decoder = Stored::new("dec", &shape, &whole[..shape.iter().product()]);
        let (_folder, encoder_file) = file(&[
            Stored::new("weight", &[2, 2], &[1.0; 4]),
            Stored::vector("bias", &[1.0; 2]),
        ]);
        let mut encoder = Assignment::default();
        encoder.copy("weight", "layers.0.encoder.weight");
        encoder.copy("bias", "layers.0.encoder.bias");
        let (_other, decoder_file) = file(&[decoder, Stored::vector("bias", &[3.0; 2])]);
        let mut names = Assignment::default();
        names.copy_tail(
            "dec",
            "layers.0.decoder",
            decoder_file.dims("dec").unwrap(),
            skipped,
        );
        names.copy("bias", "layers.0.bias");
        install(
            vec![(encoder_file, encoder), (decoder_file, names)],
            config.expected_tensors(),
            DTypePolicy::Auto,
            &defaults().limits,
            &mut module,
        )
        .unwrap();
        // Rows of features, of which the last `[1, 2]` block is kept.
        let row = 2 * (1 + skipped);
        let expected: Vec<f64> = [row - 2, row - 1, 2 * row - 2, 2 * row - 1]
            .into_iter()
            .map(|index| index as f64)
            .collect();
        assert_eq!(values(module.layers[0].decoder.val()), expected);
        assert_eq!(values(module.layers[0].bias.val()), [3.0, 3.0]);
        assert_eq!(values(module.layers[0].encoder.bias.val()), [1.0, 1.0]);
    }
}

/// Shapes are read from the header, and errors name the tensor and the file.
#[test]
fn extents_are_read_with_the_expected_number_of_axes() {
    let (_folder, file) = file(&stored());
    assert_eq!(file.dims::<2>("enc").unwrap(), [3, 2]);
    assert!(file.contains("enc") && !file.contains("other"));
    let message = refusal(file.dims::<3>("enc"));
    assert!(
        message.contains("must have 3 axes, found shape [3, 2]"),
        "{message}"
    );
    let message = refusal(file.dims::<1>("other"));
    assert!(message.contains("tensor `other` is missing"), "{message}");
    assert!(message.contains("weights.safetensors"), "{message}");
}

/// An absent and a malformed file are reported by name.
#[test]
fn missing_files_are_refused() {
    let folder = Folder::new("dictionary");
    let open = |folder: &Path, name: &str| {
        refusal(TensorFile::safetensors(folder, name, &defaults().limits))
    };
    let message = open(folder.path(), "weights.safetensors");
    assert!(
        message.contains("does not contain `weights.safetensors`"),
        "{message}"
    );
    folder.write("weights.safetensors", b"\x08\0\0\0\0\0\0\0not json");
    let message = open(folder.path(), "weights.safetensors");
    assert!(message.contains("weights.safetensors"), "{message}");
}

#[cfg(unix)]
mod links {
    //! Links that a folder may contain.

    use std::os::unix::fs::symlink;

    use super::*;

    /// Opens `weights.safetensors` in `folder`.
    fn open(folder: &Path) -> Result<TensorFile> {
        TensorFile::safetensors(folder, "weights.safetensors", &defaults().limits)
    }

    /// Links from a snapshot to the repository's own blobs are followed.
    #[test]
    fn the_hugging_face_cache_links_into_its_blobs() {
        let folder = Folder::new("hub/models--org--name/snapshots/abc/layer_1");
        let repository = folder.root().join("hub/models--org--name");
        std::fs::create_dir(repository.join("blobs")).unwrap();
        folder.tensors("weights.safetensors", &stored());
        let link = folder.path().join("weights.safetensors");
        std::fs::rename(&link, repository.join("blobs/0123")).unwrap();
        symlink("../../../blobs/0123", &link).unwrap();
        assert!(open(folder.path()).unwrap().contains("enc"));
    }

    /// A link out of the folder is refused, one inside it is followed.
    #[test]
    fn other_links_must_stay_inside_the_folder() {
        let folder = Folder::new("dictionary");
        let outside = Folder::new("elsewhere");
        outside.tensors("weights.safetensors", &stored());
        let link = folder.path().join("weights.safetensors");
        symlink(outside.path().join("weights.safetensors"), &link).unwrap();
        assert!(open(folder.path()).is_err());
        std::fs::remove_file(&link).unwrap();
        folder.tensors("inside.safetensors", &stored());
        symlink("inside.safetensors", &link).unwrap();
        assert!(open(folder.path()).is_ok());
    }
}

/// The same tensors from an archive give the same dictionary as from SafeTensors.
#[test]
fn numpy_archives_take_the_same_path() {
    let folder = Folder::new("dictionary");
    folder.arrays("params.npz", &stored());
    let path = folder.path().join("params.npz");
    let file = TensorFile::npz(&path, &defaults().limits).unwrap();
    let mut module = config().init::<Cpu>(&Default::default()).unwrap();
    install(
        vec![(file, names())],
        config().expected_tensors(),
        DTypePolicy::Auto,
        &defaults().limits,
        &mut module,
    )
    .unwrap();
    let (expected, _) = load(&stored(), names(), DTypePolicy::Auto).unwrap();
    let input =
        || crate::dictionary::test_support::tensor(&tokens(2).concat(), [1, 6, 2], DType::F32);
    assert_eq!(
        values(module.reconstruct(input()).unwrap()),
        values(expected.reconstruct(input()).unwrap())
    );
}
