//! Addresses that name a module, and the errors for those that name nothing.

use burn::backend::Flex;

use super::*;
use crate::normalization::{RmsNorm, RmsNormConfig};

/// Deterministic CPU backend.
type Cpu = Flex<f32, i32>;

/// Requires a configuration error about an address that contains every part of `texts`.
#[track_caller]
fn assert_missing<T>(result: Result<T>, texts: &[&str]) {
    let Err(Error::Configuration { field, reason }) = result else {
        panic!("an address without a module must be a configuration error");
    };
    assert_eq!(field, FIELD);
    for text in texts {
        assert!(reason.contains(text), "{reason:?} lacks {text:?}");
    }
}

/// Existing blocks are found; every other address says what is wrong with it.
#[test]
fn blocks_are_found_by_address() {
    let blocks = ["first", "second"];
    assert_eq!(
        *decoder_block(&blocks, Layer::decoder(1)).unwrap(),
        "second"
    );
    assert_eq!(*block(&blocks, Layer::encoder(0)).unwrap(), "first");
    let beyond = Layer::decoder(2);
    let name = beyond.to_string();
    assert_missing(block(&blocks, beyond), &[&name, "the stack has 2 blocks"]);
    assert_missing(decoder_block(&blocks, Layer::encoder(0)), &["no encoder"]);
    let added = Stack::Decoder.added(0);
    let name = added.to_string();
    assert_missing(block(&blocks, added), &[&name, "ExtendedModel::layer"]);
}

/// A cross attention is refused where only a self-attention exists.
#[test]
fn attentions_are_told_apart() {
    let layer = Layer::decoder(3);
    assert_eq!(self_attention(layer.self_attention()).unwrap(), layer);
    assert_missing(
        self_attention(layer.cross_attention()),
        &["no cross attention"],
    );
}

/// Each part of a block gets its own norms, and the block itself none.
#[test]
fn components_pick_their_norms() {
    let norm = |scale: f64| -> RmsNorm<Cpu> {
        // The epsilon tells the norms apart.
        let config = RmsNormConfig::new(4).with_epsilon(scale);
        config.init(&Default::default()).unwrap()
    };
    let epsilon = |norm: Option<NormRef<'_, Cpu>>| match norm {
        Some(NormRef::Rms(norm)) => Some(norm.epsilon),
        Some(NormRef::Layer(_)) => panic!("an RMSNorm"),
        None => None,
    };
    let norms = [1.0, 2.0, 3.0, 4.0].map(norm);
    let layer = Layer::decoder(0);
    for (component, [before, after]) in [
        (layer.attention(), [Some(1.0), Some(2.0)]),
        (layer.mlp(), [Some(3.0), Some(4.0)]),
        (layer.block(), [None, None]),
    ] {
        let sandwich =
            sandwich_norms(component, [&norms[0], &norms[1]], [&norms[2], &norms[3]]).unwrap();
        assert_eq!(epsilon(sandwich.input), before);
        assert_eq!(epsilon(sandwich.output), after);
        assert!(sandwich.sum.is_none());
        let pre = pre_norms(component, &norms[0], &norms[2]).unwrap();
        assert_eq!(epsilon(pre.input), before);
        assert!(pre.output.is_none() && pre.sum.is_none());
    }
    let cross = pre_norms(layer.cross(), &norms[0], &norms[2]);
    assert_missing(cross, &["no cross attention"]);
}

/// Errors that say where the asked parameters are instead.
#[test]
fn errors_name_the_alternative() {
    let layer = Layer::decoder(5);
    let name = layer.to_string();
    assert_missing::<()>(Err(no_mlp(layer)), &[&name, "with experts"]);
    assert_missing::<()>(Err(no_experts(layer)), &[&name, "mlp_weights"]);
    assert_missing::<()>(Err(no_attention(layer, "Mamba-2")), &[&name, "Mamba-2"]);
    let latent = latent_attention(layer);
    assert!(matches!(latent, Error::BackendCapability(_)));
    assert!(latent.to_string().contains(&name), "{latent}");
}
