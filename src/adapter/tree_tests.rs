//! Paths, walks over every family, and custom trees.

use std::collections::BTreeSet;

use burn::backend::Flex;

use super::*;
use crate::{
    AutoCausalLm, AutoSeq2SeqLm, Error,
    adapter::{AdapterTargets, test_support::families},
    attention::GroupedQueryAttentionConfig,
    feed_forward::DenseFeedForwardConfig,
    position::{RopeConfig, RopeScaling},
    projection::test_support::plain,
};

/// Deterministic F32 CPU backend.
type B = Flex<f32, i32>;

/// Paths of a reading walk.
fn paths(tree: &(impl ProjectionTree<B> + ?Sized)) -> Vec<String> {
    let mut paths = Vec::new();
    tree.visit_projections(&ModulePath::root(), &mut |path, _| {
        paths.push(path.to_string());
        Ok(())
    })
    .unwrap();
    paths
}

/// Paths of a changing walk.
fn paths_mut(tree: &mut (impl ProjectionTree<B> + ?Sized)) -> Vec<String> {
    let mut paths = Vec::new();
    tree.visit_projections_mut(&ModulePath::root(), &mut |path, _| {
        paths.push(path.to_string());
        Ok(())
    })
    .unwrap();
    paths
}

/// Steps are joined with dots, and the start of a walk has no name.
#[test]
fn a_path_renders_its_steps() {
    let root = ModulePath::root();
    assert_eq!(root.to_string(), "");
    let layers = root.field("layers");
    let layer = layers.index(12);
    let projection = layer.field("q_proj");
    assert_eq!(projection.to_string(), "layers.12.q_proj");
    assert_eq!(format!("{projection:?}"), "\"layers.12.q_proj\"");
    assert_eq!(root.index(3).to_string(), "3");
}

/// Both walks visit exactly the projections that Burn's visitor finds, in one order.
///
/// Burn derives its visitor from all fields, so a field that a tree forgot, or a new
/// one, fails here.
#[test]
fn walks_find_every_projection_of_every_family() {
    for mut family in families() {
        let expected = family.module_paths();
        assert!(!expected.is_empty(), "{}", family.name());
        let found = paths(family.targets());
        let unique: BTreeSet<_> = found.iter().collect();
        assert_eq!(unique.len(), found.len(), "{}", family.name());
        assert_eq!(
            unique,
            expected.iter().collect::<BTreeSet<_>>(),
            "{}",
            family.name()
        );
        assert_eq!(paths_mut(family.targets_mut()), found, "{}", family.name());
    }
}

/// The tests of this module run over every model type that loads automatically.
#[test]
fn every_registered_model_type_has_a_tiny_model() {
    let names: Vec<_> = families().iter().map(|family| family.name()).collect();
    let causal = AutoCausalLm::<B>::MODEL_TYPES;
    for model_type in causal.iter().chain(AutoSeq2SeqLm::<B>::MODEL_TYPES) {
        let name = match *model_type {
            "deepseek_v2" => "DeepSeek-V2",
            "deepseek_v3" => "DeepSeek-V3",
            "gemma2" | "gemma3_text" => "Gemma 3",
            "gpt_oss" => "gpt-oss",
            "llama" | "mistral" | "qwen2" | "qwen3" | "smollm3" | "olmo2" => "Llama",
            "muse_glimmer_text" => "Muse Glimmer",
            "nemotron_h" => "Nemotron-H",
            "qwen3_5_text" => "Qwen3.5",
            "qwen3_moe" => "Qwen3-MoE",
            "t5" => "T5",
            other => panic!("add a tiny model for {other} to `families` and name it here"),
        };
        assert!(names.contains(&name), "{model_type}: no tiny model {name}");
    }
}

/// Lists count from zero, and absent modules and markers are skipped.
#[test]
fn containers_extend_paths_as_documented() {
    let projection = || plain::<B>([2, 3], false);
    let mut tree = vec![Some(projection()), None, Some(projection())];
    assert_eq!(paths(&tree), ["0", "2"]);
    assert_eq!(paths_mut(&mut tree), ["0", "2"]);
    let mut marker = PhantomData::<B>;
    assert!(paths(&marker).is_empty());
    assert!(paths_mut(&mut marker).is_empty());
}

/// An error of the visitor ends the walk at once and is returned unchanged.
#[test]
fn a_visitor_error_stops_the_walk() {
    let mut tree = vec![
        plain::<B>([2, 3], false),
        plain([2, 3], false),
        plain([2, 3], false),
    ];
    let stop = |path: &ModulePath<'_>| {
        if path.to_string() == "1" {
            Err(Error::configuration("test", "stop"))
        } else {
            Ok(())
        }
    };
    let mut visited = 0;
    let error = tree
        .visit_projections(&ModulePath::root(), &mut |path, _| {
            visited += 1;
            stop(path)
        })
        .unwrap_err();
    assert_eq!((visited, error.to_string().contains("stop")), (2, true));
    let mut visited = 0;
    let error = tree
        .visit_projections_mut(&ModulePath::root(), &mut |path, _| {
            visited += 1;
            stop(path)
        })
        .unwrap_err();
    assert_eq!((visited, error.to_string().contains("stop")), (2, true));
}

/// Blocks of [`crate::experiment`] name their two branches and what surrounds them.
#[test]
fn experiment_blocks_are_trees() {
    let device = Default::default();
    let attention = GroupedQueryAttentionConfig::new(4, 2, 1, 2);
    let rope = RopeConfig::new(2, 2, 10_000.0, RopeScaling::None).unwrap();
    let mixer = RotaryAttention::<B>::init(&attention, rope, &device);
    let inner = DenseFeedForwardConfig::new(6, 8)
        .init::<B>(&device)
        .unwrap();
    let wide = WidthAdapter::new(inner, 4, 6, 4, &device).unwrap();
    let mut block = ResidualBlock::without_normalization(4, mixer.unwrap(), wide).unwrap();
    let expected = [
        "mixer.attention.q_proj",
        "mixer.attention.k_proj",
        "mixer.attention.v_proj",
        "mixer.attention.o_proj",
        "feed_forward.input_projection",
        "feed_forward.transform.up_proj",
        "feed_forward.transform.down_proj",
        "feed_forward.output_projection",
    ];
    assert_eq!(paths(&block), expected);
    assert_eq!(paths_mut(&mut block), expected);
}

/// A model without a layout of its own is addressed by its field paths.
#[test]
fn a_custom_model_is_addressed_by_field_paths() {
    let family = families()
        .into_iter()
        .find(|family| family.name() == "custom decoder")
        .unwrap();
    let model = family.targets();
    let layout = AdapterTargets::adapter_layout(model).unwrap();
    let names: Vec<_> = layout.modules().map(|(name, _)| name.to_owned()).collect();
    let mut expected = paths(model);
    expected.sort();
    assert_eq!(names, expected);
    assert!(names.contains(&"layers.0.mixer.Attention.attention.q_proj".to_owned()));
}
