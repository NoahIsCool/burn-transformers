//! Adapter sets: names, shapes, refusals, and fresh adapters for training.

use burn::backend::Flex;

use super::*;
use crate::{
    adapter::{
        AdapterLayout, ModuleTarget, ProjectionVisitor, ProjectionVisitorMut,
        test_support::{families, family},
    },
    projection::{Projection, test_support::matrix},
};

/// Deterministic F32 CPU backend.
type B = Flex<f32, i32>;

/// Factors of an `[input, output]` matrix.
fn pair(input: usize, rank: usize, output: usize) -> AdapterFactors<B> {
    AdapterFactors::Matrix {
        down: matrix(input, rank, 0.1),
        up: matrix(rank, output, 0.2),
    }
}

/// Modules are ordered by name and counted with all of their entries.
#[test]
fn a_set_lists_its_modules() {
    let mut set = AdapterSet::<B>::new("style").unwrap();
    assert!(set.is_empty());
    set.insert("b", pair(4, 2, 3), 0.5).unwrap();
    set.insert(
        "a",
        AdapterFactors::Stacked {
            first: Tensor::zeros([3, 5, 2], &Default::default()),
            second: Tensor::zeros([3, 2, 7], &Default::default()),
        },
        2.0,
    )
    .unwrap();
    assert_eq!((set.len(), set.name()), (2, "style"));
    let modules: Vec<_> = set
        .modules()
        .map(|(module, update)| (module, update.factors.rank(), update.scale))
        .collect();
    assert_eq!(modules, [("a", 2, 2.0), ("b", 2, 0.5)]);
    assert_eq!(set.num_params(), (30 + 42) + (8 + 6));
    assert_eq!(set.module("b").unwrap().factors.dtype(), DType::F32);
    assert!(set.module("c").is_none());
    let moved = set.to_device(&Default::default());
    assert_eq!(moved.len(), 2);
}

/// Names are kept, changed and refused as documented.
#[test]
fn names_can_be_changed() {
    assert!(AdapterSet::<B>::new("").is_err());
    let mut set = AdapterSet::<B>::new("first").unwrap();
    set.insert("model.a", pair(4, 1, 3), 1.0).unwrap();
    set.insert("model.b", pair(4, 1, 3), 1.0).unwrap();
    let set = set.renamed("second").unwrap();
    assert_eq!((set.name(), set.len()), ("second", 2));
    assert!(set.clone().renamed("").is_err());
    let moved = set
        .clone()
        .with_module_names(|name| name.replacen("model", "wrapper.model", 1))
        .unwrap();
    let names: Vec<_> = moved.modules().map(|(name, _)| name).collect();
    assert_eq!(names, ["wrapper.model.a", "wrapper.model.b"]);
    assert_eq!(moved.name(), "second");
    let error = set.with_module_names(|_| "same".into()).unwrap_err();
    assert!(error.to_string().contains("already has"), "{error}");
}

/// Factors that do not belong together are refused by the name of the module.
#[test]
fn mismatched_factors_are_refused() {
    let device = Default::default();
    let zeros = |shape: [usize; 2]| Tensor::<B, 2>::zeros(shape, &device);
    let stack = |shape: [usize; 3]| Tensor::<B, 3>::zeros(shape, &device);
    let matrix = |down, up| AdapterFactors::Matrix { down, up };
    let stacked = |first, second| AdapterFactors::Stacked { first, second };
    for (factors, message) in [
        (matrix(zeros([4, 2]), zeros([3, 5])), "one rank"),
        (matrix(zeros([4, 0]), zeros([0, 5])), "with entries"),
        (matrix(zeros([0, 2]), zeros([2, 5])), "with entries"),
        (matrix(zeros([4, 2]), zeros([2, 0])), "with entries"),
        (
            matrix(zeros([4, 2]), zeros([2, 5]).cast(DType::F16)),
            "one dense floating dtype",
        ),
        (
            stacked(stack([3, 4, 2]), stack([2, 2, 5])),
            "the same experts",
        ),
        (stacked(stack([3, 4, 2]), stack([3, 1, 5])), "one rank"),
        (stacked(stack([0, 4, 2]), stack([0, 2, 5])), "with entries"),
        (stacked(stack([3, 0, 2]), stack([3, 2, 5])), "with entries"),
        (stacked(stack([3, 4, 2]), stack([3, 2, 0])), "with entries"),
    ] {
        let mut set = AdapterSet::new("a").unwrap();
        let error = set.insert("layer.q", factors, 1.0).unwrap_err().to_string();
        assert!(error.contains("layer.q"), "{error}");
        assert!(error.contains(message), "{error}");
        assert!(set.is_empty());
    }
    let mut set = AdapterSet::new("a").unwrap();
    for scale in [f64::NAN, f64::NEG_INFINITY] {
        let error = set.insert("layer.q", pair(4, 2, 3), scale).unwrap_err();
        assert!(error.to_string().contains("must be finite"), "{error}");
    }
    set.insert("layer.q", pair(4, 2, 3), 1.0).unwrap();
    let error = set.insert("layer.q", pair(4, 2, 3), 1.0).unwrap_err();
    assert!(error.to_string().contains("already has"), "{error}");
}

/// `alpha / r` and `alpha / √r`.
#[test]
fn both_scalings_follow_their_formula() {
    assert_eq!(LoraConfig::new(4, 8.0).scale(), 2.0);
    let stabilized = LoraConfig::new(4, 8.0).with_rank_stabilization();
    assert_eq!(stabilized.scale(), 4.0);
    assert_eq!(lora_scale(3.0, 2, true), 3.0 / 2.0_f64.sqrt());
}

/// A pattern is a whole name or an ending that begins after a dot.
#[test]
fn patterns_select_whole_steps_of_a_name() {
    assert!(names_module("q_proj", "layers.0.q_proj"));
    assert!(names_module("0.q_proj", "layers.0.q_proj"));
    assert!(names_module("q_proj", "q_proj"));
    assert!(!names_module("proj", "layers.0.q_proj"));
    assert!(!names_module("layers", "layers.0.q_proj"));
    assert!(names_module("0.q_proj", "layers.10.0.q_proj"));
    assert!(!names_module("0.q_proj", "layers.10.q_proj"));
}

/// A new adapter fits its model, starts without effect and has bounded entries.
#[test]
fn a_new_adapter_fits_and_changes_nothing() {
    for mut family in families() {
        let config = LoraConfig::new(3, 6.0);
        let set = config.init::<B>("new", family.targets()).unwrap();
        let layout = family.targets().adapter_layout().unwrap();
        assert_eq!(set.len(), layout.modules().count(), "{}", family.name());
        for (module, update) in set.modules() {
            assert_eq!((update.factors.rank(), update.scale), (3, 2.0));
            let (down, up, width): (Tensor<B, 1>, Tensor<B, 1>, usize) = match &update.factors {
                AdapterFactors::Matrix { down, up } => (
                    down.clone().flatten(0, 1),
                    up.clone().flatten(0, 1),
                    down.dims()[0],
                ),
                AdapterFactors::Stacked { first, second } => (
                    first.clone().flatten(0, 2),
                    second.clone().flatten(0, 2),
                    first.dims()[1],
                ),
            };
            let largest = down.abs().max().into_scalar();
            assert!(
                largest > 0.0 && largest <= (width as f32).sqrt().recip(),
                "{module}: {largest}"
            );
            assert_eq!(up.abs().max().into_scalar(), 0.0, "{module}");
        }
        let tokens = crate::adapter::test_support::prompt(2, 5);
        let before = family.logits(tokens.clone()).unwrap();
        family.targets_mut().attach(&set).unwrap();
        let after = family.logits(tokens).unwrap();
        assert_eq!(before.into_data(), after.into_data(), "{}", family.name());
    }
}

/// Endings select modules, exclusions remove them again, and typos are refused.
#[test]
fn modules_are_selected_by_ending() {
    let family = family("Llama");
    let names = |config: LoraConfig| -> Vec<String> {
        let set = config.init::<B>("a", family.targets()).unwrap();
        set.modules().map(|(module, _)| module.into()).collect()
    };
    let config = LoraConfig::new(2, 2.0);
    let layers = |matrix: &str| [0, 1].map(|layer| format!("model.layers.{layer}.{matrix}"));
    assert_eq!(
        names(config.clone().with_modules(["q_proj"])),
        layers("self_attn.q_proj")
    );
    assert_eq!(
        names(
            config
                .clone()
                .with_modules(["q_proj", "lm_head"])
                .without_modules(["model.layers.0.self_attn.q_proj"])
        ),
        ["lm_head", "model.layers.1.self_attn.q_proj"]
    );
    assert_eq!(
        names(config.clone().without_modules(["lm_head"])).len(),
        2 * 7
    );
    for (config, field) in [
        (config.clone().with_modules(["query"]), "modules"),
        (config.clone().without_modules(["head"]), "excluded"),
    ] {
        let error = config.init::<B>("a", family.targets()).unwrap_err();
        let error = error.to_string();
        assert!(error.contains(field), "{error}");
        assert!(error.contains("names no module"), "{error}");
    }
    let nothing = config
        .with_modules(["q_proj", "lm_head"])
        .without_modules(["self_attn.q_proj", "lm_head"]);
    let error = nothing.init::<B>("a", family.targets()).unwrap_err();
    let error = error.to_string();
    assert!(
        error.contains("selected module is also excluded"),
        "{error}"
    );
    for config in [LoraConfig::new(0, 1.0), LoraConfig::new(2, f64::NAN)] {
        let error = config.init::<B>("a", family.targets()).unwrap_err();
        assert!(error.to_string().contains("nonzero rank"), "{error}");
    }
}

/// Stacked experts get one pair of factors per expert, on the stored side of each axis.
#[test]
fn stacked_experts_start_with_a_random_first_factor() {
    let family = family("gpt-oss");
    let set = LoraConfig::new(2, 2.0)
        .with_modules(["gate_up_proj"])
        .init::<B>("a", family.targets())
        .unwrap();
    let update = set.module("model.layers.0.mlp.experts.gate_up_proj");
    let AdapterFactors::Stacked { first, second } = &update.unwrap().factors else {
        panic!("stacked factors");
    };
    assert_eq!(first.dims(), [3, 12, 2]);
    assert_eq!(second.dims(), [3, 2, 20]);
}

/// A model without projections has nothing to adapt.
#[test]
fn a_model_without_projections_gets_no_adapter() {
    /// A model of no parameters.
    struct Nothing;
    impl ProjectionTree<B> for Nothing {
        /// Visits nothing.
        fn visit_projections(
            &self,
            _: &ModulePath<'_>,
            _: &mut ProjectionVisitor<'_, B>,
        ) -> Result<()> {
            Ok(())
        }

        /// Visits nothing.
        fn visit_projections_mut(
            &mut self,
            _: &ModulePath<'_>,
            _: &mut ProjectionVisitorMut<'_, B>,
        ) -> Result<()> {
            Ok(())
        }
    }
    impl AdapterTargets<B> for Nothing {
        /// Has no activations; any dtype will do.
        fn activation_dtype(&self) -> DType {
            DType::F32
        }
    }
    let error = LoraConfig::new(2, 1.0).init("a", &Nothing).unwrap_err();
    let error = error.to_string();
    assert!(error.contains("no module that can be adapted"), "{error}");
}

/// Beside packed weights, a new adapter has the dtype of the activations.
#[test]
fn a_new_adapter_has_the_activation_dtype() {
    /// One projection inside a model that computes in F16.
    struct Half(
        /// Its only matrix.
        Projection<B>,
    );
    impl ProjectionTree<B> for Half {
        /// Visits the projection.
        fn visit_projections(
            &self,
            path: &ModulePath<'_>,
            visit: &mut ProjectionVisitor<'_, B>,
        ) -> Result<()> {
            visit(&path.field("only"), &self.0)
        }

        /// Visits the projection.
        fn visit_projections_mut(
            &mut self,
            path: &ModulePath<'_>,
            visit: &mut ProjectionVisitorMut<'_, B>,
        ) -> Result<()> {
            visit(&path.field("only"), &mut self.0)
        }
    }
    impl AdapterTargets<B> for Half {
        /// The model computes in F16.
        fn activation_dtype(&self) -> DType {
            DType::F16
        }

        /// Names the projection as a checkpoint would.
        fn adapter_layout(&self) -> Result<AdapterLayout> {
            Ok(AdapterLayout::default()
                .with_module("model.only", ModuleTarget::whole("only", [4, 3])))
        }
    }
    let model = Half(crate::projection::test_support::plain([4, 3], false));
    let set = LoraConfig::new(2, 1.0).init("a", &model).unwrap();
    let update = set.module("model.only").unwrap();
    assert_eq!(update.factors.dtype(), DType::F16);
}
