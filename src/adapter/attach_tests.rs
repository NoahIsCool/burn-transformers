//! Attached adapters against checkpoints that contain them, conversions, and refusals.

use burn::{
    backend::Flex,
    module::Module,
    tensor::{Tensor, TensorData},
};

use super::*;
use crate::{
    adapter::{
        BaseWeights, RowScales,
        test_support::{
            Chain, Family, Stored, checkpoint_tensors, factors, families, family, full_set, gap,
            magnitude, prompt, weights, write_checkpoint,
        },
    },
    checkpoint::quantization::SymmetricQuantization,
    projection::test_support::{Cast, matrix, packed, plain},
};

/// Deterministic F32 CPU backend.
type B = Flex<f32, i32>;

/// Adds the updates of a set to the tensors of a checkpoint, as another tool would.
///
/// Works on the stored shapes only: PyTorch keeps linear layers as `[output, input]`,
/// GPT-2's convolutions are `[input, output]`, and stacked factors already follow the
/// axes of their parameter.
fn with_update(family: &dyn Family, mut tensors: Vec<Stored>, set: &AdapterSet<B>) -> Vec<Stored> {
    for (module, update) in set.modules() {
        let (_, shape, values) = tensors
            .iter_mut()
            .find(|(name, ..)| name.strip_suffix(".weight").unwrap_or(name) == module)
            .unwrap_or_else(|| panic!("{}: no tensor for {module}", family.name()));
        let delta = match &update.factors {
            AdapterFactors::Matrix { down, up } => {
                let delta = down.clone().matmul(up.clone());
                let stored = if family.name() == "GPT-2" {
                    delta
                } else {
                    delta.transpose()
                };
                assert_eq!(stored.dims().to_vec(), *shape, "{module}");
                stored.into_data()
            }
            AdapterFactors::Stacked { first, second } => {
                let delta = first.clone().matmul(second.clone());
                assert_eq!(delta.dims().to_vec(), *shape, "{module}");
                delta.into_data()
            }
        };
        let delta = delta.to_vec::<f32>().unwrap();
        for (value, delta) in values.iter_mut().zip(delta) {
            *value += delta * update.scale as f32;
        }
    }
    tensors
}

/// An attached and a merged adapter equal a checkpoint that already contains it.
///
/// The comparison goes through every family's own loader, so names, orientations and
/// the splits of fused matrices cannot disagree with it. Weights are compared entry by
/// entry, which finds a transposed square matrix that logits might hide.
///
/// Whether a tiny model amplifies rounding errors depends on the factors by chance. With
/// salt zero, one unit in the last place of the weights moves the logits of Nemotron-H's
/// next-token head by `2.7e-5`, as much as the test allows. With the salt used here, every
/// family stays below a third of the allowance.
#[test]
fn an_adapter_equals_a_checkpoint_that_contains_it() {
    for family in families() {
        let name = family.name();
        if family.contract().is_none() {
            continue;
        }
        let layout = family.targets().adapter_layout().unwrap();
        let set = full_set::<B>("a", &layout, 2, 0.5, 0.5);
        let folder = tempfile::tempdir().unwrap();
        let tensors = with_update(&*family, checkpoint_tensors(&*family), &set);
        write_checkpoint(folder.path(), &tensors);
        let mut expected = family.copy();
        expected.load(folder.path());

        let mut adapted = family.copy();
        let report = adapted.targets_mut().attach(&set).unwrap();
        assert_eq!(report.modules, set.len(), "{name}");
        assert_eq!(report.projections, family.module_paths().len(), "{name}");
        let tokens = prompt(2, 6);
        let base = family.logits(tokens.clone()).unwrap();
        let reference = expected.logits(tokens.clone()).unwrap();
        let attached = adapted.logits(tokens.clone()).unwrap();
        let allowed = 1e-5 + 1e-5 * magnitude(reference.clone());
        assert!(
            gap(base, reference.clone()) > 1000.0 * allowed,
            "{name}: the adapter must matter"
        );
        let deviation = gap(attached, reference.clone());
        assert!(deviation <= allowed, "{name}: {deviation} > {allowed}");

        let merged = adapted
            .targets_mut()
            .merge("a", BaseWeights::Discard)
            .unwrap();
        assert_eq!(merged.projections(), report.projections, "{name}");
        for ((path, actual), (expected_path, expected)) in weights(adapted.targets())
            .into_iter()
            .zip(weights(expected.targets()))
        {
            assert_eq!(path, expected_path);
            let tensor = |data| Tensor::<B, 2>::from_data(data, &Default::default());
            let deviation = gap(tensor(actual), tensor(expected));
            assert!(deviation <= 1e-6, "{name} {path}: {deviation}");
        }
        let deviation = gap(adapted.logits(tokens).unwrap(), reference);
        assert!(
            deviation <= allowed,
            "{name}, merged: {deviation} > {allowed}"
        );
    }
}

/// Every accepted name reaches the same projections with the same factors.
#[test]
fn alternative_names_reach_the_same_projections() {
    for name in ["Gemma 3", "Qwen3.5", "Muse Glimmer", "GPT-2"] {
        let family = family(name);
        let layout = family.targets().adapter_layout().unwrap();
        let set = full_set::<B>("a", &layout, 2, 0.5, 0.0);
        let mut expected = family.copy();
        expected.targets_mut().attach(&set).unwrap();
        assert!(layout.schemes().len() > 1, "{name}");
        for scheme in &layout.schemes()[1..] {
            let renamed = set
                .clone()
                .with_module_names(|module| {
                    let target = layout.module(module).unwrap();
                    let found = scheme.iter().find(|(_, other)| *other == target);
                    found.unwrap().0.clone()
                })
                .unwrap();
            let mut actual = family.copy();
            actual.targets_mut().attach(&renamed).unwrap();
            assert_eq!(actual.parameters(), expected.parameters(), "{name}");
        }
    }
}

/// Transformers 5 stacks experts as `[experts, output, input]`, the gate in front.
#[test]
fn stacked_experts_equal_single_ones() {
    for (name, list, [hidden, width]) in [
        ("Qwen3-MoE", "model.layers.1.mlp.experts", [12, 10]),
        ("DeepSeek-V2", "model.layers.1.mlp.experts", [8, 6]),
    ] {
        let family = family(name);
        let experts = family
            .targets()
            .adapter_layout()
            .unwrap()
            .module(&format!("{list}.down_proj"))
            .unwrap()
            .stack()
            .unwrap()
            .experts;
        let (mut single, mut stacked) = (
            AdapterSet::<B>::new("a").unwrap(),
            AdapterSet::<B>::new("a").unwrap(),
        );
        let (mut first, mut second) = ([vec![], vec![]], [vec![], vec![]]);
        for expert in 0..experts {
            let salt = expert as f32;
            let (reads, gate, up) = (
                matrix::<B>(hidden, 2, salt),
                matrix::<B>(2, width, salt + 0.1),
                matrix::<B>(2, width, salt + 0.2),
            );
            let (narrow, down) = (
                matrix::<B>(width, 2, salt + 0.3),
                matrix::<B>(2, hidden, salt + 0.4),
            );
            for (matrix, down, up) in [
                ("gate_proj", &reads, &gate),
                ("up_proj", &reads, &up),
                ("down_proj", &narrow, &down),
            ] {
                let factors = AdapterFactors::Matrix {
                    down: down.clone(),
                    up: up.clone(),
                };
                single
                    .insert(format!("{list}.{expert}.{matrix}"), factors, 1.5)
                    .unwrap();
            }
            first[0].push(Tensor::cat(vec![gate, up], 1).transpose());
            second[0].push(reads.transpose());
            first[1].push(down.transpose());
            second[1].push(narrow.transpose());
        }
        for ((parameter, first), second) in ["gate_up_proj", "down_proj"]
            .into_iter()
            .zip(first)
            .zip(second)
        {
            let factors = AdapterFactors::Stacked {
                first: Tensor::stack(first, 0),
                second: Tensor::stack(second, 0),
            };
            stacked
                .insert(format!("{list}.{parameter}"), factors, 1.5)
                .unwrap();
        }
        let (mut expected, mut actual) = (family.copy(), family.copy());
        expected.targets_mut().attach(&single).unwrap();
        let report = actual.targets_mut().attach(&stacked).unwrap();
        assert_eq!((report.modules, report.projections), (2, 3 * experts));
        assert_eq!(actual.parameters(), expected.parameters(), "{name}");
    }
}

/// Factors get the dtype of the matrix they are added beside, and the report says so.
#[test]
fn factors_are_converted_once_and_reported() {
    let half = |set: &AdapterSet<B>| {
        let mut converted = AdapterSet::new(set.name()).unwrap();
        for (module, update) in set.modules() {
            let AdapterFactors::Matrix { down, up } = &update.factors else {
                panic!("plain matrices");
            };
            let factors = AdapterFactors::Matrix {
                down: down.clone().cast(DType::F16),
                up: up.clone().cast(DType::F16),
            };
            converted.insert(module, factors, update.scale).unwrap();
        }
        converted
    };
    let mut model = Chain::<B>::new(vec![plain([4, 3], false), plain([3, 5], false)]);
    let set = full_set("a", &model.adapter_layout().unwrap(), 2, 0.5, 0.0);
    let report = model.attach(&set).unwrap();
    assert!(report.converted.is_empty());
    assert_eq!(
        report.to_string(),
        "adapter a attached to 2 projections of 2 modules"
    );

    let set = half(&set).renamed("b").unwrap();
    let report = model.attach(&set).unwrap();
    assert_eq!(report.converted.len(), 2);
    assert_eq!(
        report.converted[0],
        ConvertedModule {
            module: "layers.0".into(),
            from: DType::F16,
            to: DType::F32
        }
    );
    assert_eq!(
        report.to_string(),
        "adapter b attached to 2 projections of 2 modules; 2 of them converted, the first one from F16 to F32"
    );
    let attached = &model.layers[0].adapters[1];
    assert_eq!(attached.down.val().dtype(), DType::F32);

    // A model in F16 converts the other way, and nothing is converted afterwards.
    let mut model = Chain::new(vec![plain([4, 3], false)]).map(&mut Cast(DType::F16));
    let set = full_set("a", &model.adapter_layout().unwrap(), 2, 0.5, 0.0);
    let report = model.attach(&set).unwrap();
    assert_eq!(report.converted[0].to, DType::F16);
    let input = matrix::<B>(2, 4, 0.7).cast(DType::F16);
    let output = crate::operations::linear(input, &model.layers[0]).unwrap();
    assert_eq!(output.dtype(), DType::F16);
}

/// Beside a packed matrix, factors get the dtype of the activations.
#[test]
fn packed_weights_get_factors_in_the_activation_dtype() {
    for scheme in [SymmetricQuantization::Q4, SymmetricQuantization::Q8] {
        let mut model = Chain::new(vec![packed::<B>([64, 8], scheme, 0.3)]);
        let set = full_set("a", &model.adapter_layout().unwrap(), 2, 0.5, 0.0);
        assert!(model.attach(&set).unwrap().converted.is_empty());
        let input = matrix::<B>(3, 64, 0.7);
        let adapted = crate::operations::linear(input.clone(), &model.layers[0]).unwrap();
        let AdapterFactors::Matrix { down, up } = &set.module("layers.0").unwrap().factors else {
            panic!("a plain matrix");
        };
        let update = input.clone().matmul(down.clone()).matmul(up.clone()) * 0.5;
        model.detach("a").unwrap();
        let base = crate::operations::linear(input, &model.layers[0]).unwrap();
        assert!(gap(adapted, base + update) <= 1e-5);

        // The same model with F16 activations.
        model.dtype = DType::F16;
        let report = model.attach(&set).unwrap();
        assert_eq!(report.converted[0].to, DType::F16);
        assert!(matches!(
            model.layers[0].weight.val().dtype(),
            DType::QFloat(_)
        ));
    }
}

/// Attaches to one tiny Llama and checks that a refusal changes nothing.
fn refused(prepare: impl FnOnce(&mut dyn Family), set: &AdapterSet<B>) -> String {
    let mut model = family("Llama");
    prepare(&mut *model);
    let before = model.parameters();
    let adapters = model.targets().adapters().unwrap();
    let error = model.targets_mut().attach(set).unwrap_err();
    assert_eq!(model.parameters(), before);
    assert_eq!(model.targets().adapters().unwrap(), adapters);
    error.to_string()
}

/// Builds a set of one `[input, output]` module.
fn single(module: &str, [input, output]: [usize; 2]) -> AdapterSet<B> {
    let mut set = AdapterSet::new("a").unwrap();
    let factors = AdapterFactors::Matrix {
        down: matrix(input, 2, 0.1),
        up: matrix(2, output, 0.2),
    };
    set.insert(module, factors, 1.0).unwrap();
    set
}

/// A set that does not fit is refused by name and leaves the model as it was.
#[test]
fn a_refused_set_changes_nothing() {
    let query = "model.layers.0.self_attn.q_proj";
    // One fitting module comes first in the order of names, so a partial change would
    // be visible.
    let with_fitting = |mut set: AdapterSet<B>| {
        let factors = AdapterFactors::Matrix {
            down: matrix(12, 2, 0.1),
            up: matrix(2, 32, 0.2),
        };
        set.insert("lm_head", factors, 1.0).unwrap();
        set
    };
    let unknown = with_fitting(single("model.layers.7.self_attn.q_proj", [12, 8]));
    let error = refused(|_| {}, &unknown);
    assert!(error.contains("model.layers.7.self_attn.q_proj"), "{error}");
    assert!(error.contains("no such module"), "{error}");
    assert!(error.contains(query), "suggests a similar name: {error}");

    let error = refused(|_| {}, &AdapterSet::new("a").unwrap());
    assert!(error.contains("adapter.a") && error.contains("without modules"));

    let error = refused(
        |_| {},
        &with_fitting(single("model.embed_tokens", [32, 12])),
    );
    assert!(error.contains("embeddings and normalizations"), "{error}");

    let error = refused(|_| {}, &with_fitting(single(query, [8, 12])));
    assert!(error.contains("[12, r] and [r, 8]"), "{error}");
    assert!(error.contains("[8, 2] and [2, 12]"), "{error}");

    let attached = with_fitting(single(query, [12, 8]));
    let error = refused(
        |model| {
            let other = single("model.layers.1.mlp.up_proj", [12, 18]);
            model.targets_mut().attach(&other).unwrap();
        },
        &attached,
    );
    assert!(error.contains("a is already attached to"), "{error}");
    assert!(error.contains("layers.1.mlp.up_proj"), "{error}");

    let mut poisoned = AdapterSet::new("a").unwrap();
    let data = TensorData::new(vec![1.0, f32::NAN], [2, 1]);
    let bad = Tensor::<B, 2>::from_data(data, &Default::default());
    let factors = AdapterFactors::Matrix {
        down: matrix(12, 2, 0.1),
        up: bad.repeat_dim(1, 8),
    };
    poisoned.insert(query, factors, 1.0).unwrap();
    let error = refused(|_| {}, &with_fitting(poisoned));
    assert!(
        error.contains(query) && error.contains("not finite"),
        "{error}"
    );
}

/// Factors for one matrix and for a stack of experts cannot stand in for each other.
#[test]
fn stacked_and_single_factors_are_told_apart() {
    let model = family("gpt-oss");
    let parameter = "model.layers.0.mlp.experts.down_proj";
    let refusal = |set: &AdapterSet<B>| {
        let error = model.copy().targets_mut().attach(set).unwrap_err();
        error.to_string()
    };
    let error = refusal(&single(parameter, [10, 12]));
    assert!(error.contains("a stack of 3 experts"), "{error}");

    let stacked = |module: &str, shape: [usize; 3]| {
        let [experts, first, second] = shape;
        let mut set = AdapterSet::<B>::new("a").unwrap();
        let factors = AdapterFactors::Stacked {
            first: Tensor::ones([experts, first, 2], &Default::default()),
            second: Tensor::ones([experts, 2, second], &Default::default()),
        };
        set.insert(module, factors, 1.0).unwrap();
        set
    };
    let error = refusal(&stacked("model.layers.0.self_attn.q_proj", [3, 12, 8]));
    assert!(error.contains("a single matrix"), "{error}");
    // The two axes exchanged, as a tool with another convention would write them.
    let error = refusal(&stacked(parameter, [3, 12, 10]));
    assert!(error.contains("[3, 10, r] and [3, r, 12]"), "{error}");
    let error = refusal(&stacked(parameter, [2, 10, 12]));
    assert!(error.contains("[3, 10, r]"), "{error}");
    assert!(
        model
            .copy()
            .targets_mut()
            .attach(&stacked(parameter, [3, 10, 12]))
            .is_ok()
    );
}

/// Two names of one matrix in the same set would add its update twice.
#[test]
fn two_names_of_one_module_are_refused() {
    let mut model = family("Gemma 3");
    let mut set = single("model.layers.0.mlp.up_proj", [12, 18]);
    let factors = AdapterFactors::Matrix {
        down: matrix(12, 2, 0.1),
        up: matrix(2, 18, 0.2),
    };
    set.insert("model.language_model.layers.0.mlp.up_proj", factors, 1.0)
        .unwrap();
    let error = model.targets_mut().attach(&set).unwrap_err().to_string();
    assert!(error.contains("already adapts"), "{error}");
    assert!(model.targets().adapters().unwrap().is_empty());
}

/// Values beyond the range of F16 are refused instead of attached as infinities.
#[test]
fn factors_that_overflow_the_activation_dtype_are_refused() {
    let mut model = Chain::<B>::new(vec![plain([4, 3], false)]).map(&mut Cast(DType::F16));
    let mut set = AdapterSet::new("a").unwrap();
    let factors = AdapterFactors::Matrix {
        down: matrix(4, 2, 0.1) * 1e6,
        up: matrix(2, 3, 0.2),
    };
    set.insert("layers.0", factors, 1e-6).unwrap();
    let error = model.attach(&set).unwrap_err().to_string();
    assert!(error.contains("layers.0"), "{error}");
    assert!(error.contains("not finite in the dtype"), "{error}");
    assert!(model.layers[0].adapters.is_empty());
}

/// A layout that names a projection wrongly is reported instead of trusted.
#[test]
fn a_layout_must_describe_the_model() {
    /// A chain with a hand-written layout.
    struct Named(
        /// The projections.
        Chain<B>,
        /// The names that the model claims to have.
        AdapterLayout,
    );
    impl ProjectionTree<B> for Named {
        /// Visits the chain.
        fn visit_projections(
            &self,
            path: &ModulePath<'_>,
            visit: &mut crate::adapter::ProjectionVisitor<'_, B>,
        ) -> Result<()> {
            self.0.visit_projections(path, visit)
        }

        /// Visits the chain.
        fn visit_projections_mut(
            &mut self,
            path: &ModulePath<'_>,
            visit: &mut crate::adapter::ProjectionVisitorMut<'_, B>,
        ) -> Result<()> {
            self.0.visit_projections_mut(path, visit)
        }
    }
    impl AdapterTargets<B> for Named {
        /// Computes in F32.
        fn activation_dtype(&self) -> DType {
            DType::F32
        }

        /// Returns the hand-written layout.
        fn adapter_layout(&self) -> Result<AdapterLayout> {
            Ok(self.1.clone())
        }
    }
    let error = |target: ModuleTarget| {
        let layout = AdapterLayout::default().with_module("only", target.clone());
        let mut model = Named(Chain::new(vec![plain([4, 3], false)]), layout);
        let mut set = AdapterSet::new("a").unwrap();
        set.insert("only", factors(&target, 2, 0.0), 1.0).unwrap();
        model.attach(&set).unwrap_err().to_string()
    };
    let missing = error(ModuleTarget::whole("layers.1", [4, 3]));
    assert!(missing.contains("does not have"), "{missing}");
    let shape = error(ModuleTarget::whole("layers.0", [3, 4]));
    assert!(shape.contains("[3, 4]"), "{shape}");

    // An adapter on a projection without a name cannot be written to a file.
    let mut chain = Chain::new(vec![plain([4, 3], false)]);
    let adapter = crate::projection::test_support::adapter("a", [4, 2, 3], 1.0, 0.0);
    chain.layers[0].adapters.push(adapter);
    let model = Named(chain, AdapterLayout::default());
    let unnamed = model.adapter_set("a").unwrap_err().to_string();
    assert!(unnamed.contains("no module name for layers.0"), "{unnamed}");
}

/// Under row scales, a new adapter is off until the rows are told to use it.
#[test]
fn a_new_adapter_is_off_while_rows_have_scales() {
    let mut model = Chain::<B>::new(vec![plain([4, 3], false)]);
    let layout = model.adapter_layout().unwrap();
    let off = "attached to 1 projections of 1 modules, off until the row scales are set again";
    let report = model.attach(&full_set("a", &layout, 2, 0.5, 0.0)).unwrap();
    assert!(!report.awaits_row_scales);
    assert!(!report.to_string().contains("off"), "{report}");
    model
        .set_row_scales(&RowScales::one_each(&[Some("a"), None]))
        .unwrap();
    let input = matrix::<B>(2, 4, 0.7).reshape([2, 1, 4]);
    let run =
        |model: &Chain<B>| crate::operations::linear(input.clone(), &model.layers[0]).unwrap();
    let before = run(&model);
    let report = model.attach(&full_set("b", &layout, 1, 0.5, 3.0)).unwrap();
    assert!(report.awaits_row_scales);
    assert_eq!(report.to_string(), format!("adapter b {off}"));
    assert_eq!(
        model.layers[0].adapters[1].row_weights(),
        Some(&[0.0; 2][..])
    );
    assert_eq!(run(&model).into_data(), before.clone().into_data());
    model
        .set_row_scales(&RowScales::one_each(&[Some("a"), Some("b")]))
        .unwrap();
    assert!(gap(run(&model), before) > 1e-3);

    // The same holds for one that takes the place of the only adapter.
    model.detach("b").unwrap();
    let report = model
        .swap("a", &full_set("a", &layout, 1, 0.5, 3.0))
        .unwrap();
    assert_eq!(report.to_string(), format!("adapter a {off}"));
    assert_eq!(
        model.layers[0].adapters[0].row_weights(),
        Some(&[0.0; 2][..])
    );
    // Without any adapter there is no batch to remember.
    model.detach("a").unwrap();
    let report = model.attach(&full_set("a", &layout, 1, 0.5, 3.0)).unwrap();
    assert!(!report.awaits_row_scales);
    assert_eq!(model.layers[0].adapters[0].row_weights(), None);
}

/// The batched check names the first tensor that fails and accepts an empty list.
#[test]
fn the_finite_check_names_what_failed() {
    let error = |name: &str| Error::configuration("check", name.to_owned());
    assert!(FiniteCheck::<B>::default().finish(error).is_ok());
    let mut check = FiniteCheck::<B>::default();
    check.push("fine", &matrix::<B>(2, 2, 0.0));
    check.push("infinite", &(matrix::<B>(2, 2, 0.5) / 0.0));
    check.push("also", &(matrix::<B>(2, 2, 0.5) / 0.0));
    let message = check.finish(error).unwrap_err().to_string();
    assert!(message.contains("infinite"), "{message}");
}

#[cfg(feature = "autodiff")]
mod training {
    //! Attaching on the backend that trains.

    use burn::backend::Autodiff;

    use super::*;
    use crate::adapter::train_only_adapters;

    /// Differentiable CPU backend.
    type Ad = Autodiff<B>;

    /// Factors that are being trained fit a model of any dtype, as copies of their own.
    #[test]
    fn trained_factors_are_copied_out_of_their_graph() {
        let trained = |rows, columns, salt| matrix::<Ad>(rows, columns, salt).require_grad();
        let (down, up) = (trained(4, 2, 0.1), trained(2, 3, 0.2));
        let mut set = AdapterSet::new("a").unwrap();
        let factors = AdapterFactors::Matrix {
            down: down.clone(),
            up: up.clone(),
        };
        set.insert("layers.0", factors, 0.5).unwrap();
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let mut model = Chain::<Ad>::new(vec![plain([4, 3], false)]).map(&mut Cast(dtype));
            model.attach(&set).unwrap();
            let attached = &model.layers[0].adapters[0];
            for (copy, original) in [(&attached.down, &down), (&attached.up, &up)] {
                assert_eq!(copy.val().dtype(), dtype);
                assert_eq!(
                    copy.val().into_data(),
                    original.clone().cast(dtype).into_data()
                );
            }
            // The copies are leaves, so training can go on from here.
            let model = train_only_adapters(model, |_| true).unwrap();
            let input = matrix::<Ad>(2, 4, 0.7).cast(dtype);
            let output = crate::operations::linear(input, &model.layers[0]).unwrap();
            let gradients = output.sum().backward();
            let attached = &model.layers[0].adapters[0];
            assert!(attached.down.val().grad(&gradients).is_some());
            assert!(attached.up.val().grad(&gradients).is_some());
            assert!(down.grad(&gradients).is_none() && up.grad(&gradients).is_none());
        }
    }
}
