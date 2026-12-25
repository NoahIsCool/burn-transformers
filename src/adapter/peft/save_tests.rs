//! Written adapter folders: options, scales, names, and what cannot be written.

use burn::backend::Flex;
use proptest::prelude::*;

use super::*;
use crate::{
    adapter::{
        PeftAdapter,
        peft::pattern::Compiler,
        test_support::{factors, family},
    },
    projection::test_support::matrix,
};

/// Deterministic F32 CPU backend.
type B = Flex<f32, i32>;

/// Factors of an ordinary `[input, output]` module.
fn plain([input, rank, output]: [usize; 3], salt: f32) -> AdapterFactors<B> {
    AdapterFactors::Matrix {
        down: matrix(input, rank, salt),
        up: matrix(rank, output, salt + 0.5),
    }
}

/// Factors of a parameter that stacks `experts` matrices.
fn stacked(experts: usize, [first, rank, second]: [usize; 3], salt: f32) -> AdapterFactors<B> {
    AdapterFactors::Stacked {
        first: matrix(experts * first, rank, salt).reshape([experts, first, rank]),
        second: matrix(experts * rank, second, salt + 0.5).reshape([experts, rank, second]),
    }
}

/// A set with both kinds of modules, exceptional ranks and exceptional scales.
fn mixed() -> AdapterSet<B> {
    let mut set = AdapterSet::new("mixed").unwrap();
    for (module, factors, scale) in [
        ("lm_head", plain([4, 3, 9], 0.0), 2.0),
        (
            "model.layers.0.self_attn.q_proj",
            plain([4, 2, 5], 1.0),
            2.0,
        ),
        (
            "model.layers.1.self_attn.q_proj",
            plain([4, 2, 5], 2.0),
            0.3,
        ),
        (
            "model.layers.0.mlp.experts.gate_up_proj",
            stacked(3, [6, 2, 4], 3.0),
            2.0,
        ),
        (
            "model.layers.0.mlp.experts.down_proj",
            stacked(3, [4, 1, 3], 4.0),
            2.0,
        ),
        (
            "model.layers.1.mlp.experts.down_proj",
            stacked(3, [4, 2, 3], 5.0),
            2.0,
        ),
    ] {
        set.insert(module, factors, scale).unwrap();
    }
    let router = AdapterModule {
        factors: plain([4, 2, 3], 6.0),
        scale: 1.0,
        parameter: true,
    };
    set.insert_module("model.layers.1.mlp.router", router)
        .unwrap();
    set
}

/// One module of a set: name, scale, kind and both factors.
type Contents = (String, f64, bool, TensorData, TensorData);

/// Returns everything that a set contains, ready to be compared.
fn contents(set: &AdapterSet<B>) -> Vec<Contents> {
    set.modules()
        .map(|(module, update)| {
            let [left, right] = match update.factors.clone() {
                AdapterFactors::Matrix { down, up } => [down.into_data(), up.into_data()],
                AdapterFactors::Stacked { first, second } => {
                    [first.into_data(), second.into_data()]
                }
            };
            (
                module.to_owned(),
                update.scale,
                update.parameter,
                left,
                right,
            )
        })
        .collect()
}

/// A saved set is loaded with the same modules, scales and entries.
#[test]
fn a_saved_set_is_loaded_unchanged() {
    let set = mixed();
    let parent = tempfile::tempdir().unwrap();
    // The folder does not exist yet.
    let folder = parent.path().join("adapters").join("mixed");
    save_peft(&set, &folder, &PeftOrigin::default()).unwrap();
    let loaded = PeftAdapter::load(&folder, "mixed", &Default::default()).unwrap();
    assert_eq!(contents(loaded.set()), contents(&set));
    assert_eq!(loaded.base_model(), None);

    // Saving again replaces both files and leaves nothing else behind.
    let mut smaller = AdapterSet::new("small").unwrap();
    smaller
        .insert("lm_head", plain([4, 1, 9], 7.0), 1.0)
        .unwrap();
    save_peft(&smaller, &folder, &PeftOrigin::default()).unwrap();
    let loaded = PeftAdapter::load(&folder, "small", &Default::default()).unwrap();
    assert_eq!(contents(loaded.set()), contents(&smaller));
    let mut files: Vec<_> = fs::read_dir(&folder)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    files.sort();
    assert_eq!(files, [CONFIG_FILE, WEIGHTS_FILE]);
}

/// Factors are written in the dtype that they have.
#[test]
fn dtypes_are_kept() {
    for dtype in [DType::F16, DType::BF16, DType::F32, DType::F64] {
        let mut set = AdapterSet::<B>::new("a").unwrap();
        let factors = AdapterFactors::Matrix {
            down: matrix(4, 2, 0.0).cast(dtype),
            up: matrix(2, 3, 1.0).cast(dtype),
        };
        set.insert("lm_head", factors, 1.0).unwrap();
        let folder = tempfile::tempdir().unwrap();
        save_peft(&set, folder.path(), &PeftOrigin::default()).unwrap();
        let loaded = PeftAdapter::load(folder.path(), "a", &Default::default()).unwrap();
        assert_eq!(contents(loaded.set()), contents(&set), "{dtype:?}");
    }
}

/// The options select exactly the modules of the set, with their exceptions.
#[test]
fn options_describe_the_set() {
    let origin = PeftOrigin {
        base_model: Some("tiny".into()),
        task_type: Some("CAUSAL_LM".into()),
    };
    assert_eq!(
        configuration(&mixed(), &origin).unwrap(),
        json!({
            "alpha_pattern": {
                r"^lm_head": 6,
                r"^model\.layers\.0\.mlp\.experts\.down_proj": 2,
                r"^model\.layers\.1\.mlp\.router\.weight": 2,
                r"^model\.layers\.1\.self_attn\.q_proj": 0.6,
            },
            "base_model_name_or_path": "tiny",
            "bias": "none",
            "fan_in_fan_out": false,
            "inference_mode": true,
            "lora_alpha": 4,
            "lora_dropout": 0.0,
            "peft_type": "LORA",
            "r": 2,
            "rank_pattern": {
                r"^lm_head": 3,
                r"^model\.layers\.0\.mlp\.experts\.down_proj": 1,
            },
            "target_modules": [
                "lm_head",
                "model.layers.0.self_attn.q_proj",
                "model.layers.1.self_attn.q_proj",
            ],
            "target_parameters": [
                "model.layers.0.mlp.experts.down_proj",
                "model.layers.0.mlp.experts.gate_up_proj",
                "model.layers.1.mlp.experts.down_proj",
                "model.layers.1.mlp.router.weight",
            ],
            "task_type": "CAUSAL_LM",
        })
    );
    // Without stacked experts, older versions of PEFT can read the file.
    let mut set = AdapterSet::<B>::new("a").unwrap();
    set.insert("lm_head", plain([4, 2, 3], 0.0), 1.0).unwrap();
    let config = configuration(&set, &origin).unwrap();
    assert!(config.get("target_parameters").is_none(), "{config}");
}

/// Tensors have PEFT's names; the parameter registered first is wrapped innermost.
#[test]
fn tensors_have_the_names_of_peft() {
    let names: Vec<_> = tensors(&mixed()).unwrap().into_keys().collect();
    let layer = "base_model.model.model.layers";
    let mut expected = Vec::new();
    for module in [
        "base_model.model.lm_head".to_owned(),
        format!("{layer}.0.mlp.experts.base_layer"),
        format!("{layer}.0.mlp.experts"),
        format!("{layer}.0.self_attn.q_proj"),
        format!("{layer}.1.mlp.experts"),
        format!("{layer}.1.mlp.router"),
        format!("{layer}.1.self_attn.q_proj"),
    ] {
        expected.push(format!("{module}.lora_A.weight"));
        expected.push(format!("{module}.lora_B.weight"));
    }
    assert_eq!(names, expected);
}

/// Sets that PEFT could not read back are refused before a file is written.
#[test]
fn unreadable_sets_are_refused() {
    let scaled = |modules: Vec<(&str, AdapterFactors<B>)>, scale: f64| {
        let mut set = AdapterSet::new("a").unwrap();
        for (module, factors) in modules {
            set.insert(module, factors, scale).unwrap();
        }
        set
    };
    let set = |modules| scaled(modules, 1.0);
    for (set, expected) in [
        (set(vec![]), "without modules"),
        (
            set(vec![("mlp.experts.down_proj", stacked(1, [4, 2, 3], 0.0))]),
            "single stacked expert",
        ),
        (
            set(vec![("down_proj", stacked(2, [4, 2, 3], 0.0))]),
            "module that owns it",
        ),
        (
            set(vec![
                ("experts.down_proj", stacked(2, [4, 2, 3], 0.0)),
                ("experts.other", stacked(2, [4, 2, 3], 0.0)),
            ]),
            "experts.other",
        ),
        // Without the check, JSON would hold null for the infinite numerator.
        (
            scaled(vec![("q_proj", plain([4, 2, 3], 0.0))], f64::MAX),
            "beyond the range of F64 at rank 2",
        ),
    ] {
        let parent = tempfile::tempdir().unwrap();
        let folder = parent.path().join("adapter");
        let error = save_peft(&set, &folder, &PeftOrigin::default()).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
        assert!(!folder.exists());
    }
}

/// Factors that no loader accepts are refused with the loader's words.
#[test]
fn entries_that_are_not_finite_are_not_saved() {
    let filled =
        |value: f32, shape: [usize; 2]| Tensor::<B, 2>::full(shape, value, &Default::default());
    for (value, dtype) in [
        (f32::NAN, DType::F32),
        (f32::INFINITY, DType::BF16),
        (f32::NEG_INFINITY, DType::F16),
    ] {
        let bad = |shape| filled(value, shape).cast(dtype);
        let good = |shape| filled(0.5, shape).cast(dtype);
        for (down, up, tensor) in [
            (bad([4, 2]), good([2, 3]), "lora_A"),
            (good([4, 2]), bad([2, 3]), "lora_B"),
        ] {
            let mut set = AdapterSet::<B>::new("a").unwrap();
            set.insert("lm_head", plain([4, 2, 3], 0.0), 1.0).unwrap();
            set.insert("q_proj", AdapterFactors::Matrix { down, up }, 1.0)
                .unwrap();
            let parent = tempfile::tempdir().unwrap();
            let folder = parent.path().join("adapter");
            let error = save_peft(&set, &folder, &PeftOrigin::default()).unwrap_err();
            let expected = format!("q_proj.{tensor}.weight: has entries that are not finite");
            assert!(error.to_string().contains(&expected), "{error}");
            assert!(!folder.exists());
        }
    }
}

/// Neither file of an old adapter is touched before both new ones are complete.
#[test]
fn a_failed_write_keeps_the_old_adapter() {
    let old = mixed();
    let mut new = AdapterSet::<B>::new("new").unwrap();
    new.insert("lm_head", plain([4, 1, 9], 7.0), 1.0).unwrap();
    for file in [WEIGHTS_FILE, CONFIG_FILE] {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path();
        let files = || {
            let entries = fs::read_dir(path).unwrap();
            let mut names: Vec<_> = entries.map(|entry| entry.unwrap().file_name()).collect();
            names.sort();
            names
        };
        save_peft(&old, path, &PeftOrigin::default()).unwrap();
        let before = files();
        // A folder in the place of the temporary file makes writing it impossible.
        let obstacle = path.join(format!("{file}.partial"));
        fs::create_dir(&obstacle).unwrap();
        let error = save_peft(&new, path, &PeftOrigin::default()).unwrap_err();
        assert!(matches!(error, Error::Io { .. }), "{error}");
        assert!(error.to_string().contains(file), "{error}");
        fs::remove_dir(&obstacle).unwrap();
        assert_eq!(files(), before, "{file}");
        let loaded = PeftAdapter::load(path, "old", &Default::default()).unwrap();
        assert_eq!(contents(loaded.set()), contents(&old), "{file}");

        save_peft(&new, path, &PeftOrigin::default()).unwrap();
        assert_eq!(files(), before, "{file}");
        let loaded = PeftAdapter::load(path, "new", &Default::default()).unwrap();
        assert_eq!(contents(loaded.set()), contents(&new), "{file}");
    }
}

/// A path that is no folder is an input-output error with the path.
#[test]
fn unwritable_folders_are_reported() {
    let parent = tempfile::tempdir().unwrap();
    let file = parent.path().join("file");
    fs::write(&file, b"").unwrap();
    let error = save_peft(&mixed(), &file, &PeftOrigin::default()).unwrap_err();
    assert!(matches!(error, Error::Io { .. }), "{error}");
}

/// A module whose name ends another one keeps a rank and a scale of its own.
#[test]
fn names_that_end_other_names_do_not_mix() {
    let mut set = AdapterSet::<B>::new("a").unwrap();
    for (module, rank, scale) in [
        ("draft.lm_head", 2, 1.0),
        ("draft.norm_head", 2, 1.0),
        ("lm_head", 3, 0.5),
    ] {
        set.insert(module, plain([4, rank, 5], 0.0), scale).unwrap();
    }
    let folder = tempfile::tempdir().unwrap();
    save_peft(&set, folder.path(), &PeftOrigin::default()).unwrap();
    let loaded = PeftAdapter::load(folder.path(), "a", &Default::default()).unwrap();
    assert_eq!(contents(loaded.set()), contents(&set));
}

/// Ties between equally frequent values are broken by the smallest one.
#[test]
fn the_most_frequent_value_is_the_default() {
    for (values, expected) in [
        (vec![], None),
        (vec![3], Some(3)),
        (vec![3, 1, 3], Some(3)),
        (vec![3, 1], Some(1)),
    ] {
        assert_eq!(most_frequent(values.into_iter()), expected);
    }
}

/// Whole numbers are written as integers, everything else as it is.
#[test]
fn whole_numbers_have_no_decimal_point() {
    for (value, expected) in [
        (16.0, "16"),
        (-2.0, "-2"),
        (0.0, "0"),
        (0.3, "0.3"),
        (1e300, "1e+300"),
    ] {
        assert_eq!(number(value).to_string(), expected);
    }
}

/// The names of a real family survive: saving, loading and attaching finds them all.
#[test]
fn paths_of_a_model_are_written_as_exact_patterns() {
    let family = family("Llama");
    let layout = family.targets().adapter_layout().unwrap();
    let mut set = AdapterSet::<B>::new("a").unwrap();
    for (index, (module, target)) in layout.modules().enumerate() {
        // Every module gets a rank and a scale of its own.
        let factors = factors(target, index % 5 + 1, index as f32);
        set.insert(module, factors, 1.0 / (index + 1) as f64)
            .unwrap();
    }
    let folder = tempfile::tempdir().unwrap();
    save_peft(&set, folder.path(), &PeftOrigin::default()).unwrap();
    let loaded = PeftAdapter::load(folder.path(), "a", &Default::default()).unwrap();
    assert_eq!(contents(loaded.set()), contents(&set));
}

/// The largest numerator is still written; only a larger one is refused.
#[test]
fn numerators_stay_finite() {
    for rank in 1..=9 {
        let scale = f64::MAX / rank as f64;
        let alpha = numerator(scale, rank).unwrap();
        assert!(alpha.is_finite());
        assert_eq!(alpha / rank as f64, scale);
    }
    assert_eq!(numerator(f64::MAX, 1), Some(f64::MAX));
    assert_eq!(numerator(f64::MAX, 2), None);
    assert_eq!(numerator(-1e308, 9), None);
}

proptest! {
    /// `alpha / r` gives the scale back, up to one unit in its last place.
    ///
    /// Scales that come from a whole or half `alpha`, as people choose it, are exact.
    #[test]
    fn numerators_restore_the_scale(
        alpha in -4096_i32..4096,
        scale in -1e6_f64..1e6,
        rank in 1_usize..512,
    ) {
        let divisor = rank as f64;
        for chosen in [f64::from(alpha), f64::from(alpha) + 0.5] {
            let scale = chosen / divisor;
            prop_assert_eq!(numerator(scale, rank).unwrap() / divisor, scale);
        }
        let restored = numerator(scale, rank).unwrap() / divisor;
        prop_assert!(
            restored == scale || restored == scale.next_up() || restored == scale.next_down(),
            "{} instead of {}", restored, scale
        );
    }

    /// The key of a path matches this path, but neither longer nor other ones.
    #[test]
    fn keys_match_one_path_only(
        path in "[a-z0-9_]{1,6}(\\.[a-z0-9_]{1,6}){0,3}",
        other in "[a-z0-9_.]{1,16}",
    ) {
        let pattern = Compiler::default().ending(&exactly(&path)).unwrap();
        prop_assert!(pattern.matches(&path));
        let longer = format!("{other}.{path}");
        prop_assert!(!pattern.matches(&longer));
        prop_assert_eq!(pattern.matches(&other), other == path);
    }

    /// Characters with a meaning in expressions stand for themselves.
    #[test]
    fn escaping_neutralizes_every_character(text in "[ -~]{1,12}") {
        let pattern = Compiler::default().ending(&exactly(&text));
        prop_assert!(pattern.unwrap().matches(&text), "{}", text);
    }
}
