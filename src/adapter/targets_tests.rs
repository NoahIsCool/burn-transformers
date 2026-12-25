//! Changing adapters on whole models: strengths, combinations, batch rows and training.

use burn::{
    backend::Flex,
    module::{Module, Param},
    tensor::{DType, Int, Tensor},
};

use super::*;
use crate::{
    CausalLmInput,
    adapter::{
        AdapterFactors,
        test_support::{
            Chain, Family, factors, families, family, full_set, gap, magnitude, prompt, weights,
        },
    },
    cache::CacheConfig,
    generation::{BeamSearchConfig, Seq2SeqBeamSearchRequest, generate_seq2seq_beam_search},
    models::{
        shared::test_support::deterministic_parameters,
        t5::{T5Config, T5ForConditionalGeneration},
    },
    operations,
    projection::{
        Projection,
        test_support::{Cast, matrix, plain},
    },
};

/// Deterministic F32 CPU backend.
type B = Flex<f32, i32>;

/// A tiny model with the adapters `a` and `b` on every module.
fn with_two(mut family: Box<dyn Family>) -> Box<dyn Family> {
    let layout = family.targets().adapter_layout().unwrap();
    for (name, rank, scale, salt) in [("a", 2, 0.5, 0.0), ("b", 3, 0.25, 50.0)] {
        let set = full_set::<B>(name, &layout, rank, scale, salt);
        family.targets_mut().attach(&set).unwrap();
    }
    family
}

/// Rounding allowance for logits that one adapter was added to in two ways.
fn allowance(logits: Tensor<B, 3>) -> f32 {
    1e-5 + 1e-5 * magnitude(logits)
}

/// Attached adapters are listed once each, with their strength and extent.
#[test]
fn adapters_are_listed() {
    let mut model = with_two(family("Llama"));
    model.targets_mut().set_scale("b", 0.25).unwrap();
    let listed = model.targets().adapters().unwrap();
    let projections = model.module_paths().len();
    assert_eq!(
        listed,
        [
            AttachedAdapter {
                name: "a".into(),
                strength: 1.0,
                projections
            },
            AttachedAdapter {
                name: "b".into(),
                strength: 0.25,
                projections
            }
        ]
    );
}

/// Detaching returns the exact base model and says how much it removed.
#[test]
fn detaching_restores_the_base_model() {
    for family in families() {
        let tokens = prompt(2, 4);
        let base = family.logits(tokens.clone()).unwrap().into_data();
        let mut model = with_two(family.copy());
        assert_ne!(model.logits(tokens.clone()).unwrap().into_data(), base);
        let projections = family.module_paths().len();
        for name in ["b", "a"] {
            assert_eq!(model.targets_mut().detach(name).unwrap(), projections);
        }
        assert_eq!(
            model.logits(tokens).unwrap().into_data(),
            base,
            "{}",
            family.name()
        );
        let error = model.targets_mut().detach("a").unwrap_err();
        assert!(error.to_string().contains("no adapter a"), "{error}");
    }
}

/// Strength zero gives the base model bit for bit; other strengths scale the update.
#[test]
fn the_strength_scales_or_disables_an_adapter() {
    let base = family("Llama");
    let tokens = prompt(2, 4);
    let layout = base.targets().adapter_layout().unwrap();
    let mut model = base.copy();
    let set = full_set::<B>("a", &layout, 2, 0.5, 0.0);
    model.targets_mut().attach(&set).unwrap();
    let full = model.logits(tokens.clone()).unwrap();

    model.targets_mut().set_scale("a", 0.0).unwrap();
    let off = model.logits(tokens.clone()).unwrap();
    assert_eq!(
        off.into_data(),
        base.logits(tokens.clone()).unwrap().into_data()
    );

    model.targets_mut().set_scale("a", -0.5).unwrap();
    let mut other = base.copy();
    let scaled = full_set::<B>("other", &layout, 2, -0.25, 0.0);
    other.targets_mut().attach(&scaled).unwrap();
    let expected = other.logits(tokens.clone()).unwrap();
    let allowed = allowance(expected.clone());
    assert!(gap(model.logits(tokens.clone()).unwrap(), expected) <= allowed);

    model.targets_mut().set_scale("a", 1.0).unwrap();
    assert_eq!(
        model.logits(tokens).unwrap().into_data(),
        full.into_data(),
        "strength one is the adapter as trained"
    );
}

/// Invalid strengths and unknown names change nothing.
#[test]
fn invalid_strengths_are_refused() {
    let mut model = with_two(family("Llama"));
    let before = model.targets().adapters().unwrap();
    for strength in [f64::NAN, f64::INFINITY] {
        let error = model.targets_mut().set_scale("a", strength).unwrap_err();
        assert!(error.to_string().contains("must be finite"), "{error}");
    }
    let error = model.targets_mut().set_scale("c", 1.0).unwrap_err();
    assert!(error.to_string().contains("no adapter c"), "{error}");
    assert_eq!(model.targets().adapters().unwrap(), before);
}

/// A weight that F32 cannot hold is found before any projection changes.
#[test]
fn an_overflowing_row_weight_changes_nothing() {
    let mut model = Chain::<B>::new(vec![plain([4, 3], false), plain([3, 4], false)]);
    let mut set = AdapterSet::new("a").unwrap();
    for (module, [input, output], scale) in [("layers.0", [4, 3], 1.0), ("layers.1", [3, 4], 1e300)]
    {
        let factors = AdapterFactors::Matrix {
            down: matrix(input, 1, 0.1),
            up: matrix(1, output, 0.2),
        };
        set.insert(module, factors, scale).unwrap();
    }
    model.attach(&set).unwrap();
    let rows = RowScales::one_each(&[Some("a")]);
    assert!(model.set_row_scales(&rows).is_err());
    assert!(model.layers[0].adapters[0].row_weights().is_none());
}

/// Several adapters add up, independent of the order in which they were attached.
#[test]
fn adapters_add_up() {
    for family in families() {
        let tokens = prompt(2, 4);
        let model = with_two(family.copy());
        let together = model.logits(tokens.clone()).unwrap();
        let mut merged = family.copy();
        let layout = family.targets().adapter_layout().unwrap();
        for (name, rank, scale, salt) in [("b", 3, 0.25, 50.0), ("a", 2, 0.5, 0.0)] {
            let set = full_set::<B>(name, &layout, rank, scale, salt);
            merged.targets_mut().attach(&set).unwrap();
            merged
                .targets_mut()
                .merge(name, BaseWeights::Discard)
                .unwrap();
        }
        let expected = merged.logits(tokens).unwrap();
        let (deviation, allowed) = (gap(together, expected.clone()), allowance(expected));
        assert!(
            deviation <= allowed,
            "{}: {deviation} > {allowed}",
            family.name()
        );
    }
}

/// Swapping replaces one adapter; a set that does not fit leaves the old one attached.
#[test]
fn a_swap_succeeds_or_changes_nothing() {
    let mut model = with_two(family("Llama"));
    let layout = model.targets().adapter_layout().unwrap();
    let before = model.parameters();

    let mut unfit = AdapterSet::new("c").unwrap();
    let factors = AdapterFactors::Matrix {
        down: matrix(3, 1, 0.0),
        up: matrix(1, 3, 0.0),
    };
    unfit.insert("lm_head", factors, 1.0).unwrap();
    assert!(model.targets_mut().swap("a", &unfit).is_err());
    let empty = AdapterSet::new("c").unwrap();
    let error = model.targets_mut().swap("a", &empty).unwrap_err();
    assert!(error.to_string().contains("without modules"), "{error}");
    let taken = full_set::<B>("b", &layout, 1, 1.0, 9.0);
    let error = model.targets_mut().swap("a", &taken).unwrap_err();
    assert!(error.to_string().contains("already attached"), "{error}");
    let fit = full_set::<B>("c", &layout, 1, 1.0, 9.0);
    let error = model.targets_mut().swap("z", &fit).unwrap_err();
    assert!(error.to_string().contains("no adapter z"), "{error}");
    assert_eq!(model.parameters(), before);

    let report = model.targets_mut().swap("a", &fit).unwrap();
    assert_eq!(report.adapter, "c");
    let names = |model: &dyn Family| -> Vec<String> {
        let adapters = model.targets().adapters().unwrap();
        adapters.into_iter().map(|adapter| adapter.name).collect()
    };
    assert_eq!(names(&*model), ["b", "c"]);
    // A new version of an adapter may keep the name.
    model.targets_mut().swap("b", &taken).unwrap();
    assert_eq!(names(&*model), ["c", "b"]);
}

/// The requests of the row tests: which adapters each of four rows uses.
fn requests() -> RowScales {
    let mut scales = RowScales::one_each(&[Some("a"), None, Some("b"), Some("a")]);
    scales.set(3, "a", 0.5).unwrap();
    scales.set(3, "b", -1.0).unwrap();
    scales
}

/// The same request alone: a batch of one with plain strengths.
fn alone(model: &dyn Family, row: usize) -> Box<dyn Family> {
    let mut single = model.copy();
    single.targets_mut().clear_row_scales().unwrap();
    let scales = requests();
    for name in ["a", "b"] {
        single
            .targets_mut()
            .set_scale(name, scales.weight(row, name))
            .unwrap();
    }
    single
}

/// Every row of a batch gets what its request would get alone, with and without a cache.
///
/// Experts regroup the rows of a batch, recurrent layers split it, and latent attention
/// mixes in another space, so this runs over all families.
#[test]
fn batch_rows_use_their_own_adapters() {
    for family in families() {
        let name = family.name();
        let mut model = with_two(family);
        model.targets_mut().set_row_scales(&requests()).unwrap();
        let tokens = prompt(4, 6);
        let row = |tokens: &Tensor<B, 2, Int>, row: usize| tokens.clone().narrow(0, row, 1);
        let stateless = model.logits(tokens.clone()).unwrap();
        let decoded = model.decoded(tokens.clone()).map(Result::unwrap);
        for request in 0..4 {
            let single = alone(&*model, request);
            let expected = single.logits(row(&tokens, request)).unwrap();
            let allowed = 4.0 * allowance(expected.clone());
            let deviation = gap(stateless.clone().narrow(0, request, 1), expected);
            assert!(
                deviation <= allowed,
                "{name}, row {request}: {deviation} > {allowed}"
            );
            if let Some(decoded) = &decoded {
                let expected = single.decoded(row(&tokens, request)).unwrap().unwrap();
                let deviation = gap(decoded.clone().narrow(0, request, 1), expected);
                assert!(
                    deviation <= allowed,
                    "{name}, cached row {request}: {deviation} > {allowed}"
                );
            }
        }
        // The rows really differ from the base model where they should.
        let mut base = model.copy();
        for adapter in ["a", "b"] {
            base.targets_mut().detach(adapter).unwrap();
        }
        let base = base.logits(tokens).unwrap();
        for (request, differs) in [true, false, true, true].into_iter().enumerate() {
            let expected = base.clone().narrow(0, request, 1);
            let allowed = 4.0 * allowance(expected.clone());
            let deviation = gap(stateless.clone().narrow(0, request, 1), expected);
            assert_eq!(
                deviation > 100.0 * allowed,
                differs,
                "{name}, row {request}: {deviation}"
            );
            assert!(differs || deviation <= allowed, "{name}, row {request}");
        }
    }
}

/// Every module weighs rows on its own, also when no other module has an adapter.
///
/// Experts, latent projections and recurrent layers evaluate several matrices on
/// regrouped rows, and first ask whether any of these matrices has weights per row. While
/// all of them carry adapters, nobody notices one that the question leaves out.
#[test]
fn a_lone_module_weighs_rows_in_every_family() {
    let runs = |model: &dyn Family| -> Vec<Tensor<B, 3>> {
        let tokens = prompt(2, 4);
        let stateless = model.logits(tokens.clone());
        [Some(stateless), model.decoded(tokens)]
            .into_iter()
            .flatten()
            .collect::<Result<_>>()
            .unwrap_or_else(|error| panic!("{}: {error}", model.name()))
    };
    for family in families() {
        let layout = family.targets().adapter_layout().unwrap();
        let base = runs(&*family);
        for (index, (module, target)) in layout.modules().enumerate() {
            let mut set = AdapterSet::<B>::new("a").unwrap();
            set.insert(module, factors(target, 2, index as f32), 0.5)
                .unwrap();
            let mut model = family.copy();
            model.targets_mut().attach(&set).unwrap();
            let uniform = runs(&*model);
            let rows = RowScales::one_each(&[Some("a"), None]);
            model.targets_mut().set_row_scales(&rows).unwrap();
            for (run, output) in runs(&*model).into_iter().enumerate() {
                for (row, expected) in [&uniform[run], &base[run]].into_iter().enumerate() {
                    let expected = expected.clone().narrow(0, row, 1);
                    let allowed = 4.0 * allowance(expected.clone());
                    let deviation = gap(output.clone().narrow(0, row, 1), expected);
                    assert!(
                        deviation <= allowed,
                        "{} {module}, run {run}, row {row}: {deviation} > {allowed}",
                        family.name()
                    );
                }
            }
        }
    }
}

/// Beside packed matrices, adapters give what they give beside the unpacked numbers.
///
/// Families read their matrices in different ways: routers multiply in F32, and latent
/// attention cuts one matrix by head once its cache is filled.
#[test]
fn packed_matrices_carry_adapters_in_every_family() {
    let mut dense_only = Vec::new();
    for family in families() {
        let name = family.name();
        let packed = family.packed();
        let tokens = prompt(4, 6);
        if let Err(error) = packed.logits(tokens.clone()) {
            let error = error.to_string();
            assert!(error.contains("must share device and dtype"), "{error}");
            dense_only.push(name);
            continue;
        }
        let mut dense = with_two(packed.unpacked());
        let mut packed = with_two(packed);
        for (path, data) in weights(packed.targets()) {
            assert!(matches!(data.dtype, DType::QFloat(_)), "{name}, {path}");
        }
        for batched in [false, true] {
            if batched {
                for model in [&mut packed, &mut dense] {
                    model.targets_mut().set_row_scales(&requests()).unwrap();
                }
            }
            let expected = dense.logits(tokens.clone()).unwrap();
            let allowed = allowance(expected.clone());
            let deviation = gap(packed.logits(tokens.clone()).unwrap(), expected);
            assert!(deviation <= allowed, "{name}: {deviation} > {allowed}");
            let Some(expected) = dense.decoded(tokens.clone()) else {
                continue;
            };
            let decoded = packed.decoded(tokens.clone()).expect("a cache").unwrap();
            let deviation = gap(decoded, expected.unwrap());
            assert!(
                deviation <= allowed,
                "{name}, cached: {deviation} > {allowed}"
            );
        }
    }
    assert_eq!(dense_only, ["GPT-NeoX"], "it refuses mixed dtypes");
}

/// A batch of another size is an error in every family, never a guess.
#[test]
fn a_batch_of_another_size_is_refused() {
    for family in families() {
        let mut model = with_two(family);
        model.targets_mut().set_row_scales(&requests()).unwrap();
        for rows in [1, 3, 5] {
            let error = model.logits(prompt(rows, 4)).unwrap_err().to_string();
            assert!(error.contains("rows"), "{}: {error}", model.name());
        }
        model.targets_mut().clear_row_scales().unwrap();
        assert!(model.logits(prompt(3, 4)).is_ok(), "{}", model.name());
    }
}

/// Row scales multiply the strength, survive a change of it, and end when cleared.
#[test]
fn row_scales_multiply_the_strength() {
    let mut model = with_two(family("Llama"));
    model.targets_mut().set_row_scales(&requests()).unwrap();
    model.targets_mut().set_scale("a", 0.5).unwrap();
    let tokens = prompt(4, 4);
    let halved = model.logits(tokens.clone()).unwrap();

    let mut expected = requests();
    expected.set(0, "a", 0.5).unwrap();
    expected.set(3, "a", 0.25).unwrap();
    model.targets_mut().set_scale("a", 1.0).unwrap();
    model.targets_mut().set_row_scales(&expected).unwrap();
    let reference = model.logits(tokens.clone()).unwrap();
    let allowed = allowance(reference.clone());
    assert!(gap(halved, reference) <= allowed);

    model.targets_mut().clear_row_scales().unwrap();
    let uniform = model.logits(tokens.clone()).unwrap();
    let plain = with_two(family("Llama")).logits(tokens).unwrap();
    assert_eq!(uniform.into_data(), plain.into_data());
}

/// Refused tables leave the scales in force that were set before.
#[test]
fn refused_row_scales_change_nothing() {
    let mut model = with_two(family("Llama"));
    model.targets_mut().set_row_scales(&requests()).unwrap();
    let tokens = prompt(4, 4);
    let before = model.logits(tokens.clone()).unwrap().into_data();
    let error = model
        .targets_mut()
        .set_row_scales(&RowScales::new(0))
        .unwrap_err();
    assert!(error.to_string().contains("at least one row"), "{error}");
    let unknown = RowScales::one_each(&[Some("a"), Some("z")]);
    let error = model.targets_mut().set_row_scales(&unknown).unwrap_err();
    assert!(error.to_string().contains("no adapter z"), "{error}");
    assert_eq!(model.logits(tokens).unwrap().into_data(), before);
}

/// All projections of an adapter share one host list, so changing the batch is cheap.
#[test]
fn projections_share_their_row_weights() {
    let mut model = with_two(family("Llama"));
    model.targets_mut().set_row_scales(&requests()).unwrap();
    let mut lists: BTreeMap<String, Vec<Arc<[f64]>>> = BTreeMap::new();
    model
        .targets()
        .visit_projections(&ModulePath::root(), &mut |_, projection| {
            for adapter in &projection.adapters {
                let rows = adapter.rows.as_ref().expect("row weights");
                lists
                    .entry(adapter.name.clone())
                    .or_default()
                    .push(Arc::clone(rows.weights()));
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(lists.len(), 2);
    for shared in lists.values() {
        assert!(shared.iter().all(|list| Arc::ptr_eq(list, &shared[0])));
    }
}

/// Uploads are reused for equal multipliers and made anew for others.
#[test]
fn uploads_are_shared_between_equal_multipliers() {
    let adapter = |scale| crate::projection::test_support::adapter::<B>("a", [4, 2, 3], scale, 0.0);
    let weights: Arc<[f64]> = [1.0, 0.0].as_slice().into();
    let mut uploads = Uploads::default();
    for (scale, strength, known) in [(0.5, 1.0, 1), (1.0, 0.5, 1), (0.5, 0.5, 2), (0.5, 1.0, 2)] {
        uploads
            .weights(&adapter(scale), strength, &weights)
            .unwrap();
        assert_eq!(uploads.known.len(), known);
    }
}

/// Projections that compute in different dtypes do not share an upload.
///
/// F16 has a smaller range, and it needs a mask of the rows that do not use the adapter:
/// their products can overflow, and infinity times zero is not a number.
#[test]
fn every_dtype_gets_its_own_row_weights() {
    let half = plain([3, 2], false).map(&mut Cast(DType::F16));
    let mut model = Chain::<B>::new(vec![plain([4, 3], false), half]);
    let layout = model.adapter_layout().unwrap();
    model.attach(&full_set("a", &layout, 1, 1.0, 0.0)).unwrap();
    // On paper `x D` is 1.2e5 in the second projection, beyond the range of F16.
    let steep = Tensor::<B, 2>::full([3, 1], 4.0, (&Default::default(), DType::F16));
    model.layers[1].adapters[0].down = Param::from_tensor(steep);
    let mut scales = RowScales::one_each(&[Some("a"), None]);
    model.set_row_scales(&scales).unwrap();

    let input = Tensor::<B, 3>::from_floats([[[1.0; 3]], [[1e4; 3]]], &Default::default());
    let input = input.cast(DType::F16);
    let run = |projection: &Projection<B>| operations::linear(input.clone(), projection).unwrap();
    let mut base = model.layers[1].clone();
    base.adapters.clear();
    let unused = |output: Tensor<B, 3>| output.narrow(0, 1, 1).into_data();
    assert_eq!(unused(run(&model.layers[1])), unused(run(&base)));

    let rows = |model: &Chain<B>| -> Vec<Vec<f64>> {
        let adapters = model.layers.iter().map(|layer| &layer.adapters[0]);
        adapters
            .map(|adapter| adapter.row_weights().unwrap().to_vec())
            .collect()
    };
    scales.set(0, "a", 1e5).unwrap();
    let too_strong = [
        model.set_row_scales(&scales).unwrap_err(),
        model.set_scale("a", 1e5).unwrap_err(),
    ];
    for error in too_strong {
        assert!(error.to_string().contains("overflows F16"), "{error}");
    }
    assert_eq!(rows(&model), [[1.0, 0.0]; 2]);
    assert_eq!(model.adapters().unwrap()[0].strength, 1.0);
    // F32 alone takes the same numbers.
    model.layers.pop();
    model.set_row_scales(&scales).unwrap();
    assert_eq!(rows(&model), [[1e5, 0.0]]);
}

/// The automatic enums and a loaded bundle behave like the model inside them.
#[test]
fn wrappers_pass_everything_on() {
    use crate::{
        AutoCausalLm, AutoSeq2SeqLm, LoadedModel, ModelSourceMetadata,
        checkpoint::LoadReport,
        models::{
            llama::{LlamaForCausalLm, LlamaVariant},
            t5::{T5Config, T5ForConditionalGeneration},
        },
    };
    let device = Default::default();
    let config = crate::adapter::test_support::llama_config(LlamaVariant::Llama);
    let model = LlamaForCausalLm::<B>::init(config, &device).unwrap();
    let layout = model.adapter_layout().unwrap();
    let paths = |model: &dyn AdapterTargets<B>| -> Vec<String> {
        weights(model).into_iter().map(|(path, _)| path).collect()
    };
    let expected = paths(&model);
    let mut auto = AutoCausalLm::from(model);
    assert_eq!(paths(&auto), expected);
    assert_eq!(auto.adapter_layout().unwrap(), layout);
    assert_eq!(auto.activation_dtype(), DType::F32);
    let set = full_set("a", &layout, 1, 1.0, 0.0);
    assert_eq!(auto.attach(&set).unwrap().projections, expected.len());

    let folder = tempfile::tempdir().unwrap();
    let source = ModelSourceMetadata::local(folder.path(), "llama").unwrap();
    let mut bundle = LoadedModel::new(
        auto,
        None,
        Default::default(),
        source,
        LoadReport::new(),
        32,
    )
    .unwrap();
    assert_eq!(paths(&bundle), expected);
    assert_eq!(bundle.adapter_layout().unwrap(), layout);
    assert_eq!(bundle.activation_dtype(), DType::F32);
    assert_eq!(bundle.detach("a").unwrap(), expected.len());

    let config = T5Config {
        vocab_size: 32,
        d_model: 12,
        d_kv: 4,
        d_ff: 18,
        num_layers: 1,
        num_heads: 2,
        ..T5Config::default()
    };
    let model = T5ForConditionalGeneration::<B>::init(config, &device).unwrap();
    let (layout, expected) = (model.adapter_layout().unwrap(), paths(&model));
    let mut auto = AutoSeq2SeqLm::from(model);
    assert_eq!(auto.adapter_layout().unwrap(), layout);
    assert_eq!(auto.activation_dtype(), DType::F32);
    let set = full_set("a", &layout, 1, 1.0, 0.0);
    assert_eq!(auto.attach(&set).unwrap().projections, expected.len());
}

/// A T5 model with one block in each stack.
fn t5() -> T5ForConditionalGeneration<B> {
    let config = T5Config {
        vocab_size: 32,
        d_model: 12,
        d_kv: 4,
        d_ff: 18,
        num_layers: 1,
        num_heads: 2,
        ..T5Config::default()
    };
    let model = T5ForConditionalGeneration::init(config, &Default::default()).unwrap();
    deterministic_parameters(model, 3)
}

/// Beam search has one row per source in the encoder and one per beam in the decoder,
/// so scales per row fit both with a single beam only.
#[test]
fn beam_search_takes_row_scales_with_a_single_beam() {
    let mut model = t5();
    let layout = model.adapter_layout().unwrap();
    for (name, salt) in [("a", 0.0), ("b", 50.0)] {
        model
            .attach(&full_set(name, &layout, 2, 2.0, salt))
            .unwrap();
    }
    let input = |token_ids| CausalLmInput {
        token_ids,
        token_mask: None,
        position_ids: None,
    };
    // Every source is the same, so only the adapters can make a difference.
    let search = |model: &T5ForConditionalGeneration<B>,
                  sources: usize,
                  num_beams: usize|
     -> Result<Vec<Vec<u32>>> {
        let request = Seq2SeqBeamSearchRequest {
            source: input(prompt(1, 5).repeat_dim(0, sources)),
            decoder_prompt: input(Tensor::zeros([sources, 1], &Default::default())),
            cache: CacheConfig::new(sources * num_beams, 8).unwrap(),
            search: BeamSearchConfig {
                num_beams,
                max_new_tokens: 6,
                ..BeamSearchConfig::default()
            },
            vocabulary_size: 32,
        };
        let output = generate_seq2seq_beam_search(model, request)?;
        let best = output
            .sequences
            .into_iter()
            .map(|mut found| found.remove(0));
        Ok(best.map(|sequence| sequence.token_ids).collect::<Vec<_>>())
    };

    let rows = RowScales::one_each(&[Some("a"), Some("b")]);
    model.set_row_scales(&rows).unwrap();
    let mixed = search(&model, 2, 1).unwrap();
    assert_ne!(mixed[0], mixed[1]);
    for (scales, found) in [
        (rows, "the 4 rows of this call, found 2 rows"),
        (RowScales::new(4), "the 2 rows of this call, found 4 rows"),
    ] {
        let mut scales = scales;
        scales.set(0, "a", 1.0).unwrap();
        model.set_row_scales(&scales).unwrap();
        let error = search(&model, 2, 2).unwrap_err();
        assert!(error.to_string().contains(found), "{error}");
    }

    model.clear_row_scales().unwrap();
    for (row, other) in ["b", "a"].into_iter().enumerate() {
        model.set_scale(other, 0.0).unwrap();
        assert_eq!(search(&model, 1, 1).unwrap(), mixed[row..=row]);
        assert_eq!(search(&model, 2, 2).unwrap().len(), 2);
        model.set_scale(other, 1.0).unwrap();
    }
}

/// The encoder of T5 alone has the names that it has in the whole model.
#[test]
fn the_t5_encoder_can_be_adapted_alone() {
    let model = t5();
    let whole = model.adapter_layout().unwrap();
    let mut encoder = model.into_encoder().unwrap();
    let layout = encoder.adapter_layout().unwrap();
    let names: Vec<_> = layout.modules().map(|(name, _)| name.to_owned()).collect();
    assert!(names.iter().all(|name| name.starts_with("encoder.")));
    assert_eq!(names.len(), 4 + 2);
    for name in &names {
        assert_eq!(layout.module(name), whole.module(name), "{name}");
    }
    assert_eq!(encoder.activation_dtype(), DType::F32);
    let set = full_set("a", &layout, 1, 1.0, 0.0);
    assert_eq!(encoder.attach(&set).unwrap().projections, names.len());
}

#[cfg(feature = "autodiff")]
mod training {
    //! Training with a frozen base model.

    use burn::{
        backend::Autodiff,
        module::{Module, ModuleVisitor, Param},
        optim::{AdamConfig, GradientsParams, Optimizer},
        tensor::{Tensor, TensorData, backend::Backend},
    };

    use super::*;
    use crate::{
        CausalLmInput, ForwardOptions, LogitsSelection,
        adapter::{LoraConfig, test_support::llama_config},
        models::{
            llama::{LlamaForCausalLm, LlamaVariant},
            shared::test_support::deterministic_parameters,
        },
        training::{cross_entropy, validate_trainable_module},
    };

    /// Differentiable CPU backend.
    type Ad = Autodiff<B>;

    /// Every floating parameter: its path, its values and whether it is trained.
    #[derive(Default)]
    struct Parameters {
        /// Fields entered and not yet left.
        path: Vec<String>,
        /// The parameters found so far.
        found: Vec<(String, TensorData, bool)>,
    }

    impl<T: Backend> ModuleVisitor<T> for Parameters {
        /// Extends the path.
        fn enter_module(&mut self, name: &str, _container: &str) {
            self.path.push(name.to_owned());
        }

        /// Shortens the path.
        fn exit_module(&mut self, _name: &str, _container: &str) {
            self.path.pop();
        }

        /// Records one parameter.
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<T, D>>) {
            self.found.push((
                self.path.join("."),
                param.val().into_data(),
                param.is_require_grad(),
            ));
        }
    }

    /// Lists the parameters of a model.
    fn parameters<M: Module<Ad>>(model: &M) -> Vec<(String, TensorData, bool)> {
        let mut parameters = Parameters::default();
        model.visit(&mut parameters);
        parameters.found
    }

    /// A tiny Llama with one adapter to train and one that must stay as it is.
    fn model() -> LlamaForCausalLm<Ad> {
        let device = Default::default();
        let model = LlamaForCausalLm::init(llama_config(LlamaVariant::Llama), &device).unwrap();
        let mut model = deterministic_parameters(model, 3);
        let config = LoraConfig::new(2, 4.0).with_modules(["q_proj", "v_proj", "down_proj"]);
        let mut new = AdapterSet::new("new").unwrap();
        for (module, target) in model.adapter_layout().unwrap().modules() {
            if config.modules.iter().any(|name| module.ends_with(name)) {
                let [input, output] = [target.input(), target.output()];
                let factors = AdapterFactors::Matrix {
                    down: matrix(input, 2, 0.3),
                    up: Tensor::zeros([2, output], &device),
                };
                new.insert(module, factors, config.scale()).unwrap();
            }
        }
        let layout = model.adapter_layout().unwrap();
        model
            .attach(&full_set("fixed", &layout, 1, 0.1, 7.0))
            .unwrap();
        model.attach(&new).unwrap();
        model
    }

    /// Mean cross-entropy of predicting each next token of a fixed batch.
    fn loss(model: &LlamaForCausalLm<Ad>) -> Tensor<Ad, 1> {
        let ids = prompt(3, 7).into_data();
        let ids = Tensor::<Ad, 2, Int>::from_data(ids, &Default::default());
        let options = ForwardOptions {
            logits: LogitsSelection::All,
            ..ForwardOptions::default()
        };
        let input = CausalLmInput {
            token_ids: ids.clone().narrow(1, 0, 6),
            token_mask: None,
            position_ids: None,
        };
        let logits = model.forward(input, &options).unwrap().logits;
        let [batch, sequence, vocabulary] = logits.dims();
        cross_entropy(
            logits.reshape([batch * sequence, vocabulary]),
            ids.narrow(1, 1, 6).reshape([batch * sequence]),
        )
        .unwrap()
    }

    /// Only the chosen factors are trained: the loss falls and nothing else moves.
    #[test]
    fn a_few_steps_change_only_the_new_adapter() {
        let mut model = train_only_adapters(model(), |name| name == "new").unwrap();
        validate_trainable_module(&model).unwrap();
        let before = parameters(&model);
        let trained = |path: &str| {
            // The new adapter is the second one wherever it is attached.
            path.contains("adapters.1.")
        };
        assert!(before.iter().any(|(path, ..)| trained(path)));
        for (path, _, trainable) in &before {
            assert_eq!(*trainable, trained(path), "{path}");
        }

        let mut optimizer = AdamConfig::new().init();
        let first = loss(&model).into_scalar();
        for _ in 0..12 {
            let gradients = GradientsParams::from_grads(loss(&model).backward(), &model);
            model = optimizer.step(0.02, model, gradients);
        }
        let last = loss(&model).into_scalar();
        assert!(last < 0.9 * first, "the loss went from {first} to {last}");
        for ((path, old, _), (_, new, trainable)) in before.iter().zip(parameters(&model)) {
            assert_eq!(*old != new, trained(path), "{path}");
            assert_eq!(trainable, trained(path), "{path}");
        }

        // What was learned can be read, attached to a plain model and merged there.
        let learned = model.adapter_set("new").unwrap();
        assert_eq!(learned.len(), 6);
        let mut plain = self::model();
        plain.swap("new", &learned).unwrap();
        plain.merge("new", BaseWeights::Discard).unwrap();
        let merged = loss(&plain).into_scalar();
        assert!((merged - last).abs() < 1e-4, "{merged} for {last}");
    }

    /// Gradients reach both factors through every part of the frozen model.
    #[test]
    fn gradients_reach_the_factors_only() {
        let mut model = train_only_adapters(model(), |_| true).unwrap();
        // With U at zero the gradient of D is zero, so start from another point.
        model.detach("new").unwrap();
        let gradients = loss(&model).backward();
        let mut checked = 0;
        model
            .visit_projections(&ModulePath::root(), &mut |path, projection| {
                assert!(projection.weight.val().grad(&gradients).is_none(), "{path}");
                for factor in [&projection.adapters[0].down, &projection.adapters[0].up] {
                    let gradient = factor.val().grad(&gradients).expect("a gradient");
                    assert!(gradient.abs().max().into_scalar() > 0.0, "{path}");
                    checked += 1;
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(checked, 2 * (2 * 7 + 1));
    }

    /// Freezing everything by mistake is an error.
    #[test]
    fn at_least_one_adapter_must_be_selected() {
        let error = train_only_adapters(model(), |name| name == "typo").unwrap_err();
        assert!(error.to_string().contains("no attached adapter"), "{error}");
    }
}
