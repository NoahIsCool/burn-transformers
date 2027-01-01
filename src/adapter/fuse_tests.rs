//! Reading adapters back from split projections: exact round trips and changed parts.

use burn::{backend::Flex, module::Param};

use super::*;
use crate::{
    adapter::{
        AdapterSet, AdapterTargets, ModulePath,
        test_support::{TestBackend, families, family, full_set, gap},
    },
    projection::{Projection, test_support::matrix},
};

/// Deterministic F32 CPU backend.
type B = Flex<f32, i32>;

/// Values of the factors of one module.
fn values(factors: &AdapterFactors<B>) -> [burn::tensor::TensorData; 2] {
    match factors.clone() {
        AdapterFactors::Matrix { down, up } => [down.into_data(), up.into_data()],
        AdapterFactors::Stacked { first, second } => [first.into_data(), second.into_data()],
    }
}

/// Every projection's update `s D U`, in walking order.
fn updates(model: &dyn AdapterTargets<TestBackend>) -> Vec<(String, Tensor<B, 2>)> {
    let mut updates = Vec::new();
    model
        .visit_projections(&ModulePath::root(), &mut |path, projection| {
            for adapter in &projection.adapters {
                let update = adapter.down.val().matmul(adapter.up.val()) * adapter.scale;
                updates.push((path.to_string(), update));
            }
            Ok(())
        })
        .unwrap();
    updates
}

/// Changes one projection of a model.
fn change(
    model: &mut dyn AdapterTargets<TestBackend>,
    target: &str,
    change: impl Fn(&mut Projection<B>),
) {
    let mut found = false;
    model
        .visit_projections_mut(&ModulePath::root(), &mut |path, projection| {
            if path.to_string() == target {
                change(projection);
                found = true;
            }
            Ok(())
        })
        .unwrap();
    assert!(found, "{target}");
}

/// An adapter that was only attached is read back bit for bit in every family.
#[test]
fn an_attached_adapter_is_read_back_exactly() {
    for mut family in families() {
        let layout = family.targets().adapter_layout().unwrap();
        let set = full_set::<B>("a", &layout, 3, 0.75, 0.0);
        family.targets_mut().attach(&set).unwrap();
        // Choices of the running model are not part of the adapter.
        family.targets_mut().set_scale("a", 0.5).unwrap();
        let read = family.targets().adapter_set("a").unwrap();
        assert_eq!(read.len(), set.len(), "{}", family.name());
        for ((module, expected), (found, actual)) in set.modules().zip(read.modules()) {
            assert_eq!(found, module, "{}", family.name());
            assert_eq!(actual.scale, expected.scale);
            assert_eq!(
                values(&actual.factors),
                values(&expected.factors),
                "{}: {module}",
                family.name()
            );
        }
    }
}

/// Reads the adapter of `model` back, attaches it to a copy without one and compares.
///
/// Returns the set for further checks.
fn round_trip(
    model: &dyn AdapterTargets<TestBackend>,
    mut base: Box<dyn crate::adapter::test_support::Family>,
) -> AdapterSet<B> {
    let set = model.adapter_set("a").unwrap();
    base.targets_mut().attach(&set).unwrap();
    let expected = updates(model);
    let zero = |path: &str, update: &Tensor<B, 2>| {
        // Parts that had no term of their own come back with an update of zero.
        assert_eq!(update.clone().abs().max().into_scalar(), 0.0, "{path}");
    };
    let mut expected = expected.into_iter().peekable();
    for (path, actual) in updates(base.targets()) {
        match expected.next_if(|(expected, _)| *expected == path) {
            Some((_, update)) => assert!(gap(actual, update) <= 1e-6, "{path}"),
            None => zero(&path, &actual),
        }
    }
    assert!(expected.next().is_none());
    set
}

/// Parts that were trained apart are joined with the sum of their ranks.
#[test]
fn changed_parts_are_joined_without_loss() {
    for (name, module, part) in [
        (
            "GPT-2",
            "transformer.h.0.attn.c_attn",
            "model.layers.0.attention.k_proj",
        ),
        (
            "GPT-NeoX",
            "gpt_neox.layers.1.attention.query_key_value",
            "layers.1.attention.k_proj",
        ),
    ] {
        let base = family(name);
        let mut model = base.copy();
        let layout = model.targets().adapter_layout().unwrap();
        let set = full_set::<B>("a", &layout, 2, 0.5, 0.0);
        model.targets_mut().attach(&set).unwrap();
        change(model.targets_mut(), part, |projection| {
            let down = projection.adapters[0].down.val() + 0.25;
            projection.adapters[0].down = Param::from_tensor(down);
        });
        let read = round_trip(model.targets(), base);
        assert_eq!(read.module(module).unwrap().factors.rank(), 3 * 2, "{name}");
        // Other modules keep their rank.
        let ranks: Vec<_> = read
            .modules()
            .map(|(_, update)| update.factors.rank())
            .collect();
        assert_eq!(
            ranks.iter().filter(|&&rank| rank == 2).count(),
            ranks.len() - 1
        );
    }
}

/// Missing parts, other scales and other ranks survive the way back.
#[test]
fn uneven_parts_are_joined_without_loss() {
    let base = family("GPT-2");
    let mut model = base.copy();
    let layout = model.targets().adapter_layout().unwrap();
    model
        .targets_mut()
        .attach(&full_set::<B>("a", &layout, 2, 0.5, 0.0))
        .unwrap();
    let part = |matrix: &str| format!("model.layers.0.attention.{matrix}");
    change(model.targets_mut(), &part("q_proj"), |projection| {
        projection.adapters.clear();
    });
    change(model.targets_mut(), &part("v_proj"), |projection| {
        projection.adapters[0].scale = -2.0;
    });
    change(
        model.targets_mut(),
        "model.layers.1.mlp.up_proj",
        |projection| {
            let [input, output] = projection.weight.dims();
            projection.adapters[0].down = Param::from_tensor(matrix(input, 5, 0.1));
            projection.adapters[0].up = Param::from_tensor(matrix(5, output, 0.2));
        },
    );
    let read = round_trip(model.targets(), base);
    let rank = |module: &str| read.module(module).unwrap().factors.rank();
    assert_eq!(rank("transformer.h.1.mlp.c_fc"), 5);
    assert_eq!(rank("transformer.h.0.attn.c_attn"), 2, "D is still shared");
}

/// A stack is padded to its largest rank, and experts without a term get zeros.
#[test]
fn uneven_experts_are_padded() {
    let base = family("gpt-oss");
    let mut model = base.copy();
    let layout = model.targets().adapter_layout().unwrap();
    model
        .targets_mut()
        .attach(&full_set::<B>("a", &layout, 2, 0.5, 0.0))
        .unwrap();
    let expert =
        |expert: usize, matrix: &str| format!("model.layers.0.mlp.experts.{expert}.{matrix}");
    // The first expert loses its adapter, the second one gets separate factors for
    // gate and up, and the third one stays as it was.
    for matrix in ["gate_proj", "up_proj", "down_proj"] {
        change(model.targets_mut(), &expert(0, matrix), |projection| {
            projection.adapters.clear();
        });
    }
    change(model.targets_mut(), &expert(1, "up_proj"), |projection| {
        let down = projection.adapters[0].down.val() * 2.0;
        projection.adapters[0].down = Param::from_tensor(down);
    });
    let read = round_trip(model.targets(), base);
    let rank = |parameter: &str| {
        let module = format!("model.layers.0.mlp.experts.{parameter}");
        read.module(&module).unwrap().factors.rank()
    };
    assert_eq!(rank("gate_up_proj"), 4);
    assert_eq!(rank("down_proj"), 2);
}

/// Scales of zero do not divide by zero.
#[test]
fn a_module_without_effect_keeps_a_zero_scale() {
    let mut model = family("GPT-2");
    let layout = model.targets().adapter_layout().unwrap();
    model
        .targets_mut()
        .attach(&full_set::<B>("a", &layout, 2, 0.0, 0.0))
        .unwrap();
    let set = model.targets().adapter_set("a").unwrap();
    assert!(set.modules().all(|(_, update)| update.scale == 0.0));
}

/// A set can only be read for an adapter that is attached once to each projection.
#[test]
fn only_attached_adapters_can_be_read() {
    let mut model = family("Llama");
    let error = model.targets().adapter_set("a").unwrap_err().to_string();
    assert!(error.contains("no adapter a"), "{error}");
    let layout = model.targets().adapter_layout().unwrap();
    model
        .targets_mut()
        .attach(&full_set::<B>("a", &layout, 2, 1.0, 0.0))
        .unwrap();
    change(model.targets_mut(), "lm_head", |projection| {
        let again = projection.adapters[0].clone();
        projection.adapters.push(again);
    });
    let error = model.targets().adapter_set("a").unwrap_err().to_string();
    assert!(error.contains("two terms"), "{error}");
}
