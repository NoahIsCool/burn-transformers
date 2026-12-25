//! Column arithmetic, partitions, names from mapping plans, and all families.

use std::collections::BTreeSet;

use burn::backend::Flex;
use proptest::prelude::*;

use super::*;
use crate::{
    adapter::test_support::{families, family},
    checkpoint::ExpectedTensor,
    projection::{Projection, test_support::plain},
};

/// Deterministic F32 CPU backend.
type B = Flex<f32, i32>;

/// Builds a part of an ordinary matrix.
fn part(projection: &str, outputs: OutputColumns) -> ModulePart {
    ModulePart {
        projection: projection.into(),
        expert: 0,
        outputs,
    }
}

/// Consecutive, alternating and block-wise columns are listed in output order.
#[test]
fn columns_are_listed_in_the_order_of_the_outputs() {
    let columns = |outputs: OutputColumns| outputs.columns().collect::<Vec<_>>();
    assert_eq!(columns(OutputColumns::contiguous(3, 4)), [3, 4, 5, 6]);
    assert_eq!(columns(OutputColumns::blocks(1, 1, 2, 3)), [1, 3, 5]);
    assert_eq!(
        columns(OutputColumns::blocks(2, 2, 6, 4)),
        [2, 3, 8, 9],
        "the key of a packed matrix with two heads of width two"
    );
    assert_eq!(columns(OutputColumns::contiguous(9, 0)), [0_usize; 0]);
    assert_eq!(fused_column(2, 2, 6, 3), 9);
}

/// Only runs without gaps are reported as consecutive.
#[test]
fn consecutive_columns_are_recognized() {
    assert_eq!(OutputColumns::contiguous(3, 4).consecutive_from(), Some(3));
    assert_eq!(
        OutputColumns::blocks(5, 2, 2, 8).consecutive_from(),
        Some(5)
    );
    assert_eq!(
        OutputColumns::blocks(4, 2, 6, 2).consecutive_from(),
        Some(4)
    );
    assert_eq!(OutputColumns::blocks(4, 2, 6, 4).consecutive_from(), None);
    assert_eq!(OutputColumns::blocks(0, 1, 2, 3).consecutive_from(), None);
}

/// Parts must cover every column once: gaps, overlaps and overruns are refused.
#[test]
fn parts_must_divide_the_outputs() {
    let fused = |parts| ModuleTarget::fused(5, 6, parts);
    let even = part("even", OutputColumns::blocks(0, 1, 2, 3));
    let odd = part("odd", OutputColumns::blocks(1, 1, 2, 3));
    let target = fused(vec![even.clone(), odd]).unwrap();
    assert_eq!((target.input(), target.output()), (5, 6));
    assert_eq!(target.parts().len(), 2);
    assert!(target.stack().is_none());

    for (parts, blamed) in [
        (vec![even.clone()], "even"),
        (vec![even.clone(), even.clone()], "even"),
        (
            vec![
                even.clone(),
                part("late", OutputColumns::blocks(3, 1, 2, 3)),
            ],
            "late",
        ),
        (
            vec![part("frozen", OutputColumns::blocks(0, 0, 2, 3))],
            "frozen",
        ),
    ] {
        let error = fused(parts).unwrap_err().to_string();
        assert!(error.contains(blamed), "{error}");
        assert!(error.contains("exactly once"), "{error}");
    }
    let error = fused(Vec::new()).unwrap_err().to_string();
    assert!(error.contains("at least one projection"), "{error}");
}

/// A stack needs every column of every expert, and no expert beyond the stack.
#[test]
fn stacked_parts_must_divide_every_expert() {
    let stack = ExpertStack {
        experts: 2,
        axes: StackAxes::InputOutput,
    };
    let whole = |expert| ModulePart {
        projection: format!("experts.{expert}"),
        expert,
        outputs: OutputColumns::contiguous(0, 3),
    };
    let target = ModuleTarget::stacked(stack, 4, 3, vec![whole(0), whole(1)]).unwrap();
    assert_eq!(target.stack(), Some(stack));
    assert!(ModuleTarget::stacked(stack, 4, 3, vec![whole(0)]).is_err());
    assert!(ModuleTarget::stacked(stack, 4, 3, vec![whole(0), whole(2)]).is_err());
}

proptest! {
    /// Query, key and value blocks of a packed matrix divide it for all head counts.
    #[test]
    fn packed_attention_blocks_are_a_partition(heads in 1_usize..9, width in 1_usize..9) {
        let hidden = heads * width;
        let parts: Vec<_> = (0..3)
            .map(|component| {
                part(
                    ["q", "k", "v"][component],
                    OutputColumns::blocks(component * width, width, 3 * width, hidden),
                )
            })
            .collect();
        prop_assert!(ModuleTarget::fused(hidden, 3 * hidden, parts.clone()).is_ok());
        // Column `[head, component, channel]` belongs to channel `head · width + channel`.
        for (component, part) in parts.iter().enumerate() {
            for (output, column) in part.outputs.columns().enumerate() {
                let (head, channel) = (output / width, output % width);
                prop_assert_eq!(column, (head * 3 + component) * width + channel);
            }
        }
    }

    /// Any division into consecutive ranges is accepted, in any order.
    #[test]
    fn consecutive_ranges_are_a_partition(widths in prop::collection::vec(1_usize..7, 1..6)) {
        let mut start = 0;
        let mut parts: Vec<_> = widths
            .iter()
            .map(|&width| {
                let outputs = OutputColumns::contiguous(start, width);
                start += width;
                part("range", outputs)
            })
            .collect();
        parts.reverse();
        prop_assert!(ModuleTarget::fused(2, start, parts.clone()).is_ok());
        prop_assert!(ModuleTarget::fused(2, start + 1, parts).is_err());
    }
}

/// Two projections `a: 4 -> 3` and `b: 4 -> 5` for tests of mapping plans.
struct Pair {
    /// First projection.
    a: Projection<B>,
    /// Second projection.
    b: Projection<B>,
}

impl ProjectionTree<B> for Pair {
    /// Visits both projections.
    fn visit_projections(
        &self,
        path: &ModulePath<'_>,
        visit: &mut crate::adapter::ProjectionVisitor<'_, B>,
    ) -> Result<()> {
        visit(&path.field("a"), &self.a)?;
        visit(&path.field("b"), &self.b)
    }

    /// Visits both projections.
    fn visit_projections_mut(
        &mut self,
        path: &ModulePath<'_>,
        visit: &mut crate::adapter::ProjectionVisitorMut<'_, B>,
    ) -> Result<()> {
        visit(&path.field("a"), &mut self.a)?;
        visit(&path.field("b"), &mut self.b)
    }
}

/// Builds the model of the plan tests.
fn pair() -> Pair {
    Pair {
        a: plain([4, 3], false),
        b: plain([4, 5], false),
    }
}

/// Mapped, split, aliased and foreign tensors become modules or reasons.
#[test]
fn a_mapping_plan_names_modules() {
    let mut plan = MappingPlan::new();
    plan.map("model.first.weight", "a.weight")
        .map("model.second.weight", "b.weight")
        .map("model.first.bias", "a.bias")
        .map("model.embed.weight", "embedding.weight")
        .alias("embedding.weight", "head.weight");
    let layout = AdapterLayout::from_plan(&pair(), &plan, |_| Ok(None)).unwrap();
    let names: Vec<_> = layout.modules().map(|(name, _)| name).collect();
    assert_eq!(names, ["model.first", "model.second"]);
    assert_eq!(
        layout.module("model.first"),
        Some(&ModuleTarget::whole("a", [4, 3]))
    );
    let reason = |name| layout.resolve(name).unwrap_err().to_string();
    assert!(reason("model.embed").contains("embeddings and normalizations"));
    assert!(reason("head").contains("shares its matrix"));
    let unknown = reason("model.third");
    assert!(unknown.contains("no such module"), "{unknown}");
    assert!(unknown.contains("model.first"), "{unknown}");
}

/// A tensor that the plan splits becomes one module with a part per section.
#[test]
fn a_split_tensor_is_one_module() {
    let split = |widths: [u64; 2]| {
        let targets = vec![
            ("a.weight".to_owned(), widths[0]),
            ("b.weight".to_owned(), widths[1]),
        ];
        let mut plan = MappingPlan::new();
        plan.split("fused.weight", 1, targets);
        AdapterLayout::from_plan(&pair(), &plan, |_| Ok(None))
    };
    let layout = split([3, 5]).unwrap();
    let target = layout.module("fused").unwrap();
    assert_eq!((target.input(), target.output()), (4, 8));
    assert_eq!(
        target.parts(),
        [
            part("a", OutputColumns::contiguous(0, 3)),
            part("b", OutputColumns::contiguous(3, 5)),
        ]
    );
    let error = split([4, 4]).unwrap_err().to_string();
    assert!(error.contains("splits off [4, 4]"), "{error}");
}

/// Staged tensors are translated by the family, whose errors are passed on.
#[test]
fn staged_tensors_are_translated_by_the_family() {
    let mut plan = MappingPlan::new();
    plan.map("packed.weight", "staging.weight");
    let layout = AdapterLayout::from_plan(&pair(), &plan, |target| {
        assert_eq!(target, "staging.weight");
        ModuleTarget::fused(
            4,
            8,
            vec![
                part("a", OutputColumns::contiguous(5, 3)),
                part("b", OutputColumns::contiguous(0, 5)),
            ],
        )
        .map(Some)
    })
    .unwrap();
    assert_eq!(layout.module("packed").unwrap().parts().len(), 2);
    let refused = AdapterLayout::from_plan(&pair(), &plan, |_| {
        Err(Error::configuration("family", "cannot split"))
    });
    assert!(refused.unwrap_err().to_string().contains("cannot split"));
}

/// Alternative names are found after the first ones, which alone are listed.
#[test]
fn several_naming_schemes_are_accepted() {
    let first = AdapterLayout::default().with_module("short.a", ModuleTarget::whole("a", [4, 3]));
    let second = AdapterLayout::default().with_module("long.a", ModuleTarget::whole("a", [4, 3]));
    let both = first.clone().or(second).or(first);
    assert_eq!(both.schemes().len(), 2, "a repeated scheme adds nothing");
    assert_eq!(both.modules().count(), 1);
    assert!(both.module("long.a").is_some());

    let below = both.below("model").with_tied_head("lm_head");
    let projections = |name| below.module(name).unwrap().parts()[0].projection.clone();
    assert_eq!(projections("short.a"), "model.a");
    assert_eq!(projections("long.a"), "model.a");
    assert!(below.resolve("lm_head").is_err());
}

/// The layout of a model without a foreign checkpoint has its own paths.
#[test]
fn field_paths_name_a_model_without_a_checkpoint() {
    let layout = AdapterLayout::of(&pair()).unwrap();
    let modules: Vec<_> = layout.modules().collect();
    assert_eq!(
        modules,
        [
            ("a", &ModuleTarget::whole("a", [4, 3])),
            ("b", &ModuleTarget::whole("b", [4, 5])),
        ]
    );
}

/// Single matrices of experts are regrouped into the two stacked parameters.
#[test]
fn single_expert_matrices_have_a_stacked_form() {
    let matrix = |expert: usize, name: &str| format!("mlp.experts.{expert}.{name}");
    let mut layout =
        AdapterLayout::default().with_module("mlp.gate", ModuleTarget::whole("gate", [4, 2]));
    for expert in 0..2 {
        for (name, shape) in [
            ("gate_proj", [4, 3]),
            ("up_proj", [4, 3]),
            ("down_proj", [3, 4]),
        ] {
            let name = matrix(expert, name);
            layout = layout.with_module(name.clone(), ModuleTarget::whole(name, shape));
        }
    }
    let layout = layout.or_stacked_experts(GATED_EXPERTS).unwrap();
    assert_eq!(layout.schemes().len(), 2);
    let fused = layout.module("mlp.experts.gate_up_proj").unwrap();
    assert_eq!((fused.input(), fused.output()), (4, 6));
    assert_eq!(
        fused.stack(),
        Some(ExpertStack {
            experts: 2,
            axes: StackAxes::OutputInput
        })
    );
    let up = &fused.parts()[3];
    assert_eq!(up.projection, matrix(1, "up_proj"));
    assert_eq!(
        (up.expert, up.outputs),
        (1, OutputColumns::contiguous(3, 3))
    );
    let down = layout.module("mlp.experts.down_proj").unwrap();
    assert_eq!((down.input(), down.output()), (3, 4));
    assert!(layout.schemes()[1].contains_key("mlp.gate"));

    let missing = AdapterLayout::default()
        .with_module(matrix(1, "down_proj"), ModuleTarget::whole("only", [3, 4]));
    let error = missing
        .or_stacked_experts(GATED_EXPERTS)
        .unwrap_err()
        .to_string();
    assert!(error.contains("mlp.experts.0.gate_proj"), "{error}");
}

/// Every naming scheme of every family covers each projection exactly once.
///
/// Together with the comparison of a written checkpoint in the attach tests, this
/// ties the names to the loader: a projection without a name could not be adapted,
/// and one with two would be adapted twice.
#[test]
fn every_scheme_covers_every_projection_once() {
    for family in families() {
        let model = family.targets();
        let layout = model.adapter_layout().unwrap();
        let shapes = projection_shapes(model).unwrap();
        assert!(!layout.schemes().is_empty(), "{}", family.name());
        for scheme in layout.schemes() {
            let mut covered: BTreeMap<&str, usize> = BTreeMap::new();
            for (module, target) in scheme {
                for part in target.parts() {
                    let place = covered.entry(&part.projection).or_default();
                    *place += 1;
                    assert_eq!(
                        shapes.get(&part.projection),
                        Some(&[target.input(), part.outputs.count()]),
                        "{} {module}: {}",
                        family.name(),
                        part.projection
                    );
                }
            }
            assert!(covered.values().all(|&count| count == 1), "{covered:?}");
            assert_eq!(
                covered.keys().copied().collect::<BTreeSet<_>>(),
                shapes.keys().map(String::as_str).collect(),
                "{}",
                family.name()
            );
        }
    }
}

/// Every matrix of a checkpoint is a module, except tables, norms and convolutions.
#[test]
fn every_matrix_of_a_checkpoint_is_a_module() {
    for family in families() {
        let Some((expected, plan)) = family.contract() else {
            continue;
        };
        let layout = family.targets().adapter_layout().unwrap();
        let rank = |target: &str| {
            let named = |tensor: &&ExpectedTensor| tensor.name == target;
            expected.iter().find(named).unwrap().shape.len()
        };
        for operation in plan.operations() {
            let (source, rank) = match operation {
                TensorOperation::Map { source, target, .. } => (source, rank(target)),
                TensorOperation::Split {
                    source, targets, ..
                } => (source, rank(&targets[0].0)),
                _ => continue,
            };
            let table = [
                "embed_tokens",
                "embed_in",
                "embeddings",
                "shared.",
                "wte",
                "wpe",
                "relative_attention_bias",
            ]
            .iter()
            .any(|name| source.contains(name));
            let convolution = source.contains("conv1d");
            // Biases of stacked experts are `[experts, output]` tables of vectors.
            let bias = source.ends_with("bias");
            let addressed = layout.module(module_name(source)).is_some();
            assert_eq!(
                addressed,
                rank >= 2 && !table && !convolution && !bias,
                "{}: {source} of rank {rank}",
                family.name()
            );
        }
    }
}

/// Names that the documentation promises exist in the family that has them.
#[test]
fn documented_module_names_exist() {
    for (name, modules) in [
        ("Llama", ["model.layers.0.self_attn.q_proj", "lm_head"]),
        ("GPT-2", ["transformer.h.0.attn.c_attn", "h.1.mlp.c_fc"]),
        (
            "GPT-NeoX",
            ["gpt_neox.layers.0.attention.query_key_value", "embed_out"],
        ),
        (
            "gpt-oss",
            [
                "model.layers.0.mlp.experts.gate_up_proj",
                "model.layers.1.mlp.router",
            ],
        ),
        (
            "Qwen3-MoE",
            [
                "model.layers.1.mlp.experts.2.gate_proj",
                "model.layers.1.mlp.experts.gate_up_proj",
            ],
        ),
        (
            "Qwen3.5",
            [
                "model.layers.0.linear_attn.in_proj_qkv",
                "model.language_model.layers.1.self_attn.o_proj",
            ],
        ),
        (
            "Gemma 3",
            [
                "model.layers.0.mlp.gate_proj",
                "model.language_model.layers.0.mlp.gate_proj",
            ],
        ),
        (
            "Nemotron-H",
            [
                "backbone.layers.3.mixer.experts.1.up_proj",
                "model.layers.3.mixer.experts.up_proj",
            ],
        ),
        (
            "FLAN-T5",
            [
                "decoder.block.1.layer.1.EncDecAttention.k",
                "encoder.block.0.layer.1.DenseReluDense.wi_0",
            ],
        ),
    ] {
        let layout = family(name).targets().adapter_layout().unwrap();
        for module in modules {
            assert!(layout.resolve(module).is_ok(), "{name}: {module}");
        }
    }
}

/// Embeddings and norms are refused with the reason under every naming scheme.
#[test]
fn modules_without_a_projection_are_refused_with_the_reason() {
    for (name, prefixes, modules) in [
        (
            "Gemma 3",
            &["model.", "model.language_model.", "language_model.model."][..],
            ["embed_tokens", "layers.1.self_attn.q_norm"],
        ),
        (
            "Qwen3.5",
            &["model.", "model.language_model."],
            ["embed_tokens", "norm"],
        ),
        (
            "Muse Glimmer",
            &["model.", "model.language_model."],
            ["embed_tokens", "norm"],
        ),
        ("GPT-2", &["", "transformer."], ["wte", "h.1.ln_2"]),
        (
            "Nemotron-H",
            &["backbone.", "model."],
            ["embeddings", "norm_f"],
        ),
        ("Qwen3-MoE", &["model."], ["embed_tokens", "norm"]),
    ] {
        let layout = family(name).targets().adapter_layout().unwrap();
        for module in prefixes
            .iter()
            .flat_map(|prefix| modules.map(|module| format!("{prefix}{module}")))
        {
            let error = layout.resolve(&module).unwrap_err().to_string();
            assert!(
                error.contains(&module) && error.contains("the model has no projection for it"),
                "{name}: {error}"
            );
        }
        // Another prefix is only an unknown name.
        let error = layout.resolve("other.embed_tokens").unwrap_err();
        assert!(error.to_string().contains("no such module"), "{error}");
    }
}

/// A vocabulary head that shares the embedding is refused with the reason.
#[test]
fn a_tied_head_is_refused_with_the_reason() {
    for name in ["Qwen3 with tied head", "GPT-2", "T5"] {
        let layout = family(name).targets().adapter_layout().unwrap();
        let error = layout.resolve("lm_head").unwrap_err().to_string();
        assert!(error.contains("token embedding"), "{name}: {error}");
    }
}
