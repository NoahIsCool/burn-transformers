//! Tests of the joint expert matrices of gpt-oss.

use super::{
    super::tests::{assumed, configured, refusal, trace},
    *,
};
use crate::checkpoint::gguf::{
    architecture::Geometry,
    test_support::{GgufBuilder, tiny_decoder},
};

/// A model with two experts per layer.
fn tiny() -> GgufBuilder {
    tiny_decoder("gpt-oss")
        .u32("gpt-oss.expert_count", 2)
        .u32("gpt-oss.expert_used_count", 1)
        .u32("gpt-oss.expert_feed_forward_length", 12)
        .u32("gpt-oss.attention.sliding_window", 16)
}

/// Gate and up projections alternate in the columns of one matrix.
#[test]
fn gate_and_up_projections_alternate() {
    let (experts, width, inputs) = (2, 3, 4);
    let geometry = Geometry {
        experts,
        ..Geometry::default()
    };
    let mut origin = vec![None; (experts * inputs * 2 * width) as usize];
    let mut biases = vec![None; (experts * 2 * width) as usize];
    for (half, matrix, bias) in [
        (
            0,
            gate as super::super::Build,
            gate_bias as super::super::Build,
        ),
        (1, up, up_bias),
    ] {
        for (build, shape, joint, slots) in [
            (
                matrix,
                &[experts, width, inputs][..],
                &[experts, inputs, 2 * width][..],
                &mut origin,
            ),
            (bias, &[experts, width], &[experts, 2 * width], &mut biases),
        ] {
            let pieces = build(&Stored {
                shape,
                geometry: &geometry,
                original: &["joint"],
                found: super::super::Placeholders {
                    block: 0,
                    suffix: "",
                },
            })
            .unwrap();
            assert_eq!(pieces[0].shape, joint);
            for index in 0..pieces[0].placement.elements() {
                let slot = &mut slots[pieces[0].placement.target(index) as usize];
                assert_eq!(slot.replace((half, index)), None);
            }
        }
    }
    for expert in 0..experts {
        for output in 0..width {
            for half in 0..2 {
                let column = 2 * output + half;
                for input in 0..inputs {
                    let target = (expert * inputs + input) * 2 * width + column;
                    let stored = (expert * width + output) * inputs + input;
                    assert_eq!(origin[target as usize], Some((half, stored)));
                }
                let target = expert * 2 * width + column;
                let stored = expert * width + output;
                assert_eq!(biases[target as usize], Some((half, stored)));
            }
        }
    }
}

/// The down projections are transposed expert by expert.
#[test]
fn down_projections_are_transposed() {
    let geometry = Geometry {
        experts: 2,
        ..Geometry::default()
    };
    let traced = trace(down, &["down"], &geometry, &[2, 3, 2]).unwrap();
    assert_eq!(
        traced["down"],
        (vec![2, 2, 3], vec![0, 2, 4, 1, 3, 5, 6, 8, 10, 7, 9, 11])
    );
    let other = trace(down, &["down"], &geometry, &[3, 3, 2]).unwrap_err();
    assert!(other.contains("3 matrices, but there are 2"), "{other}");
}

/// The runtime's fixed settings are stated, and contradictions refused.
#[test]
fn settings_are_translated() {
    let yarn = tiny()
        .string("gpt-oss.rope.scaling.type", "yarn")
        .f32("gpt-oss.rope.scaling.factor", 32.0);
    let config = configured(&yarn).unwrap().config;
    assert_eq!(config["rope_parameters"]["truncate"], false);
    assert_eq!(config["num_local_experts"], 2);
    assert_eq!(config["num_experts_per_tok"], 1);
    assert_eq!(config["attention_bias"], false);
    let mut open = vec![
        "hidden_act",
        "layer_types",
        "rope_parameters.mscale",
        "rope_parameters.mscale_all_dim",
        "rope_parameters.truncate",
    ];
    assert_eq!(assumed(&yarn), open);
    open.pop();
    let stated = yarn.bool("gpt-oss.rope.scaling.yarn_truncate", false);
    assert_eq!(assumed(&stated), open);
    let plain = configured(&tiny()).unwrap().config;
    assert!(plain["rope_parameters"].get("truncate").is_none());

    let widths = tiny()
        .without("gpt-oss.feed_forward_length")
        .u32("gpt-oss.feed_forward_length", 13);
    for (builder, expected) in [
        (widths, "`feed_forward_length` is 13"),
        (
            tiny().f32("gpt-oss.rope.freq_base_swa", 1.0),
            "another rotary base",
        ),
        (
            tiny().without("gpt-oss.expert_count"),
            "`gpt-oss.expert_count` is missing",
        ),
        (
            tiny().without("gpt-oss.attention.sliding_window"),
            "`gpt-oss.attention.sliding_window` is missing",
        ),
    ] {
        let reason = refusal(&builder);
        assert!(reason.contains(expected), "{expected}: {reason}");
    }
}
