//! Tests of what the dense architectures read beyond the shared settings.

use proptest::prelude::*;

use super::{
    super::tests::{assumed, configured, refusal},
    *,
};
use crate::checkpoint::gguf::test_support::{GgufBuilder, tiny_decoder};

/// Computes `rope_freqs.weight` as the converter does (`conversion/llama.py`).
///
/// Its `freqs` are F32, everything after that F64 rounded to F32 at the end.
fn stored_factors(theta: f32, factor: f64, width: usize) -> Vec<f32> {
    (0..width / 2)
        .map(|pair| {
            let exponent = (2 * pair) as f32 / width as f32;
            let frequency = 1.0 / theta.powf(exponent);
            let wavelength = 2.0 * std::f64::consts::PI / f64::from(frequency);
            let scale = if wavelength < 8192.0 / 4.0 {
                1.0
            } else if wavelength > 8192.0 {
                factor
            } else {
                let smooth = (8192.0 / wavelength - 1.0) / 3.0;
                1.0 / ((1.0 - smooth) / factor + smooth)
            };
            scale as f32
        })
        .collect()
}

/// An unscaled rotary embedding with the given base.
fn unscaled(theta: f64) -> Map<String, Value> {
    object(json!({"rope_type": "default", "rope_theta": theta}))
}

/// A tiny model of head width four with these frequency factors.
fn with_factors(factors: &[f32]) -> GgufBuilder {
    tiny_decoder("llama").tensor_f32(FREQUENCY_FACTORS, &[factors.len() as u64], factors)
}

/// The factors of the released models are recognized by Llama 3's parameters.
#[test]
fn llama3_factors_become_llama3_parameters() {
    for (factor, width) in [(8.0, 128), (32.0, 64), (32.0, 128)] {
        let factors = stored_factors(500_000.0, factor, width);
        assert_eq!(
            Value::Object(frequency_factors(&unscaled(500_000.0), &factors, 131_072)),
            json!({
                "rope_type": "llama3",
                "rope_theta": 500_000.0,
                "factor": factor,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            })
        );
    }
}

/// All other factors are kept as they are.
#[test]
fn other_factors_are_stated_one_by_one() {
    let mut changed = stored_factors(500_000.0, 8.0, 64);
    changed[20] *= 1.001;
    let mut reversed = stored_factors(500_000.0, 8.0, 64);
    reversed.reverse();
    for factors in [changed, reversed, vec![1.0; 32], vec![0.5; 32]] {
        assert_eq!(
            Value::Object(frequency_factors(&unscaled(500_000.0), &factors, 4096)),
            json!({
                "rope_type": "longrope",
                "rope_theta": 500_000.0,
                "short_factor": factors,
                "long_factor": factors,
                "original_max_position_embeddings": 4096,
                "attention_factor": 1.0,
            })
        );
    }
}

/// `llama` takes biases from the tensors and the factors from their tensor.
#[test]
fn llama_reads_biases_and_frequency_factors() {
    let plain = configured(&tiny_decoder("llama")).unwrap().config;
    assert_eq!(plain["attention_bias"], false);
    assert_eq!(plain["mlp_bias"], false);
    assert_eq!(plain["rope_parameters"]["rope_theta"], 20_000.0);
    let biased = tiny_decoder("llama")
        .tensor_f32("blk.0.attn_q.bias", &[8], &[0.0; 8])
        .tensor_f32("blk.0.ffn_gate.bias", &[12], &[0.0; 12]);
    let biased = configured(&biased).unwrap().config;
    assert_eq!(biased["attention_bias"], true);
    assert_eq!(biased["mlp_bias"], true);

    let scaled = configured(&with_factors(&[1.0, 3.0])).unwrap().config;
    assert_eq!(scaled["rope_parameters"]["rope_type"], "longrope");
    assert_eq!(scaled["rope_parameters"]["long_factor"], json!([1.0, 3.0]));

    let wrong_length = refusal(&with_factors(&[1.0; 3]));
    assert!(wrong_length.contains("[3], expected [2]"), "{wrong_length}");
    let twice = with_factors(&[1.0, 3.0]).f32("llama.rope.scaling.factor", 2.0);
    let twice = refusal(&twice);
    assert!(twice.contains("together with another scaling"), "{twice}");
}

/// Mixtures of experts and OLMo 3 have the names of dense architectures.
#[test]
fn features_without_counterpart_are_refused() {
    for (builder, expected) in [
        (
            tiny_decoder("llama").u32("llama.expert_count", 8),
            "a mixture of experts in this architecture",
        ),
        (
            tiny_decoder("qwen2").u32("qwen2.expert_used_count", 2),
            "a mixture of experts in this architecture",
        ),
        (
            tiny_decoder("olmo2").u32("olmo2.attention.sliding_window", 4096),
            "OLMo 3's sliding-window attention",
        ),
        (
            tiny_decoder("qwen3").u32("qwen3.attention.value_length", 8),
            "value heads of width 8",
        ),
        (
            tiny_decoder("qwen2").without("qwen2.attention.layer_norm_rms_epsilon"),
            "`qwen2.attention.layer_norm_rms_epsilon` is missing",
        ),
        (
            tiny_decoder("qwen2").u32("qwen2.attention.sliding_window", 32),
            "no counterpart for the metadata `qwen2.attention.sliding_window`",
        ),
    ] {
        let reason = refusal(&builder);
        assert!(reason.contains(expected), "{expected}: {reason}");
    }
    let old = tiny_decoder("llama")
        .u32("llama.expert_count", 0)
        .u32("llama.expert_used_count", 0)
        .f32("llama.attention.layer_norm_epsilon", 1e-5);
    assert!(configured(&old).is_ok());
}

/// The activation, windows, and unknown scalings of RoPE are not in the file.
#[test]
fn dense_models_name_what_their_files_leave_open() {
    let unscaled = "rope_parameters.rope_type";
    for (architecture, expected) in [
        ("llama", &["hidden_act", unscaled, "sliding_window"][..]),
        ("qwen2", &["hidden_act", unscaled, "use_sliding_window"]),
        ("qwen3", &["hidden_act", unscaled, "use_sliding_window"]),
        ("olmo2", &["hidden_act", unscaled]),
        (
            "smollm3",
            &[
                "hidden_act",
                "no_rope_layer_interval",
                unscaled,
                "use_sliding_window",
            ],
        ),
    ] {
        assert_eq!(assumed(&tiny_decoder(architecture)), expected);
    }
    // Stored factors decide how the frequencies are scaled.
    let factors = with_factors(&[1.0, 3.0]);
    assert_eq!(assumed(&factors), ["hidden_act", "sliding_window"]);
}

/// `SmolLM3` lists the layers with RoPE only when the file does.
#[test]
fn smollm3_reads_its_rope_pattern() {
    let regular = configured(&tiny_decoder("smollm3")).unwrap().config;
    assert_eq!(regular["no_rope_layer_interval"], 4);
    assert!(!regular.contains_key("no_rope_layers"));
    let listed = tiny_decoder("smollm3").bools("smollm3.attention.rope_pattern", &[true, false]);
    assert!(!assumed(&listed).contains(&"no_rope_layer_interval".into()));
    let listed = configured(&listed).unwrap().config;
    assert_eq!(listed["no_rope_layers"], json!([1, 0]));
}

proptest! {
    /// Llama 3's parameters are found for any factor, base, and head width.
    #[test]
    fn llama3_parameters_are_found_for_any_factor(
        factor in 3_u32..256,
        theta in 10_000_u32..2_000_000,
        width in 8_usize..64,
    ) {
        let (factor, theta) = (f64::from(factor) / 2.0, theta as f32);
        let factors = stored_factors(theta, factor, 4 * width);
        prop_assume!(factors.contains(&(factor as f32)));
        prop_assert!(llama3_factors_match(f64::from(theta), factor as f32, &factors));
    }
}
