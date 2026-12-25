//! Runs the comparisons of the example on a random model and an adapter in PEFT's format.

use burn::tensor::{Int, backend::Backend};
use transformers::{
    adapter::{PeftOrigin, save_peft},
    models::llama::{LlamaFamilyConfig, LlamaForCausalLm, LlamaVariant},
};

use super::*;

#[path = "../../tests/support/low_rank.rs"]
mod low_rank;

/// The base, the attached and the merged adapter, and the rows of a batch agree.
#[test]
fn every_way_to_use_the_adapter_agrees() {
    let config = LlamaFamilyConfig {
        vocab_size: 64,
        hidden_size: 16,
        intermediate_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        head_dim: 8,
        max_position_embeddings: 32,
        ..LlamaFamilyConfig::new(LlamaVariant::Llama)
    };
    let device = Default::default();
    Cpu::seed(&device, 0);
    let mut model = AutoCausalLm::Llama(LlamaForCausalLm::init(config, &device).unwrap());
    let prompt = CausalLmInput {
        token_ids: Tensor::<Cpu, 2, Int>::from_ints([[5, 17, 42, 8, 63]], &device),
        token_mask: None,
        position_ids: None,
    };
    let base = generate(&model, prompt.clone(), 6).unwrap().remove(0);

    let folder = tempfile::tempdir().unwrap();
    let layout = model.adapter_layout().unwrap();
    let set = low_rank::wave_adapter::<Cpu>("saved", &layout, 2, 0.5, 0.0, &device);
    save_peft(&set, folder.path(), &PeftOrigin::default()).unwrap();
    let adapter = PeftAdapter::load(folder.path(), ADAPTER, &device).unwrap();
    adapter.attach_to(&mut model).unwrap();

    let runs = compare(&mut model, &prompt, 6).unwrap();
    let [off, on, merged] = &runs[..] else {
        panic!("{} runs", runs.len());
    };
    assert_eq!((off.change, &off.tokens), (0.0, &base));
    assert!(on.change > 0.1, "{}", on.change);
    assert_ne!(on.tokens, base);
    assert!((merged.change - on.change).abs() < 1e-5);
    assert_eq!(merged.tokens, on.tokens);

    let rows = by_row(&mut model, &prompt, 6).unwrap();
    assert_eq!(rows, [base, on.tokens.clone()]);
}
