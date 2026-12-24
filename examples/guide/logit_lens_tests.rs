//! Checks the lens against a tiny random model, without a checkpoint.

use burn::tensor::{Tensor, TensorData};
use transformers::models::custom::ModularCausalLm;

use super::*;

#[path = "tiny.rs"]
mod tiny;

/// Reading the last block through the lens reproduces the model's own prediction.
#[test]
fn the_last_row_is_the_models_own_prediction() {
    let device = Default::default();
    let model: ModularCausalLm<Cpu> = tiny::model(3, &device);
    let input = CausalLmInput {
        token_ids: Tensor::from_data(TensorData::from([[3_i32, 1, 4, 1, 5]]), &device),
        token_mask: None,
        position_ids: None,
    };
    let lens = logit_lens(&model, input.clone(), 4).unwrap();
    assert_eq!(lens.len(), 3);

    let logits = model
        .forward(input, &ForwardOptions::default())
        .unwrap()
        .logits;
    let expected = softmax(logits.flatten::<1>(0, 2), 0)
        .into_data()
        .to_vec::<f32>()
        .unwrap();
    for (id, probability) in &lens[2] {
        assert!((expected[*id as usize] - probability).abs() < 1e-6);
    }
    let most_likely = (0..expected.len()).max_by(|&a, &b| expected[a].total_cmp(&expected[b]));
    assert_eq!(Some(lens[2][0].0 as usize), most_likely);

    // Earlier blocks are read through the same layers but give other distributions.
    assert_ne!(lens[0], lens[2]);
    for candidates in &lens {
        assert!(candidates.windows(2).all(|pair| pair[0].1 >= pair[1].1));
    }
}
