//! Checks steered generation against a tiny random model, without a checkpoint.

use transformers::models::custom::ModularCausalLm;

use super::*;

#[path = "tiny.rs"]
mod tiny;

/// A zero change reproduces plain greedy decoding, and a large one overrides it.
#[test]
fn only_a_nonzero_change_alters_the_continuation() {
    let device = Default::default();
    let model: ModularCausalLm<Cpu> = tiny::model(2, &device);
    let prompt = [3, 1, 4];

    let mut plain = prompt.to_vec();
    for _ in 0..5 {
        let output = model.forward(input(&plain, &device), &ForwardOptions::default());
        let next = output.unwrap().logits.flatten::<1>(0, 2).argmax(0);
        plain.push(next.into_scalar() as u32);
    }
    let zero = Tensor::<Cpu, 3>::zeros([1, 1, tiny::WIDTH], &device);
    let unchanged = generate(&model, &prompt, 0, zero, 5, &device).unwrap();
    assert_eq!(unchanged, plain);

    // Steering far along one token's unembedding row makes the model repeat that token.
    let target = 7_u32;
    let direction = tiny::unembedding(&model, target as usize) * 1e3;
    let steered = generate(&model, &prompt, 1, direction, 5, &device).unwrap();
    assert_eq!(steered[..3], prompt);
    assert_eq!(steered[3..], [target; 5]);
}
