//! Runs the comparisons of the example on a tiny golden and an adapter that PEFT wrote.

use std::path::Path;

use burn::tensor::Int;

use super::*;

/// The base, the attached and the merged adapter, and the rows of a batch agree.
#[test]
fn every_way_to_use_the_adapter_agrees() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let device = Default::default();
    let options = AutoLoadOptions {
        load_tokenizer: false,
        ..AutoLoadOptions::default()
    };
    let mut model =
        AutoCausalLm::<Cpu>::load_local(fixtures.join("tiny_goldens/llama3"), &options, &device)
            .unwrap()
            .into_model();
    let prompt = CausalLmInput {
        token_ids: Tensor::<Cpu, 2, Int>::from_ints([[5, 17, 42, 8, 63]], &device),
        token_mask: None,
        position_ids: None,
    };
    let base = generate(&model, prompt.clone(), 6).unwrap().remove(0);
    let folder = fixtures.join("lora_goldens/llama3/first");
    let adapter = PeftAdapter::load(folder, ADAPTER, &device).unwrap();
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
