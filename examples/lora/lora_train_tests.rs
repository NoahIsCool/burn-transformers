//! Trains the example's random model and passes the adapter through PEFT's format.

use transformers::adapter::PeftAdapter;

use super::*;

/// Returns the F32 values of a tensor.
fn values(tensor: Tensor<Cpu, 1>) -> Vec<f32> {
    tensor.into_data().to_vec().unwrap()
}

/// The loss falls, the base stays as it was, and the saved adapter does the same again.
#[test]
fn a_trained_adapter_can_be_saved_and_used_again() {
    let tokens = [5, 1, 9, 2, 7, 3, 8, 1, 4];
    let row =
        Tensor::<Cpu, 2, Int>::from_ints([tokens.map(|token| token as i32)], &Default::default());
    let model = random_model().unwrap();
    // Weights are drawn when they are first read, so both models come from one draw.
    let base = model.valid();
    let (mut model, losses) = train(model, &tokens, 0.02).unwrap();
    assert_eq!(losses.len(), STEPS + 1);
    assert!(losses[STEPS] < 0.8 * losses[0], "{losses:?}");
    report(&model, &losses).unwrap();

    let folder = tempfile::tempdir().unwrap();
    let set = model.adapter_set(ADAPTER).unwrap();
    save_peft(&set, folder.path(), &PeftOrigin::default()).unwrap();
    let trained = values(next_token_loss(&model, &row).unwrap());
    model.detach(ADAPTER).unwrap();
    let untrained = values(next_token_loss(&base, &row).unwrap());
    assert_eq!(values(next_token_loss(&model, &row).unwrap()), untrained);

    let adapter = PeftAdapter::load(folder.path(), "again", &Default::default()).unwrap();
    adapter.attach_to(&mut model).unwrap();
    assert_eq!(values(next_token_loss(&model, &row).unwrap()), trained);
}
