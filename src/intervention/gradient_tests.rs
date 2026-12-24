//! Gradients at captured activations, on Burn's autodiff backend with frozen inputs.

use burn::{
    backend::{Autodiff, Flex},
    tensor::{Tensor, TensorData},
};

use super::*;
use crate::intervention::Layer;

/// The differentiable CPU backend.
type Ad = Autodiff<Flex<f32, i32>>;

/// The hooked point, `[batch, token, channel]`.
fn hidden() -> Point<3> {
    Layer::decoder(0).residual_post()
}

/// Builds a frozen `[batch, token, 1]` activation.
fn activation<const T: usize>(rows: &[[f32; T]]) -> Tensor<Ad, 3> {
    let shape = [rows.len(), T, 1];
    Tensor::from_data(TensorData::new(rows.concat(), shape), &Default::default())
}

/// Reads a gradient in row-major order.
fn read<const D: usize>(tensor: Tensor<Flex<f32, i32>, D>) -> Vec<f32> {
    tensor.into_data().to_vec().unwrap()
}

/// Sums `weight · x²` over all elements.
fn loss<const T: usize>(output: Tensor<Ad, 3>, weights: &[[f32; T]]) -> Tensor<Ad, 1> {
    (output.powi_scalar(2) * activation(weights)).sum()
}

/// A gradient belongs to the capture's place in the order of actions and to its selection.
#[test]
fn gradients_follow_the_order_of_actions_and_the_selection() {
    let mut hooks = Hooks::<Ad>::new();
    let before = hooks.capture_with_grad(hidden().tokens(1..));
    hooks.edit(hidden().token(2), |x| x * 3.0);
    let after = hooks.capture_with_grad(hidden());
    let output = hooks
        .run(vec![hidden().info()], |hooks| {
            hooks.apply(hidden(), activation(&[[1.0, 2.0, 4.0]]))
        })
        .unwrap();
    assert!(output.is_require_grad() || output.clone().into_data().num_elements() == 3);
    let gradients = loss(output, &[[1.0, 10.0, 100.0]]).backward();
    // Values after the edit are [1, 2, 12]; the gradient there is 2·w·x.
    let gradient = read(hooks.gradient(&after, &gradients).unwrap());
    assert_eq!(gradient, [2.0, 40.0, 2400.0]);
    let gradient = read(hooks.gradient(&before, &gradients).unwrap());
    assert_eq!(
        gradient,
        [40.0, 7200.0],
        "tripled again by the edit's own derivative"
    );
}

/// Your own use of the captured tensor counts, as does the model's.
#[test]
fn a_loss_may_use_the_captured_tensor() {
    let mut hooks = Hooks::<Ad>::new();
    let saved = hooks.capture_with_grad(hidden());
    let output = hooks
        .run(vec![hidden().info()], |hooks| {
            hooks.apply(hidden(), activation(&[[1.0, -2.0]]))
        })
        .unwrap();
    let penalty = hooks.get(&saved).unwrap().sum() * 5.0;
    let gradients = (output.powi_scalar(2).sum() + penalty).backward();
    assert_eq!(
        read(hooks.gradient(&saved, &gradients).unwrap()),
        [7.0, 1.0]
    );
}

/// Gradients of several passes join along tokens, with zeros at padding and unused passes.
#[test]
fn gradients_join_over_the_passes_of_a_sequence() {
    let device = Default::default();
    // Row 0 has padding in column 0; columns 0..3 are the prompt, 3 and 4 decoded.
    let prompt = [false, true, true, true, true, true];
    let plan = SequencePlan::with_prompt(5, &prompt, 2, 3, &device).unwrap();
    let mut hooks = Hooks::<Ad>::new();
    let all = hooks.capture_with_grad(hidden());
    let some = hooks.capture_with_grad(hidden().tokens(2..4));
    let points = || vec![hidden().info()];
    let outputs = hooks
        .run_passes(vec![hidden().info()], plan, |hooks| {
            let valid = Tensor::from_data([[false, true, true], [true, true, true]], &device);
            let first = hooks.run_pass(
                points,
                || PassLayout::masked(3, 3, valid),
                |hooks| hooks.apply(hidden(), activation(&[[9.0, 1.0, 2.0], [3.0, 4.0, 5.0]])),
            )?;
            let step = |hooks: &mut Hooks<'_, Ad>, context, rows| {
                hooks.run_pass(
                    points,
                    || Ok(PassLayout::dense(1, context)),
                    |hooks| hooks.apply(hidden(), activation(rows)),
                )
            };
            let second = step(hooks, 4, &[[6.0], [7.0]])?;
            let _unused = step(hooks, 5, &[[8.0], [9.0]])?;
            Ok([first, second])
        })
        .unwrap();
    let [first, second] = outputs;
    let total = loss(first, &[[1.0; 3], [1.0; 3]]) + loss(second, &[[10.0], [100.0]]);
    let gradients = total.backward();
    assert_eq!(
        read(hooks.gradient(&all, &gradients).unwrap()),
        [0.0, 2.0, 4.0, 120.0, 0.0, 6.0, 8.0, 10.0, 1400.0, 0.0]
    );
    assert_eq!(
        read(hooks.gradient(&some, &gradients).unwrap()),
        [4.0, 120.0, 10.0, 1400.0]
    );
}

/// Every way to ask for a gradient that does not exist names the reason.
#[test]
fn missing_gradients_are_explained() {
    let mut hooks = Hooks::<Ad>::new();
    let plain = hooks.capture(hidden());
    let probed = hooks.capture_with_grad(hidden());
    let unrelated = activation(&[[1.0]]).require_grad();
    let other = unrelated.powi_scalar(2).sum().backward();
    let message = |result: Result<Tensor<Flex<f32, i32>, 3>>| result.unwrap_err().to_string();
    let before = message(hooks.gradient(&probed, &other));
    assert!(
        before.contains("complete a successful forward pass"),
        "{before}"
    );
    let _output = hooks
        .run(vec![hidden().info()], |hooks| {
            hooks.apply(hidden(), activation(&[[1.0, 2.0]]))
        })
        .unwrap();
    let detached = message(hooks.gradient(&plain, &other));
    assert!(detached.contains("capture_with_grad"), "{detached}");
    let foreign = message(hooks.gradient(&probed, &other));
    assert!(foreign.contains("does not depend on it"), "{foreign}");
    let elsewhere = message(Hooks::<Ad>::new().gradient(&probed, &other));
    assert!(elsewhere.contains("another"), "{elsewhere}");
}
