//! Checks that every candidate mixer builds, runs, and receives gradients.

use super::*;

/// Three updates of each candidate give a finite loss near chance and a nonempty model.
#[test]
fn every_mixer_trains_for_a_few_steps() {
    for (name, mixer) in mixers() {
        let (parameters, losses) = train(decoder(mixer), &[3]).unwrap();
        let [loss] = losses[..] else {
            panic!("{name}: {losses:?}")
        };
        assert!(parameters > 2 * VOCABULARY * WIDTH, "{name}: {parameters}");
        assert!(
            (loss - (VOCABULARY as f32).ln()).abs() < 0.5,
            "{name}: {loss}"
        );
    }
}
