//! Checks that every candidate mixer builds, runs, and changes when it is trained.

use super::*;

/// Each candidate is still near chance after three updates, and the updates change its loss.
#[test]
fn every_mixer_trains_for_a_few_steps() {
    for (name, mixer) in mixers() {
        let (parameters, losses) = train(decoder(mixer), &[1, 3]).unwrap();
        let [first, last] = losses[..] else {
            panic!("{name}: {losses:?}")
        };
        assert!(parameters > 2 * VOCABULARY * WIDTH, "{name}: {parameters}");
        assert!(
            (last - (VOCABULARY as f32).ln()).abs() < 0.5,
            "{name}: {last}"
        );
        assert_ne!(first, last, "{name}: two updates changed nothing");
    }
}
