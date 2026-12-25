//! Dictionaries in cached generation, compared with one pass over the text it produced.

use burn::{module::Param, tensor::DType};
use proptest::prelude::*;

use super::*;
use crate::{
    CausalGenerationRequest, ForwardOptions, GenerationConfig,
    architecture::HookedCausalLanguageModel,
    cache::CacheConfig,
    dictionary::{
        CrossLayerTranscoderConfig, FeatureActivation, InputNormalization, InputPolicy,
        test_support::{Cpu, Reference, assert_close, matrix, tensor, values},
    },
    generation::generate_causal_with_hooks,
    intervention::{Layer, SequencePlan, Stack},
    models::llama::{
        LlamaForCausalLm, LlamaVariant,
        model::test_support::{VOCABULARY, input, ints, mask, tiny_model},
    },
};

/// Residual channels of the model.
const WIDTH: usize = 16;
/// Columns of the prompts.
const PROMPT: usize = 5;
/// Two prompts, the first with two columns of padding.
const TOKENS: [[i64; PROMPT]; 2] = [[0, 0, 21, 4, 13], [8, 30, 7, 11, 5]];
/// Which columns of the prompts hold a token.
const VALID: [[bool; PROMPT]; 2] = [[false, false, true, true, true], [true; PROMPT]];
/// Prompt tokens in scope: all but the first of each row.
const SCOPE: [[bool; PROMPT]; 2] = [
    [false, false, false, true, true],
    [false, true, true, true, true],
];
/// Columns that the model reads; the last generated token is never read.
const COLUMNS: usize = PROMPT + 5;

// The text of a generation.

/// Generates greedily from both prompts until `end` appears, and returns the tokens of each row.
fn generate(
    model: &LlamaForCausalLm<Cpu>,
    chunk: Option<usize>,
    end: Option<u32>,
    hooks: &mut Hooks<'_, Cpu>,
) -> Result<Vec<Vec<u32>>> {
    let request = CausalGenerationRequest {
        prompt: input(ints(TOKENS), Some(mask(VALID)), None),
        cache: CacheConfig::new(2, COLUMNS + 1)?,
        generation: GenerationConfig {
            max_new_tokens: COLUMNS + 1 - PROMPT,
            eos_token_ids: end.into_iter().collect(),
            pad_token_id: end,
            ..GenerationConfig::default()
        },
        prefill_chunk_size: chunk,
        vocabulary_size: VOCABULARY,
    };
    let output = generate_causal_with_hooks(model, request, hooks)?;
    let rows = output.sequences.into_iter();
    Ok(rows.map(|row| row.token_ids).collect())
}

/// Flags of the prompt's columns, continued to the last token that each row reads.
fn extended(prompt: [[bool; PROMPT]; 2], generated: &[Vec<u32>]) -> [[bool; COLUMNS]; 2] {
    core::array::from_fn(|row| {
        core::array::from_fn(|column| match column.checked_sub(PROMPT) {
            None => prompt[row][column],
            Some(index) => index + 1 < generated[row].len(),
        })
    })
}

/// Reads the prompts and their continuations in one stateless pass.
fn read(model: &LlamaForCausalLm<Cpu>, generated: &[Vec<u32>], hooks: &mut Hooks<'_, Cpu>) {
    let text: [[i64; COLUMNS]; 2] = core::array::from_fn(|row| {
        core::array::from_fn(|column| match column.checked_sub(PROMPT) {
            None => TOKENS[row][column],
            Some(index) => generated[row].get(index).map_or(0, |&token| token.into()),
        })
    });
    let input = input(ints(text), Some(mask(extended(VALID, generated))), None);
    model
        .forward_with_hooks(input, &ForwardOptions::default(), hooks)
        .unwrap();
}

// Actions.

/// How an attachment learns which tokens are in scope.
#[derive(Clone, Copy, Debug)]
enum Scope<'a> {
    /// From flags of the prompt, before the generation.
    Prompt,
    /// From flags of every column, once the generated tokens are known.
    Text(
        /// Tokens that each row generated.
        &'a [Vec<u32>],
    ),
}

/// Limits an attachment to [`SCOPE`] in one of the two forms.
fn limited<'d, D: ActivationDictionary<Cpu>>(
    attached: &AttachedDictionary<'d, Cpu, D>,
    scope: Scope<'_>,
) -> AttachedDictionary<'d, Cpu, D> {
    match scope {
        Scope::Prompt => attached.clone().with_prompt_mask(mask(SCOPE)),
        Scope::Text(generated) => attached.clone().with_mask(mask(extended(SCOPE, generated))),
    }
}

/// Checks that a generation with some actions leaves the states of one pass over its text.
///
/// `register` adds the same actions to both. The tolerance is that of the
/// model's own tests of cached hooks.
fn assert_conforms<'h>(
    name: &str,
    model: &LlamaForCausalLm<Cpu>,
    register: impl Fn(&mut Hooks<'h, Cpu>, Scope<'_>),
) {
    // Hidden states at the end of the model, which every action reaches.
    let states = |hooks: &mut Hooks<'h, Cpu>| hooks.capture(Stack::Decoder.final_norm());
    for chunk in [None, Some(2)] {
        let mut hooks = Hooks::new();
        register(&mut hooks, Scope::Prompt);
        let actual = states(&mut hooks);
        let generated = generate(model, chunk, None, &mut hooks).unwrap();

        let mut reference = Hooks::new();
        register(&mut reference, Scope::Text(&generated));
        let expected = states(&mut reference);
        read(model, &generated, &mut reference);
        let expected = values(reference.get(&expected).unwrap());
        assert_close(&values(hooks.get(&actual).unwrap()), &expected, 2e-5);

        let mut plain = Hooks::new();
        let untouched = states(&mut plain);
        read(model, &generated, &mut plain);
        let untouched = values(plain.get(&untouched).unwrap());
        let difference = expected.iter().zip(&untouched).map(|(a, b)| (a - b).abs());
        assert!(difference.fold(0.0, f64::max) > 1e-2, "{name}: no effect");
    }
}

/// An autoencoder and a transcoder that normalize every token by its own statistics.
fn dictionaries() -> (SparseAutoencoder<Cpu>, Transcoder<Cpu>) {
    let reference = |seed, activation| {
        let policy = InputPolicy {
            normalization: InputNormalization::LayerNorm,
            ..InputPolicy::default()
        };
        Reference::new(seed, [WIDTH, 24, WIDTH], activation, policy)
    };
    let autoencoder = reference(820, FeatureActivation::TopK { k: 5 }).autoencoder(DType::F32);
    let transcoder = reference(830, FeatureActivation::Relu).transcoder(DType::F32);
    (autoencoder, transcoder)
}

/// Every action on a dictionary has the effect in a generation that it has on the complete text.
#[test]
fn generation_equals_one_pass_over_the_text() {
    /// Registers one action.
    type Action<D> = for<'d> fn(&AttachedDictionary<'d, Cpu, D>, &mut Hooks<'d, Cpu>) -> Result<()>;
    /// Every kind of action, for any dictionary.
    fn actions<D: ActivationDictionary<Cpu>>() -> [(&'static str, Action<D>); 5] {
        [
            ("replace", |attached, hooks| {
                attached.replace(hooks, &[FeatureEdit::scale(3, 2.0)])
            }),
            ("edit", |attached, hooks| {
                attached.edit(hooks, &[FeatureEdit::set(1, 2.0), FeatureEdit::ablate(4)])
            }),
            ("steer", |attached, hooks| attached.steer(hooks, 7, 1.5)),
            ("zero", |attached, hooks| attached.zero(hooks)),
            ("replace and steer", |attached, hooks| {
                attached.replace(hooks, &[])?;
                attached.steer(hooks, 2, -1.0)
            }),
        ]
    }
    let model = tiny_model(LlamaVariant::Llama, 81);
    let (autoencoder, transcoder) = dictionaries();
    let layer = Layer::decoder(1);
    let sites = [
        ActivationSite::from(layer.residual_post()),
        ActivationSite::residual_mid(layer),
    ];
    for site in sites {
        let attached = AttachedDictionary::new(&autoencoder, site);
        for (name, action) in actions() {
            assert_conforms(name, &model, |hooks, _| action(&attached, hooks).unwrap());
            assert_conforms(name, &model, |hooks, scope| {
                action(&limited(&attached, scope), hooks).unwrap();
            });
        }
    }
    let attached = AttachedDictionary::between(&transcoder, layer.mlp_input(), layer.mlp_output());
    for (name, action) in actions() {
        assert_conforms(name, &model, |hooks, scope| {
            action(&limited(&attached, scope), hooks).unwrap();
        });
    }
}

/// A dictionary that reads a sum of several points sees later-registered edits of its terms in
/// every pass.
#[test]
fn generation_reads_the_final_values_of_every_source() {
    let model = tiny_model(LlamaVariant::Llama, 85);
    let (autoencoder, transcoder) = dictionaries();
    let layer = Layer::decoder(1);
    let mid = ActivationSite::residual_mid(layer);
    let edit_input = |hooks: &mut Hooks<'_, Cpu>| {
        hooks.edit(layer.residual_pre(), |states| states * -2.0);
    };
    let spliced = AttachedDictionary::new(&autoencoder, mid.clone());
    let across = AttachedDictionary::between(&transcoder, mid, layer.mlp_output());
    assert_conforms("sum", &model, |hooks, scope| {
        limited(&spliced, scope).replace(hooks, &[]).unwrap();
        edit_input(hooks);
    });
    assert_conforms("source", &model, |hooks, scope| {
        limited(&across, scope).replace(hooks, &[]).unwrap();
        edit_input(hooks);
    });
    // Either order of registration has the same effect.
    let generated = generate(&model, None, None, &mut Hooks::new()).unwrap();
    let states = |edited_first: bool| {
        let mut hooks = Hooks::new();
        if edited_first {
            edit_input(&mut hooks);
        }
        across.replace(&mut hooks, &[]).unwrap();
        if !edited_first {
            edit_input(&mut hooks);
        }
        let states = hooks.capture(Stack::Decoder.final_norm());
        read(&model, &generated, &mut hooks);
        values(hooks.get(&states).unwrap())
    };
    assert_eq!(states(true), states(false));
}

/// So have the actions of a transcoder that spans all layers, and its captures.
#[test]
fn cross_layer_generation_equals_one_pass_over_the_text() {
    let config = CrossLayerTranscoderConfig {
        width: WIDTH,
        layers: 3,
        features_per_layer: 12,
        activation: FeatureActivation::Relu,
        skip: false,
    };
    let mut transcoder = config.init::<Cpu>(&Default::default()).unwrap();
    for (layer, source) in transcoder.layers.iter_mut().enumerate() {
        let shape = [12, 3 - layer, WIDTH];
        let decoder = matrix(840 + layer as u64, 1, shape.iter().product()).concat();
        source.decoder = Param::from_tensor(tensor(&decoder, shape, DType::F32));
    }
    let sites = (0..3).map(|layer| {
        let layer = Layer::decoder(layer);
        (layer.mlp_input().into(), layer.mlp_output().into())
    });
    let attached = AttachedCrossLayerTranscoder::new(&transcoder, sites.collect()).unwrap();
    let limited = |scope: Scope<'_>| match scope {
        Scope::Prompt => attached.clone().with_prompt_mask(mask(SCOPE)),
        Scope::Text(generated) => attached.clone().with_mask(mask(extended(SCOPE, generated))),
    };
    let edit = LayerFeatureEdit {
        layer: 1,
        edit: FeatureEdit::add(5, 2.0),
    };
    let model = tiny_model(LlamaVariant::Llama, 82);
    assert_conforms("replace", &model, |hooks, scope| {
        limited(scope).replace(hooks, &[edit]).unwrap();
    });
    assert_conforms("edit", &model, |hooks, scope| {
        limited(scope).edit(hooks, &[edit]).unwrap();
    });
    assert_conforms("zero", &model, |hooks, scope| {
        limited(scope).zero(hooks).unwrap();
    });

    let mut hooks = Hooks::new();
    let captured = limited(Scope::Prompt).capture(&mut hooks);
    let generated = generate(&model, None, None, &mut hooks).unwrap();
    let mut reference = Hooks::new();
    let expected = limited(Scope::Text(&generated)).capture(&mut reference);
    read(&model, &generated, &mut reference);
    let mask = mask(extended(SCOPE, &generated));
    // The mask of the complete text says the same as that of the prompt.
    for captured in [captured.clone(), captured.with_mask(mask)] {
        for features in captured.features(&hooks).unwrap() {
            assert_eq!(features.shape(), [2, COLUMNS, 12]);
            assert_eq!(features.included_tokens(), 2 * COLUMNS - 4);
        }
        let statistics = captured.statistics(&hooks).unwrap();
        let expected = expected.statistics(&reference).unwrap();
        for (statistics, expected) in statistics.iter().zip(&expected) {
            assert_eq!(statistics.tokens(), expected.tokens());
            let actual = [statistics.mean_squared_error().unwrap()];
            let expected = [expected.mean_squared_error().unwrap()];
            assert_close(&actual, &expected, 1e-4);
        }
    }
}

/// Captured features of a generation are those of the complete text, also where one row ends early.
#[test]
fn captured_features_cover_the_generated_text() {
    let model = tiny_model(LlamaVariant::Llama, 83);
    let (autoencoder, _) = dictionaries();
    let attached = AttachedDictionary::new(&autoencoder, Layer::decoder(2).residual_pre());
    let complete = generate(&model, None, None, &mut Hooks::new()).unwrap();
    // A token that ends one row before the other.
    let length = |end: u32| {
        complete
            .iter()
            .map(move |row| row.iter().position(|t| *t == end))
    };
    let end = complete.iter().flatten().copied().find(|&end| {
        let lengths = length(end).collect::<Vec<_>>();
        lengths.contains(&None) && lengths.iter().flatten().any(|last| *last < 4)
    });
    let end = end.expect("both rows contain the same tokens; choose another seed");
    for end in [None, Some(end)] {
        let mut hooks = Hooks::new();
        let captured = limited(&attached, Scope::Prompt).capture(&mut hooks);
        let generated = generate(&model, Some(3), end, &mut hooks).unwrap();
        assert_eq!(generated.iter().any(|row| row.len() < 6), end.is_some());
        let captured = captured.with_mask(mask(extended(SCOPE, &generated)));
        let mut reference = Hooks::new();
        let expected = limited(&attached, Scope::Text(&generated)).capture(&mut reference);
        read(&model, &generated, &mut reference);

        let features = captured.features(&hooks).unwrap();
        let expected_features = expected.features(&reference).unwrap();
        assert_eq!(features.shape(), [2, COLUMNS, 24]);
        assert_eq!(
            features.included_tokens(),
            expected_features.included_tokens()
        );
        let dense =
            |features: &SparseFeatures| values(features.to_dense::<Cpu>(&Default::default()));
        assert_close(&dense(&features), &dense(&expected_features), 1e-4);

        let mut statistics = [(); 2].map(|()| ReconstructionStatistics::new());
        captured.record(&hooks, &mut statistics[0]).unwrap();
        expected.record(&reference, &mut statistics[1]).unwrap();
        assert_eq!(statistics[0].tokens(), statistics[1].tokens());
        let [actual, expected] = statistics.map(|one| [one.explained_variance().unwrap()]);
        assert_close(&actual, &expected, 1e-4);
    }
}

/// Masks that do not belong to the captured or changed columns are errors.
#[test]
fn masks_of_other_columns_are_refused() {
    let model = tiny_model(LlamaVariant::Llama, 84);
    let (autoencoder, _) = dictionaries();
    let attached = AttachedDictionary::new(&autoencoder, Layer::decoder(0).residual_post());
    let mut hooks = Hooks::new();
    let captured = limited(&attached, Scope::Prompt).capture(&mut hooks);

    // A text that ends before the prompt does.
    let shorter = input(ints([[3, 4, 5], [6, 7, 8]]), None, None);
    model
        .forward_with_hooks(shorter, &ForwardOptions::default(), &mut hooks)
        .unwrap();
    let error = captured.features(&hooks).unwrap_err().to_string();
    assert!(error.contains("dictionary.token_mask"), "{error}");

    // Activations of a prompt that was cached without hooks do not exist.
    let points = model.cached_activation_points().unwrap();
    let plan = SequencePlan::new(COLUMNS).after(PROMPT);
    let error = hooks
        .run_passes(points.clone(), plan.clone(), |_| Ok(()))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("cached before the first hooked pass"),
        "{error}"
    );
    let mut unlimited = Hooks::new();
    let _ = attached.capture(&mut unlimited);
    unlimited.run_passes(points, plan, |_| Ok(())).unwrap();

    // The mask of one model call does not fit the next one.
    let mut hooks = Hooks::new();
    let attached = attached.with_mask(mask(SCOPE));
    attached.steer(&mut hooks, 1, 1.0).unwrap();
    let error = generate(&model, None, None, &mut hooks)
        .unwrap_err()
        .to_string();
    assert!(error.contains("dictionary.token_mask"), "{error}");
}

// Scopes.

/// Prompt masks keep their columns, and later columns are in scope.
#[test]
fn prompt_masks_are_extended_by_later_columns() {
    let scope = TokenScope::Prompt(mask::<2, 3>([[false, true, true], [true, false, true]]));
    let flags = |columns: Range<usize>| {
        scope.mask(&columns).map(|mask| {
            let mask = mask.as_tensor().clone().int();
            (
                mask.dims(),
                mask.into_data().iter::<i64>().collect::<Vec<_>>(),
            )
        })
    };
    assert_eq!(flags(0..3), Some(([2, 3], vec![0, 1, 1, 1, 0, 1])));
    assert_eq!(flags(1..2), Some(([2, 1], vec![1, 0])));
    assert_eq!(flags(1..5), Some(([2, 4], vec![1, 1, 1, 1, 0, 1, 1, 1])));
    assert_eq!(flags(3..4), None);
    assert!(TokenScope::<Cpu>::All.mask(&(0..9)).is_none());
}

proptest! {
    /// Every column belongs either to the prompt or to the generated text.
    #[test]
    fn columns_split_at_the_end_of_the_prompt(
        start in 0_usize..20,
        length in 0_usize..20,
        prompt in 0_usize..20,
    ) {
        let columns = start..start + length;
        let (held, later) = split_columns(&columns, prompt);
        prop_assert_eq!(held.len(), columns.clone().filter(|column| *column < prompt).count());
        prop_assert_eq!(later, columns.clone().filter(|column| *column >= prompt).count());
        prop_assert!(held.end <= prompt && (held.is_empty() || held.start == columns.start));
    }
}
