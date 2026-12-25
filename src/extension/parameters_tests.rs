//! Tests of the ownership, the drawing, and the loading of added parameters.

use burn::{
    module::{Module, Param, ParamId, list_param_ids},
    nn::{Linear, LinearConfig},
    record::{BinBytesRecorder, FullPrecisionSettings, Recorder},
    tensor::{
        DType, Tensor,
        backend::{Backend, BackendTypes},
        quantization::QTensorPrimitive,
    },
};

use super::super::{ExtendedModel, LayerStep, TokenLayer, test_support::*};
use crate::{
    Result,
    intervention::Layer,
    models::llama::{
        LlamaForCausalLm, LlamaVariant,
        model::test_support::{B, host, ints, max_gap, tiny_model},
    },
    models::shared::test_support::deterministic_parameters,
};

// Layers under test.

/// Adds `h W` to every state `h`, and `b` when it has a bias.
#[derive(Module, Debug)]
struct Affine<B: Backend> {
    /// The matrix `W`, `[16, 16]`.
    weight: Param<Tensor<B, 2>>,
    /// The bias `b`, `[16]`.
    bias: Option<Param<Tensor<B, 1>>>,
}

impl<B: Backend> Affine<B> {
    /// Builds a layer without a bias.
    const fn new(weight: Param<Tensor<B, 2>>) -> Self {
        Self { weight, bias: None }
    }
}

impl<B: Backend> TokenLayer for Affine<B> {
    /// Any backend.
    type Backend = B;

    /// Computes `h + h W + b`.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        _step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let output = hidden.clone() + hidden.matmul(self.weight.val().unsqueeze());
        Ok(match &self.bias {
            Some(bias) => output + bias.val().unsqueeze(),
            None => output,
        })
    }
}

/// Computes `h + (h R) W` with a rank that differs between layers.
#[derive(Module, Debug)]
struct Factors<B: Backend> {
    /// The matrix `R`, `[16, rank]`.
    read: Linear<B>,
    /// The matrix `W`, `[rank, 16]`.
    write: Linear<B>,
}

impl<B: Backend> Factors<B> {
    /// Leaves the random matrices of a layer with `rank` channels pending.
    fn pending(rank: usize) -> Self {
        let device = Default::default();
        Self {
            read: LinearConfig::new(WIDTH, rank).init(&device),
            write: LinearConfig::new(rank, WIDTH).init(&device),
        }
    }
}

impl<B: Backend> TokenLayer for Factors<B> {
    /// Any backend.
    type Backend = B;

    /// Adds the low-rank product.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        _step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        Ok(hidden.clone() + self.write.forward(self.read.forward(hidden)))
    }
}

/// Puts `layers` behind the first, second, and third block of the seeded tiny model.
fn extended<L: TokenLayer<Backend = B>>(
    layers: impl IntoIterator<Item = L>,
) -> ExtendedModel<B, LlamaForCausalLm<B>, L> {
    let mut model = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 31));
    for (block, layer) in layers.into_iter().enumerate() {
        model
            .insert(Layer::decoder(block).residual_post(), layer)
            .unwrap();
    }
    model
}

/// Requires equal logits but for the rounding of kernels that see the same values elsewhere in memory.
#[track_caller]
fn assert_close(actual: &[f32], expected: &[f32]) {
    let gap = max_gap(actual, expected);
    assert!(gap < 1e-5, "{gap}");
}

/// Passes a record through the bytes that a file would hold.
fn through_bytes<M: Module<B>>(module: M) -> M::Record {
    let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
    let bytes = recorder.record(module.into_record(), ()).unwrap();
    recorder.load(bytes, &Default::default()).unwrap()
}

// Identity.

/// Parameters keep their identifiers unless the model or an earlier layer has them.
#[test]
fn only_copies_get_new_identifiers() {
    let original = tiny_model(LlamaVariant::Llama, 31);
    let copied = original.model.layers[0].self_attn.q_proj.weight.clone();
    let taken = copied.id;
    let own = Affine {
        weight: values(1, [WIDTH, WIDTH]),
        bias: Some(values(2, [WIDTH])),
    };
    let own_ids = list_param_ids(&own);
    let mut model = ExtendedModel::new(original);
    let place = Layer::decoder(1).residual_post();
    for layer in [own.clone(), Affine::new(copied), own] {
        model.insert(place.clone(), layer).unwrap();
    }

    let ids = |index: usize| list_param_ids(&model.layers()[index]);
    assert_eq!(ids(0), own_ids);
    assert!(list_param_ids(model.model()).contains(&taken));
    let mut all = list_param_ids(&model);
    let count = all.len();
    all.sort();
    all.dedup();
    assert_eq!(all.len(), count, "two parameters share an identifier");
    // The copies hold the values of their sources.
    let weight = |index: usize| host(model.layers()[index].weight.val());
    let source = &model.model().model.layers[0].self_attn.q_proj.weight;
    assert_eq!(weight(1), host(source.val()));
    assert_eq!(weight(2), weight(0));
}

/// Two fields of one layer with one identifier still share one, but not with the model.
#[test]
fn ties_inside_a_layer_stay() {
    let mut model = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 31));
    let source = &model.model().model.layers[0].self_attn;
    let (weight, other) = (source.q_proj.weight.clone(), source.o_proj.weight.clone());
    let place = Layer::decoder(1).residual_post();
    let tied = vec![
        Affine::new(weight.clone()),
        Affine::new(other),
        Affine::new(weight),
    ];
    let given = list_param_ids(&tied);
    /// Runs several matrices after each other.
    #[derive(Module, Debug)]
    struct Chain<B: Backend> {
        /// The matrices in order.
        matrices: Vec<Affine<B>>,
    }
    impl<B: Backend> TokenLayer for Chain<B> {
        /// Any backend.
        type Backend = B;

        /// Applies every matrix.
        fn forward(
            &self,
            hidden: Tensor<B, 3>,
            step: &mut LayerStep<'_, '_, B>,
        ) -> Result<Tensor<B, 3>> {
            self.matrices
                .iter()
                .try_fold(hidden, |hidden, layer| layer.forward(hidden, step))
        }
    }
    model.insert(place, Chain { matrices: tied }).unwrap();
    let ids = list_param_ids(&model.layers()[0]);
    assert_eq!(ids[0], ids[2]);
    assert_ne!(ids[0], ids[1]);
    assert!(ids.iter().all(|id| !given.contains(id)));
}

/// Integer and Boolean parameters get identifiers of their own as well.
#[test]
fn every_kind_of_parameter_is_separated() {
    /// Holds one parameter of each kind and returns its input.
    #[derive(Module, Debug)]
    struct Mixed<B: Backend> {
        /// A floating-point parameter.
        float: Param<Tensor<B, 1>>,
        /// An integer parameter.
        integer: Param<Tensor<B, 1, burn::tensor::Int>>,
        /// A Boolean parameter.
        boolean: Param<Tensor<B, 1, burn::tensor::Bool>>,
    }
    impl<B: Backend> TokenLayer for Mixed<B> {
        /// Any backend.
        type Backend = B;

        /// Changes nothing.
        fn forward(
            &self,
            hidden: Tensor<B, 3>,
            _step: &mut LayerStep<'_, '_, B>,
        ) -> Result<Tensor<B, 3>> {
            Ok(hidden)
        }
    }
    let device = Default::default();
    let layer = Mixed::<B> {
        float: values(1, [3]),
        integer: Param::initialized(ParamId::new(), Tensor::from_data([4, 5], &device)),
        boolean: Param::initialized(ParamId::new(), Tensor::from_data([true, false], &device)),
    };
    let model = extended([layer.clone(), layer.clone()]);
    let ids = list_param_ids(&model.layers()[1]);
    assert_eq!(list_param_ids(&model.layers()[0]), list_param_ids(&layer));
    assert!(ids.iter().all(|id| !list_param_ids(&layer).contains(id)));
    let second = &model.layers()[1];
    assert_eq!(
        second.integer.val().into_data(),
        layer.integer.val().into_data()
    );
    assert_eq!(
        second.boolean.val().into_data(),
        layer.boolean.val().into_data()
    );

    // They survive a record too.
    let mut restored = extended([layer.clone(), layer]);
    restored
        .load_layers(through_bytes(model.layers().to_vec()))
        .unwrap();
    assert_eq!(list_param_ids(&restored.layers()[1]), ids);
}

/// A copy of packed weights stays packed.
#[test]
fn packed_weights_stay_packed() {
    let device = Default::default();
    let scheme = <B as BackendTypes>::QuantizedTensorPrimitive::default_scheme();
    let packed = Tensor::<B, 2>::ones([WIDTH, WIDTH], &device).quantize_dynamic(&scheme);
    let dtype = packed.dtype();
    assert!(!dtype.is_float(), "{dtype:?}");
    let mut original = tiny_model(LlamaVariant::Llama, 31);
    original.model.layers[0].self_attn.q_proj.weight = Param::initialized(ParamId::new(), packed);
    let copy = original.model.layers[0].self_attn.q_proj.weight.clone();
    let mut model = ExtendedModel::new(original);
    let place = Layer::decoder(1).residual_post();
    model.insert(place, Affine::new(copy.clone())).unwrap();
    let weight = &model.layers()[0].weight;
    assert_ne!(weight.id, copy.id);
    assert_eq!(weight.val().dtype(), dtype);
}

/// Pending parameters are drawn when the layer joins, so every copy holds the same values.
#[test]
fn pending_parameters_are_drawn_once() {
    let tokens = ints([[3, 17, 8, 25]]);
    let model = extended([Factors::pending(4)]);
    // Neither this copy nor this record has seen a pass.
    let (copy, saved) = (model.clone(), through_bytes(model.layers().to_vec()));
    let expected = logits(&model, tokens.clone());
    assert_close(&logits(&model, tokens.clone()), &expected);
    assert_close(&logits(&copy, tokens.clone()), &expected);
    let mut other = extended([Factors::pending(4)]);
    assert!(max_gap(&logits(&other, tokens.clone()), &expected) > 1e-4);
    other.load_layers(saved).unwrap();
    assert_close(&logits(&other, tokens), &expected);
}

// Training.

#[cfg(feature = "autodiff")]
mod training {
    //! Copied weights train like independent weights of the same values.

    use burn::{
        backend::Autodiff,
        module::{AutodiffModule, ModuleMapper},
        optim::{GradientsParams, Optimizer, SgdConfig},
        tensor::Int,
    };

    use super::*;
    use crate::{
        CausalLmInput, ForwardOptions, architecture::CausalLanguageModel,
        training::validate_trainable_module,
    };

    /// The differentiable test backend.
    type Ad = Autodiff<B>;
    /// The tiny model with matrices of the test's own.
    type Trainable = ExtendedModel<Ad, LlamaForCausalLm<Ad>, Affine<Ad>>;

    /// Makes every parameter trainable.
    struct Unfreeze;

    impl ModuleMapper<Ad> for Unfreeze {
        /// Requires a gradient.
        fn map_float<const D: usize>(
            &mut self,
            param: Param<Tensor<Ad, D>>,
        ) -> Param<Tensor<Ad, D>> {
            param.set_require_grad(true)
        }
    }

    /// Builds the trainable tiny model.
    fn original() -> LlamaForCausalLm<Ad> {
        let model = LlamaForCausalLm::from_inner(tiny_model(LlamaVariant::Llama, 31));
        let model = Module::<Ad>::map(model, &mut Unfreeze);
        assert!(source(&model).is_require_grad());
        model
    }

    /// Returns the first query matrix of a model, `[16, 16]`.
    fn source(model: &LlamaForCausalLm<Ad>) -> &Param<Tensor<Ad, 2>> {
        &model.model.layers[0].self_attn.q_proj.weight
    }

    /// Reads a matrix.
    fn read(weight: &Param<Tensor<Ad, 2>>) -> Vec<f32> {
        host(weight.val().inner())
    }

    /// Puts the matrices behind the last two blocks, where every one of them gets a gradient.
    fn with_matrices(model: LlamaForCausalLm<Ad>, weights: [Param<Tensor<Ad, 2>>; 2]) -> Trainable {
        let mut model = ExtendedModel::new(model);
        for (block, weight) in [1, 2].into_iter().zip(weights) {
            let place = Layer::decoder(block).residual_post();
            model.insert(place, Affine::new(weight)).unwrap();
        }
        model
    }

    /// Takes one step of gradient descent on the mean squared logits.
    fn train(model: Trainable) -> Trainable {
        validate_trainable_module(&model).unwrap();
        let tokens = Tensor::<Ad, 2, Int>::from_data([[3, 17, 8, 25]], &Default::default());
        let output = model
            .forward(CausalLmInput::new(tokens), &ForwardOptions::default())
            .unwrap();
        let loss = output.logits.powi_scalar(2).mean();
        let gradients = GradientsParams::from_grads(loss.backward(), &model);
        SgdConfig::new().init().step(0.5, model, gradients)
    }

    /// Whatever way a weight was copied, it takes its own step and leaves the model's alone.
    #[test]
    fn copied_weights_train_on_their_own() {
        let device = Default::default();
        for frozen in [false, true] {
            let start = || {
                if frozen {
                    original().no_grad()
                } else {
                    original()
                }
            };
            // Weights with the same values that never belonged to the model.
            let before = read(source(&original()));
            let fresh = || {
                let values = burn::tensor::TensorData::new(before.clone(), [WIDTH, WIDTH]);
                Param::from_data(values, &device)
            };
            let expected = train(with_matrices(start(), [fresh(), fresh()]));
            let updated = expected.layers().iter().map(|layer| read(&layer.weight));
            let updated = updated.collect::<Vec<_>>();
            assert!(updated.iter().all(|after| max_gap(after, &before) > 1e-3));

            let donor = original();
            let cloned = source(&donor).clone();
            // This one has a new identifier but the graph node of the model's weight.
            let sharing = |model: &LlamaForCausalLm<Ad>| Param::from_tensor(source(model).val());
            let model = if frozen { donor.no_grad() } else { donor };
            let from_tensor = sharing(&model);
            for weights in [[cloned.clone(), cloned], [from_tensor.clone(), from_tensor]] {
                let trained = train(with_matrices(model.clone(), weights));
                for (layer, expected) in trained.layers().iter().zip(&updated) {
                    let gap = max_gap(&read(&layer.weight), expected);
                    assert!(gap < 1e-6, "frozen: {frozen}, {gap}");
                }
                let actual = read(source(trained.model()));
                let gap = max_gap(&actual, &read(source(expected.model())));
                assert!(gap < 1e-6, "frozen: {frozen}, {gap}");
                assert_eq!(actual == before, frozen);
            }
        }
    }

    /// A copy is as trainable as its source was.
    #[test]
    fn copies_of_frozen_weights_stay_frozen() {
        let model = original();
        let trainable = source(&model).clone();
        let model = model.no_grad();
        let frozen = source(&model).clone();
        let model = with_matrices(model, [trainable, frozen]);
        let trains = |index: usize| model.layers()[index].weight.is_require_grad();
        assert!(trains(0));
        assert!(!trains(1));
    }

    /// Loading keeps a layer trainable, also when its values change their type.
    #[test]
    fn loaded_layers_stay_trainable() {
        let tokens = Tensor::<Ad, 2, Int>::from_data([[3, 17, 8, 25]], &Default::default());
        let weight = || Param::from_data([[0.25_f32; WIDTH]; WIDTH], &Default::default());
        let half = |param: Param<Tensor<Ad, 2>>| {
            Param::from_tensor(param.val().detach().cast(DType::F16).detach())
        };
        let saved = with_matrices(original(), [weight(), weight()]);
        let saved = saved.layers().to_vec().into_record();
        let mut model = with_matrices(original().no_grad(), [half(weight()), weight()]);
        model.load_layers(saved).unwrap();
        assert_eq!(model.layers()[0].weight.val().dtype(), DType::F16);
        let output = model
            .forward(CausalLmInput::new(tokens), &ForwardOptions::default())
            .unwrap();
        let gradients = output.logits.powi_scalar(2).mean().backward();
        assert_eq!(GradientsParams::from_grads(gradients, &model).len(), 2);
    }
}

// Records.

/// The layers of one model compute the same in another after loading them there.
#[test]
fn layers_load_into_the_same_places() {
    let tokens = ints([[3, 17, 8, 25]]);
    let mut model = extend(LlamaVariant::Llama, 17);
    add_everywhere(&mut model);
    let expected = logits(&model, tokens.clone());
    let record = through_bytes(model.layers().to_vec());

    let mut other = extend(LlamaVariant::Llama, 17);
    add_everywhere(&mut other);
    let changed = deterministic_parameters(other.layers().to_vec(), 99);
    other.layers_mut().clone_from_slice(&changed);
    assert!(max_gap(&logits(&other, tokens.clone()), &expected) > 1e-3);
    other.load_layers(record).unwrap();
    assert_close(&logits(&other, tokens), &expected);
    assert_eq!(
        list_param_ids(&other.layers().to_vec()),
        list_param_ids(&model.layers().to_vec())
    );
}

/// A record of the whole extended model restores the model and its layers.
#[test]
fn a_complete_record_restores_model_and_layers() {
    let tokens = ints([[3, 17, 8, 25]]);
    let mut model = extend(LlamaVariant::Qwen3, 18);
    add_everywhere(&mut model);
    let expected = logits(&model, tokens.clone());
    let record = through_bytes(model);

    let mut other = extend(LlamaVariant::Qwen3, 19);
    let added = add_everywhere(&mut other);
    let other = deterministic_parameters(other, 99).load_record(record);
    assert_close(&logits(&other, tokens), &expected);
    assert!(other.layer(added[5]).is_some());
}

/// A record that does not fit is refused with a reason, and the layers stay as they were.
#[test]
fn records_that_do_not_fit_are_refused() {
    let tokens = ints([[3, 17, 8, 25]]);
    let model = extended([Factors::pending(2), Factors::pending(3)]);
    let expected = logits(&model, tokens.clone());
    let record = |ranks: &[usize]| {
        let layers = ranks.iter().map(|&rank| Factors::pending(rank));
        through_bytes(layers.collect::<Vec<_>>())
    };
    for (ranks, reasons) in [
        (
            &[2][..],
            ["holds 1 layers and this model 2", "extension.layers"],
        ),
        (
            &[2, 3, 2],
            ["holds 3 layers and this model 2", "same order"],
        ),
        // The first layer fits; the second does not.
        (
            &[2, 2],
            [
                "decoder.added.1",
                "read.weight has the shape [16, 3] here and [16, 2] in the record",
            ],
        ),
    ] {
        let mut model = model.clone();
        let refused = error(model.load_layers(record(ranks)));
        for reason in reasons {
            assert!(refused.contains(reason), "{refused}");
        }
        assert_close(&logits(&model, tokens.clone()), &expected);
    }

    let biased = || Affine {
        weight: values(1, [WIDTH, WIDTH]),
        bias: Some(values(2, [WIDTH])),
    };
    let mut model = extended([biased()]);
    let without = vec![Affine::<B>::new(values(1, [WIDTH, WIDTH]))];
    let refused = error(model.load_layers(through_bytes(without)));
    assert!(
        refused.contains("the record has no parameter bias"),
        "{refused}"
    );
    assert!(model.layers()[0].bias.is_some());
}

/// One record may fill two places; the second layer then gets identifiers of its own.
#[test]
fn a_record_loaded_twice_gives_two_layers() {
    let tokens = ints([[3, 17, 8, 25]]);
    let trained = extended([Affine::new(values(1, [WIDTH, WIDTH]))]);
    let layer = trained.layers()[0].clone();
    let mut model = extended([
        Affine::new(values(2, [WIDTH, WIDTH])),
        Affine::new(values(3, [WIDTH, WIDTH])),
    ]);
    model
        .load_layers(through_bytes(vec![layer.clone(), layer.clone()]))
        .unwrap();
    let [first, second] = model.layers() else {
        unreachable!("two layers were added");
    };
    assert_eq!(first.weight.id, layer.weight.id);
    assert_ne!(second.weight.id, layer.weight.id);
    let expected = extended([layer.clone(), layer]);
    assert_close(&logits(&model, tokens.clone()), &logits(&expected, tokens));
}

/// A recorder returns F32, and the layer still computes in the type it had.
#[test]
fn loading_keeps_the_precision_of_the_layer() {
    let tokens = ints([[3, 17, 8, 25]]);
    let half = |seed| {
        let weight = values::<B, 2>(seed, [WIDTH, WIDTH]).val().cast(DType::F16);
        Affine::new(Param::from_tensor(weight))
    };
    let model = extended([half(1), half(2)]);
    let mut other = extended([half(3), half(4)]);
    let record = through_bytes(model.layers().to_vec());
    other.load_layers(record).unwrap();
    for layer in other.layers() {
        assert_eq!(layer.weight.val().dtype(), DType::F16);
    }
    assert_close(&logits(&other, tokens.clone()), &logits(&model, tokens));
}
