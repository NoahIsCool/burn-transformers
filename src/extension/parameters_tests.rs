//! Tests of the ownership, the drawing, and the loading of added parameters.

use burn::{
    module::{Module, Param, ParamId, list_param_ids},
    nn::{Linear, LinearConfig, LinearLayout},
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
    intervention::{Layer, Stack},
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
        Self::stored(rank, LinearLayout::Row)
    }

    /// Stores the matrices transposed, as the attentions and MLPs of this crate do.
    #[cfg(feature = "autodiff")]
    fn in_columns(rank: usize) -> Self {
        Self::stored(rank, LinearLayout::Col)
    }

    /// Leaves random matrices in a layout pending.
    fn stored(rank: usize, layout: LinearLayout) -> Self {
        let matrix = |from, to| {
            LinearConfig::new(from, to)
                .with_layout(layout)
                .init(&Default::default())
        };
        Self {
            read: matrix(WIDTH, rank),
            write: matrix(rank, WIDTH),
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

/// A layer that takes the place of another keeps its parameters unless they are taken.
///
/// Those of the old layer are free. An optimizer keeps its state by identifier, so it goes
/// on when a changed copy of a layer takes the place of the layer in a training.
#[test]
fn an_exchanged_layer_shares_no_parameter() {
    let weight = |seed| values(seed, [WIDTH, WIDTH]);
    let mut model = extended([Affine::new(weight(1)), Affine::new(weight(2))]);
    let first = Stack::Decoder.added(0);
    let ids = |model: &ExtendedModel<B, LlamaForCausalLm<B>, Affine<B>>| {
        [0, 1].map(|index| model.layers()[index].weight.id)
    };
    let before = ids(&model);

    let mut changed = model.layers()[0].clone();
    changed.bias = Some(values(3, [WIDTH]));
    model.set_layer(first, changed).unwrap();
    assert!(model.layers()[0].bias.is_some());
    assert_eq!(ids(&model), before);

    let other = model.layers()[1].clone();
    model.set_layer(first, other).unwrap();
    let after = ids(&model);
    assert!(!before.contains(&after[0]));
    assert_eq!(after[1], before[1]);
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
///
/// Loading passes over them on its way to the floating-point parameters behind them, whose
/// types it restores.
#[test]
fn every_kind_of_parameter_is_separated() {
    /// Holds parameters of every kind and returns its input.
    #[derive(Module, Debug)]
    struct Mixed<B: Backend> {
        /// An integer parameter.
        integer: Param<Tensor<B, 1, burn::tensor::Int>>,
        /// A floating-point parameter behind it.
        second: Param<Tensor<B, 1>>,
        /// A Boolean parameter.
        boolean: Param<Tensor<B, 1, burn::tensor::Bool>>,
        /// A floating-point parameter behind that.
        last: Param<Tensor<B, 1>>,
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
    let half = |seed| Param::from_tensor(values::<B, 1>(seed, [3]).val().cast(DType::F16));
    let layer = Mixed::<B> {
        integer: Param::initialized(ParamId::new(), Tensor::from_data([4, 5], &device)),
        second: half(1),
        boolean: Param::initialized(ParamId::new(), Tensor::from_data([true, false], &device)),
        last: half(2),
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
    let restored = &restored.layers()[1];
    assert_eq!(list_param_ids(restored), ids);
    for (name, float) in [("second", &restored.second), ("last", &restored.last)] {
        assert_eq!(float.val().dtype(), DType::F16, "{name}");
    }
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

    /// A copy that takes the place of an added layer trains like one that was added.
    ///
    /// Assigning it would give the model the updates. The check before training says so.
    #[test]
    fn exchanged_layers_train_on_their_own() {
        let donor = original();
        let before = read(source(&donor));
        let copy = source(&donor).clone();
        let model = donor.no_grad();
        let weight = |seed| values(seed, [WIDTH, WIDTH]);
        let expected = train(with_matrices(model.clone(), [copy.clone(), weight(2)]));

        let mut exchanged = with_matrices(model, [weight(1), weight(2)]);
        let mut assigned = exchanged.clone();
        assigned.layers_mut()[0] = Affine::new(copy.clone());
        let reported = error(validate_trainable_module(&assigned));
        assert!(reported.contains("duplicate parameter"), "{reported}");

        let address = Stack::Decoder.added(0);
        exchanged.set_layer(address, Affine::new(copy)).unwrap();
        let trained = train(exchanged);
        assert_eq!(read(source(trained.model())), before, "the model is frozen");
        for (actual, expected) in trained.layers().iter().zip(expected.layers()) {
            let gap = max_gap(&read(&actual.weight), &read(&expected.weight));
            assert!(gap < 1e-6, "{gap}");
        }
        assert!(max_gap(&read(&trained.layers()[0].weight), &before) > 1e-3);
    }

    /// A model that takes over the weight of an added layer does not take over its training.
    #[test]
    fn a_model_may_get_the_weight_of_a_layer() {
        let weight = |seed| values(seed, [WIDTH, WIDTH]);
        let model = with_matrices(original(), [weight(1), weight(2)]);
        let taken = model.layers()[0].weight.clone();
        let kept = model.layers()[1].weight.id;
        let model = model.map_model(|mut model| {
            model.model.layers[0].self_attn.q_proj.weight = taken.clone();
            model.no_grad()
        });
        let [first, second] = [0, 1].map(|index| model.layers()[index].weight.id);
        assert_ne!(first, taken.id);
        assert_eq!(
            second, kept,
            "only a shared parameter needs a new identifier"
        );
        assert_eq!(read(&model.layers()[0].weight), read(&taken));
        let trained = train(model);
        assert_eq!(read(source(trained.model())), read(&taken));
        assert!(max_gap(&read(&trained.layers()[0].weight), &read(&taken)) > 1e-3);
    }

    /// Freezing the model after the backward pass takes no gradient from the layers.
    #[test]
    fn the_model_may_change_before_the_optimizer_steps() {
        let weight = |seed| values(seed, [WIDTH, WIDTH]);
        let model = with_matrices(original(), [weight(1), weight(2)]);
        let tokens = Tensor::<Ad, 2, Int>::from_data([[3, 17, 8, 25]], &Default::default());
        let output = model
            .forward(CausalLmInput::new(tokens), &ForwardOptions::default())
            .unwrap();
        let gradients = output.logits.powi_scalar(2).mean().backward();
        let model = model.map_model(Module::no_grad);
        assert_eq!(GradientsParams::from_grads(gradients, &model).len(), 2);
    }

    /// The model that `valid()` returns forgets that it stores a matrix transposed.
    ///
    /// The record of the model that trains fits every model with the same layers. The
    /// record of the other one does not, nor does the other one take this record.
    #[test]
    fn records_of_the_inner_model_are_refused_with_the_reason() {
        /// Writes the layers of a model into the bytes of a file.
        fn save<B: Backend>(model: &ExtendedModel<B, LlamaForCausalLm<B>, Factors<B>>) -> Vec<u8> {
            let record = model.layers().to_vec().into_record();
            let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
            Recorder::<B>::record(&recorder, record, ()).unwrap()
        }
        /// Loads the bytes into the layers of a model.
        fn load<B: Backend>(
            model: &mut ExtendedModel<B, LlamaForCausalLm<B>, Factors<B>>,
            bytes: Vec<u8>,
        ) -> Result<()> {
            let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
            let record = Recorder::<B>::load(&recorder, bytes, &Default::default());
            model.load_layers(record.unwrap())
        }
        let place = Layer::decoder(1).residual_post();
        let mut training = ExtendedModel::new(original());
        training
            .insert(place.clone(), Factors::in_columns(4))
            .unwrap();
        let tokens = Tensor::<Ad, 2, Int>::from_data([[3, 17, 8, 25]], &Default::default());
        let expected = training
            .forward(CausalLmInput::new(tokens), &ForwardOptions::default())
            .unwrap();
        let expected = host(expected.logits.inner());

        let mut restored = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 31));
        restored.insert(place, Factors::in_columns(4)).unwrap();
        load(&mut restored, save(&training)).unwrap();
        assert_close(&logits(&restored, ints([[3, 17, 8, 25]])), &expected);

        let mut inner = training.valid();
        let (outer_record, inner_record) = (save(&training), save(&inner));
        for refused in [
            load(&mut inner, outer_record),
            load(&mut training, inner_record.clone()),
            load(&mut restored, inner_record),
        ] {
            let refused = error(refused);
            for part in ["read.weight has the shape", "transpose", "valid()"] {
                assert!(refused.contains(part), "{refused}");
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
                "read.weight has the shape [16, 3] here and [16, 2] in the record; add the same layers",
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

/// The error names the parameter that the record lacks, not the next one of its shape.
#[test]
fn a_missing_parameter_is_named() {
    /// Holds two parameters that it may do without, and returns its input.
    #[derive(Module, Debug)]
    struct Pair<B: Backend> {
        /// The first.
        first: Option<Param<Tensor<B, 1>>>,
        /// The second.
        second: Option<Param<Tensor<B, 1>>>,
    }
    impl<B: Backend> TokenLayer for Pair<B> {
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
    let pair = |first: bool, second: bool| Pair::<B> {
        first: first.then(|| values(1, [3])),
        second: second.then(|| values(2, [3])),
    };
    let mut model = extended([pair(true, true)]);
    for (saved, missing) in [(pair(false, true), "first"), (pair(true, false), "second")] {
        let refused = error(model.load_layers(through_bytes(vec![saved])));
        let expected = format!("the record has no parameter {missing};");
        assert!(refused.contains(&expected), "{refused}");
    }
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

/// Two layers that were saved with one weight of the model each get a weight of their own.
#[test]
fn loaded_copies_of_one_weight_are_separated() {
    let mut model = extended([
        Affine::new(values(2, [WIDTH, WIDTH])),
        Affine::new(values(3, [WIDTH, WIDTH])),
    ]);
    // These copies never joined a model, so they still have the identifier of the original.
    let weight = &model.model().model.layers[0].self_attn.q_proj.weight;
    let (id, saved) = (weight.id, vec![Affine::new(weight.clone()); 2]);
    model.load_layers(through_bytes(saved)).unwrap();
    let [first, second] = [0, 1].map(|index| model.layers()[index].weight.id);
    assert_ne!(first, second);
    assert!(![first, second].contains(&id));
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
