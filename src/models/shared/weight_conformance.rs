//! Checks that the parameters a model returns explain the activations of one run.
//!
//! [`ModelWeights`] and the activation points describe one computation from two sides.
//! Every family therefore runs a small model once, captures all points of its catalog,
//! and has this module recompute them from the parameters alone:
//!
//! | Recomputed | From |
//! |---|---|
//! | the embedding | the rows of the embedding and the position matrix |
//! | the input of every branch | the residual stream and the norm in front of the branch |
//! | values, gates and head outputs | the matrices and biases of every head |
//! | neurons and MLP outputs | the matrices and biases of every neuron |
//! | the outputs of sparse layers | each expert's matrices and the router's |
//! | the residual stream after every branch | the sum of the branches, with the norms after them |
//! | the logits | the last residual state, and the sum over its parts |
//! | a logit lens after any number of blocks | the state that a staged run reached |
//!
//! A family that mixes up two matrices, leaves out a bias or a factor, or names another
//! block's norm fails. Matrices alone do not give queries and keys, which are also
//! rotated, so these are compared at the first token, which a rotation leaves as it is.
//!
//! Models get [`varied_parameters`]: with the unit norms and zero biases of a fresh
//! model, many of these mistakes would change nothing.

use burn::{
    module::{Module, ModuleMapper, Param},
    tensor::{
        DType, ElementConversion, IndexingUpdateOp, Int, Tensor, TensorData, activation,
        backend::Backend,
    },
};

use super::test_support::deterministic_parameters;
use crate::{
    CausalLmInput, CausalLmOutput, Error, ForwardOptions, LogitsSelection, Result,
    architecture::{HookedModel, ModelWeights, StagedModel},
    feed_forward::MlpWeights,
    intervention::{AttentionPoints, Component, DynamicCapture, Hooks, Layer, Part, Point, Stack},
};

/// Chooses experts for the input `[batch, token, channel]` of a sparse layer.
///
/// Returns their numbers and their mixture weights, both `[batch, token, slot]`.
type Route<'a, B> = Box<dyn Fn(Layer, Tensor<B, 3>) -> (Tensor<B, 3, Int>, Tensor<B, 3>) + 'a>;

/// Value of an expert's neurons for the content of a gated unit and its gate, if it has one.
type Unit<B> = fn(Tensor<B, 2>, Option<Tensor<B, 2>>) -> Tensor<B, 2>;

/// What the checks have to know about a family besides its parameters.
pub(crate) struct Anatomy<'a, B: Backend> {
    /// Blocks whose attention has heads with matrices.
    pub(crate) heads: Vec<usize>,
    /// Blocks with one MLP.
    pub(crate) mlps: Vec<usize>,
    /// Blocks with experts.
    pub(crate) experts: Vec<usize>,
    /// Whether both branches of a block read the same residual state.
    pub(crate) parallel: bool,
    /// Whether queries and keys pass a norm of their own, which no matrix contains.
    pub(crate) query_key_norm: bool,
    /// Factor that the family's rotation applies to queries and keys at every position.
    pub(crate) rotation_scale: f64,
    /// Nonlinearity of the experts.
    pub(crate) unit: Unit<B>,
    /// The routing of a sparse block.
    pub(crate) route: Route<'a, B>,
}

impl<B: Backend> Anatomy<'_, B> {
    /// Describes `blocks` sequential blocks with attention heads and one MLP each.
    pub(crate) fn dense(blocks: usize) -> Self {
        Self {
            heads: (0..blocks).collect(),
            mlps: (0..blocks).collect(),
            experts: Vec::new(),
            parallel: false,
            query_key_norm: false,
            rotation_scale: 1.0,
            unit: |content, gate| activation::silu(gate.expect("a gated unit")) * content,
            route: Box::new(|layer, _| panic!("{layer} has experts, but the test has no route")),
        }
    }
}

/// Gives a model parameters without any trivial value.
///
/// Matrices are those of [`deterministic_parameters`]. Vectors, among them the scales of
/// norms and all biases, are moved by up to 0.3, so that none is one or zero throughout.
pub(crate) fn varied_parameters<B: Backend, M: Module<B>>(model: M, seed: u64) -> M {
    deterministic_parameters(model, seed).map(&mut VariedVectors { drawn: seed })
}

/// Moves every vector away from its constant initial value.
struct VariedVectors {
    /// Position in the sequence of offsets, which starts at the seed.
    drawn: u64,
}

impl<B: Backend> ModuleMapper<B> for VariedVectors {
    /// Adds a deterministic offset in `[-0.3, 0.3)` to every element of a vector.
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        if D != 1 {
            return param;
        }
        param.map(|vector| {
            let shape = vector.dims();
            let offsets = (0..shape.iter().product())
                .map(|_| {
                    self.drawn += 1;
                    // Multiples of the golden ratio fill the unit interval evenly.
                    let unit = (self.drawn as f64 * 0.618_033_988_749_894_9).fract();
                    (0.6 * unit - 0.3) as f32
                })
                .collect::<Vec<_>>();
            let offsets = TensorData::new(offsets, shape);
            vector.clone() + Tensor::from_data(offsets, (&vector.device(), vector.dtype()))
        })
    }
}

/// Every activation and the logits of one run.
pub(crate) struct Run<B: Backend> {
    /// One capture for each point of the catalog.
    captures: Vec<DynamicCapture>,
    /// The hooks that hold the captured tensors.
    hooks: Hooks<'static, B>,
    /// Logits of every token, `[batch, token, vocabulary]`.
    logits: Tensor<B, 3>,
}

impl<B: Backend> Run<B> {
    /// Runs a model without padding and captures its whole catalog.
    ///
    /// `logits` picks the logits out of the model's output.
    pub(crate) fn of<M: HookedModel<B>>(
        model: &M,
        input: M::Input,
        logits: impl FnOnce(M::Output) -> Tensor<B, 3>,
    ) -> Self {
        let mut hooks = Hooks::new();
        let captures = model
            .activation_points()
            .expect("a model with hooks has a catalog")
            .into_iter()
            .map(|point| hooks.capture_dynamic(point))
            .collect();
        let options = ForwardOptions {
            logits: LogitsSelection::All,
            ..ForwardOptions::default()
        };
        let output = model
            .forward_with_hooks(input, &options, &mut hooks)
            .expect("the run succeeds");
        Self {
            captures,
            hooks,
            logits: logits(output),
        }
    }

    /// Returns the activation at `point`, or `None` if the catalog does not list it.
    pub(crate) fn read<const D: usize>(&self, point: Point<D>) -> Option<Tensor<B, D>> {
        let same = |capture: &&DynamicCapture| capture.point() == &point.info();
        let capture = self.captures.iter().find(same)?;
        let activation = self.hooks.get_dynamic(capture).expect("a finished capture");
        let shape: [usize; D] = activation.shape.try_into().expect("the point's rank");
        Some(activation.values.reshape(shape))
    }

    /// Returns the activation at a `point` that the catalog has to list.
    pub(crate) fn get<const D: usize>(&self, point: Point<D>) -> Tensor<B, D> {
        let name = point.info().name;
        self.read(point)
            .unwrap_or_else(|| panic!("the catalog does not list {name}"))
    }
}

/// Checks the parameters of a decoder-only model on two short texts without padding.
///
/// The vocabulary needs at least twelve tokens.
pub(crate) fn assert_causal_weights_explain<B, M>(model: &M, anatomy: &Anatomy<'_, B>)
where
    B: Backend,
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>>
        + StagedModel<B>
        + ModelWeights<B>,
{
    let ids = Tensor::<B, 2, Int>::from_ints([[3, 7, 1, 11], [9, 2, 10, 4]], &Default::default());
    let input = CausalLmInput::new(ids.clone());
    let run = Run::of(model, input.clone(), |output| output.logits);
    let parts = assert_stack_weights_explain(model, Stack::Decoder, &ids, &run, None, anatomy);
    assert_readout_explains(model, &run, parts);
    assert_prefixes_read_out(model, &input, &run.logits);
    let layer = Layer::encoder(0);
    assert_refused(model, layer, "the model has no encoder");
    for result in [
        model.embedding_matrix(Stack::Encoder).map(|_| ()),
        model.position_matrix(Stack::Encoder).map(|_| ()),
        model.final_norm(Stack::Encoder).map(|_| ()),
    ] {
        // Only a model with learned positions has to look at the stack for them.
        if let Err(error) = result {
            assert!(error.to_string().contains("no encoder"), "{error}");
        }
    }
    assert!(model.embedding_matrix(Stack::Encoder).is_err());
    assert!(model.final_norm(Stack::Encoder).is_err());
}

/// Checks that a staged run can be read out after any number of blocks.
///
/// The state is normalized by the stage and by the readout, and both must agree. After
/// all blocks the result is the model's `logits`.
fn assert_prefixes_read_out<B: Backend, M: StagedModel<B> + ModelWeights<B>>(
    model: &M,
    input: &CausalLmInput<B>,
    logits: &Tensor<B, 3>,
) {
    let readout = model.readout().expect("a vocabulary head");
    let depth = model.num_layers();
    for blocks in 0..=depth {
        let state = model.embed(input.clone()).expect("an embedding");
        let state = model.run_layers(state, 0..blocks).expect("a prefix");
        let lens = readout.logit_lens(state.hidden.clone()).expect("a lens");
        let state = model.normalize(state).expect("a raw state");
        let read = readout.unembed(state.hidden.clone()).expect("logits");
        let name = format!("the logits after {blocks} of {depth} blocks");
        assert_same(&name, read.clone(), lens);
        if blocks == depth {
            assert_same(&name, read, logits.clone());
        }
        assert!(model.normalize(state.clone()).is_err(), "normalized twice");
        assert!(model.run_layers(state, blocks..depth).is_err(), "not raw");
    }
}

/// Checks everything but the logits for one stack, and returns the parts of its last residual.
///
/// `ids` are the stack's tokens and `source` the states that its cross attention reads.
/// The parts are the embedding and what each block added.
pub(crate) fn assert_stack_weights_explain<B: Backend, M: ModelWeights<B>>(
    model: &M,
    stack: Stack,
    ids: &Tensor<B, 2, Int>,
    run: &Run<B>,
    source: Option<&Tensor<B, 3>>,
    anatomy: &Anatomy<'_, B>,
) -> Vec<Tensor<B, 3>> {
    let mut state = run.get(stack.embedding());
    assert_same("the embedding", embed(model, stack, ids), state.clone());
    let mut parts = vec![state.clone()];
    let mut blocks = 0;
    while let Some(entering) = run.read(stack.layer(blocks).residual_pre()) {
        let layer = stack.layer(blocks);
        assert_close(&format!("the state entering {layer}"), state, &entering);
        let block = Block {
            model,
            layer,
            run,
            source,
            anatomy,
        };
        let leaving = run.get(layer.residual_post());
        assert_close(
            &format!("the state leaving {layer}"),
            block.recompute(entering.clone()),
            &leaving,
        );
        parts.push(leaving.clone() - entering);
        state = leaving;
        blocks += 1;
    }
    assert!(blocks > 0, "the catalog lists no block of {stack:?}");
    let normalized = match model.final_norm(stack).expect("the final norm") {
        Some(norm) => {
            if let Some(divisor) = run.read(stack.final_norm_scale()) {
                assert_close("the final divisor", norm.divisor(state.clone()), &divisor);
            }
            norm.forward(state)
        }
        None => state,
    };
    assert_same("the final state", normalized, run.get(stack.final_norm()));
    let unknown = format!("the stack has {blocks} blocks");
    assert_refused(model, stack.layer(blocks), &unknown);
    assert_refused(model, stack.added(0), "is an added layer");
    parts
}

/// Looks tokens and positions up in the matrices that a model returns.
fn embed<B: Backend, M: ModelWeights<B>>(
    model: &M,
    stack: Stack,
    ids: &Tensor<B, 2, Int>,
) -> Tensor<B, 3> {
    let [batch, tokens] = ids.dims();
    let rows = |matrix: Tensor<B, 2>, ids: Tensor<B, 1, Int>| {
        let [_, channels] = matrix.dims();
        matrix.select(0, ids).reshape([batch, tokens, channels])
    };
    let table = model.embedding_matrix(stack).expect("the embedding matrix");
    let embedded = rows(table, ids.clone().reshape([batch * tokens]));
    match model.position_matrix(stack).expect("the position matrix") {
        Some(table) => {
            let positions = Tensor::arange(0..tokens as i64, &ids.device()).repeat_dim(0, batch);
            embedded + rows(table, positions)
        }
        None => embedded,
    }
}

/// One block of a recorded run.
struct Block<'c, 'a, B: Backend, M> {
    /// The model whose parameters are checked.
    model: &'c M,
    /// Address of the block.
    layer: Layer,
    /// The recorded activations.
    run: &'c Run<B>,
    /// States that a cross attention reads.
    source: Option<&'c Tensor<B, 3>>,
    /// What the family has in which block.
    anatomy: &'c Anatomy<'a, B>,
}

impl<B: Backend, M: ModelWeights<B>> Block<'_, '_, B, M> {
    /// Checks every branch and returns the residual stream after the block.
    fn recompute(&self, entering: Tensor<B, 3>) -> Tensor<B, 3> {
        let layer = self.layer;
        let whole = self.model.norms(layer.block()).expect("the block exists");
        assert!(
            whole.input.is_none() && whole.output.is_none() && whole.sum.is_none(),
            "norms belong to a branch, not to {layer}"
        );
        let mut state = entering.clone();
        // What a branch leaves behind; after the last one, that is the output of the block.
        let branches = [
            (layer.attention(), Some(layer.residual_mid())),
            (layer.cross(), Some(layer.residual_mid_cross())),
            (layer.mlp(), None),
        ];
        for (branch, sum) in branches {
            let reads = if self.anatomy.parallel {
                entering.clone()
            } else {
                state.clone()
            };
            state = self.add_branch(branch, reads, state);
            if let Some(sum) = sum.and_then(|point| self.run.read(point)) {
                assert_close(&format!("the state after {branch}"), state.clone(), &sum);
            }
        }
        state
    }

    /// Checks one branch and returns the residual stream after it.
    ///
    /// `reads` is the state in front of the branch's norm, and `state` the one that the
    /// branch is added to.
    fn add_branch(
        &self,
        branch: Component,
        reads: Tensor<B, 3>,
        state: Tensor<B, 3>,
    ) -> Tensor<B, 3> {
        let run = self.run;
        let Some(input) = run.read(branch.input()) else {
            self.assert_absent(branch);
            return state;
        };
        let norms = self.model.norms(branch).expect("the norms of a branch");
        assert!(
            norms.input.is_none() || norms.sum.is_none(),
            "{branch} has a norm before and one after the addition"
        );
        // The divisors before the branch, or those of the sum after it.
        let divisor = branch.norm_scale().and_then(|point| run.read(point));
        let expected = match norms.input {
            Some(norm) => {
                if let Some(divisor) = &divisor {
                    let name = format!("the divisor before {branch}");
                    assert_close(&name, norm.divisor(reads.clone()), divisor);
                }
                norm.forward(reads)
            }
            None => reads,
        };
        assert_close(&format!("the input of {branch}"), expected, &input);

        let computed = match branch.part() {
            Part::Attention => self.attention(self.layer.self_attention(), &input, &input),
            Part::CrossAttention => {
                let source = self.source.expect("the states a cross attention reads");
                self.attention(self.layer.cross_attention(), &input, source)
            }
            Part::Mlp => Some(self.mlp(&input)),
            Part::Block => unreachable!("a block is no branch"),
        };
        let output = run.get(branch.output());
        let normalize = |computed: Tensor<B, 3>| match norms.output {
            Some(norm) => norm.forward(computed),
            None => computed,
        };
        let inner = branch.post_norm_scale().and_then(|point| run.read(point));
        // A family that does not emit the divisor of its output norm emits the branch's
        // output before that norm.
        let written = if norms.output.is_some() && inner.is_none() {
            if let Some(computed) = computed {
                assert_close(&format!("the output of {branch}"), computed, &output);
            }
            normalize(output)
        } else {
            if let Some(computed) = computed {
                if let (Some(norm), Some(divisor)) = (norms.output, inner) {
                    let name = format!("the divisor after {branch}");
                    assert_close(&name, norm.divisor(computed.clone()), &divisor);
                }
                let name = format!("the output of {branch}");
                assert_close(&name, normalize(computed), &output);
            }
            output
        };
        let sum = state + written;
        match norms.sum {
            Some(norm) => {
                if let Some(divisor) = divisor {
                    let name = format!("the divisor of the sum after {branch}");
                    assert_close(&name, norm.divisor(sum.clone()), &divisor);
                }
                norm.forward(sum)
            }
            None => sum,
        }
    }

    /// Checks that the model returns no parameters for a branch that its catalog does not have.
    fn assert_absent(&self, branch: Component) {
        let (model, layer) = (self.model, self.layer);
        assert!(model.norms(branch).is_err(), "{branch} has norms");
        let points = match branch.part() {
            Part::Attention => layer.self_attention(),
            Part::CrossAttention => layer.cross_attention(),
            Part::Mlp => {
                assert!(model.mlp_weights(layer).is_err(), "{layer} has an MLP");
                assert!(model.experts(layer).is_err(), "{layer} has experts");
                return;
            }
            Part::Block => unreachable!("a block is no branch"),
        };
        assert!(model.attention_weights(points).is_err(), "{branch} exists");
    }

    /// Checks the matrices of all heads and returns the sum of what they write.
    ///
    /// `source` holds the states that keys and values are made of. Returns `None` for a
    /// mixer without heads or matrices, which the model has to refuse.
    fn attention(
        &self,
        points: AttentionPoints,
        input: &Tensor<B, 3>,
        source: &Tensor<B, 3>,
    ) -> Option<Tensor<B, 3>> {
        let layer = self.layer;
        let weights = self.model.attention_weights(points);
        if !self.anatomy.heads.contains(&layer.index()) {
            let error = weights.expect_err("a mixer without heads has no matrices");
            assert!(error.to_string().contains(&layer.to_string()), "{error}");
            return None;
        }
        let weights = weights.expect("the matrices of all heads");
        let run = self.run;
        let value = per_head(source, weights.value, weights.value_bias);
        assert_close(
            &format!("values of {layer}"),
            value,
            &run.get(points.value()),
        );
        if !self.anatomy.query_key_norm {
            let query = per_head(input, weights.query, weights.query_bias);
            let key = per_head(source, weights.key, weights.key_bias);
            for (name, expected, point) in [
                ("queries", query, points.query()),
                ("keys", key, points.key()),
            ] {
                assert_close(
                    &format!("{name} of the first token in {layer}"),
                    expected.narrow(2, 0, 1) * self.anatomy.rotation_scale,
                    &run.get(point).narrow(2, 0, 1),
                );
            }
        }
        let mut context = run.get(points.head_context());
        if let Some(gate) = weights.gate {
            let gate = activation::sigmoid(per_head(input, gate, weights.gate_bias));
            if let Some(captured) = run.read(points.output_gate()) {
                assert_close(&format!("gates of {layer}"), gate.clone(), &captured);
            }
            context = context * gate;
        }
        let outputs = context.matmul(weights.output.unsqueeze());
        if let Some(captured) = run.read(points.head_output()) {
            assert_close(
                &format!("head outputs of {layer}"),
                outputs.clone(),
                &captured,
            );
        }
        let sum = outputs.sum_dim(1).squeeze_dim::<3>(1);
        Some(match weights.output_bias {
            Some(bias) => sum + bias.unsqueeze(),
            None => sum,
        })
    }

    /// Checks the matrices of all neurons and returns the sum of what they write.
    fn mlp(&self, input: &Tensor<B, 3>) -> Tensor<B, 3> {
        let (layer, anatomy) = (self.layer, self.anatomy);
        let (dense, sparse) = (self.model.mlp_weights(layer), self.model.experts(layer));
        assert_eq!(dense.is_ok(), anatomy.mlps.contains(&layer.index()));
        assert_eq!(sparse.is_ok(), anatomy.experts.contains(&layer.index()));
        assert_ne!(dense.is_ok(), sparse.is_ok(), "{layer} has either or");
        let shape = input.dims();
        let [batch, tokens, channels] = shape;
        let flat = input.clone().reshape([batch * tokens, channels]);
        let output = match dense {
            Ok(weights) => {
                let error = sparse.expect_err("one MLP is no set of experts");
                assert!(error.to_string().contains("mlp_weights"), "{error}");
                self.neurons(&weights, flat)
            }
            Err(error) => {
                assert!(
                    error.to_string().contains("read them with experts"),
                    "{error}"
                );
                self.experts(input, flat)
            }
        };
        output.reshape(shape)
    }

    /// Recomputes one MLP from its neurons, for `[token, channel]` states.
    fn neurons(&self, weights: &MlpWeights<B>, input: Tensor<B, 2>) -> Tensor<B, 2> {
        let (layer, run) = (self.layer, self.run);
        let flat = |point: Point<3>| {
            let activation = run.get(point);
            let [batch, tokens, neurons] = activation.dims();
            assert_eq!(neurons, weights.neurons());
            activation.reshape([batch * tokens, neurons])
        };
        let listed = |point: Point<3>| run.read(point.clone()).map(|_| flat(point));
        let content = affine(&input, &weights.input, &weights.input_bias);
        let read = flat(layer.mlp_pre_activation());
        let activated = flat(layer.mlp_activation());
        let neurons = match &weights.gate {
            Some(gate) => {
                let gate = affine(&input, gate, &weights.gate_bias);
                assert_close(&format!("the gates of {layer}"), gate, &read);
                if let Some(captured) = listed(layer.mlp_content()) {
                    assert_close(&format!("content of {layer}"), content.clone(), &captured);
                }
                activated * content
            }
            None => {
                assert_close(&format!("what neurons of {layer} read"), content, &read);
                activated
            }
        };
        if let Some(captured) = listed(layer.mlp_neurons()) {
            assert_close(&format!("neurons of {layer}"), neurons.clone(), &captured);
        }
        affine(&neurons, &weights.output, &weights.output_bias)
    }

    /// Recomputes a sparse layer from its experts, for `[token, channel]` states.
    fn experts(&self, input: &Tensor<B, 3>, flat: Tensor<B, 2>) -> Tensor<B, 2> {
        let layer = self.layer;
        let experts = self.model.experts(layer).expect("a sparse layer");
        assert!(!experts.is_empty());
        let matrix = experts.router_matrix().expect("the router's matrix");
        let scores = affine(&flat, &matrix, &experts.router_bias());
        let [tokens, _] = flat.dims();
        if let Some(captured) = self.run.read(layer.router_logits()) {
            let captured = captured.reshape([tokens, experts.len()]);
            assert_close(&format!("the router of {layer}"), scores, &captured);
        }
        let (chosen, mixture) = (self.anatomy.route)(layer, input.clone());
        let [_, _, slots] = chosen.dims();
        let mixture = Tensor::<B, 2>::zeros([tokens, experts.len()], &flat.device()).scatter(
            1,
            chosen.reshape([tokens, slots]),
            mixture.reshape([tokens, slots]),
            IndexingUpdateOp::Add,
        );
        let evaluate = |weights: MlpWeights<B>| {
            let content = affine(&flat, &weights.input, &weights.input_bias);
            let gate = weights.gate.as_ref();
            let gate = gate.map(|gate| affine(&flat, gate, &weights.gate_bias));
            let neurons = (self.anatomy.unit)(content, gate);
            affine(&neurons, &weights.output, &weights.output_bias)
        };
        let routed = (0..experts.len()).map(|index| {
            let expert = experts.expert(index).expect("a routed expert");
            evaluate(expert) * mixture.clone().narrow(1, index, 1)
        });
        let shared = (0..experts.shared_len())
            .map(|index| evaluate(experts.shared(index).expect("a shared expert")));
        assert!(experts.expert(experts.len()).is_err());
        assert!(experts.shared(experts.shared_len()).is_err());
        let output = routed
            .chain(shared)
            .reduce(|sum, output| sum + output)
            .expect("at least one expert");
        match experts.output_bias() {
            Some(bias) => output + bias.unsqueeze(),
            None => output,
        }
    }
}

/// Checks that the readout gives the run's logits, and gives them as a sum over `parts`.
///
/// `parts` are the summands of the decoder's last residual state.
pub(crate) fn assert_readout_explains<B: Backend, M: ModelWeights<B>>(
    model: &M,
    run: &Run<B>,
    parts: Vec<Tensor<B, 3>>,
) {
    let readout = model.readout().expect("the readout");
    let logits = &run.logits;
    let [_, _, vocabulary] = logits.dims();
    assert_eq!(readout.vocabulary(), vocabulary);
    let normalized = run.get(Stack::Decoder.final_norm());
    assert_same(
        "the logits",
        readout.unembed(normalized.clone()).expect("the logits"),
        logits.clone(),
    );
    let last = (0..)
        .map_while(|index| run.read(Layer::decoder(index).residual_post()))
        .last()
        .expect("at least one block");
    let lens = readout.logit_lens(last.clone()).expect("the last state");
    assert_same("the lens at the last state", lens, logits.clone());

    // Every part, with the divisor of the whole.
    let divisor = readout.divisor(last.clone()).expect("the divisor");
    let constant = readout.constant_logits().expect("the constant part");
    let finish = |sum: Tensor<B, 3>| {
        let sum = match &constant {
            Some(constant) => sum + constant.clone().unsqueeze(),
            None => sum,
        };
        match readout.soft_cap() {
            Some(cap) => (sum / cap).tanh() * cap,
            None => sum,
        }
    };
    let shares = parts.into_iter().map(|part| {
        readout
            .component_logits(part, divisor.clone())
            .expect("the share of a part")
    });
    let sum = shares.reduce(|sum, share| sum + share).expect("parts");
    assert_close("the sum over all parts", finish(sum), logits);

    // A few tokens of the vocabulary.
    let tokens = [5, 0, 5, vocabulary - 1];
    let few = readout
        .token_logits(last.clone(), divisor.clone(), &tokens)
        .expect("the logits of a few tokens");
    let all = readout.component_logits(last, divisor).expect("all logits");
    let ids = tokens.map(|token| token as i64);
    let ids = Tensor::<B, 1, Int>::from_ints(ids, &all.device());
    assert_close("a few tokens", few, &all.select(2, ids.clone()));

    // The matrix itself, and its columns.
    let matrix = readout.unembedding_matrix().expect("the matrix");
    let columns = readout.directions(&tokens).expect("the columns");
    assert_same(
        "the directions of tokens",
        matrix.clone().cast(DType::F32).select(1, ids).transpose(),
        columns,
    );
    if constant.is_none() {
        let product = normalized.matmul(matrix.unsqueeze());
        assert_close("the matrix product", finish(product), logits);
    }
}

/// Checks that no parameters are returned for a layer that the model does not have.
///
/// Every error names the layer or the stack, and contains `reason`.
fn assert_refused<B: Backend, M: ModelWeights<B>>(model: &M, layer: Layer, reason: &str) {
    let results: [(&str, Result<()>); 5] = [
        ("norms", model.norms(layer.attention()).map(|_| ())),
        ("block", model.norms(layer.block()).map(|_| ())),
        (
            "attention",
            model.attention_weights(layer.self_attention()).map(|_| ()),
        ),
        ("mlp", model.mlp_weights(layer).map(|_| ())),
        ("experts", model.experts(layer).map(|_| ())),
    ];
    for (name, result) in results {
        let Err(Error::Configuration {
            field,
            reason: text,
        }) = result
        else {
            panic!("{name} of {layer} must be a configuration error: {result:?}");
        };
        assert_eq!(field, "model_weights.address", "{name} of {layer}");
        // A model without any experts says so before it looks at the address.
        if name != "experts" {
            assert!(text.contains(reason), "{name} of {layer}: {text}");
        }
    }
}

/// Multiplies `[batch, token, channel]` states by every head's matrix, `[head, channel, width]`.
fn per_head<B: Backend>(
    states: &Tensor<B, 3>,
    matrices: Tensor<B, 3>,
    biases: Option<Tensor<B, 2>>,
) -> Tensor<B, 4> {
    let products = states
        .clone()
        .unsqueeze_dim::<4>(1)
        .matmul(matrices.unsqueeze());
    match biases {
        Some(biases) => products + biases.unsqueeze_dim::<3>(1).unsqueeze(),
        None => products,
    }
}

/// Evaluates `x W + b` for `[token, channel]` states.
fn affine<B: Backend>(
    states: &Tensor<B, 2>,
    matrix: &Tensor<B, 2>,
    bias: &Option<Tensor<B, 1>>,
) -> Tensor<B, 2> {
    let product = states.clone().matmul(matrix.clone());
    match bias {
        Some(bias) => product + bias.clone().unsqueeze(),
        None => product,
    }
}

/// Asserts equal numbers, bit for bit.
fn assert_same<B: Backend, const D: usize>(
    name: &str,
    recomputed: Tensor<B, D>,
    recorded: Tensor<B, D>,
) {
    assert_not_trivial(name, &recorded);
    assert_eq!(recomputed.dims(), recorded.dims(), "{name}");
    let (recomputed, recorded) = (recomputed.into_data(), recorded.into_data());
    assert_eq!(recomputed, recorded, "{name}");
}

/// Asserts equal numbers up to the rounding of sums in another order.
fn assert_close<B: Backend, const D: usize>(
    name: &str,
    recomputed: Tensor<B, D>,
    recorded: &Tensor<B, D>,
) {
    assert_not_trivial(name, recorded);
    assert_eq!(recomputed.dims(), recorded.dims(), "{name}");
    let bound = 2e-5
        * recorded
            .clone()
            .abs()
            .max()
            .into_scalar()
            .elem::<f32>()
            .max(1.0);
    let gap = (recomputed - recorded.clone()).abs().max();
    let gap = gap.into_scalar().elem::<f32>();
    assert!(gap <= bound, "{name}: off by {gap}, allowed is {bound}");
}

/// Asserts that a comparison with `recorded` can fail: its numbers are neither all zero nor all equal.
fn assert_not_trivial<B: Backend, const D: usize>(name: &str, recorded: &Tensor<B, D>) {
    let spread = recorded.clone().max() - recorded.clone().min();
    let spread = spread.into_scalar().elem::<f32>();
    assert!(spread > 1e-3, "{name}: the numbers differ by only {spread}");
}
