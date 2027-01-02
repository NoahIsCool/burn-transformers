//! Which heads, neurons, and prompt tokens make a model prefer one answer?
//!
//! The last residual state of a decoder is a sum: the embedding plus what every
//! attention head and every MLP adds. If the divisors of the norms keep the values they
//! have in this run, a logit is a sum over the same parts. Reading the parts off is
//! called direct logit attribution. This example
//!
//! 1. splits the logits of two possible answers into the parts of every layer, and
//!    checks that they add up to what the model computed;
//! 2. splits the strongest head by the token it reads from; and
//! 3. splits the strongest MLP into its neurons, and lists the tokens that the strongest
//!    neuron promotes in any prompt.
//!
//! Without arguments it runs a tiny Gemma 2 with random weights. Its parts mean nothing,
//! but its blocks normalize what each branch writes and its logits pass a soft cap, so
//! the sums are checked in the hardest case. For a real answer, name a local checkpoint
//! of the Llama family or Gemma, a prompt, and two answers of one token each. This is
//! the task of Wang et al. (2022), Interpretability in the Wild:
//!
//! ```text
//! cargo run --release --locked --features tokenizers --example logit_attribution -- MODEL_DIR \
//!   "When Mary and John went to the store, John gave a drink to" " Mary" " John"
//! ```
//!
//! An attribution counts direct effects only. A head whose output a later layer reads
//! can matter without any effect here; patch it to see that (`activation_patching`).

use std::{env, error::Error as StdError, slice};

use burn::{backend::Flex, tensor::Tensor};
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalLmInput, CausalLmOutput, EncodeOptions, ForwardOptions,
    LocalTokenizer, Result,
    architecture::{HookedModel, ModelWeights, StagedModel},
    checkpoint::{DTypePolicy, LoadOptions, TensorDType},
    intervention::{Capture, Component, Hooks, Layer, Stack},
};

/// CPU backend with F32 activations.
type B = Flex<f32, i32>;
/// Largest accepted difference between a logit and the sum of its parts, relative to the logit.
const TOLERANCE: f32 = 1e-4;
/// Number of rows in each printed table.
const ROWS: usize = 8;
/// A Gemma 2 that is small enough to run in a moment; its weights are random.
const TINY_GEMMA: &str = r#"{"model_type": "gemma2", "vocab_size": 32, "hidden_size": 16,
    "intermediate_size": 24, "num_hidden_layers": 3, "num_attention_heads": 4,
    "num_key_value_heads": 2, "head_dim": 4, "query_pre_attn_scalar": 4,
    "sliding_window": 4, "attn_logit_softcapping": 50.0, "final_logit_softcapping": 30.0,
    "max_position_embeddings": 32}"#;

/// A prompt and the two next tokens to compare.
struct Question {
    /// The prompt, one row of token IDs.
    input: CausalLmInput<B>,
    /// The prompt's tokens as text.
    tokens: Vec<String>,
    /// Vocabulary IDs of both answers.
    answers: [usize; 2],
    /// Both answers as text.
    names: [String; 2],
}

/// One summand of the last residual state.
#[derive(Clone)]
struct Part {
    /// Where it comes from.
    name: String,
    /// What it adds to the logits of both answers.
    logits: [f32; 2],
}

impl Part {
    /// How much the part speaks for the first answer against the second.
    fn preference(&self) -> f32 {
        self.logits[0] - self.logits[1]
    }
}

/// Analyzes the checkpoint of the command line, or the tiny random model.
fn main() -> std::result::Result<(), Box<dyn StdError>> {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    let device = Default::default();
    match arguments.as_slice() {
        [] => {
            let model = AutoCausalLm::<B>::from_config_json(TINY_GEMMA, &device)?;
            let ids = [3, 17, 5, 9, 17, 2];
            let question = Question {
                input: CausalLmInput::new(Tensor::from_ints([ids], &device)),
                tokens: ids.map(|id| format!("token {id}")).to_vec(),
                answers: [11, 23],
                names: ["token 11".into(), "token 23".into()],
            };
            explain(&model, &question, |id| format!("token {id}"))?;
        }
        [root, prompt, first, second] => {
            let options = AutoLoadOptions {
                checkpoint: LoadOptions {
                    dtype_policy: DTypePolicy::Cast(TensorDType::F32),
                    ..LoadOptions::default()
                },
                ..AutoLoadOptions::default()
            };
            let model = AutoCausalLm::<B>::load_local(root, &options, &device)?;
            let tokenizer = model
                .tokenizer()
                .ok_or("the model directory has no tokenizer.json")?;
            let text = |id: u32| match tokenizer.decode(&[id], false) {
                Ok(text) => format!("{text:?}"),
                Err(_) => format!("token {id}"),
            };
            let encoding = tokenizer.encode(prompt, &EncodeOptions::default())?;
            let question = Question {
                input: encoding.to_causal_input(&device)?,
                tokens: encoding.token_ids()[0].iter().copied().map(text).collect(),
                answers: [
                    single_token(tokenizer, first)?,
                    single_token(tokenizer, second)?,
                ],
                names: [format!("{first:?}"), format!("{second:?}")],
            };
            explain(&model, &question, text)?;
        }
        _ => return Err("usage: logit_attribution [MODEL_DIR PROMPT ANSWER OTHER_ANSWER]".into()),
    }
    Ok(())
}

/// Explains why the model prefers one answer, and prints the strongest parts of each step.
///
/// The bounds name no family. The model has to list the points of single heads, as
/// [`HookedModel::activation_points`] tells, and needs a dense MLP in every block: the
/// strongest one is split into its neurons.
///
/// Two options of composed models are not covered. The bias of a LayerNorm after the
/// attention is no part here, so the sum fails, and the split by source token ignores an
/// output gate.
fn explain<M>(model: &M, question: &Question, text: impl Fn(u32) -> String) -> Result<()>
where
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>>
        + StagedModel<B>
        + ModelWeights<B>,
{
    let analysis = Analysis::new(model, question)?;
    let (heads, mlps, biases) = (&analysis.heads, &analysis.mlps, &analysis.biases);
    let [first, second] = &question.names;
    let mut parts = [
        heads.as_slice(),
        mlps,
        biases,
        slice::from_ref(&analysis.embedding),
    ]
    .concat();
    println!(
        "The model prefers {first} to {second} by {:+.3} logits, the sum of {} parts:",
        analysis.preference,
        parts.len()
    );
    print_strongest(&mut parts);

    let head = strongest(heads).expect("a model has heads");
    println!("\n{} reads this from the prompt:", heads[head].name);
    let per_layer = heads.len() / model.num_layers();
    let layer = model.layer(head / per_layer);
    print_strongest(&mut analysis.by_source_token(layer, head % per_layer)?);

    let mlp = strongest(mlps).expect("a model has MLPs");
    println!("\n{} consists of these neurons:", mlps[mlp].name);
    let (mut neurons, promoted) = analysis.by_neuron(model.layer(mlp))?;
    print_strongest(&mut neurons);
    let promoted = promoted.into_iter().map(text).collect::<Vec<_>>();
    println!(
        "With a value of this sign, the first of them promotes {} in any prompt.",
        promoted.join(", ")
    );
    Ok(())
}

/// A model's last residual state for one question, split into its summands.
struct Analysis<'a, M> {
    /// The model that answers.
    model: &'a M,
    /// The question it answers.
    question: &'a Question,
    /// Divisor of the final norm at the last token, `[1, 1]`.
    divisor: Tensor<B, 2>,
    /// Difference between the logits of both answers, before a soft cap.
    preference: f32,
    /// The part of the last token's embedding.
    embedding: Part,
    /// The parts of all heads, layer by layer.
    heads: Vec<Part>,
    /// The part of every MLP.
    mlps: Vec<Part>,
    /// The part of every attention's output bias. Most models have none.
    biases: Vec<Part>,
}

impl<'a, M> Analysis<'a, M>
where
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>>
        + StagedModel<B>
        + ModelWeights<B>,
{
    /// Runs the model once and checks that the parts add up to its logits.
    fn new(model: &'a M, question: &'a Question) -> Result<Self> {
        // ANCHOR: capture
        // Captures hold only the last token, whose logits decide about the next one.
        let last = question.tokens.len() - 1;
        let mut hooks = Hooks::new();
        let divisor = hooks.capture(Stack::Decoder.final_norm_scale().token(last));
        let embedding = hooks.capture(Stack::Decoder.embedding().token(last));
        let mut branches = Vec::new();
        for layer in (0..model.num_layers()).map(|index| model.layer(index)) {
            branches.push((
                layer,
                hooks.capture(layer.self_attention().head_output().token(last)),
                OutputNorm::capture(model, layer.attention(), last, &mut hooks)?,
                hooks.capture(layer.mlp_output().token(last)),
            ));
        }
        let options = ForwardOptions::default();
        let output = model.forward_with_hooks(question.input.clone(), &options, &mut hooks)?;
        // ANCHOR_END: capture

        let mut analysis = Self {
            model,
            question,
            divisor: rows(hooks.get(&divisor)?),
            preference: 0.0,
            embedding: Part {
                name: "the embedding".into(),
                logits: [0.0; 2],
            },
            heads: Vec::new(),
            mlps: Vec::new(),
            biases: Vec::new(),
        };
        analysis.embedding.logits = analysis.logits(rows(hooks.get(&embedding)?))?[0];
        // ANCHOR: parts
        for (layer, heads, norm, mlp) in branches {
            // One row per head. Gemma and OLMo 2 normalize the sum of the heads once more.
            let heads = norm.apply(&hooks, rows(hooks.get(&heads)?))?;
            for (head, logits) in analysis.logits(heads)?.into_iter().enumerate() {
                let name = format!("{layer}, head {head}");
                analysis.heads.push(Part { name, logits });
            }
            // Some attentions add a bias after their heads. It belongs to none of them.
            let weights = model.attention_weights(layer.self_attention())?;
            if let Some(bias) = weights.output_bias {
                let logits = analysis.logits(norm.apply(&hooks, rows(bias))?)?[0];
                let name = format!("{layer}, attention bias");
                analysis.biases.push(Part { name, logits });
            }
            // The MLP's output is captured after such a norm.
            let logits = analysis.logits(rows(hooks.get(&mlp)?))?[0];
            let name = format!("{layer}, MLP");
            analysis.mlps.push(Part { name, logits });
        }
        // ANCHOR_END: parts
        analysis.check(output.logits)?;
        Ok(analysis)
    }

    /// Compares the sum of all parts with the model's own logits, `[1, 1, vocabulary]`.
    fn check(&mut self, actual: Tensor<B, 3>) -> Result<()> {
        let readout = self.model.readout()?;
        let answers = self.question.answers;
        let one = |logits: Tensor<B, 1>, id: usize| logits.narrow(0, id, 1).into_scalar();
        let mut sums = match readout.constant_logits()? {
            Some(biases) => answers.map(|id| one(biases.clone(), id)),
            None => [0.0; 2],
        };
        let parts = self.heads.iter().chain(&self.mlps).chain(&self.biases);
        for part in parts.chain([&self.embedding]) {
            sums[0] += part.logits[0];
            sums[1] += part.logits[1];
        }
        for (sum, id) in sums.into_iter().zip(answers) {
            // The cap is not a sum, so it is applied to the complete logit.
            let expected = match readout.soft_cap() {
                Some(cap) => cap as f32 * (sum / cap as f32).tanh(),
                None => sum,
            };
            let actual = one(actual.clone().flatten(0, 2), id);
            let error = (expected - actual).abs() / actual.abs().max(1.0);
            assert!(error < TOLERANCE, "the parts miss a logit by {error:.1e}");
        }
        self.preference = sums[0] - sums[1];
        Ok(())
    }

    // ANCHOR: logits
    /// Returns what each summand `[part, channel]` adds to the logits of both answers.
    fn logits(&self, summands: Tensor<B, 2>) -> Result<Vec<[f32; 2]>> {
        let readout = self.model.readout()?;
        let logits =
            readout.token_logits(summands, self.divisor.clone(), &self.question.answers)?;
        Ok(logits
            .into_data()
            .iter::<f32>()
            .collect::<Vec<_>>()
            .chunks(2)
            .map(|pair| [pair[0], pair[1]])
            .collect())
    }
    // ANCHOR_END: logits

    /// Splits the part of one head by the prompt token that the head reads.
    ///
    /// A head writes `Σ_s p[s] v[s] W_O`: the values of all tokens `s`, weighted by the
    /// attention that the last token pays them.
    fn by_source_token(&self, layer: Layer, head: usize) -> Result<Vec<Part>> {
        let last = self.question.tokens.len() - 1;
        let attention = layer.self_attention();
        let weights = self.model.attention_weights(attention)?;
        let shared = weights.key_value_head(head)?;
        let mut hooks = Hooks::new();
        let pattern = hooks.capture(attention.pattern().head(head).query_token(last));
        let values = hooks.capture(attention.value().head(shared));
        let norm = OutputNorm::capture(self.model, layer.attention(), last, &mut hooks)?;
        self.run(&mut hooks)?;

        let pattern = hooks.get(&pattern)?.reshape([last + 1, 1]);
        let output = weights.output.narrow(0, head, 1).squeeze_dim::<2>(0);
        let written = (rows(hooks.get(&values)?) * pattern.clone()).matmul(output);
        let logits = self.logits(norm.apply(&hooks, written)?)?;
        let attention = pattern.into_data().iter::<f32>().collect::<Vec<_>>();
        Ok(logits
            .into_iter()
            .enumerate()
            .map(|(token, logits)| Part {
                name: format!(
                    "token {token}, {} (attention {:.2})",
                    self.question.tokens[token], attention[token]
                ),
                logits,
            })
            .collect())
    }

    /// Splits the part of one MLP into its neurons. A bias of the MLP belongs to none of them.
    ///
    /// Also returns the tokens that the strongest neuron promotes. A prompt changes only
    /// the neuron's value and the divisors of the norms, which scale all logits of the
    /// neuron alike. The tokens are therefore the same for every prompt in which the value
    /// has the same sign.
    fn by_neuron(&self, layer: Layer) -> Result<(Vec<Part>, Vec<u32>)> {
        let last = self.question.tokens.len() - 1;
        let weights = self.model.mlp_weights(layer)?;
        let mut hooks = Hooks::new();
        let neurons = hooks.capture(layer.mlp_neurons().token(last));
        let norm = OutputNorm::capture(self.model, layer.mlp(), last, &mut hooks)?;
        self.run(&mut hooks)?;

        let neurons = rows(hooks.get(&neurons)?).transpose();
        let written = norm.apply(&hooks, weights.output.clone() * neurons.clone())?;
        let values = neurons.into_data().iter::<f32>().collect::<Vec<_>>();
        let parts = self
            .logits(written.clone())?
            .into_iter()
            .enumerate()
            .map(|(neuron, logits)| Part {
                name: format!("neuron {neuron} (value {:.2})", values[neuron]),
                logits,
            })
            .collect::<Vec<_>>();

        let strongest = strongest(&parts).expect("an MLP has neurons");
        // What the residual stream receives: after the value's sign and a norm of the output.
        let direction = written.narrow(0, strongest, 1);
        let one = Tensor::ones([1, 1], &direction.device());
        let (_, promoted) = self
            .model
            .readout()?
            .component_logits(direction, one)?
            .topk_with_indices(5, 1);
        Ok((parts, promoted.into_data().iter::<u32>().collect()))
    }

    /// Runs the model on the question for its captures only.
    fn run(&self, hooks: &mut Hooks<'_, B>) -> Result<()> {
        let options = ForwardOptions::default();
        self.model
            .forward_with_hooks(self.question.input.clone(), &options, hooks)?;
        Ok(())
    }
}

/// The norm that some families apply to a branch's output before they add it to the residual.
struct OutputNorm<'a, M> {
    /// The model that owns the norm.
    model: &'a M,
    /// The branch that the norm ends.
    component: Component,
    /// Its divisor at the last token, or `None` for a family without such norms.
    divisor: Option<Capture<3>>,
}

impl<'a, M: ModelWeights<B>> OutputNorm<'a, M> {
    /// Registers a capture of the divisor if the branch has an output norm.
    fn capture(
        model: &'a M,
        component: Component,
        token: usize,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Self> {
        let divisor = match (model.norms(component)?.output, component.post_norm_scale()) {
            (Some(_), Some(point)) => Some(hooks.capture(point.token(token))),
            _ => None,
        };
        Ok(Self {
            model,
            component,
            divisor,
        })
    }

    /// Returns what the residual stream receives of summands `[part, channel]` of the branch.
    fn apply(&self, hooks: &Hooks<'_, B>, summands: Tensor<B, 2>) -> Result<Tensor<B, 2>> {
        let norm = self.model.norms(self.component)?.output;
        Ok(match (norm, &self.divisor) {
            (Some(norm), Some(divisor)) => norm.share(summands, rows(hooks.get(divisor)?)),
            _ => summands,
        })
    }
}

/// Drops the axes of length one before the last, `[.., channel]` to `[part, channel]`.
fn rows<const D: usize>(activation: Tensor<B, D>) -> Tensor<B, 2> {
    let channels = activation.dims()[D - 1];
    let parts = activation.shape().num_elements() / channels;
    activation.reshape([parts, channels])
}

/// Returns the position of the part with the largest effect, in either direction.
fn strongest(parts: &[Part]) -> Option<usize> {
    let effect = |index: &usize| parts[*index].preference().abs();
    (0..parts.len()).max_by(|a, b| effect(a).total_cmp(&effect(b)))
}

/// Prints the parts with the largest effects, in either direction.
fn print_strongest(parts: &mut [Part]) {
    parts.sort_by(|a, b| b.preference().abs().total_cmp(&a.preference().abs()));
    for part in parts.iter().take(ROWS) {
        println!("  {:+8.3}  {}", part.preference(), part.name);
    }
}

/// Encodes an answer, which has to be one token.
fn single_token(
    tokenizer: &LocalTokenizer,
    text: &str,
) -> std::result::Result<usize, Box<dyn StdError>> {
    let encoding = tokenizer.encode(
        text,
        &EncodeOptions {
            add_special_tokens: false,
            ..EncodeOptions::default()
        },
    )?;
    match encoding.token_ids()[0][..] {
        [id] => Ok(id as usize),
        _ => Err(format!("{text:?} is not a single token; choose another answer").into()),
    }
}

#[cfg(test)]
#[path = "guide/logit_attribution_tests.rs"]
mod tests;
