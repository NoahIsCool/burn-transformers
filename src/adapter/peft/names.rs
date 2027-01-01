//! Names of the tensors in an adapter file.
//!
//! PEFT wraps every adapted module, so the state of an adapter has names such as
//!
//! `base_model.model.` `model.layers.0.self_attn.q_proj` `.lora_A` `.weight`
//!
//! with the module path of the base model in the middle. A file written without
//! PEFT's own function may also keep the adapter's name, `.lora_A.default.weight`, or
//! lack the prefix, as Transformers writes it with `save_peft_format=False`.
//!
//! # Parameters without a layer
//!
//! Stacked experts are plain parameters, and PEFT adapts them by wrapping their owner
//! once per parameter. The name then has the owner's path, not the parameter's, and
//! one `.base_layer` for every wrapper further out:
//!
//! | Adapted parameters of `mlp.experts` | Factor names of each |
//! | --- | --- |
//! | `down_proj` | `mlp.experts.lora_A.weight` |
//! | `gate_up_proj` and `down_proj` | `mlp.experts.base_layer.lora_A.weight` and `mlp.experts.lora_A.weight` |
//!
//! Wrappers are added in the order in which the owner registered its parameters, the
//! first one innermost. Which parameter a tensor belongs to thus follows from
//! `target_parameters` in the configuration together with [`REGISTERED`].

use crate::{Error, Result};

/// Prefix that PEFT's wrapper classes add to every module path.
const PREFIX: &str = "base_model.model.";

/// Name of the wrapped module inside its wrapper.
const WRAPPED: &str = ".base_layer";

/// Parameters of stacked experts in the order in which Transformers registers them.
///
/// Read in Transformers 5.2.0 from the expert classes of gpt-oss, Qwen3-MoE and
/// DeepSeek-V2, and at commit `cfa309cfa34b5497a32fd50af49aa97aac94c054` from that of
/// Nemotron-H, whose experts have no gate.
const REGISTERED: [&str; 3] = ["gate_up_proj", "up_proj", "down_proj"];

/// One of PEFT's two factors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Factor {
    /// `lora_A`, `[r, input]`.
    A,
    /// `lora_B`, `[output, r]`.
    B,
}

impl Factor {
    /// Returns the name of the factor inside its module.
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::A => "lora_A",
            Self::B => "lora_B",
        }
    }
}

/// The parts of a factor's name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FactorName<'n> {
    /// Path of the adapted module, or of the owner of an adapted parameter.
    pub(super) owner: &'n str,
    /// Number of wrappers for other parameters around this one.
    pub(super) depth: usize,
    /// Which factor the tensor is.
    pub(super) factor: Factor,
    /// Name of the adapter, if the file keeps it.
    pub(super) adapter: Option<&'n str>,
}

impl<'n> FactorName<'n> {
    /// Takes a tensor name apart.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] naming the tensor if it is no factor, with the
    /// kind of adapter that it belongs to if that is known.
    pub(super) fn parse(tensor: &'n str) -> Result<Self> {
        let path = tensor.strip_prefix(PREFIX).unwrap_or(tensor);
        let split = [Factor::A, Factor::B].into_iter().find_map(|factor| {
            let (module, rest) = path.rsplit_once(factor.as_str())?;
            Some((factor, module.strip_suffix('.')?, rest))
        });
        let known = split.and_then(|(factor, module, rest)| {
            let rest = rest.strip_prefix('.')?;
            let adapter = match rest.strip_suffix("weight")? {
                "" => None,
                name => Some(name.strip_suffix('.')?),
            };
            let mut owner = module;
            let mut depth = 0;
            while let Some(inner) = owner.strip_suffix(WRAPPED) {
                owner = inner;
                depth += 1;
            }
            let plain = !owner.is_empty() && adapter.is_none_or(|name| !name.contains('.'));
            plain.then_some(Self {
                owner,
                depth,
                factor,
                adapter,
            })
        });
        known.ok_or_else(|| {
            Error::configuration(format!("adapter.tensor.{tensor}"), stranger(tensor))
        })
    }
}

/// Explains a tensor that is no factor `A` or `B` of a matrix.
fn stranger(tensor: &str) -> &'static str {
    if tensor.contains("lora_embedding_") {
        "adapters of token embeddings are not supported"
    } else if tensor.contains("lora_magnitude_vector") {
        "the magnitudes of DoRA are not supported"
    } else if tensor.contains("lora_B") && tensor.ends_with("bias") {
        "biases of up-projections (lora_bias) are not supported"
    } else if tensor.contains("trainable_tokens") {
        "replaced rows of the token embedding are not supported"
    } else {
        "is no factor of a low-rank adapter, and nothing in the file may be ignored"
    }
}

/// Returns the name of a factor as PEFT writes it.
pub(super) fn factor_name(owner: &str, depth: usize, factor: Factor) -> String {
    let wrappers = WRAPPED.repeat(depth);
    format!("{PREFIX}{owner}{wrappers}.{}.weight", factor.as_str())
}

/// Orders the adapted parameters of one owner as PEFT wraps them, innermost first.
///
/// # Errors
///
/// Returns [`Error::Configuration`] if there are several and the order of one of them
/// is unknown.
pub(super) fn wrapping_order<'p>(
    owner: &str,
    mut parameters: Vec<&'p str>,
) -> Result<Vec<&'p str>> {
    let position = |parameter: &str| REGISTERED.iter().position(|known| *known == parameter);
    if parameters.len() > 1 {
        if let Some(unknown) = parameters.iter().find(|name| position(name).is_none()) {
            return Err(Error::configuration(
                format!("adapter.module.{owner}.{unknown}"),
                format!(
                    "PEFT does not store which of several parameters a factor belongs to, and the order is only known for {}",
                    REGISTERED.join(" and ")
                ),
            ));
        }
        parameters.sort_by_key(|parameter| position(parameter));
    }
    Ok(parameters)
}

/// Returns the number of wrappers around the parameter at `position` of the wrapping order.
///
/// The parameter must be one of the `count` parameters; the last one has none.
pub(super) const fn wrappers(position: usize, count: usize) -> usize {
    count - 1 - position
}

#[cfg(test)]
#[path = "names_tests.rs"]
mod tests;
