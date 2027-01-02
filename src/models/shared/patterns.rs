//! Attention patterns as an output of a pass, collected through hooks.

use burn::tensor::backend::Backend;

use crate::{
    CausalLmOutput, Error, ForwardOptions, Result,
    intervention::{Hooks, Point},
};

/// Runs `pass` with captures of `patterns` and returns them as the output's attentions.
///
/// `pass` receives the options without `attentions` and the collection that
/// holds the captures. A stateless pass returns `[batch, head, token, token]`
/// probabilities, a cached one `[batch, head, token, position]` over the cache
/// positions of the longest row, oldest first.
///
/// # Errors
///
/// Returns the errors of `pass`, and an error for a pattern it did not emit.
pub(crate) fn with_attention_patterns<B: Backend>(
    patterns: impl IntoIterator<Item = Point<4>>,
    options: &ForwardOptions,
    pass: impl FnOnce(&ForwardOptions, &mut Hooks<'_, B>) -> Result<CausalLmOutput<B>>,
) -> Result<CausalLmOutput<B>> {
    let mut hooks = Hooks::new();
    let captures = patterns
        .into_iter()
        .map(|point| hooks.capture(point))
        .collect::<Vec<_>>();
    let options = ForwardOptions {
        attentions: false,
        ..options.clone()
    };
    let mut output = pass(&options, &mut hooks)?;
    output.attentions = captures
        .iter()
        .map(|capture| hooks.get(capture))
        .collect::<Result<_>>()?;
    Ok(output)
}

/// Reports that a model without an attention layer was asked for attention probabilities.
///
/// An empty list would look like an answer. `family` names the model.
pub(crate) fn without_attention(family: &str) -> Error {
    Error::BackendCapability(format!(
        "this {family} model has no attention layer and so no attention probabilities"
    ))
}

/// Refuses `options.attentions` in a pass whose hooks belong to the caller.
///
/// # Errors
///
/// Returns [`Error::BackendCapability`] when attention output is requested.
pub(crate) fn reject_nested_attentions(options: &ForwardOptions) -> Result<()> {
    if options.attentions {
        return Err(Error::BackendCapability(
            "request attention probabilities through the attention.pattern hook point inside a hooked pass".into(),
        ));
    }
    Ok(())
}
