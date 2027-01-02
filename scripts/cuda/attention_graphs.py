"""Attention graphs that differ from Transformers' eager one only in where they round.

``eager_attention_forward`` of a Transformers model rounds the products
``Q K^T``, the scaled scores and the probabilities to the model's dtype, and
evaluates the softmax in F32. In F16 or BF16 the rounding of a score is an
absolute error in a softmax logit, up to 0.25 for a BF16 score of 64, so where
an attention graph rounds decides much of a model's half-precision error. The
diagnosis scripts of this folder put one of these functions in the place of the
model's own:

``f32_scores``
    keeps the scores in F32, as PyTorch's fused kernels do, and rounds the
    probabilities and the output as the eager graph does. The distance between
    the two is the cost of rounding the scores.
``f32_attention``
    keeps the probabilities in F32 as well and rounds only the output. This
    crate's ``AttentionPrecisionMode::BackendDefault`` computes it since January
    2027. On a device that rounds F32 matrix inputs to TF32, such as an L40S,
    the crate's product with the values takes the probabilities with 11
    significant bits; this function leaves that out.
``burn_default``
    is the graph of ``attention_fallback`` in Burn 0.21, which the crate ran on
    CUDA before that, also in the campaign of December 24: the scale is rounded
    to the model's dtype before it multiplies, and the difference, the
    exponentials, the row sum and the quotient of the softmax are rounded once
    each.

All are for inference, so they ignore the dropout argument.
"""

from __future__ import annotations

import sys


def grouped(module, key, value):
    """Keys and values repeated for the query heads, by the model's own helper."""
    repeat = sys.modules[type(module).__module__].repeat_kv
    return repeat(key, module.num_key_value_groups), repeat(value, module.num_key_value_groups)


def f32_scores(module, query, key, value, attention_mask, scaling, dropout=0.0, **_):
    """``eager_attention_forward`` with its scores left in F32."""
    import torch

    key, value = grouped(module, key, value)
    scores = torch.matmul(query.float(), key.transpose(2, 3).float()) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask.float()
    weights = torch.softmax(scores, dim=-1).to(query.dtype)
    return torch.matmul(weights, value).transpose(1, 2).contiguous(), weights


def f32_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **_):
    """Scores, softmax and the product with the values in F32, and the output rounded once."""
    import torch

    key, value = grouped(module, key, value)
    scores = torch.matmul(query.float(), key.transpose(2, 3).float()) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask.float()
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, value.float()).to(query.dtype).transpose(1, 2).contiguous(), weights


def burn_default(module, query, key, value, attention_mask, scaling, dropout=0.0, **_):
    """The rounding steps of Burn 0.21's ``attention_fallback``."""
    import torch

    key, value = grouped(module, key, value)
    scores = torch.matmul(query, key.transpose(2, 3)) * torch.tensor(scaling, dtype=query.dtype, device=query.device)
    if attention_mask is not None:
        scores = scores + attention_mask
    exponentials = (scores - scores.amax(dim=-1, keepdim=True)).exp()
    weights = exponentials / exponentials.sum(dim=-1, keepdim=True)
    return torch.matmul(weights, value).transpose(1, 2).contiguous(), weights


def install(model, attention):
    """Replaces the eager attention of ``model``'s own module and returns the function that was there.

    The module looks the function up at every call, so the change holds for
    every model of that module until the returned function is installed again.
    """
    modeling = sys.modules[type(model).__module__]
    previous = modeling.eager_attention_forward
    modeling.eager_attention_forward = attention
    return previous
