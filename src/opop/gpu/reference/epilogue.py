"""Reference implementation for the attention-epilogue chain (plan todo 5).

The epilogue is the attention-score subgraph that precedes the final ``pv``
matmul: ``qk-matmul -> scale -> [causal-mask] -> softmax``. This reference
computes the attention probabilities with plain torch operations (no fused
kernel), serving as the differential-verification oracle for generated epilogue
kernels.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import torch

from opop.gpu.contracts import SemanticRegion
from opop.gpu.frontends import parse_epilogue

from ._common import require_tensor, torch_dtype


@dataclass(frozen=True, slots=True)
class EpilogueInputs:
    q: torch.Tensor
    k: torch.Tensor


@dataclass(frozen=True, slots=True)
class EpilogueResult:
    output: torch.Tensor


def _validate(region: SemanticRegion, inputs: EpilogueInputs) -> None:
    problem = parse_epilogue(region)
    dtype = torch_dtype(problem.dtype)
    q_shape = (problem.batch, problem.query_length, problem.query_heads, problem.head_dim)
    kv_shape = (problem.batch, problem.key_length, problem.key_value_heads, problem.head_dim)
    require_tensor(inputs.q, "q", q_shape, dtype)
    require_tensor(inputs.k, "k", kv_shape, dtype)


def execute_epilogue(region: SemanticRegion, inputs: EpilogueInputs) -> EpilogueResult:
    """Compute the attention probabilities (qk -> scale -> [mask] -> softmax)."""
    _validate(region, inputs)
    problem = parse_epilogue(region)
    group_size = problem.query_heads // problem.key_value_heads
    q = inputs.q.detach()
    k = inputs.k.detach()
    repeated_k = k.repeat_interleave(group_size, dim=2)
    # (B, Q, H, D) -> (B, H, Q, D); (B, K, H, D) -> (B, H, D, K)
    q_t = q.transpose(1, 2)
    k_t = repeated_k.transpose(1, 2).transpose(2, 3)
    scores = torch.matmul(q_t, k_t) / sqrt(problem.head_dim)
    if problem.causal:
        query_length = problem.query_length
        key_length = problem.key_length
        mask = torch.ones(query_length, key_length, dtype=torch.bool, device=scores.device).tril()
        scores = scores.masked_fill(~mask, float("-inf"))
    probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32)
    return EpilogueResult(probabilities.contiguous())
