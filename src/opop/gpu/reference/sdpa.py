from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional

from opop.gpu.contracts import SemanticRegion
from opop.gpu.frontends import SdpaPhase, parse_sdpa

from ._common import ReferenceValidationError, require, require_tensor, torch_dtype

SdpaGradients = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True, slots=True)
class SdpaInputs:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    dout: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class SdpaResult:
    output: torch.Tensor
    gradients: SdpaGradients | None


def _validate(region: SemanticRegion, inputs: SdpaInputs) -> SdpaPhase:
    problem = parse_sdpa(region)
    dtype = torch_dtype(problem.dtype)
    q_shape = (problem.batch, problem.query_length, problem.query_heads, problem.head_dim)
    kv_shape = (problem.batch, problem.key_length, problem.key_value_heads, problem.head_dim)
    require_tensor(inputs.q, "q", q_shape, dtype)
    require_tensor(inputs.k, "k", kv_shape, dtype)
    require_tensor(inputs.v, "v", kv_shape, dtype)
    match problem.phase:
        case SdpaPhase.FORWARD:
            require(inputs.dout is None, "dout", "must be absent for forward phase")
        case SdpaPhase.FORWARD_BACKWARD:
            require(inputs.dout is not None, "dout", "required for forward_backward phase")
            if inputs.dout is not None:
                require_tensor(inputs.dout, "dout", q_shape, dtype)
    return problem.phase


def execute_sdpa(region: SemanticRegion, inputs: SdpaInputs) -> SdpaResult:
    phase = _validate(region, inputs)
    problem = parse_sdpa(region)
    group_size = problem.query_heads // problem.key_value_heads
    q = inputs.q.detach().requires_grad_(phase is SdpaPhase.FORWARD_BACKWARD)
    k = inputs.k.detach().requires_grad_(phase is SdpaPhase.FORWARD_BACKWARD)
    v = inputs.v.detach().requires_grad_(phase is SdpaPhase.FORWARD_BACKWARD)
    repeated_k = k.repeat_interleave(group_size, dim=2)
    repeated_v = v.repeat_interleave(group_size, dim=2)
    output = functional.scaled_dot_product_attention(
        q.transpose(1, 2),
        repeated_k.transpose(1, 2),
        repeated_v.transpose(1, 2),
        attn_mask=None,
        dropout_p=0.0,
        is_causal=problem.causal,
    ).transpose(1, 2).contiguous()
    match phase:
        case SdpaPhase.FORWARD:
            return SdpaResult(output, None)
        case SdpaPhase.FORWARD_BACKWARD:
            if inputs.dout is None:
                raise ReferenceValidationError("dout", "required for forward_backward phase")
            gradients = torch.autograd.grad((output * inputs.dout).sum(), (q, k, v))
            return SdpaResult(output, gradients)
