"""Eager (unfused) baseline runner (plan todo 9).

Executes semantic regions the way an UNFUSED pipeline does — one kernel per
operation, every intermediate materialized — and accounts the kernel launches.
This is the baseline a fused kernel is compared against in the fusion A/B
protocol (todo 17): same numerics, more launches, more HBM traffic.

Numerics mirror the reference oracles operation-for-operation, so eager outputs
are equivalent to ``execute_sdpa`` (forward), ``execute_epilogue``, and
``execute_rwkv7`` within the dtype tolerances (fixture-tested on CPU). The
timing path is GPU-gated: CPU wall-clock of eager torch ops is not GPU
performance evidence, so timing requires a CUDA device (typed error otherwise).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import assert_never

import torch

from opop.gpu.contracts import DType, SemanticRegion
from opop.gpu.frontends import (
    SdpaPhase,
    parse_epilogue,
    parse_laces_rwkv7,
    parse_sdpa,
)
from opop.gpu.reference import EpilogueInputs, Rwkv7Inputs, SdpaInputs

from .errors import GpuBenchError

__all__ = [
    "RWKV7_EAGER_KERNELS_PER_STEP",
    "EagerArtifacts",
    "EagerError",
    "EagerTimingUnavailable",
    "execute_epilogue_eager",
    "execute_rwkv7_eager",
    "execute_sdpa_eager",
    "require_cuda_for_timing",
]

RWKV7_EAGER_KERNELS_PER_STEP: int = 10


@dataclass(frozen=True, slots=True)
class EagerError(GpuBenchError):
    detail: str

    def __str__(self) -> str:
        return f"invalid eager execution: {self.detail}"


@dataclass(frozen=True, slots=True)
class EagerTimingUnavailable(GpuBenchError):
    detail: str

    def __str__(self) -> str:
        return f"eager timing is GPU-gated: {self.detail}"


@dataclass(frozen=True, slots=True)
class EagerArtifacts:
    output: torch.Tensor
    kernel_count: int
    intermediates: tuple[torch.Tensor, ...]
    final_state: torch.Tensor | None = None
    state_trace: torch.Tensor | None = None


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise EagerError(detail)


def _require_tensor(tensor: torch.Tensor, name: str, shape: tuple[int, ...], dtype: torch.dtype) -> None:
    _require(tensor.device.type == "cpu", f"{name} must be a CPU tensor")
    _require(tuple(tensor.shape) == shape, f"{name} must have shape {shape}")
    _require(tensor.dtype is dtype, f"{name} must have dtype {dtype}")
    _require(tensor.is_contiguous(), f"{name} must be contiguous")


def _torch_dtype(dtype: DType) -> torch.dtype:
    match dtype:
        case DType.FP16:
            return torch.float16
        case DType.BF16:
            return torch.bfloat16
        case DType.FP32:
            return torch.float32
        case unreachable:
            assert_never(unreachable)


def require_cuda_for_timing() -> None:
    if not torch.cuda.is_available():
        raise EagerTimingUnavailable("no CUDA device available")


def execute_epilogue_eager(region: SemanticRegion, inputs: EpilogueInputs) -> EagerArtifacts:
    """Eager epilogue chain: qk, scale, [causal_mask], softmax — one kernel per
    op, every score-plane intermediate materialized."""
    problem = parse_epilogue(region)
    dtype = _torch_dtype(problem.dtype)
    q_shape = (problem.batch, problem.query_length, problem.query_heads, problem.head_dim)
    kv_shape = (problem.batch, problem.key_length, problem.key_value_heads, problem.head_dim)
    _require_tensor(inputs.q, "q", q_shape, dtype)
    _require_tensor(inputs.k, "k", kv_shape, dtype)
    group_size = problem.query_heads // problem.key_value_heads
    q_t = inputs.q.detach().transpose(1, 2)
    k_t = inputs.k.detach().repeat_interleave(group_size, dim=2).transpose(1, 2).transpose(2, 3)
    scores = torch.matmul(q_t, k_t)
    scaled_scores = scores / sqrt(problem.head_dim)
    intermediates = [scores, scaled_scores]
    softmax_input = scaled_scores
    if problem.causal:
        mask = torch.ones(
            problem.query_length, problem.key_length, dtype=torch.bool, device=scores.device
        ).tril()
        masked_scores = scaled_scores.masked_fill(~mask, float("-inf"))
        intermediates.append(masked_scores)
        softmax_input = masked_scores
    probabilities = torch.softmax(softmax_input, dim=-1, dtype=torch.float32)
    return EagerArtifacts(probabilities.contiguous(), len(intermediates) + 1, tuple(intermediates))


def execute_sdpa_eager(region: SemanticRegion, inputs: SdpaInputs) -> EagerArtifacts:
    """Eager forward SDPA: qk, scale, [causal_mask], softmax, pv — one kernel
    per op. Forward phase only: the eager baseline is the forward execution a
    fused kernel replaces."""
    problem = parse_sdpa(region)
    if problem.phase is not SdpaPhase.FORWARD:
        raise EagerError("eager SDPA baseline serves the forward phase only")
    dtype = _torch_dtype(problem.dtype)
    q_shape = (problem.batch, problem.query_length, problem.query_heads, problem.head_dim)
    kv_shape = (problem.batch, problem.key_length, problem.key_value_heads, problem.head_dim)
    _require_tensor(inputs.q, "q", q_shape, dtype)
    _require_tensor(inputs.k, "k", kv_shape, dtype)
    _require_tensor(inputs.v, "v", kv_shape, dtype)
    _require(inputs.dout is None, "dout must be absent for the forward phase")
    group_size = problem.query_heads // problem.key_value_heads
    q_t = inputs.q.detach().transpose(1, 2)
    k_t = inputs.k.detach().repeat_interleave(group_size, dim=2).transpose(1, 2).transpose(2, 3)
    v_t = inputs.v.detach().repeat_interleave(group_size, dim=2).transpose(1, 2)
    scores = torch.matmul(q_t, k_t)
    scaled_scores = scores / sqrt(problem.head_dim)
    intermediates = [scores, scaled_scores]
    softmax_input = scaled_scores
    if problem.causal:
        mask = torch.ones(
            problem.query_length, problem.key_length, dtype=torch.bool, device=scores.device
        ).tril()
        masked_scores = scaled_scores.masked_fill(~mask, float("-inf"))
        intermediates.append(masked_scores)
        softmax_input = masked_scores
    probabilities = torch.softmax(softmax_input, dim=-1, dtype=torch.float32).to(dtype)
    output = torch.matmul(probabilities, v_t).transpose(1, 2).contiguous()
    return EagerArtifacts(output, len(intermediates) + 2, tuple(intermediates))


def execute_rwkv7_eager(region: SemanticRegion, inputs: Rwkv7Inputs) -> EagerArtifacts:
    """Eager RWKV7 recurrence: the reference loop decomposed into its
    RWKV7_EAGER_KERNELS_PER_STEP elementwise/reduce kernels per step, with the
    fp32 state materialized at every step."""
    problem = parse_laces_rwkv7(region)
    dtype = _torch_dtype(problem.dtype)
    key_shape = (problem.batch, problem.sequence, problem.heads, problem.key_dim)
    value_shape = (problem.batch, problem.sequence, problem.heads, problem.value_dim)
    for name, tensor in (("r", inputs.r), ("w", inputs.w), ("k", inputs.k), ("kk", inputs.kk), ("a", inputs.a)):
        _require_tensor(tensor, name, key_shape, dtype)
    _require_tensor(inputs.v, "v", value_shape, dtype)
    state_shape = (problem.batch, problem.heads, problem.key_dim, problem.value_dim)
    if problem.has_initial_state:
        _require(inputs.initial_state is not None, "initial_state required by region")
        if inputs.initial_state is not None:
            _require_tensor(inputs.initial_state, "initial_state", state_shape, torch.float32)
    else:
        _require(inputs.initial_state is None, "initial_state must be absent for zero-state region")
    state = (
        torch.zeros(state_shape, dtype=torch.float32)
        if inputs.initial_state is None
        else inputs.initial_state.float()
    )
    outputs: list[torch.Tensor] = []
    states: list[torch.Tensor] = []
    for index in range(problem.sequence):
        r = inputs.r[:, index].float()
        w = inputs.w[:, index].float()
        k = inputs.k[:, index].float()
        v = inputs.v[:, index].float()
        kk = inputs.kk[:, index].float()
        a = inputs.a[:, index].float()
        decay = torch.exp(w)
        state = decay.unsqueeze(-1) * state
        gated = (-kk).unsqueeze(-1) * state
        projection = gated.sum(dim=-2).unsqueeze(-2)
        gate = kk * a
        update = gate.unsqueeze(-1) * projection
        state = state + update
        outer = k.unsqueeze(-1) * v.unsqueeze(-2)
        state = state + outer
        output_slice = (state * r.unsqueeze(-1)).sum(dim=-2).to(dtype=dtype)
        states.append(state)
        outputs.append(output_slice)
    kernel_count = RWKV7_EAGER_KERNELS_PER_STEP * problem.sequence
    return EagerArtifacts(
        torch.stack(outputs, dim=1),
        kernel_count,
        (),
        final_state=state,
        state_trace=torch.stack(states, dim=1),
    )
