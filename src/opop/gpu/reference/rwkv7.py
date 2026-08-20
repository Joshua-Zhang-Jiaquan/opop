from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional

from opop.gpu.contracts import SemanticRegion
from opop.gpu.frontends import parse_laces_rwkv7

from ._common import require, require_tensor, torch_dtype


@dataclass(frozen=True, slots=True)
class Rwkv7Inputs:
    r: torch.Tensor
    w: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    kk: torch.Tensor
    a: torch.Tensor
    initial_state: torch.Tensor | None = None

    @property
    def streams(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.r, self.w, self.k, self.v, self.kk, self.a

    def with_initial_state(self, state: torch.Tensor) -> Rwkv7Inputs:
        return Rwkv7Inputs(*self.streams, initial_state=state)


@dataclass(frozen=True, slots=True)
class Rwkv7Result:
    output: torch.Tensor
    final_state: torch.Tensor
    state_trace: torch.Tensor


@dataclass(frozen=True, slots=True)
class LacesHostInputs:
    pre_norm_y: torch.Tensor
    r: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    gate: torch.Tensor
    r_k: torch.Tensor
    group_norm_weight: torch.Tensor
    group_norm_bias: torch.Tensor
    projection_weight: torch.Tensor
    group_norm_eps: float


def _validate_inputs(region: SemanticRegion, inputs: Rwkv7Inputs) -> tuple[int, int, int, int, int]:
    problem = parse_laces_rwkv7(region)
    dtype = torch_dtype(problem.dtype)
    key_shape = (problem.batch, problem.sequence, problem.heads, problem.key_dim)
    value_shape = (problem.batch, problem.sequence, problem.heads, problem.value_dim)
    for name, tensor in zip(("r", "w", "k", "kk", "a"), (inputs.r, inputs.w, inputs.k, inputs.kk, inputs.a), strict=True):
        require_tensor(tensor, name, key_shape, dtype)
    require_tensor(inputs.v, "v", value_shape, dtype)
    state_shape = (problem.batch, problem.heads, problem.key_dim, problem.value_dim)
    if problem.has_initial_state:
        require(inputs.initial_state is not None, "initial_state", "required by region")
        if inputs.initial_state is not None:
            require_tensor(inputs.initial_state, "initial_state", state_shape, torch.float32)
    else:
        require(inputs.initial_state is None, "initial_state", "must be absent for zero-state region")
    return problem.batch, problem.sequence, problem.heads, problem.key_dim, problem.value_dim


def execute_rwkv7(region: SemanticRegion, inputs: Rwkv7Inputs) -> Rwkv7Result:
    batch, sequence, heads, key_dim, value_dim = _validate_inputs(region, inputs)
    state = (
        torch.zeros(batch, heads, key_dim, value_dim, dtype=torch.float32)
        if inputs.initial_state is None
        else inputs.initial_state.float()
    )
    outputs: list[torch.Tensor] = []
    states: list[torch.Tensor] = []
    for index in range(sequence):
        r = inputs.r[:, index].float()
        w = inputs.w[:, index].float()
        k = inputs.k[:, index].float()
        v = inputs.v[:, index].float()
        kk = inputs.kk[:, index].float()
        a = inputs.a[:, index].float()
        state = torch.exp(w).unsqueeze(-1) * state
        projection = ((-kk).unsqueeze(-1) * state).sum(dim=-2).unsqueeze(-2)
        state = state + (kk * a).unsqueeze(-1) * projection
        state = state + k.unsqueeze(-1) * v.unsqueeze(-2)
        states.append(state)
        outputs.append((state * r.unsqueeze(-1)).sum(dim=-2).to(dtype=inputs.v.dtype))
    return Rwkv7Result(torch.stack(outputs, dim=1), state, torch.stack(states, dim=1))


def compose_laces_host(inputs: LacesHostInputs) -> torch.Tensor:
    batch, sequence, heads, value_dim = inputs.pre_norm_y.shape
    hidden = heads * value_dim
    key_dim = inputs.r.shape[-1]
    require(tuple(inputs.r.shape) == (batch, sequence, heads, key_dim), "r", "shape mismatch")
    require(tuple(inputs.k.shape) == tuple(inputs.r.shape), "k", "shape mismatch")
    require(tuple(inputs.v.shape) == tuple(inputs.pre_norm_y.shape), "v", "shape mismatch")
    require(tuple(inputs.gate.shape) == (batch, sequence, hidden), "gate", "shape mismatch")
    require(tuple(inputs.r_k.shape) == (heads, key_dim), "r_k", "shape mismatch")
    require(tuple(inputs.group_norm_weight.shape) == (hidden,), "group_norm_weight", "shape mismatch")
    require(tuple(inputs.group_norm_bias.shape) == (hidden,), "group_norm_bias", "shape mismatch")
    require(inputs.projection_weight.shape[1] == hidden, "projection_weight", "shape mismatch")
    normalized = functional.group_norm(
        inputs.pre_norm_y.reshape(batch * sequence, hidden).float(),
        heads,
        inputs.group_norm_weight.float(),
        inputs.group_norm_bias.float(),
        inputs.group_norm_eps,
    ).to(dtype=inputs.gate.dtype).view(batch, sequence, hidden)
    correction = (
        (
            inputs.r
            * inputs.k
            * inputs.r_k.to(dtype=inputs.r.dtype).view(1, 1, heads, key_dim)
        ).sum(dim=-1, keepdim=True)
        * inputs.v
    ).reshape(batch, sequence, hidden)
    return functional.linear((normalized + correction) * inputs.gate, inputs.projection_weight)
