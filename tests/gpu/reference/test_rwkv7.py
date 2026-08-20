from __future__ import annotations

import torch
import torch.nn.functional as functional

from opop.gpu.contracts import DType
from opop.gpu.frontends import LacesRwkv7Problem, lower_laces_rwkv7
from opop.gpu.reference import (
    LacesHostInputs,
    Rwkv7Inputs,
    compose_laces_host,
    execute_rwkv7,
)


def _inputs(sequence: int = 5) -> Rwkv7Inputs:
    generator = torch.Generator().manual_seed(20260726)
    key_shape = (2, sequence, 2, 4)
    value_shape = (2, sequence, 2, 3)
    def sample_key() -> torch.Tensor:
        return torch.randn(key_shape, generator=generator)

    return Rwkv7Inputs(
        sample_key(),
        -torch.rand(key_shape, generator=generator) - 0.1,
        sample_key(),
        torch.randn(value_shape, generator=generator),
        functional.normalize(sample_key(), dim=-1),
        torch.sigmoid(sample_key()),
    )


def _region(sequence: int = 5, *, state: bool = False):
    problem = LacesRwkv7Problem(2, sequence, 2, 4, 3, DType.FP32, state)
    return lower_laces_rwkv7(problem)


def test_rwkv7_reference_records_exact_fp32_state_trace() -> None:
    inputs = _inputs()

    result = execute_rwkv7(_region(), inputs)

    state = torch.zeros(2, 2, 4, 3)
    expected_states = []
    expected_outputs = []
    for index in range(5):
        state = torch.exp(inputs.w[:, index]).unsqueeze(-1) * state
        projection = ((-inputs.kk[:, index]).unsqueeze(-1) * state).sum(-2).unsqueeze(-2)
        state = state + (inputs.kk[:, index] * inputs.a[:, index]).unsqueeze(-1) * projection
        state = state + inputs.k[:, index].unsqueeze(-1) * inputs.v[:, index].unsqueeze(-2)
        expected_states.append(state)
        expected_outputs.append((state * inputs.r[:, index].unsqueeze(-1)).sum(-2))

    torch.testing.assert_close(result.output, torch.stack(expected_outputs, dim=1))
    torch.testing.assert_close(result.state_trace, torch.stack(expected_states, dim=1))
    torch.testing.assert_close(result.final_state, state)
    assert result.final_state.dtype is torch.float32


def test_rwkv7_reference_continuation_matches_single_pass() -> None:
    inputs = _inputs()
    first_inputs = Rwkv7Inputs(*(value[:, :2].contiguous() for value in inputs.streams))
    second_inputs = Rwkv7Inputs(*(value[:, 2:].contiguous() for value in inputs.streams))

    first = execute_rwkv7(_region(2), first_inputs)
    continued = execute_rwkv7(_region(3, state=True), second_inputs.with_initial_state(first.final_state))
    complete = execute_rwkv7(_region(), inputs)

    torch.testing.assert_close(torch.cat((first.output, continued.output), dim=1), complete.output)
    torch.testing.assert_close(continued.final_state, complete.final_state)


def test_composed_host_path_preserves_group_norm_correction_gate_and_projection() -> None:
    torch.manual_seed(43)
    recurrence = execute_rwkv7(_region(), _inputs())
    r, _, k, v, _, _ = _inputs().streams
    gate = torch.sigmoid(torch.randn(2, 5, 6)).requires_grad_(True)
    r_k = torch.randn(2, 4, requires_grad=True)
    weight = torch.randn(6, requires_grad=True)
    bias = torch.randn(6, requires_grad=True)
    projection = torch.randn(7, 6, requires_grad=True)
    host = LacesHostInputs(recurrence.output, r, k, v, gate, r_k, weight, bias, projection, 4e-5)

    actual = compose_laces_host(host)
    normalized = functional.group_norm(recurrence.output.reshape(10, 6), 2, weight, bias, 4e-5).view(2, 5, 6)
    correction = ((r * k * r_k.view(1, 1, 2, 4)).sum(-1, keepdim=True) * v).reshape(2, 5, 6)
    expected = functional.linear((normalized + correction) * gate, projection)

    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    assert all(value.grad is not None for value in (gate, r_k, weight, bias, projection))
