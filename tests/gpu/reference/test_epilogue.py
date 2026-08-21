"""Tests for the attention-epilogue reference implementation (plan todo 5).

The expected values are computed with an independent formulation of the chain
(``einsum`` for the qk contraction, index-comparison for the causal mask) so
the test does not share the reference's ``matmul``/``tril`` code path.
"""

from __future__ import annotations

from math import sqrt

import pytest
import torch

from opop.gpu.contracts import DType
from opop.gpu.frontends import EpilogueProblem, lower_epilogue
from opop.gpu.reference import EpilogueInputs, ReferenceValidationError, execute_epilogue


def _expected_probabilities(problem: EpilogueProblem, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    repeated_k = k.repeat_interleave(problem.query_heads // problem.key_value_heads, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q, repeated_k) / sqrt(problem.head_dim)
    if problem.causal:
        rows = torch.arange(problem.query_length).unsqueeze(1)
        cols = torch.arange(problem.key_length).unsqueeze(0)
        scores = scores.masked_fill(rows < cols, float("-inf"))
    return torch.softmax(scores, dim=-1, dtype=torch.float32)


def test_epilogue_reference_matches_torch_causal_gqa() -> None:
    torch.manual_seed(17)
    problem = EpilogueProblem(2, 5, 5, 4, 2, 8, DType.FP32, True)
    q = torch.randn(2, 5, 4, 8)
    k = torch.randn(2, 5, 2, 8)

    result = execute_epilogue(lower_epilogue(problem), EpilogueInputs(q, k))

    torch.testing.assert_close(result.output, _expected_probabilities(problem, q, k))


def test_epilogue_reference_matches_torch_noncausal_rectangular() -> None:
    torch.manual_seed(29)
    problem = EpilogueProblem(1, 3, 7, 4, 1, 5, DType.FP32, False)
    q = torch.randn(1, 3, 4, 5)
    k = torch.randn(1, 7, 1, 5)

    result = execute_epilogue(lower_epilogue(problem), EpilogueInputs(q, k))

    torch.testing.assert_close(result.output, _expected_probabilities(problem, q, k))


def test_epilogue_reference_causal_mask_is_upper_left() -> None:
    torch.manual_seed(43)
    problem = EpilogueProblem(1, 2, 4, 1, 1, 6, DType.FP32, True)
    q = torch.randn(1, 2, 1, 6)
    k = torch.randn(1, 4, 1, 6)

    result = execute_epilogue(lower_epilogue(problem), EpilogueInputs(q, k))

    # Upper-left alignment: query row i attends only to key columns j <= i.
    assert torch.all(result.output[:, :, 0, 1:] == 0.0)
    assert torch.all(result.output[:, :, 1, 2:] == 0.0)
    torch.testing.assert_close(result.output.sum(dim=-1), torch.ones(1, 1, 2))


def test_epilogue_reference_fp16_inputs_yield_fp32_row_stochastic_output() -> None:
    torch.manual_seed(17)
    problem = EpilogueProblem(2, 8, 8, 2, 1, 16, DType.FP16, False)
    q = torch.randn(2, 8, 2, 16, dtype=torch.float16)
    k = torch.randn(2, 8, 1, 16, dtype=torch.float16)

    result = execute_epilogue(lower_epilogue(problem), EpilogueInputs(q, k))

    assert result.output.dtype is torch.float32
    assert torch.isfinite(result.output).all()
    torch.testing.assert_close(result.output.sum(dim=-1), torch.ones(2, 2, 8))


@pytest.mark.parametrize(
    "q_shape,k_shape",
    [
        ((2, 4, 4, 8), (2, 4, 2, 7)),  # head_dim mismatch
        ((2, 5, 4, 8), (2, 3, 2, 8)),  # key_length mismatch
    ],
)
def test_epilogue_reference_rejects_invalid_inputs(q_shape: tuple[int, ...], k_shape: tuple[int, ...]) -> None:
    problem = EpilogueProblem(2, 5, 4, 4, 2, 8, DType.FP32, False)
    q = torch.randn(q_shape)
    k = torch.randn(k_shape)

    with pytest.raises(ReferenceValidationError):
        execute_epilogue(lower_epilogue(problem), EpilogueInputs(q, k))
