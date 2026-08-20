from __future__ import annotations

import torch
import torch.nn.functional as functional

from opop.gpu.contracts import DType
from opop.gpu.frontends import SdpaPhase, SdpaProblem, lower_sdpa
from opop.gpu.reference import SdpaInputs, execute_sdpa


def _repeat_kv(value: torch.Tensor, groups: int) -> torch.Tensor:
    return value.repeat_interleave(groups, dim=2)


def test_sdpa_reference_matches_pytorch_causal_gqa() -> None:
    torch.manual_seed(17)
    problem = SdpaProblem(2, 5, 5, 4, 2, 8, DType.FP32, True, SdpaPhase.FORWARD)
    q = torch.randn(2, 5, 4, 8)
    k = torch.randn(2, 5, 2, 8)
    v = torch.randn(2, 5, 2, 8)

    result = execute_sdpa(lower_sdpa(problem), SdpaInputs(q, k, v))
    expected = functional.scaled_dot_product_attention(
        q.transpose(1, 2),
        _repeat_kv(k, 2).transpose(1, 2),
        _repeat_kv(v, 2).transpose(1, 2),
        dropout_p=0.0,
        is_causal=True,
    ).transpose(1, 2)

    torch.testing.assert_close(result.output, expected)
    assert result.gradients is None


def test_sdpa_reference_returns_exact_fixed_loss_gradients() -> None:
    torch.manual_seed(29)
    problem = SdpaProblem(1, 3, 4, 4, 1, 5, DType.FP32, False, SdpaPhase.FORWARD_BACKWARD)
    q = torch.randn(1, 3, 4, 5)
    k = torch.randn(1, 4, 1, 5)
    v = torch.randn(1, 4, 1, 5)
    dout = torch.randn(1, 3, 4, 5)

    result = execute_sdpa(lower_sdpa(problem), SdpaInputs(q, k, v, dout))

    q_expected = q.detach().requires_grad_(True)
    k_expected = k.detach().requires_grad_(True)
    v_expected = v.detach().requires_grad_(True)
    expected = functional.scaled_dot_product_attention(
        q_expected.transpose(1, 2),
        _repeat_kv(k_expected, 4).transpose(1, 2),
        _repeat_kv(v_expected, 4).transpose(1, 2),
        dropout_p=0.0,
        is_causal=False,
    ).transpose(1, 2)
    expected_gradients = torch.autograd.grad((expected * dout).sum(), (q_expected, k_expected, v_expected))

    assert result.gradients is not None
    torch.testing.assert_close(result.output, expected)
    for actual, reference in zip(result.gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual, reference)
