"""CPU numerical-equivalence fixture tests for the eager baseline runner
(plan todo 9): eager per-op execution must match the reference oracles within
dtype tolerances, account kernel launches, and keep timing GPU-gated."""

from __future__ import annotations

import pytest
import torch

from opop.gpu.bench.eager import (
    RWKV7_EAGER_KERNELS_PER_STEP,
    EagerError,
    EagerTimingUnavailable,
    execute_epilogue_eager,
    execute_rwkv7_eager,
    execute_sdpa_eager,
    require_cuda_for_timing,
)
from opop.gpu.contracts import DType
from opop.gpu.frontends import (
    EpilogueProblem,
    LacesRwkv7Problem,
    SdpaPhase,
    SdpaProblem,
    lower_epilogue,
    lower_laces_rwkv7,
    lower_sdpa,
)
from opop.gpu.reference import (
    EpilogueInputs,
    Rwkv7Inputs,
    SdpaInputs,
    execute_epilogue,
    execute_rwkv7,
    execute_sdpa,
)
from opop.gpu.search.roofline import epilogue_eager_plan
from opop.gpu.verify import DEFAULT_TOLERANCES


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, dtype: DType) -> None:
    spec = DEFAULT_TOLERANCES.output[dtype]
    torch.testing.assert_close(actual, expected, rtol=spec.rtol, atol=spec.atol)


@pytest.mark.parametrize("causal", [False, True])
def test_epilogue_eager_matches_reference_fp32(causal: bool) -> None:
    torch.manual_seed(17)
    problem = EpilogueProblem(2, 5, 5, 4, 2, 8, DType.FP32, causal)
    region = lower_epilogue(problem)
    q = torch.randn(2, 5, 4, 8)
    k = torch.randn(2, 5, 2, 8)
    eager = execute_epilogue_eager(region, EpilogueInputs(q, k))
    reference = execute_epilogue(region, EpilogueInputs(q, k))
    _assert_close(eager.output, reference.output, DType.FP32)
    assert eager.kernel_count == len(epilogue_eager_plan(problem).steps)
    assert eager.kernel_count == (4 if causal else 3)
    assert len(eager.intermediates) == (3 if causal else 2)


def test_epilogue_eager_matches_reference_fp16() -> None:
    torch.manual_seed(29)
    problem = EpilogueProblem(2, 8, 8, 2, 1, 16, DType.FP16, True)
    region = lower_epilogue(problem)
    q = torch.randn(2, 8, 2, 16, dtype=torch.float16)
    k = torch.randn(2, 8, 1, 16, dtype=torch.float16)
    eager = execute_epilogue_eager(region, EpilogueInputs(q, k))
    reference = execute_epilogue(region, EpilogueInputs(q, k))
    assert eager.output.dtype is torch.float32
    _assert_close(eager.output, reference.output, DType.FP16)


@pytest.mark.parametrize("causal", [False, True])
def test_sdpa_eager_matches_reference_forward_fp32(causal: bool) -> None:
    torch.manual_seed(43)
    problem = SdpaProblem(2, 5, 5, 4, 2, 8, DType.FP32, causal, SdpaPhase.FORWARD)
    region = lower_sdpa(problem)
    q = torch.randn(2, 5, 4, 8)
    k = torch.randn(2, 5, 2, 8)
    v = torch.randn(2, 5, 2, 8)
    eager = execute_sdpa_eager(region, SdpaInputs(q, k, v))
    reference = execute_sdpa(region, SdpaInputs(q, k, v))
    _assert_close(eager.output, reference.output, DType.FP32)
    assert reference.gradients is None
    assert eager.kernel_count == (5 if causal else 4)
    assert len(eager.intermediates) == (3 if causal else 2)


def test_sdpa_eager_matches_reference_forward_fp16() -> None:
    torch.manual_seed(17)
    problem = SdpaProblem(1, 8, 8, 2, 1, 16, DType.FP16, False, SdpaPhase.FORWARD)
    region = lower_sdpa(problem)
    q = torch.randn(1, 8, 2, 16, dtype=torch.float16)
    k = torch.randn(1, 8, 1, 16, dtype=torch.float16)
    v = torch.randn(1, 8, 1, 16, dtype=torch.float16)
    eager = execute_sdpa_eager(region, SdpaInputs(q, k, v))
    reference = execute_sdpa(region, SdpaInputs(q, k, v))
    _assert_close(eager.output, reference.output, DType.FP16)


def test_sdpa_eager_rejects_backward_phase() -> None:
    problem = SdpaProblem(1, 4, 4, 1, 1, 8, DType.FP32, False, SdpaPhase.FORWARD_BACKWARD)
    region = lower_sdpa(problem)
    dout = torch.randn(1, 4, 1, 8)
    with pytest.raises(EagerError):
        execute_sdpa_eager(region, SdpaInputs(torch.randn(1, 4, 1, 8), torch.randn(1, 4, 1, 8), torch.randn(1, 4, 1, 8), dout))


@pytest.mark.parametrize("has_initial_state", [False, True])
def test_rwkv7_eager_matches_reference_fp32(has_initial_state: bool) -> None:
    torch.manual_seed(29)
    problem = LacesRwkv7Problem(1, 4, 2, 8, 8, DType.FP32, has_initial_state)
    region = lower_laces_rwkv7(problem)
    key_shape = (1, 4, 2, 8)
    value_shape = (1, 4, 2, 8)
    streams = [torch.randn(key_shape) for _ in range(5)]
    streams[1] = -torch.nn.functional.softplus(streams[1])
    v = torch.randn(value_shape)
    state = torch.randn(1, 2, 8, 8) if has_initial_state else None
    inputs = Rwkv7Inputs(streams[0], streams[1], streams[2], v, streams[3], streams[4], state)
    eager = execute_rwkv7_eager(region, inputs)
    reference = execute_rwkv7(region, inputs)
    _assert_close(eager.output, reference.output, DType.FP32)
    assert eager.final_state is not None
    assert eager.state_trace is not None
    _assert_close(eager.final_state, reference.final_state, DType.FP32)
    _assert_close(eager.state_trace, reference.state_trace, DType.FP32)
    assert eager.kernel_count == RWKV7_EAGER_KERNELS_PER_STEP * problem.sequence


def test_rwkv7_eager_matches_reference_fp16() -> None:
    torch.manual_seed(43)
    problem = LacesRwkv7Problem(1, 3, 1, 4, 4, DType.FP16, False)
    region = lower_laces_rwkv7(problem)
    key_shape = (1, 3, 1, 4)
    streams = [torch.randn(key_shape, dtype=torch.float16) for _ in range(5)]
    streams[1] = -torch.nn.functional.softplus(streams[1])
    v = torch.randn(1, 3, 1, 4, dtype=torch.float16)
    inputs = Rwkv7Inputs(streams[0], streams[1], streams[2], v, streams[3], streams[4], None)
    eager = execute_rwkv7_eager(region, inputs)
    reference = execute_rwkv7(region, inputs)
    _assert_close(eager.output, reference.output, DType.FP16)


def test_eager_rejects_invalid_inputs() -> None:
    problem = EpilogueProblem(1, 4, 4, 1, 1, 8, DType.FP32, False)
    region = lower_epilogue(problem)
    with pytest.raises(EagerError):
        execute_epilogue_eager(region, EpilogueInputs(torch.randn(1, 3, 1, 8), torch.randn(1, 4, 1, 8)))


def test_eager_timing_is_gpu_gated() -> None:
    if torch.cuda.is_available():
        pytest.skip("CUDA is available; the GPU gate cannot be observed on this machine")
    with pytest.raises(EagerTimingUnavailable):
        require_cuda_for_timing()
