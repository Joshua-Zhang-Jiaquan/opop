from __future__ import annotations

from dataclasses import replace

import pytest

from opop.gpu.contracts import DType, OperationKind, RegionKind, content_id
from opop.gpu.frontends import (
    FrontendValidationError,
    SdpaPhase,
    SdpaProblem,
    lower_sdpa,
    parse_sdpa,
)


def _problem(**changes: int | bool | DType | SdpaPhase) -> SdpaProblem:
    values: dict[str, int | bool | DType | SdpaPhase] = {
        "batch": 2,
        "query_length": 5,
        "key_length": 7,
        "query_heads": 8,
        "key_value_heads": 2,
        "head_dim": 16,
        "dtype": DType.BF16,
        "causal": True,
        "phase": SdpaPhase.FORWARD_BACKWARD,
    }
    values.update(changes)
    return SdpaProblem(**values)


def test_lower_sdpa_emits_exact_gqa_causal_backward_graph() -> None:
    problem = _problem()

    region = lower_sdpa(problem)

    assert region.kind is RegionKind.SDPA
    assert region.inputs[-1] == "dout"
    assert tuple(operation.kind for operation in region.operations) == (
        OperationKind.MATMUL,
        OperationKind.SCALE,
        OperationKind.CAUSAL_MASK,
        OperationKind.SOFTMAX,
        OperationKind.MATMUL,
    )
    assert parse_sdpa(region) == problem
    assert content_id(lower_sdpa(problem)) == content_id(region)


@pytest.mark.parametrize(
    ("field", "value"),
    [("query_heads", 7), ("batch", 0), ("head_dim", -1)],
)
def test_sdpa_problem_rejects_invalid_shapes(field: str, value: int) -> None:
    with pytest.raises(FrontendValidationError):
        _problem(**{field: value})


def test_parse_sdpa_rejects_noncanonical_layout_and_semantics() -> None:
    region = lower_sdpa(_problem())
    q = region.tensors[0]
    malformed_q = replace(q, layout=replace(q.layout, strides=(1, 1, 1, 1)))
    malformed = replace(region, tensors=(malformed_q, *region.tensors[1:]))

    with pytest.raises(FrontendValidationError, match="canonical"):
        parse_sdpa(malformed)


def test_forward_phase_omits_backward_seed_tensor() -> None:
    region = lower_sdpa(_problem(phase=SdpaPhase.FORWARD, causal=False))

    assert "dout" not in region.inputs
    assert OperationKind.CAUSAL_MASK not in tuple(op.kind for op in region.operations)
    assert parse_sdpa(region).phase is SdpaPhase.FORWARD
