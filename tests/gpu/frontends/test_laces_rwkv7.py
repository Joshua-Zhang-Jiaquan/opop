from __future__ import annotations

from dataclasses import replace

import pytest

from opop.gpu.contracts import DType, RegionKind, TensorRole, content_id
from opop.gpu.frontends import (
    FrontendValidationError,
    LacesRwkv7Problem,
    lower_laces_rwkv7,
    parse_laces_rwkv7,
)


def _problem(**changes: int | bool | DType) -> LacesRwkv7Problem:
    values: dict[str, int | bool | DType] = {
        "batch": 2,
        "sequence": 5,
        "heads": 3,
        "key_dim": 4,
        "value_dim": 6,
        "dtype": DType.FP16,
        "has_initial_state": True,
    }
    values.update(changes)
    return LacesRwkv7Problem(**values)


def test_lower_rwkv7_emits_recurrence_core_only_with_fp32_state() -> None:
    problem = _problem()

    region = lower_laces_rwkv7(problem)

    assert region.kind is RegionKind.RWKV7_RECURRENCE
    assert len(region.operations) == 1
    assert tuple(tensor.id for tensor in region.tensors) == (
        "r", "w", "k", "v", "kk", "a", "initial_state", "pre_norm_y", "final_state",
    )
    pre_norm, final_state = region.tensors[-2:]
    assert pre_norm.dtype is DType.FP16
    assert final_state.dtype is DType.FP32 and final_state.role is TensorRole.STATE
    assert parse_laces_rwkv7(region) == problem
    assert content_id(lower_laces_rwkv7(problem)) == content_id(region)


def test_lower_rwkv7_omits_optional_initial_state() -> None:
    region = lower_laces_rwkv7(_problem(has_initial_state=False))

    assert "initial_state" not in region.inputs
    assert all(tensor.id != "initial_state" for tensor in region.tensors)
    assert parse_laces_rwkv7(region).has_initial_state is False


def test_parse_rwkv7_rejects_wrong_state_shape_and_output_dtype() -> None:
    region = lower_laces_rwkv7(_problem())
    final_state = region.tensors[-1]
    malformed_state = replace(final_state, shape=(2, 3, 6, 4))

    with pytest.raises(FrontendValidationError, match="canonical"):
        parse_laces_rwkv7(replace(region, tensors=(*region.tensors[:-1], malformed_state)))

    pre_norm = region.tensors[-2]
    malformed_output = replace(pre_norm, dtype=DType.FP32)
    with pytest.raises(FrontendValidationError, match="canonical"):
        parse_laces_rwkv7(
            replace(region, tensors=(*region.tensors[:-2], malformed_output, final_state)),
        )


@pytest.mark.parametrize("field", ["batch", "sequence", "heads", "key_dim", "value_dim"])
def test_rwkv7_problem_rejects_nonpositive_dimensions(field: str) -> None:
    with pytest.raises(FrontendValidationError):
        _problem(**{field: 0})
