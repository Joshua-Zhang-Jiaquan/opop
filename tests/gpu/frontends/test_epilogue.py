"""Tests for the epilogue-chain frontend (plan todo 5): canonical roundtrip,
causal/noncausal variants, validation invariants, and fail-closed parsing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest

from opop.gpu.contracts import DType, RegionKind, TensorId
from opop.gpu.frontends import (
    EpilogueProblem,
    FrontendValidationError,
    lower_epilogue,
    parse_epilogue,
)


def _problem(
    batch: int = 2,
    query_length: int = 16,
    key_length: int = 16,
    query_heads: int = 4,
    key_value_heads: int = 2,
    head_dim: int = 32,
    dtype: DType = DType.FP16,
    causal: bool = False,
) -> EpilogueProblem:
    return EpilogueProblem(
        batch, query_length, key_length, query_heads, key_value_heads, head_dim, dtype, causal,
    )


def test_roundtrip_noncausal() -> None:
    problem = _problem()
    region = lower_epilogue(problem)
    assert region.kind is RegionKind.EPILOGUE_CHAIN
    assert parse_epilogue(region) == problem


def test_roundtrip_causal() -> None:
    problem = _problem(causal=True)
    region = lower_epilogue(problem)
    assert parse_epilogue(region) == problem
    # causal adds a masked_scores intermediate + causal_mask op
    assert TensorId("masked_scores") in {t.id for t in region.tensors}


def test_region_id_encodes_causality() -> None:
    assert str(lower_epilogue(_problem()).id) == "epilogue.matmul_scale_softmax.noncausal"
    assert str(lower_epilogue(_problem(causal=True)).id) == "epilogue.matmul_scale_softmax.causal"


def test_output_is_probabilities() -> None:
    region = lower_epilogue(_problem())
    assert region.outputs == (TensorId("probabilities"),)
    assert region.inputs == (TensorId("q"), TensorId("k"))


@pytest.mark.parametrize(
    "make_problem",
    [
        lambda: _problem(batch=0),
        lambda: _problem(query_length=-1),
        lambda: _problem(head_dim=0),
        lambda: _problem(query_heads=3),  # not divisible by key_value_heads=2
    ],
    ids=["batch_zero", "query_length_negative", "head_dim_zero", "heads_not_divisible"],
)
def test_invalid_problem_rejected(make_problem: Callable[[], EpilogueProblem]) -> None:
    with pytest.raises(FrontendValidationError):
        make_problem()


def test_parse_rejects_noncanonical_region() -> None:
    region = lower_epilogue(_problem())
    # Drop the softmax operation -> no longer a canonical epilogue chain.
    tampered = replace(region, operations=region.operations[:-1], outputs=(TensorId("scaled_scores"),))
    with pytest.raises(FrontendValidationError):
        parse_epilogue(tampered)


def test_parse_rejects_wrong_region_kind() -> None:
    from opop.gpu.frontends.sdpa import SdpaPhase, SdpaProblem, lower_sdpa

    sdpa_region = lower_sdpa(
        SdpaProblem(
            batch=2,
            query_length=16,
            key_length=16,
            query_heads=4,
            key_value_heads=2,
            head_dim=32,
            dtype=DType.FP16,
            causal=False,
            phase=SdpaPhase.FORWARD,
        )
    )
    with pytest.raises(FrontendValidationError):
        parse_epilogue(sdpa_region)
