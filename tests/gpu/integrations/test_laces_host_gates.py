from __future__ import annotations

from dataclasses import replace
from typing import Literal

import pytest

from opop.gpu.integrations.laces_host_gates import (
    LacesHostGateConfig,
    LacesHostGateError,
    run_laces_host_gates,
)
from opop.gpu.integrations.laces_provenance import DoneClaim


def test_host_gates_return_synthetic_done_claim() -> None:
    # Given the supported effective variant at the release blend.
    config = LacesHostGateConfig()

    # When real LACES hosts run the reference and injected protocols.
    claim = run_laces_host_gates(config)

    # Then every host, optimizer, inference, and blend gate is represented by one claim.
    assert isinstance(claim, DoneClaim)
    assert claim.release_kind == "synthetic_fixture"
    assert claim.fixture_identity == "fused_rwkv7:blend_0.5"


@pytest.mark.parametrize(
    ("fault", "gate"),
    [
        ("output", "host"),
        ("state", "recurrence"),
        ("gradient", "autograd"),
        ("update", "optimizer"),
        ("nonfinite", "finite"),
    ],
)
def test_host_gates_fail_the_intended_causal_gate(
    fault: Literal["output", "state", "gradient", "update", "nonfinite"],
    gate: str,
) -> None:
    # Given one adversarial change in the injected generated protocol.
    config = replace(LacesHostGateConfig(), fault=fault)

    # When the real host gate executes.
    # Then it rejects the causally affected contract.
    with pytest.raises(LacesHostGateError, match=gate):
        run_laces_host_gates(config)


def test_host_gates_allow_blend_one_only_with_appendix_label() -> None:
    # Given the documented appendix-only hard-write setting.
    config = LacesHostGateConfig(blend=1.0, appendix_label="appendix_blend_1")

    # When the real cache blend is executed.
    claim = run_laces_host_gates(config)

    # Then its label distinguishes it from the release gate.
    assert claim.fixture_identity == "fused_rwkv7:appendix_blend_1"


def test_host_gates_reject_nonexact_variant_and_unlabelled_blend_one() -> None:
    # Given values that are not the explicitly contracted release arguments.
    invalid_variant = LacesHostGateConfig(effective_variant="fused_rwkv7 ")
    unlabelled_blend_one = LacesHostGateConfig(blend=1.0)

    # When either gate is requested.
    # Then it fails closed before claiming execution.
    with pytest.raises(LacesHostGateError, match="effective_variant"):
        run_laces_host_gates(invalid_variant)
    with pytest.raises(LacesHostGateError, match="appendix"):
        run_laces_host_gates(unlabelled_blend_one)
