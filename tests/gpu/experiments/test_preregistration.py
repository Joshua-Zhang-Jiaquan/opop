"""Drift-rejection tests for the fusion + flash-attention preregistration (todo 2)."""

from __future__ import annotations

import copy

import pytest

from opop.gpu.experiments import preregistration as pre
from opop.gpu.experiments.preregistration import PreregistrationError


def test_manifest_is_deterministic() -> None:
    assert pre.sealed_hash() == pre.sealed_hash()
    assert pre.canonical_bytes() == pre.canonical_bytes()


def test_validate_accepts_canonical_manifest() -> None:
    pre.validate(pre.manifest(), pre.sealed_hash())


def test_manifest_covers_all_four_theses() -> None:
    theses = pre.manifest()["theses"]
    assert set(theses) == {"FT1", "FT2", "FT3", "FT4"}
    for thesis in theses.values():
        assert thesis["threshold"] > 0
        assert thesis["evidence_tier"] in {"T5", "T6", "T7", "T8"}


def test_performance_claims_require_gpu_tiers() -> None:
    # Analytical / emit-only / static-only evidence is capped below the
    # performance tiers (T5+), so it can never back a performance claim.
    cap = pre.CLAIM_TIER_CAP
    for non_performance in ("analytical", "emit_only", "static_only", "cpu_differential_fixture"):
        assert cap[non_performance] in {"T2", "T3"}
    assert cap["gpu_timing_exploratory"] in {"T5", "T6", "T7"}
    assert cap["sealed_vault_production"] == "T8"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m["theses"]["FT1"].__setitem__("threshold", 1.05),
        lambda m: m["seeds"].__setitem__(0, 99),
        lambda m: m["budgets"].__setitem__(0, 1),
        lambda m: m["splits"].__setitem__("final", "tampered-suite"),
        lambda m: m["theses"]["FT4"].__setitem__("evidence_tier", "T2"),
    ],
)
def test_validate_rejects_drift(mutate) -> None:
    sealed = pre.sealed_hash()
    tampered = copy.deepcopy(pre.manifest())
    mutate(tampered)
    with pytest.raises(PreregistrationError):
        pre.validate(tampered, sealed)


def test_final_suite_is_one_shot_128_cases() -> None:
    splits = pre.manifest()["splits"]
    assert splits["final"] == "sdpa-final-v1"
    assert splits["final_case_count"] == 128
    assert pre.ARCHITECTURE == "sm89"
