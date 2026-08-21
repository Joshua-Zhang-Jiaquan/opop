"""Tests for the FA emit + static census (plan todo 11): rejection taxonomy,
fail-closed split binding, emission-denied accounting, and seal determinism."""

from __future__ import annotations

from dataclasses import replace

import pytest

from opop.gpu.contracts import Capability, CapabilityMode, EnvironmentId, EnvironmentManifest
from opop.gpu.experiments import fa_census, fa_split
from opop.gpu.experiments.fa_census import CensusError


def _split() -> fa_split.SplitManifest:
    from opop.gpu.experiments import preregistration

    return fa_split.split_manifest(preregistration.sealed_hash())


def _environment(triton: CapabilityMode) -> EnvironmentManifest:
    return EnvironmentManifest(
        EnvironmentId("environment.sm89.cpu-test"),
        "3.12",
        "synthetic-cpu",
        89,
        "none",
        "none",
        (),
        (
            Capability("triton", triton),
            Capability("sandbox", CapabilityMode.UNAVAILABLE),
        ),
    )


def test_census_taxonomy_and_totals_on_a_tuning_subset() -> None:
    cases = fa_split.tuning_cases()[:2]
    report = fa_census.run_fa_census(_environment(CapabilityMode.EMIT_ONLY), _split(), cases)

    assert report.totals.cases == 2
    assert [case.case_id for case in report.cases] == [case.case_id for case in cases]
    assert report.totals.candidates_emitted > 0
    assert report.totals.emission_denied == 0
    assert report.totals.static_fail == 0
    assert report.totals.static_pass == report.totals.candidates_emitted
    assert report.totals.failing_check_histogram == ()
    for case in report.cases:
        for candidate in case.candidates:
            assert candidate.mode == "emit_only"
            assert candidate.verdict == fa_census.VERDICT_STATIC_PASS
            assert candidate.failed_checks == ()
            assert "prerequisite.candidate_mode" in candidate.unavailable_checks


def test_census_accounts_emission_denied_candidates() -> None:
    cases = fa_split.tuning_cases()[:1]
    report = fa_census.run_fa_census(_environment(CapabilityMode.UNAVAILABLE), _split(), cases)

    assert report.totals.candidates_emitted > 0
    assert report.totals.emission_denied == report.totals.candidates_emitted
    assert report.totals.static_pass == 0
    for candidate in report.cases[0].candidates:
        assert candidate.verdict == fa_census.VERDICT_EMISSION_DENIED
        assert candidate.emission_reason == "capability_denied"


def test_census_refuses_a_leaked_split() -> None:
    leaked = replace(_split(), final_shapes=((1, 256), (4, 512)))
    with pytest.raises(CensusError, match="leakage audit failed"):
        fa_census.run_fa_census(_environment(CapabilityMode.EMIT_ONLY), leaked)


def test_census_refuses_empty_case_selection() -> None:
    with pytest.raises(CensusError, match="at least one case"):
        fa_census.run_fa_census(_environment(CapabilityMode.EMIT_ONLY), _split(), ())


def test_census_seal_is_deterministic_and_drift_sensitive() -> None:
    environment = _environment(CapabilityMode.EMIT_ONLY)
    cases = fa_split.tuning_cases()[:1]
    first = fa_census.run_fa_census(environment, _split(), cases)
    second = fa_census.run_fa_census(environment, _split(), cases)
    assert fa_census.sealed_hash(first) == fa_census.sealed_hash(second)
    assert first.split_hash == fa_split.sealed_hash(_split())
    tampered = replace(first, environment_id="environment.other")
    assert fa_census.sealed_hash(tampered) != fa_census.sealed_hash(first)
