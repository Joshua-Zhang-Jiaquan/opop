"""Tests for the FA split manifest + leakage audit (plan todo 10): sealed
preregistration binding, fail-closed drift rejection, tuning materialization,
and census agreement with the published benchmarks/gpu protocol."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest

from opop.gpu.contracts import SuitePhase
from opop.gpu.experiments import fa_split, preregistration
from opop.gpu.experiments.fa_split import SplitError
from opop.gpu.frontends import lower_sdpa

REPO = Path(__file__).resolve().parents[3]
GPU_BENCHMARKS = REPO / "benchmarks" / "gpu"

_SEALED = preregistration.sealed_hash()


def _manifest() -> fa_split.SplitManifest:
    return fa_split.split_manifest(_SEALED)


def _protocol() -> ModuleType:
    import sys

    if str(GPU_BENCHMARKS) not in sys.path:
        sys.path.insert(0, str(GPU_BENCHMARKS))
    spec = importlib.util.spec_from_file_location(
        "sdpa_protocol", GPU_BENCHMARKS / "sdpa_protocol.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_split_manifest_binds_the_preregistration_seal() -> None:
    manifest = _manifest()
    assert manifest.preregistration_hash == _SEALED
    assert manifest.architecture == "sm89"
    assert manifest.tuning_suite_id == "sdpa-tuning-v1"
    assert manifest.tuning_case_count == 128
    assert manifest.final_suite_id == "sdpa-final-v1"
    assert manifest.final_case_count == 128
    assert set(manifest.tuning_shapes) == {(1, 256), (1, 1024), (2, 256), (2, 1024)}
    assert set(manifest.final_shapes) == {(1, 128), (4, 512), (2, 2048), (1, 4096)}


def test_split_manifest_rejects_preregistration_drift() -> None:
    with pytest.raises(SplitError, match="drift"):
        fa_split.split_manifest("0" * 64)


def test_split_sealed_hash_is_deterministic_and_drift_sensitive() -> None:
    manifest = _manifest()
    assert fa_split.sealed_hash(manifest) == fa_split.sealed_hash(_manifest())
    tampered = replace(manifest, final_case_count=127)
    assert fa_split.sealed_hash(tampered) != fa_split.sealed_hash(manifest)


def test_audit_passes_on_the_canonical_split() -> None:
    audit = fa_split.audit_split_leakage(_manifest())
    assert audit.verdict is True
    assert audit.failed_checks == ()
    assert dict(audit.checks).keys() == {
        "preregistration_bound",
        "final_suite_matches_preregistration",
        "architecture_sole",
        "shape_census_disjoint",
        "case_counts_match_axis_grid",
    }


@pytest.mark.parametrize(
    "tamper,failed_check",
    [
        (lambda m: replace(m, preregistration_hash="0" * 64), "preregistration_bound"),
        (lambda m: replace(m, final_suite_id="sdpa-other-v1"), "final_suite_matches_preregistration"),
        (lambda m: replace(m, final_case_count=64), "final_suite_matches_preregistration"),
        (lambda m: replace(m, architecture="h100"), "architecture_sole"),
        (lambda m: replace(m, final_shapes=((1, 256), (4, 512))), "shape_census_disjoint"),
        (lambda m: replace(m, tuning_case_count=127), "case_counts_match_axis_grid"),
    ],
)
def test_audit_fails_closed_on_each_drift(
    tamper: Callable[[fa_split.SplitManifest], fa_split.SplitManifest], failed_check: str
) -> None:
    audit = fa_split.audit_split_leakage(tamper(_manifest()))
    assert audit.verdict is False
    assert failed_check in audit.failed_checks


def test_tuning_cases_materialize_128_unique_problems() -> None:
    cases = fa_split.tuning_cases()
    assert len(cases) == 128
    assert len({case.case_id for case in cases}) == 128
    assert cases[0].case_id == "sdpa-tuning-v1-000"
    first = cases[0].problem
    assert (first.batch, first.query_length, first.key_length) == (1, 256, 256)
    assert (first.query_heads, first.key_value_heads, first.head_dim) == (16, 16, 64)
    assert first.causal is False


def test_tuning_suite_manifest_binds_the_sealed_split() -> None:
    manifest = _manifest()
    suite = fa_split.tuning_suite_manifest(manifest)
    assert str(suite.id) == "sdpa-tuning-v1"
    assert suite.phase is SuitePhase.TUNING
    assert str(suite.protocol_id) == f"sha256:{fa_split.sealed_hash(manifest)}"
    assert len(suite.cases) == 128
    cases = fa_split.tuning_cases()
    for suite_case, case in zip(suite.cases, cases, strict=True):
        assert str(suite_case.id) == case.case_id
        assert str(suite_case.region_id) == str(lower_sdpa(case.problem).id)
    assert {case.seed for case in suite.cases} == {17, 29, 43}


def test_tuning_suite_manifest_refuses_a_leaked_split() -> None:
    leaked = replace(_manifest(), final_shapes=((1, 256), (4, 512)))
    with pytest.raises(SplitError, match="leakage audit failed"):
        fa_split.tuning_suite_manifest(leaked)


def test_split_census_matches_the_published_protocol() -> None:
    protocol = _protocol()
    protocol_tuning = protocol.enumerate_cases("tuning", "sm89")
    cases = fa_split.tuning_cases()
    assert [case.case_id for case in cases] == [case.case_id for case in protocol_tuning]
    assert {(case.problem.batch, case.problem.query_length) for case in cases} == {
        (case.axes.batch, case.axes.seqlen) for case in protocol_tuning
    }
    protocol_final = protocol.enumerate_cases("final", "sm89")
    assert {(case.axes.batch, case.axes.seqlen) for case in protocol_final} == set(
        _manifest().final_shapes
    )
