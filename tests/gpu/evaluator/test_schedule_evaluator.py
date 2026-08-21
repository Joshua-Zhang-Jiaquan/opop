"""Tests for the capability-aware schedule evaluator (plan todo 8): STATIC runs
on CPU over real emitted candidates; GPU stages degrade fail-closed with typed
reasons; failures are typed candidate outcomes; the subpackage imports without
the GPU stack."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from opop.gpu.artifacts import ArtifactKind, sha256_id
from opop.gpu.backends.triton.compiler import CompileRequest, CompileResult, CompileUnavailable
from opop.gpu.contracts import (
    Capability,
    CapabilityMode,
    ContentId,
    DType,
    EnvironmentId,
    EnvironmentManifest,
    SuiteCase,
    SuiteCaseId,
    SuiteId,
    SuiteManifest,
    SuitePhase,
)
from opop.gpu.evaluator import (
    DegradationReason,
    ScheduleEvaluator,
    StageUnavailableError,
)
from opop.gpu.frontends import SdpaPhase, SdpaProblem, lower_sdpa
from opop.gpu.search import (
    Architecture,
    CandidateParameters,
    Fidelity,
    OperationFamily,
    SearchSuite,
)
from opop.gpu.search.budget import StageCostEstimate, StageReservation
from opop.gpu.search.domain import EvaluationFailure, GpuSearchError
from opop.gpu.search.identity import SearchCacheIdentity, SearchContext, candidate_id, schedule_id


class _FakeCompiler:
    def compile(self, request: CompileRequest) -> CompileResult:
        del request
        return CompileUnavailable("test compiler does not compile")


def _problem(head_dim: int = 16) -> SdpaProblem:
    return SdpaProblem(1, 16, 16, 1, 1, head_dim, DType.FP16, False, SdpaPhase.FORWARD)


def _environment(triton: CapabilityMode, sandbox: CapabilityMode) -> EnvironmentManifest:
    return EnvironmentManifest(
        EnvironmentId("environment.evaluator"),
        "3.12",
        "synthetic-cpu",
        89,
        "synthetic",
        "synthetic",
        (),
        (Capability("triton", triton), Capability("sandbox", sandbox)),
    )


def _suite(problem: SdpaProblem) -> SuiteManifest:
    region_id = lower_sdpa(problem).id
    return SuiteManifest(
        SuiteId("suite.evaluator"),
        SuitePhase.TUNING,
        ContentId(f"sha256:{'c' * 64}"),
        (
            SuiteCase(SuiteCaseId("case.one"), region_id, 7),
            SuiteCase(SuiteCaseId("case.two"), region_id, 11),
        ),
    )


def _candidate(tile_m: int = 16, tile_n: int = 16, stages: int = 2) -> CandidateParameters:
    return CandidateParameters("candidate.evaluator", tile_m, tile_n, stages)


def _identity(candidate: CandidateParameters, fidelity: Fidelity) -> SearchCacheIdentity:
    context = SearchContext(
        *(
            sha256_id(f"evaluator.{label}".encode())
            for label in (
                "policy", "semantic", "environment", "compiler",
                "backend", "input", "suite", "method",
            )
        )
    )
    return SearchCacheIdentity(
        context, 17, OperationFamily.ATTENTION, Architecture.SM89, SearchSuite.TUNING,
        schedule_id(candidate), candidate_id(candidate), fidelity,
    )


def _evaluator(
    triton: CapabilityMode = CapabilityMode.EMIT_ONLY,
    sandbox: CapabilityMode = CapabilityMode.UNAVAILABLE,
    available_vram_bytes: int = 10 * 1024**3,
    compiler: _FakeCompiler | None = None,
    problem: SdpaProblem | None = None,
) -> ScheduleEvaluator:
    chosen = problem or _problem()
    return ScheduleEvaluator(
        chosen, _environment(triton, sandbox), _suite(chosen), available_vram_bytes, compiler
    )


def _reservation(
    evaluator: ScheduleEvaluator, identity: SearchCacheIdentity, candidate: CandidateParameters
) -> StageReservation:
    return StageReservation(identity, evaluator.estimate(identity, candidate))


def test_static_stage_passes_on_cpu_with_a_real_emitted_candidate() -> None:
    evaluator = _evaluator()
    candidate = _candidate()
    identity = _identity(candidate, Fidelity.STATIC)
    evaluation = evaluator.evaluate(identity, candidate, _reservation(evaluator, identity, candidate))
    assert evaluation.outcome.failure is None
    assert evaluation.outcome.stage is Fidelity.STATIC
    assert evaluation.score is None
    assert evaluation.failure_artifact_id is None
    assert [artifact.kind for artifact in evaluation.artifacts] == [
        ArtifactKind.SOURCE,
        ArtifactKind.MANIFEST,
    ]
    source = evaluation.artifacts[0].payload.decode("utf-8")
    assert "opop_sdpa_forward" in source
    assert "block_m: tl.constexpr = 16" in source


def test_static_evaluation_is_deterministic() -> None:
    evaluator = _evaluator()
    candidate = _candidate()
    identity = _identity(candidate, Fidelity.STATIC)
    first = evaluator.evaluate(identity, candidate, _reservation(evaluator, identity, candidate))
    second = evaluator.evaluate(identity, candidate, _reservation(evaluator, identity, candidate))
    assert first == second


@pytest.mark.parametrize(
    "fidelity",
    [Fidelity.COMPILE, Fidelity.MICRO, Fidelity.REPRESENTATIVE, Fidelity.FULL_TUNING],
)
def test_gpu_stages_degrade_with_typed_reasons_on_cpu(fidelity: Fidelity) -> None:
    evaluator = _evaluator()
    candidate = _candidate()
    identity = _identity(candidate, fidelity)
    with pytest.raises(StageUnavailableError) as raised:
        evaluator.evaluate(identity, candidate, _reservation(evaluator, identity, candidate))
    assert raised.value.fidelity is fidelity
    assert raised.value.reason is DegradationReason.TRITON_UNAVAILABLE


def test_gpu_stages_stay_fail_closed_even_in_capable_environments() -> None:
    evaluator = _evaluator(
        triton=CapabilityMode.EXECUTE, sandbox=CapabilityMode.EXECUTE, compiler=_FakeCompiler()
    )
    assert all(stage.available for stage in evaluator.capabilities)
    candidate = _candidate()
    identity = _identity(candidate, Fidelity.COMPILE)
    with pytest.raises(StageUnavailableError) as raised:
        evaluator.evaluate(identity, candidate, _reservation(evaluator, identity, candidate))
    assert raised.value.reason is DegradationReason.EXECUTION_UNAVAILABLE


def test_unmappable_candidate_is_rejected_with_failure_evidence() -> None:
    evaluator = _evaluator()
    candidate = _candidate(tile_m=15)
    identity = _identity(candidate, Fidelity.STATIC)
    evaluation = evaluator.evaluate(identity, candidate, _reservation(evaluator, identity, candidate))
    assert evaluation.outcome.failure is EvaluationFailure.REJECTED
    assert evaluation.failure_artifact_id is not None
    assert evaluation.failure_artifact_id == evaluation.artifacts[0].content_id
    payload = evaluation.artifacts[0].payload.decode("utf-8")
    assert '"failure":"rejected"' in payload


def test_resource_ineligible_candidate_is_rejected() -> None:
    evaluator = _evaluator(problem=_problem(head_dim=256))
    candidate = _candidate(tile_m=128, tile_n=128)
    identity = _identity(candidate, Fidelity.STATIC)
    evaluation = evaluator.evaluate(identity, candidate, _reservation(evaluator, identity, candidate))
    assert evaluation.outcome.failure is EvaluationFailure.REJECTED
    assert "resource-ineligible" in evaluation.artifacts[0].payload.decode("utf-8")


def test_candidate_above_the_vram_ceiling_is_infeasible() -> None:
    evaluator = _evaluator(available_vram_bytes=1024)
    candidate = _candidate()
    identity = _identity(candidate, Fidelity.STATIC)
    evaluation = evaluator.evaluate(identity, candidate, _reservation(evaluator, identity, candidate))
    assert evaluation.outcome.failure is EvaluationFailure.INFEASIBLE


def test_stage_estimates_are_deterministic_constants() -> None:
    evaluator = _evaluator()
    candidate = _candidate()
    expected = {
        Fidelity.STATIC: StageCostEstimate(0.0, 0.0),
        Fidelity.COMPILE: StageCostEstimate(1.0, 120.0),
        Fidelity.MICRO: StageCostEstimate(1.0, 10.0),
        Fidelity.REPRESENTATIVE: StageCostEstimate(5.0, 180.0),
        Fidelity.FULL_TUNING: StageCostEstimate(5.0, 180.0),
    }
    for fidelity, estimate in expected.items():
        identity = _identity(candidate, fidelity)
        assert evaluator.estimate(identity, candidate) == estimate


def test_evaluation_requires_matching_reservation_and_attention_family() -> None:
    evaluator = _evaluator()
    candidate = _candidate()
    identity = _identity(candidate, Fidelity.STATIC)
    other = _candidate(stages=3)
    foreign = StageReservation(_identity(other, Fidelity.STATIC), StageCostEstimate(0.0, 0.0))
    with pytest.raises(GpuSearchError):
        evaluator.evaluate(identity, candidate, foreign)
    family = _identity(candidate, Fidelity.STATIC)
    drifted = SearchCacheIdentity(
        family.context, 17, OperationFamily.MATMUL, Architecture.SM89, SearchSuite.TUNING,
        family.schedule_id, family.candidate_id, Fidelity.STATIC,
    )
    with pytest.raises(GpuSearchError):
        evaluator.evaluate(drifted, candidate, StageReservation(drifted, StageCostEstimate(0.0, 0.0)))


def test_evaluator_identity_is_stable_and_unbound() -> None:
    evaluator = _evaluator()
    assert evaluator.backend == sha256_id(b"opop.gpu.evaluator.schedule.v1")
    assert evaluator.score_upper_bound is None
    assert evaluator.region == lower_sdpa(_problem())


def test_evaluator_subpackage_imports_without_the_gpu_stack() -> None:
    repository = Path(__file__).resolve().parents[3]
    code = (
        "import sys; import opop.gpu.evaluator;"
        " assert 'triton' not in sys.modules;"
        " assert opop.gpu.evaluator.ScheduleEvaluator is not None"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "PYTHONPATH": str(repository / "src")},
        check=False,
    )
    assert result.returncode == 0, result.stderr
