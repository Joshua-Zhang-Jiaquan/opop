"""Capability-aware schedule evaluator (plan todo 8).

A concrete :class:`~opop.gpu.search.evaluator.SearchEvaluator` for the SDPA
flagship that runs the verification pipeline ``emit -> static -> [compile ->
differential -> measure]`` as far as the environment allows:

* STATIC is CPU-safe: the candidate is mapped through the schedule bridge,
  emitted as real Triton source, and judged by ``static_checks``. The stage
  passes iff no check FAILs and every non-``prerequisite.*`` check PASSes —
  the GPU prerequisites (candidate mode, sandbox, backend capability/identity)
  degrade to UNAVAILABLE on CPU without failing the stage (typed degradation).
* COMPILE / MICRO / REPRESENTATIVE / FULL_TUNING need a GPU stack; without one
  they raise :class:`StageUnavailableError` carrying their typed
  :class:`DegradationReason`. Degradation is evidence, never a silent skip, and
  a degraded stage never fabricates an outcome.

Failures inside the STATIC stage are typed candidate outcomes: INFEASIBLE
(exceeds the 90% VRAM ceiling) or REJECTED (unmappable schedule,
resource-ineligible schedule, emission denied, or failing static checks).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Final, assert_never

from opop.gpu.artifacts import (
    ArtifactId,
    ArtifactKind,
    ArtifactRecord,
    canonical_json_bytes,
    make_artifact,
    sha256_id,
)
from opop.gpu.backends.triton.compiler import TritonCompiler
from opop.gpu.backends.triton.emission import (
    CandidateEmission,
    EmissionPlan,
    GenerationContext,
    emit_candidate,
)
from opop.gpu.backends.triton.schedules import SdpaSchedule, assess_sdpa_schedule
from opop.gpu.backends.triton.templates import RenderedSource, TemplateId, render_templates
from opop.gpu.contracts import (
    Backend,
    CandidateMode,
    CheckStatus,
    ContentId,
    EnvironmentManifest,
    LaunchSpec,
    NamedInt,
    ScheduleSpec,
    SemanticRegion,
    SuiteCase,
    SuiteManifest,
    VerificationCheck,
)
from opop.gpu.frontends import SdpaPhase, SdpaProblem, lower_sdpa
from opop.gpu.search.budget import StageCostEstimate, StageReservation
from opop.gpu.search.domain import (
    VRAM_FRACTION,
    AttemptIdentity,
    AttemptOutcome,
    BackendId,
    CandidateParameters,
    EvaluationFailure,
    Fidelity,
    GpuSearchError,
    ModelMethodId,
    OperationFamily,
)
from opop.gpu.search.evaluator import StageEvaluation
from opop.gpu.search.identity import SearchCacheIdentity, candidate_id
from opop.gpu.search.schedule_bridge import ScheduleBridgeError, sdpa_schedule_from_candidate
from opop.gpu.verify import ExecutionArtifacts, ObservedIdentity
from opop.gpu.verify.checks_static import static_checks

from .capability import DegradationReason, StageCapability, assess_stage_capabilities

__all__ = ["ScheduleEvaluator", "StageUnavailableError"]

_BACKEND_LABEL: Final[bytes] = b"opop.gpu.evaluator.schedule.v1"
_STAGE_COSTS: Final[dict[Fidelity, StageCostEstimate]] = {
    Fidelity.STATIC: StageCostEstimate(0.0, 0.0),
    Fidelity.COMPILE: StageCostEstimate(1.0, 120.0),
    Fidelity.MICRO: StageCostEstimate(1.0, 10.0),
    Fidelity.REPRESENTATIVE: StageCostEstimate(5.0, 180.0),
    Fidelity.FULL_TUNING: StageCostEstimate(5.0, 180.0),
}


@dataclass(frozen=True, slots=True)
class StageUnavailableError(GpuSearchError):
    """Typed degradation: the environment cannot run this fidelity stage."""

    fidelity: Fidelity
    reason: DegradationReason

    def __str__(self) -> str:
        return f"stage {self.fidelity.value} is unavailable: {self.reason.value}"


class _EmitOnlyExecutor:
    """Static-check executor for emit-only candidates (never executes kernels)."""

    def __init__(self, binary_id: ContentId) -> None:
        self._identity = ObservedIdentity(Backend.TRITON, binary_id)

    def identity(self) -> ObservedIdentity:
        return self._identity

    def execute(self, region: SemanticRegion, case: SuiteCase, inputs: object) -> ExecutionArtifacts:
        raise StageUnavailableError(Fidelity.MICRO, DegradationReason.EXECUTION_UNAVAILABLE)


class ScheduleEvaluator:
    """SearchEvaluator over emit->static with typed GPU-stage degradation."""

    def __init__(
        self,
        problem: SdpaProblem,
        environment: EnvironmentManifest,
        suite: SuiteManifest,
        available_vram_bytes: int,
        compiler: TritonCompiler | None = None,
    ) -> None:
        if type(problem) is not SdpaProblem:
            raise GpuSearchError("schedule evaluator requires an SdpaProblem")
        if type(environment) is not EnvironmentManifest:
            raise GpuSearchError("schedule evaluator requires an EnvironmentManifest")
        if type(suite) is not SuiteManifest:
            raise GpuSearchError("schedule evaluator requires a SuiteManifest")
        if available_vram_bytes < 0:
            raise GpuSearchError("schedule evaluator available VRAM must be nonnegative")
        self._problem = problem
        self._region = lower_sdpa(problem)
        self._environment = environment
        self._suite = suite
        self._available_vram_bytes = available_vram_bytes
        self._compiler = compiler
        self._executor = _EmitOnlyExecutor(ContentId(str(sha256_id(_BACKEND_LABEL))))

    @property
    def backend(self) -> ArtifactId:
        return sha256_id(_BACKEND_LABEL)

    @property
    def score_upper_bound(self) -> float | None:
        return None

    @property
    def region(self) -> SemanticRegion:
        return self._region

    @property
    def capabilities(self) -> tuple[StageCapability, ...]:
        return assess_stage_capabilities(self._environment, self._compiler)

    def estimate(self, identity: SearchCacheIdentity, candidate: CandidateParameters) -> StageCostEstimate:
        del candidate
        return _STAGE_COSTS[identity.fidelity]

    def evaluate(
        self,
        identity: SearchCacheIdentity,
        candidate: CandidateParameters,
        reservation: StageReservation,
    ) -> StageEvaluation:
        self._require_reserved(identity, candidate, reservation)
        capability = next(item for item in self.capabilities if item.fidelity is identity.fidelity)
        if not capability.available:
            assert capability.reason is not None
            raise StageUnavailableError(identity.fidelity, capability.reason)
        match identity.fidelity:
            case Fidelity.STATIC:
                return self._evaluate_static(identity, candidate)
            case Fidelity.COMPILE | Fidelity.MICRO | Fidelity.REPRESENTATIVE | Fidelity.FULL_TUNING:
                # Environment capability was checked above; the GPU pipeline for
                # these stages lands with the GPU-gated waves (todos 13/17/18).
                # Until then they degrade fail-closed even in capable environments.
                raise StageUnavailableError(identity.fidelity, DegradationReason.EXECUTION_UNAVAILABLE)
            case unreachable:
                assert_never(unreachable)

    def _require_reserved(
        self,
        identity: SearchCacheIdentity,
        candidate: CandidateParameters,
        reservation: StageReservation,
    ) -> None:
        if reservation.identity != identity or candidate_id(candidate) != identity.candidate_id:
            raise GpuSearchError("schedule evaluation requires its exact reservation and candidate")
        if identity.operation_family is not OperationFamily.ATTENTION:
            raise GpuSearchError("schedule evaluator only serves the SDPA attention family")

    def _evaluate_static(
        self, identity: SearchCacheIdentity, candidate: CandidateParameters
    ) -> StageEvaluation:
        failure: EvaluationFailure | None = None
        detail = ""
        source: str | None = None
        checks: tuple[VerificationCheck, ...] = ()
        if candidate.required_vram_bytes > self._available_vram_bytes * VRAM_FRACTION:
            failure = EvaluationFailure.INFEASIBLE
            detail = "candidate exceeds 90% of available VRAM"
        else:
            emitted = self._emit(candidate)
            if isinstance(emitted, str):
                failure, detail = EvaluationFailure.REJECTED, emitted
            else:
                source = emitted.source
                checks = static_checks(
                    self._region, emitted.candidate, self._environment, self._suite, self._executor
                )
                if not self._static_passed(checks):
                    failure, detail = EvaluationFailure.REJECTED, "static checks did not pass"
        outcome = self._outcome(identity, candidate, failure)
        return self._evaluation(identity, outcome, failure, detail, source, checks)

    def _emit(self, candidate: CandidateParameters) -> CandidateEmission | str:
        """Emit the candidate's kernel source; returns the emission or a rejection detail."""
        try:
            schedule = sdpa_schedule_from_candidate(candidate, self._problem)
        except ScheduleBridgeError as error:
            return str(error)
        assessment = assess_sdpa_schedule(self._problem, schedule, self._environment.target_sm)
        if not assessment.eligible:
            reason = assessment.reason.value if assessment.reason is not None else "ineligible"
            return f"schedule is resource-ineligible: {reason}"
        plan = EmissionPlan(
            self._region.id,
            self._schedule_spec(schedule),
            assessment.resources,
            self._rendered(schedule),
        )
        context = GenerationContext(self._environment.target_sm, self._environment, self._compiler)
        emission = emit_candidate(plan, context)
        if emission.candidate.mode is CandidateMode.UNAVAILABLE:
            reason = emission.reason.value if emission.reason is not None else "unavailable"
            return f"emission denied: {reason}"
        return emission

    def _schedule_spec(self, schedule: SdpaSchedule) -> ScheduleSpec:
        problem = self._problem
        return ScheduleSpec(
            Backend.TRITON,
            (
                NamedInt("block_m", schedule.block_m),
                NamedInt("block_n", schedule.block_n),
                NamedInt("head_dim_tile", schedule.head_dim_tile),
            ),
            LaunchSpec(
                (
                    ceil(problem.query_length / schedule.block_m),
                    problem.batch * problem.query_heads,
                    1,
                ),
                (schedule.num_warps * 32, 1, 1),
                schedule.num_warps,
                schedule.num_stages,
            ),
        )

    def _rendered(self, schedule: SdpaSchedule) -> RenderedSource:
        bindings = {
            "BLOCK_M": schedule.block_m,
            "BLOCK_N": schedule.block_n,
            "HEAD_DIM_TILE": schedule.head_dim_tile,
            "NUM_WARPS": schedule.num_warps,
            "NUM_STAGES": schedule.num_stages,
            "CAUSAL": self._problem.causal,
        }
        match self._problem.phase:
            case SdpaPhase.FORWARD:
                template_ids: tuple[TemplateId, ...] = (TemplateId.SDPA_FORWARD,)
            case SdpaPhase.FORWARD_BACKWARD:
                template_ids = (TemplateId.SDPA_FORWARD, TemplateId.SDPA_BACKWARD)
            case unreachable:
                assert_never(unreachable)
        return render_templates(template_ids, bindings)

    @staticmethod
    def _static_passed(checks: tuple[VerificationCheck, ...]) -> bool:
        """Typed degradation verdict: no FAIL anywhere; every check that is not
        a GPU prerequisite must PASS; prerequisite checks may degrade to
        UNAVAILABLE on CPU without failing the stage."""
        if not checks:
            return False
        if any(check.status is CheckStatus.FAIL for check in checks):
            return False
        return all(
            check.status is CheckStatus.PASS
            for check in checks
            if not check.name.startswith("prerequisite.")
        )

    def _outcome(
        self,
        identity: SearchCacheIdentity,
        candidate: CandidateParameters,
        failure: EvaluationFailure | None,
    ) -> AttemptOutcome:
        actual = 0 if failure is EvaluationFailure.INFEASIBLE else candidate.required_vram_bytes
        return AttemptOutcome(
            AttemptIdentity(
                ModelMethodId(str(identity.context.method_id)),
                identity.seed,
                identity.operation_family,
                identity.architecture,
                identity.suite,
                candidate.id,
                BackendId(str(self.backend)),
            ),
            candidate,
            identity.fidelity,
            max(self._available_vram_bytes, 1),
            actual,
            0.0,
            0.0,
            0.0,
            0.0,
            None,
            None,
            failure,
        )

    def _evaluation(
        self,
        identity: SearchCacheIdentity,
        outcome: AttemptOutcome,
        failure: EvaluationFailure | None,
        detail: str,
        source: str | None,
        checks: tuple[VerificationCheck, ...],
    ) -> StageEvaluation:
        if failure is not None:
            payload = canonical_json_bytes(
                {
                    "candidate_id": outcome.candidate.id,
                    "checks": [[check.name, check.status.value] for check in checks],
                    "detail": detail,
                    "failure": failure.value,
                }
            )
            artifact = make_artifact(ArtifactKind.FAILURE, payload)
            return StageEvaluation(identity, outcome, None, (artifact,), artifact.content_id)
        assert source is not None
        manifest = canonical_json_bytes(
            {
                "candidate_id": outcome.candidate.id,
                "checks": [[check.name, check.status.value] for check in checks],
                "schema": "opop.gpu.evaluator.static",
            }
        )
        artifacts: tuple[ArtifactRecord, ...] = (
            make_artifact(ArtifactKind.SOURCE, source.encode("utf-8")),
            make_artifact(ArtifactKind.MANIFEST, manifest),
        )
        return StageEvaluation(identity, outcome, None, artifacts, None)
