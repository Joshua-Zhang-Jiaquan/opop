"""Analytical schedule evaluator for the CPU FA search campaign (plan todo 12).

A :class:`ScheduleEvaluator` that can complete the whole fidelity ladder WITHOUT
a GPU, for the pre-registered analytical search campaign:

* STATIC runs the REAL pipeline (bridge -> emit -> static checks) unchanged.
* COMPILE / MICRO / REPRESENTATIVE / FULL_TUNING degrade to typed analytical
  outcomes: no compilation, no execution, no measurement — the outcome records
  carry analytical verification/admission identities (never measured ones) and
  consume zero GPU-seconds.
* FULL_TUNING carries the analytical score: the problem's fused roofline time
  plus a wave-quantization overhead derived from the candidate's block_m
  (grid = ceil(Q/block_m) * batch * query_heads blocks over NUM_SMS_SM89 SMs).

Everything this evaluator produces is analytical evidence (preregistration
claim-tier cap T2/T3): it can never back a performance claim, and the campaign
receipt must say so.
"""

from __future__ import annotations

from math import ceil
from typing import Final

from opop.gpu.artifacts import (
    ArtifactId,
    ArtifactKind,
    canonical_json_bytes,
    make_artifact,
    sha256_id,
)
from opop.gpu.contracts import EnvironmentManifest, SuiteManifest
from opop.gpu.frontends import SdpaProblem
from opop.gpu.search.budget import StageCostEstimate, StageReservation
from opop.gpu.search.domain import (
    AttemptIdentity,
    AttemptOutcome,
    BackendId,
    CandidateParameters,
    Fidelity,
    ModelMethodId,
    TimingAdmission,
    TimingAdmissionId,
    VerificationReportId,
)
from opop.gpu.search.evaluator import StageEvaluation
from opop.gpu.search.identity import SearchCacheIdentity
from opop.gpu.search.roofline import SM89_SPEC, sdpa_fused_cost

from .schedule_evaluator import ScheduleEvaluator

__all__ = ["NUM_SMS_SM89", "AnalyticalScheduleEvaluator"]

_ANALYTICAL_BACKEND_LABEL: Final[bytes] = b"opop.gpu.evaluator.analytical-schedule.v1"

#: RTX 4090 (sm89) streaming multiprocessors — published hardware constant.
NUM_SMS_SM89: Final[int] = 128


class AnalyticalScheduleEvaluator(ScheduleEvaluator):
    """Full-ladder CPU evaluator: real STATIC, analytical GPU stages."""

    def __init__(
        self,
        problem: SdpaProblem,
        environment: EnvironmentManifest,
        suite: SuiteManifest,
        available_vram_bytes: int,
    ) -> None:
        super().__init__(problem, environment, suite, available_vram_bytes, None)
        self._roofline = sdpa_fused_cost(problem)

    @property
    def backend(self) -> ArtifactId:
        return sha256_id(_ANALYTICAL_BACKEND_LABEL)

    def estimate(self, identity: SearchCacheIdentity, candidate: CandidateParameters) -> StageCostEstimate:
        del identity, candidate
        return StageCostEstimate(0.0, 0.0)

    def evaluate(
        self,
        identity: SearchCacheIdentity,
        candidate: CandidateParameters,
        reservation: StageReservation,
    ) -> StageEvaluation:
        self._require_reserved(identity, candidate, reservation)
        if identity.fidelity is Fidelity.STATIC:
            return self._evaluate_static(identity, candidate)
        return self._evaluate_analytical(identity, candidate)

    def analytical_score(self, candidate: CandidateParameters) -> float:
        """Analytical roofline score (higher = faster): fused roofline time plus
        wave-quantization overhead from the candidate's block_m. Schedule-
        dependent via the grid size; problem-level FLOPs/bytes otherwise."""
        problem = self._problem
        blocks = ceil(problem.query_length / candidate.tile_m) * problem.batch * problem.query_heads
        waves = ceil(blocks / NUM_SMS_SM89)
        base = max(self._roofline.compute_seconds, self._roofline.memory_seconds)
        return -(base + waves * SM89_SPEC.launch_overhead_seconds)

    def _evaluate_analytical(
        self, identity: SearchCacheIdentity, candidate: CandidateParameters
    ) -> StageEvaluation:
        fidelity = identity.fidelity
        score = self.analytical_score(candidate) if fidelity is Fidelity.FULL_TUNING else None
        report = VerificationReportId(f"analytical:{candidate.id}")
        admission = TimingAdmission(
            TimingAdmissionId(f"analytical:{candidate.id}"), report, BackendId(str(self.backend))
        )
        outcome = AttemptOutcome(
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
            fidelity,
            max(self._available_vram_bytes, 1),
            candidate.required_vram_bytes,
            0.0,
            0.0,
            0.0,
            0.0,
            report,
            admission,
            None,
        )
        manifest = canonical_json_bytes(
            {
                "candidate_id": candidate.id,
                "evidence": "analytical",
                "fidelity": fidelity.value,
                "schema": "opop.gpu.evaluator.analytical-stage",
                "score": score,
            }
        )
        artifact = make_artifact(ArtifactKind.MANIFEST, manifest)
        return StageEvaluation(identity, outcome, score, (artifact,), None)
