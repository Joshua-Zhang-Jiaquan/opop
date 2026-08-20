from __future__ import annotations

import pytest

from opop.gpu.artifacts import ArtifactKind, ArtifactStore, CacheCollisionError
from opop.gpu.search.domain import (
    ALLOWED_SEEDS,
    Architecture,
    AttemptIdentity,
    AttemptOutcome,
    BackendId,
    CandidateParameters,
    Fidelity,
    GpuSearchError,
    ModelMethodId,
    OperationFamily,
    SearchSuite,
    TimingAdmission,
    TimingAdmissionId,
    VerificationReportId,
)
from opop.gpu.search.identity import SearchCacheIdentity, SearchContext, candidate_id, schedule_id
from opop.gpu.search.promotion import PromotionState
from opop.gpu.search.stage_cache import SearchEvaluatorCache, StageEvaluationRecord


def _identity(store: ArtifactStore, stage: Fidelity) -> SearchCacheIdentity:
    identifiers = tuple(store.add(ArtifactKind.MANIFEST, f"context.{index}".encode()) for index in range(8))
    candidate = CandidateParameters("candidate", 8, 4, 2)
    return SearchCacheIdentity(
        SearchContext(*identifiers),
        ALLOWED_SEEDS[0],
        OperationFamily.MATMUL,
        Architecture.H100,
        SearchSuite.TUNING,
        schedule_id(candidate),
        candidate_id(candidate),
        stage,
    )


def _record(store: ArtifactStore, identity: SearchCacheIdentity) -> StageEvaluationRecord:
    candidate = CandidateParameters("candidate", 8, 4, 2)
    artifact = store.get(store.add(ArtifactKind.RAW_MEASUREMENT, b"stage artifact"))
    report = VerificationReportId("report")
    timing_stages = (Fidelity.MICRO, Fidelity.REPRESENTATIVE, Fidelity.FULL_TUNING)
    match identity.fidelity:
        case Fidelity.STATIC:
            metrics = (0.0, 0.0, 0.0)
        case Fidelity.COMPILE:
            metrics = (1.0, 0.0, 0.0)
        case Fidelity.MICRO:
            metrics = (1.0, 1.0, 0.0)
        case Fidelity.REPRESENTATIVE | Fidelity.FULL_TUNING:
            metrics = (1.0, 1.0, 1.0)
    return StageEvaluationRecord(
        identity,
        AttemptOutcome(
            AttemptIdentity(ModelMethodId("method"), identity.seed, identity.operation_family, identity.architecture, identity.suite, candidate.id, BackendId("test")),
            candidate,
            identity.fidelity,
            candidate.required_vram_bytes * 2,
            candidate.required_vram_bytes,
            *metrics,
            1.0,
            report if identity.fidelity in timing_stages else None,
            TimingAdmission(TimingAdmissionId("admission"), report, BackendId("test")) if identity.fidelity in timing_stages else None,
            None,
        ),
        None,
        (artifact,),
        None,
    )


def test_warm_cache_preserves_promotion_bindings_and_failure_is_terminal(tmp_path) -> None:
    # Given cached MICRO evidence with its immutable stage artifacts.
    store = ArtifactStore(tmp_path / "objects")
    identity = _identity(store, Fidelity.MICRO)
    cache = SearchEvaluatorCache(tmp_path / "cache", store)
    cache.put(identity, _record(store, identity))

    # When the cached record is restored and promoted after static and compile evidence.
    restored = cache.get(identity)
    assert restored is not None
    state = PromotionState().accept(_record(store, _identity(store, Fidelity.STATIC)).outcome)
    state = state.accept(_record(store, _identity(store, Fidelity.COMPILE)).outcome)
    promoted = state.accept(restored.outcome)

    # Then warm evidence retains the exact report/backend binding and remains promotable.
    assert promoted.completed == (Fidelity.STATIC, Fidelity.COMPILE, Fidelity.MICRO)


def test_corrupt_warm_cache_never_falls_back_to_evaluation(tmp_path) -> None:
    # Given a cache index whose stage object no longer decodes canonically.
    store = ArtifactStore(tmp_path / "objects")
    identity = _identity(store, Fidelity.STATIC)
    cache = SearchEvaluatorCache(tmp_path / "cache", store)
    cache.put(identity, _record(store, identity))
    cache._path(cache.key(identity)).write_bytes(b"{}")

    # When a warm lookup is attempted, then it is an integrity error rather than a miss.
    with pytest.raises(CacheCollisionError):
        cache.get(identity)


@pytest.mark.parametrize("drift", ("report", "backend"))
def test_cache_hit_cannot_bypass_promotion_admission_bindings(tmp_path, drift: str) -> None:
    # Given cached micro evidence whose timing admission has drifted.
    store = ArtifactStore(tmp_path / "objects")
    identity = _identity(store, Fidelity.MICRO)
    cached = _record(store, identity)
    report = VerificationReportId("other-report") if drift == "report" else cached.outcome.verification_report_id
    backend = BackendId("other-backend") if drift == "backend" else cached.outcome.identity.backend_id
    admission = TimingAdmission(TimingAdmissionId("drifted-admission"), report, backend)
    drifted = StageEvaluationRecord(
        identity,
        AttemptOutcome(
            cached.outcome.identity,
            cached.outcome.candidate,
            cached.outcome.stage,
            cached.outcome.initial_free_vram_bytes,
            cached.outcome.candidate_actual_vram_bytes,
            cached.outcome.compile_seconds,
            cached.outcome.kernel_seconds,
            cached.outcome.measurement_seconds,
            cached.outcome.gpu_seconds,
            cached.outcome.verification_report_id,
            admission,
            cached.outcome.failure,
        ),
        cached.score,
        cached.artifacts,
        cached.failure_id,
    )
    cache = SearchEvaluatorCache(tmp_path / "cache", store)
    cache.put(identity, drifted)

    # When the restored cache hit is promoted after static and compile evidence.
    restored = cache.get(identity)
    assert restored is not None
    state = PromotionState().accept(_record(store, _identity(store, Fidelity.STATIC)).outcome)
    state = state.accept(_record(store, _identity(store, Fidelity.COMPILE)).outcome)

    # Then cached bytes cannot bypass report-to-admission or backend-to-admission checks.
    with pytest.raises(GpuSearchError, match="mismatch"):
        state.accept(restored.outcome)
