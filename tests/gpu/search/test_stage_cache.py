from __future__ import annotations

import json

import pytest

from opop.gpu.artifacts import ArtifactIntegrityError, ArtifactKind, ArtifactNotFoundError, ArtifactStore, CacheCollisionError, canonical_json_bytes
from opop.gpu.search.stage_cache import SearchEvaluatorCache, StageEvaluationRecord
from opop.gpu.search.domain import (
    ALLOWED_SEEDS,
    Architecture,
    AttemptIdentity,
    AttemptOutcome,
    BackendId,
    CandidateParameters,
    EvaluationFailure,
    Fidelity,
    ModelMethodId,
    OperationFamily,
    SearchSuite,
)
from opop.gpu.search.identity import SearchCacheIdentity, SearchContext, candidate_id, schedule_id


def _identity(store: ArtifactStore, stage: Fidelity = Fidelity.STATIC) -> SearchCacheIdentity:
    identifiers = tuple(store.add(ArtifactKind.MANIFEST, name.encode()) for name in (
        "policy", "semantic", "environment", "compiler", "backend", "input", "suite", "method",
    ))
    candidate = CandidateParameters("candidate", 8, 4, 2)
    return SearchCacheIdentity(
        SearchContext(*identifiers), ALLOWED_SEEDS[0], OperationFamily.MATMUL,
        Architecture.H100, SearchSuite.TUNING, schedule_id(candidate), candidate_id(candidate), stage,
    )


def _record(store: ArtifactStore, identity: SearchCacheIdentity, failure: EvaluationFailure | None = None) -> StageEvaluationRecord:
    candidate = CandidateParameters("candidate", 8, 4, 2)
    match identity.fidelity:
        case Fidelity.STATIC:
            metrics = (0.0, 0.0, 0.0)
        case Fidelity.COMPILE:
            metrics = (1.0, 0.0, 0.0)
        case Fidelity.MICRO:
            metrics = (1.0, 1.0, 0.0)
        case Fidelity.REPRESENTATIVE | Fidelity.FULL_TUNING:
            metrics = (1.0, 1.0, 1.0)
    outcome = AttemptOutcome(
        AttemptIdentity(ModelMethodId("method"), identity.seed, identity.operation_family, identity.architecture, identity.suite, candidate.id, BackendId("test")),
        candidate, identity.fidelity, candidate.required_vram_bytes * 2, candidate.required_vram_bytes,
        *metrics, 1.0, None, None, failure,
    )
    kind = ArtifactKind.FAILURE if failure is not None else ArtifactKind.RAW_MEASUREMENT
    artifact = store.get(store.add(kind, b"stage artifact"))
    score = 2.5 if failure is None and identity.fidelity is Fidelity.FULL_TUNING else None
    return StageEvaluationRecord(identity, outcome, score, (artifact,), artifact.content_id if failure is not None else None)


@pytest.mark.parametrize("stage", tuple(Fidelity))
def test_stage_cache_round_trips_every_stage_through_artifact_store(tmp_path, stage: Fidelity) -> None:
    # Given one exact stage outcome and its real Task15 artifacts.
    store = ArtifactStore(tmp_path / "objects")
    identity = _identity(store, stage)
    expected = _record(store, identity)
    cache = SearchEvaluatorCache(tmp_path / "index", store)

    # When the canonical stage result is persisted and restored.
    cache.put(identity, expected)
    actual = cache.get(identity)

    # Then every typed outcome, score, artifact record, and failure ID survives.
    assert actual == expected


def test_stage_cache_round_trips_failure_and_rejects_conflicting_result(tmp_path) -> None:
    # Given a cached failed stage and a different immutable result for its identity.
    store = ArtifactStore(tmp_path / "objects")
    identity = _identity(store, Fidelity.COMPILE)
    expected = _record(store, identity, EvaluationFailure.COMPILE)
    cache = SearchEvaluatorCache(tmp_path / "index", store)

    # When the failure is restored or a conflicting result is inserted.
    cache.put(identity, expected)

    # Then failure evidence is exact and collisions fail closed.
    assert cache.get(identity) == expected
    with pytest.raises(CacheCollisionError):
        cache.put(identity, _record(store, identity))


def test_stage_cache_misses_for_context_drift_and_rejects_tampering(tmp_path) -> None:
    # Given an indexed stage result.
    store = ArtifactStore(tmp_path / "objects")
    identity = _identity(store)
    cache = SearchEvaluatorCache(tmp_path / "index", store)
    cache.put(identity, _record(store, identity))

    # When context drifts, the index is malformed, or its manifest object is removed.
    drifted = SearchCacheIdentity(
        SearchContext(store.add(ArtifactKind.MANIFEST, b"other"), *identity.context.artifact_ids[1:]),
        identity.seed, identity.operation_family, identity.architecture, identity.suite,
        identity.schedule_id, identity.candidate_id, identity.fidelity,
    )

    # Then drift is a miss and every persisted-integrity violation is a typed error.
    assert cache.get(drifted) is None
    cache._path(cache.key(identity)).write_bytes(b"{}")
    with pytest.raises(CacheCollisionError):
        cache.get(identity)


def test_stage_cache_rejects_forced_collision_and_schema_drift(tmp_path) -> None:
    # Given a cache whose digest intentionally maps distinct canonical identities together.
    store = ArtifactStore(tmp_path / "objects")
    first = _identity(store)
    second = _identity(store, Fidelity.COMPILE)
    cache = SearchEvaluatorCache(tmp_path / "index", store, lambda _: "sha256:" + "0" * 64)

    # When an immutable collision or version drift reaches the index.
    cache.put(first, _record(store, first))

    # Then no different result or incompatible document can become a cache hit.
    with pytest.raises(CacheCollisionError):
        cache.put(second, _record(store, second))
    path = cache._path(cache.key(first))
    entry = json.loads(path.read_bytes())
    entry["version"] = 1
    path.write_bytes(canonical_json_bytes(entry))
    with pytest.raises(CacheCollisionError):
        cache.get(first)


@pytest.mark.parametrize("mutation", ("missing", "mutated"))
def test_stage_cache_rejects_missing_or_mutated_artifacts(tmp_path, mutation: str) -> None:
    # Given a cache entry whose retained evaluator artifact has been damaged.
    store = ArtifactStore(tmp_path / "objects")
    identity = _identity(store)
    record = _record(store, identity)
    cache = SearchEvaluatorCache(tmp_path / "index", store)
    cache.put(identity, record)

    # When its object is removed or its canonical bytes change.
    path = store.object_path(record.artifacts[0].content_id)
    match mutation:
        case "missing":
            path.unlink()
        case "mutated":
            path.write_bytes(b"mutated")

    # Then restoration fails with the Task15 typed storage error, never a fallback.
    error = ArtifactNotFoundError if mutation == "missing" else ArtifactIntegrityError
    with pytest.raises(error):
        cache.get(identity)
