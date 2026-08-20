from __future__ import annotations

from dataclasses import replace

import pytest

from opop.gpu.artifacts import (
    ArtifactIntegrityError,
    ArtifactKind,
    ArtifactStore,
    CacheCollisionError,
    CacheIdentity,
    EvaluatorCache,
    make_artifact,
)


def _identity(store: ArtifactStore) -> CacheIdentity:
    refs = tuple(
        store.add(ArtifactKind.MANIFEST, name.encode("ascii"))
        for name in ("semantic", "schedule", "environment", "compiler", "input", "backend")
    )
    return CacheIdentity(*refs)


def test_store_hash_is_immutable_and_detects_altered_bytes(tmp_path) -> None:
    # Given a source artifact stored by canonical content ID.
    store = ArtifactStore(tmp_path / "objects")
    artifact = make_artifact(ArtifactKind.SOURCE, b"kernel-v1")
    artifact_id = store.put(artifact)

    # When the retained object bytes are altered in place.
    store.object_path(artifact_id).write_bytes(b"kernel-v2")

    # Then retrieval fails rather than accepting bytes under the old hash.
    with pytest.raises(ArtifactIntegrityError):
        store.get(artifact_id)


def test_evaluator_cache_binds_every_identity_and_never_overwrites(tmp_path) -> None:
    # Given a complete semantic/schedule/environment/compiler/input/backend identity.
    store = ArtifactStore(tmp_path / "objects")
    cache = EvaluatorCache(tmp_path / "cache")
    identity = _identity(store)
    first = store.add(ArtifactKind.RAW_MEASUREMENT, b"first")
    second = store.add(ArtifactKind.RAW_MEASUREMENT, b"second")

    # When the result is cached and one identity component changes.
    cache.put(identity, first)
    changed = replace(identity, compiler_id=store.add(ArtifactKind.COMPILER_LOG, b"compiler-v2"))

    # Then the changed identity misses and conflicting replacement is rejected.
    assert cache.get(identity) == first
    assert cache.get(changed) is None
    with pytest.raises(CacheCollisionError):
        cache.put(identity, second)


def test_cache_detects_digest_collision_between_distinct_identities(tmp_path) -> None:
    # Given a test digest that deliberately maps every identity to one key.
    store = ArtifactStore(tmp_path / "objects")
    fixed = "sha256:" + "0" * 64
    cache = EvaluatorCache(tmp_path / "cache", digest=lambda _: fixed)
    first_identity = _identity(store)
    second_identity = replace(
        first_identity,
        backend_id=store.add(ArtifactKind.MANIFEST, b"different-backend"),
    )
    result = store.add(ArtifactKind.RAW_MEASUREMENT, b"result")

    # When two distinct identities collide at the digest layer.
    cache.put(first_identity, result)

    # Then the cache compares canonical key bytes and fails closed.
    with pytest.raises(CacheCollisionError):
        cache.put(second_identity, result)
