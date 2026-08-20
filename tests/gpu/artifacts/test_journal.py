from __future__ import annotations

import pytest

from opop.gpu.artifacts import (
    ArtifactKind,
    ArtifactStore,
    AttemptId,
    AttemptJournal,
    AttemptRecord,
    AttemptStatus,
    CacheIdentity,
    CampaignId,
    IncompleteFinalizationError,
    JournalIntegrityError,
)


def _identity(store: ArtifactStore) -> CacheIdentity:
    refs = tuple(store.add(ArtifactKind.MANIFEST, bytes([index])) for index in range(6))
    return CacheIdentity(*refs)


def test_interrupted_run_finalizes_without_discarding_failures(tmp_path) -> None:
    # Given failed and interrupted attempts with retained failure artifacts.
    store = ArtifactStore(tmp_path / "objects")
    identity = _identity(store)
    failure = store.add(ArtifactKind.FAILURE, b"compile failed")
    interrupted = store.add(ArtifactKind.FAILURE, b"keyboard interrupt")
    journal = AttemptJournal(tmp_path / "attempts.jsonl")
    journal.append(
        AttemptRecord(0, AttemptId("attempt.0"), identity, AttemptStatus.FAILED, (failure,), (), failure),
    )
    journal.append(
        AttemptRecord(
            1,
            AttemptId("attempt.1"),
            identity,
            AttemptStatus.INTERRUPTED,
            (interrupted,),
            (),
            interrupted,
        ),
    )

    # When the interrupted campaign is finalized without an incumbent.
    finalization = journal.finalize(CampaignId("campaign.interrupted"), None)

    # Then ordering and both failure records remain part of the sealed prefix.
    assert finalization.attempt_ids == (AttemptId("attempt.0"), AttemptId("attempt.1"))
    assert journal.finalization() == finalization
    assert tuple(record.failure_id for record in journal.attempts()) == (failure, interrupted)


def test_finalization_rejects_missing_or_mutated_journal_prefix(tmp_path) -> None:
    # Given one successful attempt and a valid finalization record.
    store = ArtifactStore(tmp_path / "objects")
    identity = _identity(store)
    raw = store.add(ArtifactKind.RAW_MEASUREMENT, b"raw")
    path = tmp_path / "attempts.jsonl"
    journal = AttemptJournal(path)
    journal.append(
        AttemptRecord(0, AttemptId("attempt.0"), identity, AttemptStatus.SUCCEEDED, (raw,), (raw,), None),
    )
    journal.finalize(CampaignId("campaign.one"), raw)

    # When the attempt row is removed from the finalized journal.
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text(lines[-1] + "\n", encoding="utf-8")

    # Then the finalization cannot be treated as complete.
    with pytest.raises(JournalIntegrityError):
        journal.finalization()


def test_unfinalized_journal_is_incomplete(tmp_path) -> None:
    # Given an empty attempt journal with no finalization event.
    journal = AttemptJournal(tmp_path / "attempts.jsonl")

    # When finalization is requested, then replay cannot infer completion.
    with pytest.raises(IncompleteFinalizationError):
        journal.finalization()
