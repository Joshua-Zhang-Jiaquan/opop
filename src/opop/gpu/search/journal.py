from __future__ import annotations

import os
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias, assert_never

from opop.gpu.artifacts import ArtifactId, JournalIntegrityError, canonical_json_bytes, sha256_id

from .domain import CandidateParameters, Counters, Lineage, ProposalId, StopReason
from .identity import CampaignContext, schedule_id
from .surrogate import AcquisitionDecision


@dataclass(frozen=True, slots=True)
class StopEvidence:
    reason: StopReason


@dataclass(frozen=True, slots=True)
class CampaignStarted:
    sequence: int
    context: CampaignContext


@dataclass(frozen=True, slots=True)
class ProposalSelected:
    sequence: int
    proposal_id: ProposalId
    candidate: CandidateParameters
    schedule_id: ArtifactId
    lineage: Lineage
    decision: AcquisitionDecision

    def __post_init__(self) -> None:
        if (
            self.candidate != self.decision.candidate
            or self.schedule_id != schedule_id(self.candidate)
            or self.decision.schedule_id != str(self.schedule_id)
        ):
            raise JournalIntegrityError("proposal selection identity is inconsistent")


@dataclass(frozen=True, slots=True)
class StageCompleted:
    sequence: int
    proposal_id: ProposalId
    stage_index: int
    source: str
    reservation: ArtifactId
    stage_manifest_id: ArtifactId
    canonical_stage_bytes: bytes

    def __post_init__(self) -> None:
        if self.stage_index < 0 or self.source not in {"COLD", "CACHE_HIT"} or not self.reservation:
            raise JournalIntegrityError("stage completion fields are invalid")
        try:
            parsed = json.loads(self.canonical_stage_bytes)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise JournalIntegrityError("stage bytes are malformed JSON") from error
        if canonical_json_bytes(parsed) != self.canonical_stage_bytes:
            raise JournalIntegrityError("stage bytes are not canonical")


@dataclass(frozen=True, slots=True)
class CampaignFinalized:
    sequence: int
    proposal_ids: tuple[ProposalId, ...]
    counters: Counters
    stop_evidence: StopEvidence
    stagnation: int
    incumbent_proposal_id: ProposalId | None
    state_id: ArtifactId
    journal_id: ArtifactId

    def __post_init__(self) -> None:
        if self.stagnation < 0 or not self.state_id or not self.journal_id:
            raise JournalIntegrityError("finalization fields are invalid")


CampaignEvent: TypeAlias = CampaignStarted | ProposalSelected | StageCompleted | CampaignFinalized
AppendableEvent: TypeAlias = CampaignStarted | ProposalSelected | StageCompleted


class CampaignJournal:
    """Append-only event journal with single-writer size+mtime cache coherence.

    Assumes single-writer semantics: exactly one process appends via
    append()/finalize(), and that same process reads via records(). The
    size+mtime cache provides best-effort detection of external modifications.
    It does NOT provide cryptographic tamper proofing; an adversary who
    preserves file size and restores mtime via os.utime can bypass cache
    invalidation. Concurrent writers are detected as integrity errors when
    feasible but are not guaranteed to be caught in all interleavings.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._cached_lines: list[bytes] | None = None
        self._cached_events: tuple[CampaignEvent, ...] | None = None
        self._cached_file_size: int = -1
        self._cached_mtime_ns: int = -1

    def _invalidate_if_stale(self) -> None:
        if self._cached_lines is None:
            return
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            stat = None
        actual_size = stat.st_size if stat else 0
        actual_mtime = stat.st_mtime_ns if stat else 0
        if actual_size != self._cached_file_size or actual_mtime != self._cached_mtime_ns:
            self._cached_lines = None
            self._cached_events = None

    def _lines(self) -> tuple[bytes, ...]:
        self._invalidate_if_stale()
        if self._cached_lines is not None:
            return tuple(self._cached_lines)
        content: bytes = b""
        stat_after: os.stat_result | None = None
        for _ in range(3):
            try:
                stat_before = self.path.stat()
            except FileNotFoundError:
                continue
            try:
                content = self.path.read_bytes()
                stat_after = self.path.stat()
            except FileNotFoundError:
                continue
            if stat_before.st_size == stat_after.st_size and stat_before.st_mtime_ns == stat_after.st_mtime_ns:
                break
        else:
            try:
                self.path.stat()
            except FileNotFoundError:
                self._cached_lines = []
                self._cached_file_size = 0
                self._cached_mtime_ns = 0
                return ()
            raise JournalIntegrityError("campaign journal was modified concurrently during read")
        assert stat_after is not None
        lines = tuple(content.splitlines())
        if any(not line for line in lines):
            raise JournalIntegrityError("blank campaign journal rows are forbidden")
        self._cached_lines = list(lines)
        self._cached_file_size = stat_after.st_size
        self._cached_mtime_ns = stat_after.st_mtime_ns
        return lines

    def _validate(self, events: tuple[CampaignEvent, ...]) -> None:
        if any(event.sequence != index for index, event in enumerate(events)):
            raise JournalIntegrityError("campaign journal sequence is not contiguous")
        if events and not isinstance(events[0], CampaignStarted):
            raise JournalIntegrityError("campaign journal must start with CampaignStarted")
        proposals: list[ProposalId] = []
        stages: dict[ProposalId, int] = {}
        for event in events:
            match event:
                case CampaignStarted():
                    if event.sequence != 0:
                        raise JournalIntegrityError("campaign start must be first")
                case ProposalSelected():
                    if event.proposal_id in proposals:
                        raise JournalIntegrityError("duplicate campaign proposal")
                    if event.lineage.parent_id is not None and event.lineage.parent_id not in proposals:
                        raise JournalIntegrityError("proposal lineage parent is missing or reordered")
                    proposals.append(event.proposal_id)
                    stages[event.proposal_id] = 0
                case StageCompleted():
                    if event.proposal_id not in stages or event.stage_index != stages[event.proposal_id]:
                        raise JournalIntegrityError("stage ladder is missing or reordered")
                    stages[event.proposal_id] += 1
                case CampaignFinalized():
                    if event != events[-1] or event.proposal_ids != tuple(proposals):
                        raise JournalIntegrityError("campaign finalization is not terminal or ordered")
                    if event.incumbent_proposal_id is not None and event.incumbent_proposal_id not in proposals:
                        raise JournalIntegrityError("campaign incumbent is not selected")
                case unreachable:
                    assert_never(unreachable)
        if sum(isinstance(event, CampaignStarted) for event in events) > 1:
            raise JournalIntegrityError("campaign journal has duplicate starts")
        if sum(isinstance(event, CampaignFinalized) for event in events) > 1:
            raise JournalIntegrityError("campaign journal has duplicate finalizations")

    def records(self) -> tuple[CampaignEvent, ...]:
        self._invalidate_if_stale()
        if self._cached_events is not None:
            return self._cached_events
        from .journal_codec import decode_event

        events = tuple(decode_event(line) for line in self._lines())
        self._validate(events)
        self._cached_events = events
        return events

    def prefix_id(self) -> ArtifactId:
        records = self.records()
        if records and isinstance(records[-1], CampaignFinalized):
            raise JournalIntegrityError("finalized campaign has no appendable prefix")
        return sha256_id(b"".join(self._lines()))

    def append(self, event: AppendableEvent) -> None:
        from .journal_codec import event_bytes

        records = self.records()
        if records and isinstance(records[-1], CampaignFinalized):
            raise JournalIntegrityError("finalized campaign journal is immutable")
        self._validate((*records, event))
        encoded = event_bytes(event)
        post_size, post_mtime = self._write(encoded)
        if self._cached_lines is not None:
            self._cached_lines.append(encoded)
            self._cached_file_size = post_size
            self._cached_mtime_ns = post_mtime
        if self._cached_events is not None:
            self._cached_events = (*self._cached_events, event)

    def finalize(self, event: CampaignFinalized) -> CampaignFinalized:
        from .journal_codec import event_bytes

        records = self.records()
        if event.journal_id != self.prefix_id():
            raise JournalIntegrityError("campaign finalization does not bind journal prefix")
        self._validate((*records, event))
        encoded = event_bytes(event)
        post_size, post_mtime = self._write(encoded)
        if self._cached_lines is not None:
            self._cached_lines.append(encoded)
            self._cached_file_size = post_size
            self._cached_mtime_ns = post_mtime
        if self._cached_events is not None:
            self._cached_events = (*self._cached_events, event)
        return event

    def finalization(self) -> CampaignFinalized:
        records = self.records()
        if not records or not isinstance(records[-1], CampaignFinalized):
            raise JournalIntegrityError("campaign journal lacks finalization")
        finalization = records[-1]
        if finalization.journal_id != sha256_id(b"".join(self._lines()[:-1])):
            raise JournalIntegrityError("campaign finalization prefix digest mismatch")
        return finalization

    def _write(self, encoded: bytes) -> tuple[int, int]:
        with self.path.open("ab") as stream:
            pre_stat = os.fstat(stream.fileno())
            stream.write(encoded + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
            post_stat = os.fstat(stream.fileno())
            if post_stat.st_size != pre_stat.st_size + len(encoded) + 1:
                raise JournalIntegrityError("concurrent journal modification detected during write")
            return post_stat.st_size, post_stat.st_mtime_ns


__all__ = (
    "AppendableEvent", "CampaignEvent", "CampaignFinalized", "CampaignJournal", "CampaignStarted",
    "ProposalSelected", "StageCompleted", "StopEvidence",
)
