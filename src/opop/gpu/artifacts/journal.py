from __future__ import annotations

import json
from pathlib import Path
from typing import assert_never

from .codec import JsonValue, canonical_json_bytes, sha256_id
from .errors import DuplicateAttemptError, IncompleteFinalizationError, JournalIntegrityError
from .records import (
    ArtifactId,
    AttemptId,
    AttemptRecord,
    AttemptStatus,
    CacheIdentity,
    CampaignId,
    FinalizationRecord,
    JournalRecord,
)


def _identity_value(identity: CacheIdentity) -> dict[str, JsonValue]:
    return {
        "backend_id": identity.backend_id,
        "compiler_id": identity.compiler_id,
        "environment_id": identity.environment_id,
        "input_id": identity.input_id,
        "schedule_id": identity.schedule_id,
        "semantic_id": identity.semantic_id,
    }


def journal_record_bytes(record: JournalRecord) -> bytes:
    value: dict[str, JsonValue]
    match record:
        case AttemptRecord():
            value = {
                "artifact_ids": list(record.artifact_ids),
                "attempt_id": record.attempt_id,
                "cache_identity": _identity_value(record.cache_identity),
                "failure_id": record.failure_id,
                "kind": "attempt",
                "raw_measurement_ids": list(record.raw_measurement_ids),
                "schema": "opop.gpu.attempt-journal",
                "sequence": record.sequence,
                "status": record.status.value,
                "version": 1,
            }
        case FinalizationRecord():
            value = {
                "attempt_ids": list(record.attempt_ids),
                "campaign_id": record.campaign_id,
                "incumbent_id": record.incumbent_id,
                "journal_id": record.journal_id,
                "kind": "finalization",
                "raw_measurement_ids": list(record.raw_measurement_ids),
                "schema": "opop.gpu.attempt-journal",
                "sequence": record.sequence,
                "version": 1,
            }
        case unreachable:
            assert_never(unreachable)
    return canonical_json_bytes(value)


def _require_mapping(value: JsonValue, detail: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise JournalIntegrityError(detail)
    return value


def _require_string(value: JsonValue, detail: str) -> str:
    if not isinstance(value, str):
        raise JournalIntegrityError(detail)
    return value


def _require_integer(value: JsonValue, detail: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise JournalIntegrityError(detail)
    return value


def _string_tuple(value: JsonValue, detail: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise JournalIntegrityError(detail)
    return tuple(_require_string(item, detail) for item in value)


def _decode_identity(value: JsonValue) -> CacheIdentity:
    mapping = _require_mapping(value, "cache identity must be an object")
    expected = {"semantic_id", "schedule_id", "environment_id", "compiler_id", "input_id", "backend_id"}
    if set(mapping) != expected:
        raise JournalIntegrityError("cache identity fields do not match schema")
    return CacheIdentity(
        ArtifactId(_require_string(mapping["semantic_id"], "invalid semantic ID")),
        ArtifactId(_require_string(mapping["schedule_id"], "invalid schedule ID")),
        ArtifactId(_require_string(mapping["environment_id"], "invalid environment ID")),
        ArtifactId(_require_string(mapping["compiler_id"], "invalid compiler ID")),
        ArtifactId(_require_string(mapping["input_id"], "invalid input ID")),
        ArtifactId(_require_string(mapping["backend_id"], "invalid backend ID")),
    )


def _decode_record(line: bytes) -> JournalRecord:
    try:
        parsed: JsonValue = json.loads(line)
        value = _require_mapping(parsed, "journal row must be an object")
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise JournalIntegrityError("journal row is malformed JSON") from error
    if value.get("schema") != "opop.gpu.attempt-journal" or value.get("version") != 1:
        raise JournalIntegrityError("journal schema or version mismatch")
    kind = value.get("kind")
    sequence = _require_integer(value.get("sequence"), "invalid journal sequence")
    if kind == "attempt":
        failure = value.get("failure_id")
        failure_id = None if failure is None else ArtifactId(_require_string(failure, "invalid failure ID"))
        try:
            status = AttemptStatus(_require_string(value.get("status"), "invalid attempt status"))
        except ValueError as error:
            raise JournalIntegrityError("unknown attempt status") from error
        record: JournalRecord = AttemptRecord(
            sequence,
            AttemptId(_require_string(value.get("attempt_id"), "invalid attempt ID")),
            _decode_identity(value.get("cache_identity")),
            status,
            tuple(ArtifactId(item) for item in _string_tuple(value.get("artifact_ids"), "invalid artifact IDs")),
            tuple(
                ArtifactId(item)
                for item in _string_tuple(value.get("raw_measurement_ids"), "invalid measurement IDs")
            ),
            failure_id,
        )
    elif kind == "finalization":
        incumbent = value.get("incumbent_id")
        incumbent_id = None if incumbent is None else ArtifactId(_require_string(incumbent, "invalid incumbent ID"))
        record = FinalizationRecord(
            sequence,
            CampaignId(_require_string(value.get("campaign_id"), "invalid campaign ID")),
            tuple(AttemptId(item) for item in _string_tuple(value.get("attempt_ids"), "invalid attempt IDs")),
            tuple(
                ArtifactId(item)
                for item in _string_tuple(value.get("raw_measurement_ids"), "invalid measurement IDs")
            ),
            incumbent_id,
            ArtifactId(_require_string(value.get("journal_id"), "invalid journal ID")),
        )
    else:
        raise JournalIntegrityError("unknown journal record kind")
    if journal_record_bytes(record) != line:
        raise JournalIntegrityError("journal row is not canonical")
    return record


class AttemptJournal:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _lines(self) -> tuple[bytes, ...]:
        if not self.path.is_file():
            return ()
        lines = tuple(self.path.read_bytes().splitlines())
        if any(not line for line in lines):
            raise JournalIntegrityError("blank journal rows are forbidden")
        return lines

    def records(self) -> tuple[JournalRecord, ...]:
        records = tuple(_decode_record(line) for line in self._lines())
        if any(record.sequence != index for index, record in enumerate(records)):
            raise JournalIntegrityError("journal sequence is not contiguous")
        finalizations = tuple(index for index, record in enumerate(records) if isinstance(record, FinalizationRecord))
        if finalizations and finalizations != (len(records) - 1,):
            raise JournalIntegrityError("finalization must be the last and only finalization row")
        return records

    def attempts(self) -> tuple[AttemptRecord, ...]:
        return tuple(record for record in self.records() if isinstance(record, AttemptRecord))

    def append(self, record: AttemptRecord) -> None:
        existing = self.records()
        if existing and isinstance(existing[-1], FinalizationRecord):
            raise IncompleteFinalizationError("finalized journals are immutable")
        if record.sequence != len(existing):
            raise JournalIntegrityError("attempt sequence does not follow journal order")
        if any(item.attempt_id == record.attempt_id for item in self.attempts()):
            raise DuplicateAttemptError(record.attempt_id)
        with self.path.open("ab") as stream:
            stream.write(journal_record_bytes(record) + b"\n")
            stream.flush()

    def finalize(self, campaign_id: CampaignId, incumbent_id: ArtifactId | None) -> FinalizationRecord:
        attempts = self.attempts()
        if len(self.records()) != len(attempts):
            raise IncompleteFinalizationError("campaign is already finalized")
        lines = self._lines()
        finalization = FinalizationRecord(
            len(attempts),
            campaign_id,
            tuple(record.attempt_id for record in attempts),
            tuple(item for record in attempts for item in record.raw_measurement_ids),
            incumbent_id,
            sha256_id(b"".join(lines)),
        )
        with self.path.open("ab") as stream:
            stream.write(journal_record_bytes(finalization) + b"\n")
            stream.flush()
        return finalization

    def finalization(self) -> FinalizationRecord:
        records = self.records()
        if not records or not isinstance(records[-1], FinalizationRecord):
            raise IncompleteFinalizationError()
        finalization = records[-1]
        attempts = tuple(record for record in records[:-1] if isinstance(record, AttemptRecord))
        if finalization.attempt_ids != tuple(record.attempt_id for record in attempts):
            raise JournalIntegrityError("finalization attempt list does not match journal")
        raw_ids = tuple(item for record in attempts for item in record.raw_measurement_ids)
        if finalization.raw_measurement_ids != raw_ids:
            raise JournalIntegrityError("finalization measurement list does not match journal")
        if finalization.journal_id != sha256_id(b"".join(self._lines()[:-1])):
            raise JournalIntegrityError("finalization journal digest mismatch")
        return finalization
