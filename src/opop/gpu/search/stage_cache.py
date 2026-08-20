from __future__ import annotations

import base64
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from opop.gpu.artifacts import ArtifactId, ArtifactKind, ArtifactRecord, ArtifactStore, CacheCollisionError, CacheKey, canonical_json_bytes, sha256_id
from opop.gpu.artifacts.codec import JsonValue

from .domain import Architecture, AttemptIdentity, AttemptOutcome, BackendId, CandidateParameters, EvaluationFailure, Fidelity, GpuSearchError, ModelMethodId, OperationFamily, SearchSuite, TimingAdmission, TimingAdmissionId, VerificationReportId
from .identity import SearchCacheIdentity, candidate_id, decode_search_cache_identity, search_cache_identity_bytes

Digest = Callable[[bytes], str]
_KEY_SCHEMA = "opop.gpu.search-cache-key"
_ENTRY_SCHEMA = "opop.gpu.search-cache-entry"
_STAGE_SCHEMA = "opop.gpu.stage-evaluation"


@dataclass(frozen=True, slots=True)
class StageEvaluationRecord:
    identity: SearchCacheIdentity
    outcome: AttemptOutcome
    score: float | None
    artifacts: tuple[ArtifactRecord, ...]
    failure_id: ArtifactId | None

    def __post_init__(self) -> None:
        if not _matches(self.identity, self.outcome):
            raise GpuSearchError("stage evaluation identity does not match outcome")
        if len({item.content_id for item in self.artifacts}) != len(self.artifacts):
            raise GpuSearchError("stage artifacts must have unique content IDs")
        if self.outcome.failure is None:
            if self.failure_id is not None or (self.identity.fidelity is Fidelity.FULL_TUNING and (self.score is None or not math.isfinite(self.score))) or (self.identity.fidelity is not Fidelity.FULL_TUNING and self.score is not None):
                raise GpuSearchError("successful stage score or failure evidence is invalid")
        elif self.score is not None or self.failure_id is None or self.failure_id not in {item.content_id for item in self.artifacts}:
            raise GpuSearchError("failed stage requires retained failure artifact and no score")
        elif next(item for item in self.artifacts if item.content_id == self.failure_id).kind is not ArtifactKind.FAILURE:
            raise GpuSearchError("failed stage requires a failure artifact")


def _json_value(encoded: bytes) -> JsonValue:
    value: JsonValue = json.loads(encoded)
    return value


def _mapping(value: JsonValue, detail: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise ValueError(f"{detail} must be an object")
    return value


def _items(value: JsonValue, detail: str) -> list[JsonValue]:
    if not isinstance(value, list):
        raise ValueError(f"{detail} must be a list")
    return value


def _text(value: JsonValue, detail: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{detail} must be text")
    return value


def _integer(value: JsonValue, detail: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{detail} must be an integer")
    return value


def _number(value: JsonValue, detail: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{detail} must be numeric")
    return float(value)


def _identity_value(identity: SearchCacheIdentity) -> dict[str, JsonValue]:
    return _mapping(_json_value(search_cache_identity_bytes(identity)), "search identity")


def _outcome_value(outcome: AttemptOutcome) -> dict[str, JsonValue]:
    admission = outcome.timing_admission
    return {"admission": None if admission is None else [admission.id, admission.verification_report_id, admission.backend_id], "candidate": [outcome.candidate.id, outcome.candidate.tile_m, outcome.candidate.tile_n, outcome.candidate.stages], "failure": None if outcome.failure is None else outcome.failure.value, "identity": [outcome.identity.model_method_id, outcome.identity.seed, outcome.identity.operation_family.value, outcome.identity.architecture.value, outcome.identity.suite.value, outcome.identity.candidate_id, outcome.identity.backend_id], "metrics": [outcome.initial_free_vram_bytes, outcome.candidate_actual_vram_bytes, outcome.compile_seconds, outcome.kernel_seconds, outcome.measurement_seconds, outcome.gpu_seconds], "stage": outcome.stage.value, "verification_report_id": outcome.verification_report_id}


def stage_evaluation_bytes(record: StageEvaluationRecord) -> bytes:
    return bytes(canonical_json_bytes({"artifacts": [[item.content_id, item.kind.value] for item in record.artifacts], "failure_id": record.failure_id, "identity": _identity_value(record.identity), "outcome": _outcome_value(record.outcome), "schema": _STAGE_SCHEMA, "score": record.score, "version": 1}))


def _stage_record(encoded: bytes, identity: SearchCacheIdentity, store: ArtifactStore) -> StageEvaluationRecord:
    try:
        value = _mapping(_json_value(encoded), "stage record")
        if not isinstance(value, dict) or set(value) != {"artifacts", "failure_id", "identity", "outcome", "schema", "score", "version"} or value["schema"] != _STAGE_SCHEMA or value["version"] != 1:
            raise CacheCollisionError(identity.cache_key)
        saved = decode_search_cache_identity(canonical_json_bytes(value["identity"]))
        artifacts_value = _items(value["artifacts"], "stage artifacts")
        outcome_value = _mapping(value["outcome"], "stage outcome")
        if saved != identity:
            raise CacheCollisionError(identity.cache_key)
        artifacts = tuple(_artifact(item, store) for item in artifacts_value)
        record = StageEvaluationRecord(saved, _outcome(outcome_value), _score(value["score"]), artifacts, _optional_id(value["failure_id"]))
    except (KeyError, TypeError, UnicodeDecodeError, ValueError, json.JSONDecodeError, GpuSearchError) as error:
        raise CacheCollisionError(identity.cache_key) from error
    if record.identity != identity or stage_evaluation_bytes(record) != encoded:
        raise CacheCollisionError(identity.cache_key)
    return record


def decode_stage_evaluation(encoded: bytes, identity: SearchCacheIdentity, store: ArtifactStore) -> StageEvaluationRecord:
    """Decode one canonical, artifact-backed stage record for its exact identity."""
    return _stage_record(encoded, identity, store)


def _artifact(value: JsonValue, store: ArtifactStore) -> ArtifactRecord:
    parts = _items(value, "stage artifact reference")
    if len(parts) != 2:
        raise ValueError("stage artifact reference is invalid")
    record = store.get(ArtifactId(_text(parts[0], "stage artifact ID")))
    if record.kind is not ArtifactKind(_text(parts[1], "stage artifact kind")):
        raise ValueError("stage artifact kind drifted")
    return record


def _score(value: JsonValue) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError("stage score is invalid")
    return float(value)


def _optional_id(value: JsonValue) -> ArtifactId | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("stage failure ID is invalid")
    return ArtifactId(value)


def _outcome(value: dict[str, JsonValue]) -> AttemptOutcome:
    identity = _items(value["identity"], "stage outcome identity")
    candidate = _items(value["candidate"], "stage outcome candidate")
    metrics = _items(value["metrics"], "stage outcome metrics")
    if len(identity) != 7 or len(candidate) != 4 or len(metrics) != 6:
        raise ValueError("stage outcome shape is invalid")
    admission_value = value["admission"]
    if admission_value is None:
        admission = None
    else:
        admission_parts = _items(admission_value, "stage timing admission")
        if len(admission_parts) != 3:
            raise ValueError("stage timing admission is invalid")
        admission = TimingAdmission(TimingAdmissionId(_text(admission_parts[0], "timing admission ID")), VerificationReportId(_text(admission_parts[1], "verification report ID")), BackendId(_text(admission_parts[2], "timing backend ID")))
    return AttemptOutcome(
        AttemptIdentity(ModelMethodId(_text(identity[0], "model method ID")), _integer(identity[1], "attempt seed"), OperationFamily(_text(identity[2], "operation family")), Architecture(_text(identity[3], "architecture")), SearchSuite(_text(identity[4], "suite")), _text(identity[5], "candidate label"), BackendId(_text(identity[6], "backend ID"))),
        CandidateParameters(_text(candidate[0], "candidate label"), _integer(candidate[1], "candidate tile_m"), _integer(candidate[2], "candidate tile_n"), _integer(candidate[3], "candidate stages")),
        Fidelity(_text(value["stage"], "stage")),
        _integer(metrics[0], "initial free VRAM"),
        _integer(metrics[1], "candidate actual VRAM"),
        _number(metrics[2], "compile seconds"),
        _number(metrics[3], "kernel seconds"),
        _number(metrics[4], "measurement seconds"),
        _number(metrics[5], "GPU seconds"),
        None if value["verification_report_id"] is None else VerificationReportId(_text(value["verification_report_id"], "verification report ID")),
        admission,
        None if value["failure"] is None else EvaluationFailure(_text(value["failure"], "evaluation failure")),
    )


def _matches(identity: SearchCacheIdentity, outcome: AttemptOutcome) -> bool:
    return outcome.stage is identity.fidelity and outcome.identity.seed == identity.seed and outcome.identity.operation_family is identity.operation_family and outcome.identity.architecture is identity.architecture and outcome.identity.suite is identity.suite and candidate_id(outcome.candidate) == identity.candidate_id


class SearchEvaluatorCache:
    def __init__(self, root: str | Path, store: ArtifactStore, digest: Digest = sha256_id) -> None:
        self.root, self.store, self._digest = Path(root), store, digest
        self.root.mkdir(parents=True, exist_ok=True)

    def key(self, identity: SearchCacheIdentity) -> CacheKey:
        return CacheKey(self._digest(canonical_json_bytes({"identity": _identity_value(identity), "schema": _KEY_SCHEMA, "version": 2})))

    def _path(self, key: CacheKey) -> Path:
        return self.root / f"{str(key).removeprefix('sha256:')}.json"

    def put(self, identity: SearchCacheIdentity, record: StageEvaluationRecord) -> CacheKey:
        if record.identity != identity:
            raise CacheCollisionError(self.key(identity))
        for artifact in record.artifacts:
            self.store.put(artifact)
        manifest_id = self.store.add(ArtifactKind.MANIFEST, stage_evaluation_bytes(record))
        key = self.key(identity)
        encoded = canonical_json_bytes({"identity_base64": base64.b64encode(search_cache_identity_bytes(identity)).decode("ascii"), "manifest_id": manifest_id, "schema": _ENTRY_SCHEMA, "version": 2})
        try:
            with self._path(key).open("xb") as stream:
                stream.write(encoded)
        except FileExistsError:
            if self._path(key).read_bytes() != encoded:
                raise CacheCollisionError(key) from None
        return key

    def get(self, identity: SearchCacheIdentity) -> StageEvaluationRecord | None:
        key, path = self.key(identity), self._path(self.key(identity))
        if not path.is_file():
            return None
        try:
            encoded = path.read_bytes()
            value = _mapping(_json_value(encoded), "stage cache entry")
            if canonical_json_bytes(value) != encoded or set(value) != {"identity_base64", "manifest_id", "schema", "version"} or value["schema"] != _ENTRY_SCHEMA or value["version"] != 2 or base64.b64decode(_text(value["identity_base64"], "cache identity"), validate=True) != search_cache_identity_bytes(identity):
                raise CacheCollisionError(key)
            manifest = self.store.get(ArtifactId(_text(value["manifest_id"], "cache manifest ID")))
            if manifest.kind is not ArtifactKind.MANIFEST:
                raise CacheCollisionError(key)
        except (KeyError, TypeError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as error:
            raise CacheCollisionError(key) from error
        return _stage_record(manifest.payload, identity, self.store)
