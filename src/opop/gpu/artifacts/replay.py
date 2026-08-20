from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from opop.gpu.bench import CampaignIdentity, MeasuredCase, ParityScore, score_parity
from opop.gpu.contracts import (
    EnvironmentManifest,
    MeasurementStatus,
    SuiteManifest,
    SuitePhase,
    VerificationReport,
    VerificationStatus,
    encode_contract,
)

from .codec import canonical_json_bytes, make_artifact, payload_id
from .errors import (
    DriftError,
    DuplicateRowsError,
    FunctionalReplayError,
    MissingRowsError,
    RejectedRowError,
    ReplayIntegrityError,
)
from .journal import AttemptJournal
from .records import ArtifactId, ArtifactKind, CampaignId
from .store import ArtifactStore


@dataclass(frozen=True, slots=True)
class ReplayIdentity:
    semantic_id: ArtifactId
    schedule_id: ArtifactId
    environment_id: ArtifactId
    compiler_id: ArtifactId
    input_id: ArtifactId
    backend_id: ArtifactId
    suite_id: ArtifactId
    source_id: ArtifactId
    binary_id: ArtifactId
    baseline_binary_id: ArtifactId
    report_id: ArtifactId


@dataclass(frozen=True, slots=True)
class ReplayContext:
    identity: ReplayIdentity


@dataclass(frozen=True, slots=True)
class FunctionalResult:
    output: bytes
    correct: bool


CorrectnessCallback = Callable[[], FunctionalResult]
RemeasureCallback = Callable[[], tuple[MeasuredCase, ...]]


@dataclass(frozen=True, slots=True)
class ReplayBundle:
    campaign_id: CampaignId
    identity: ReplayIdentity
    environment: EnvironmentManifest
    suite: SuiteManifest
    report: VerificationReport
    campaign_identity: CampaignIdentity
    rows: tuple[MeasuredCase, ...]
    raw_measurement_ids: tuple[ArtifactId, ...]
    score_seed: int
    expected_output_id: ArtifactId


@dataclass(frozen=True, slots=True)
class ReplayResult:
    score: ParityScore
    output_id: ArtifactId


@dataclass(frozen=True, slots=True)
class SealedReplayRequest:
    bundle: ReplayBundle
    context: ReplayContext
    store: ArtifactStore
    journal: AttemptJournal
    correctness: CorrectnessCallback


@dataclass(frozen=True, slots=True)
class TuningReplayRequest:
    bundle: ReplayBundle
    context: ReplayContext
    store: ArtifactStore
    correctness: CorrectnessCallback
    remeasure: RemeasureCallback


def measured_case_bytes(row: MeasuredCase) -> bytes:
    return canonical_json_bytes(
        {
            "attempts": row.attempts,
            "case_id": row.case_id,
            "failure": None if row.failure is None else row.failure.value,
            "identity": {
                "backend": row.identity.backend.value,
                "baseline_binary_id": row.identity.baseline_binary_id,
                "candidate_binary_id": row.identity.candidate_binary_id,
                "environment_id": row.identity.environment_id,
                "suite_id": row.identity.suite_id,
            },
            "measurement": {
                "candidate_id": row.measurement.candidate_id,
                "environment_id": row.measurement.environment_id,
                "gpu_seconds": row.measurement.gpu_seconds,
                "id": row.measurement.id,
                "pairs": [
                    {
                        "baseline_ns": pair.baseline_ns,
                        "candidate_ns": pair.candidate_ns,
                        "order": pair.order.value,
                    }
                    for pair in row.measurement.pairs
                ],
                "peak_memory_bytes": row.measurement.peak_memory_bytes,
                "status": row.measurement.status.value,
                "suite_id": row.measurement.suite_id,
                "throughput_ratio": row.measurement.throughput_ratio,
            },
            "schema": "opop.gpu.raw-measurement",
            "version": 1,
        },
    )


def _validate_context(expected: ReplayIdentity, actual: ReplayIdentity) -> None:
    fields = (
        "semantic_id",
        "schedule_id",
        "environment_id",
        "compiler_id",
        "input_id",
        "backend_id",
        "suite_id",
        "source_id",
        "binary_id",
        "baseline_binary_id",
        "report_id",
    )
    for field in fields:
        expected_id = getattr(expected, field)
        actual_id = getattr(actual, field)
        if expected_id != actual_id:
            raise DriftError(field.removesuffix("_id"), expected_id, actual_id)


def _artifact(store: ArtifactStore, artifact_id: ArtifactId, kind: ArtifactKind) -> bytes:
    record = store.get(artifact_id)
    if record.kind is not kind:
        raise ReplayIntegrityError(f"artifact {artifact_id} has kind {record.kind.value}, expected {kind.value}")
    return record.payload


def _validate_artifacts(bundle: ReplayBundle, context: ReplayContext, store: ArtifactStore) -> None:
    _validate_context(bundle.identity, context.identity)
    identity = bundle.identity
    for artifact_id, kind in (
        (identity.semantic_id, ArtifactKind.MANIFEST),
        (identity.schedule_id, ArtifactKind.PROPOSAL),
        (identity.compiler_id, ArtifactKind.COMPILER_LOG),
        (identity.input_id, ArtifactKind.MANIFEST),
        (identity.backend_id, ArtifactKind.MANIFEST),
        (identity.source_id, ArtifactKind.SOURCE),
    ):
        _artifact(store, artifact_id, kind)
    environment = _artifact(store, identity.environment_id, ArtifactKind.MANIFEST)
    suite = _artifact(store, identity.suite_id, ArtifactKind.MANIFEST)
    report = _artifact(store, identity.report_id, ArtifactKind.VERIFICATION_REPORT)
    binary = store.get(identity.binary_id)
    baseline = store.get(identity.baseline_binary_id)
    if binary.kind is not ArtifactKind.BINARY or baseline.kind is not ArtifactKind.BINARY:
        raise ReplayIntegrityError("candidate and baseline artifacts must be binaries")
    if environment != encode_contract(bundle.environment):
        raise ReplayIntegrityError("retained environment bytes do not match replay bundle")
    if suite != encode_contract(bundle.suite):
        raise ReplayIntegrityError("retained suite bytes do not match replay bundle")
    if report != encode_contract(bundle.report):
        raise ReplayIntegrityError("retained verification report bytes do not match replay bundle")
    if str(payload_id(binary)) != str(bundle.report.binary_id):
        raise ReplayIntegrityError("verification report is not bound to retained binary bytes")
    campaign = bundle.campaign_identity
    if str(payload_id(binary)) != str(campaign.candidate_binary_id):
        raise ReplayIntegrityError("campaign identity is not bound to candidate binary bytes")
    if str(payload_id(baseline)) != str(campaign.baseline_binary_id):
        raise ReplayIntegrityError("campaign identity is not bound to baseline binary bytes")
    if bundle.report.status is not VerificationStatus.PASS:
        raise ReplayIntegrityError("verification report is not passing")
    if bundle.report.environment_id != bundle.environment.id or bundle.report.suite_id != bundle.suite.id:
        raise ReplayIntegrityError("verification report environment or suite binding drifted")


def _validate_rows(bundle: ReplayBundle, store: ArtifactStore, *, retained: bool) -> None:
    expected = tuple(case.id for case in bundle.suite.cases)
    actual = tuple(row.case_id for row in bundle.rows)
    counts = Counter(actual)
    duplicates = tuple(sorted(str(case_id) for case_id, count in counts.items() if count > 1))
    if duplicates:
        raise DuplicateRowsError(duplicates)
    missing = tuple(str(case_id) for case_id in expected if case_id not in counts)
    if missing:
        raise MissingRowsError(missing)
    if actual != expected:
        raise ReplayIntegrityError("measurement rows are not in suite order")
    for row in bundle.rows:
        if row.measurement.status is not MeasurementStatus.COMPLETE:
            raise RejectedRowError(row.case_id)
    if retained:
        if len(bundle.raw_measurement_ids) != len(bundle.rows):
            raise ReplayIntegrityError("raw measurement artifact count does not match rows")
        for row, artifact_id in zip(bundle.rows, bundle.raw_measurement_ids, strict=True):
            if _artifact(store, artifact_id, ArtifactKind.RAW_MEASUREMENT) != measured_case_bytes(row):
                raise ReplayIntegrityError(f"raw measurement bytes drifted for {row.case_id}")


def _functional(bundle: ReplayBundle, store: ArtifactStore, callback: CorrectnessCallback) -> ArtifactId:
    expected = _artifact(store, bundle.expected_output_id, ArtifactKind.INCUMBENT)
    first = callback()
    second = callback()
    if not first.correct or not second.correct:
        raise FunctionalReplayError("correctness callback rejected output")
    if first.output != second.output:
        raise FunctionalReplayError("correctness callback was nondeterministic")
    actual_id = make_artifact(ArtifactKind.INCUMBENT, first.output).content_id
    if actual_id != bundle.expected_output_id or first.output != expected:
        raise FunctionalReplayError("functional output differs from sealed incumbent")
    return actual_id


def replay_sealed(request: SealedReplayRequest) -> ReplayResult:
    bundle = request.bundle
    if bundle.suite.phase is not SuitePhase.FINAL:
        raise ReplayIntegrityError("sealed replay requires a final suite")
    _validate_artifacts(bundle, request.context, request.store)
    _validate_rows(bundle, request.store, retained=True)
    finalization = request.journal.finalization()
    if finalization.campaign_id != bundle.campaign_id:
        raise ReplayIntegrityError("journal finalized another campaign")
    if finalization.raw_measurement_ids != bundle.raw_measurement_ids:
        raise ReplayIntegrityError("journal finalization does not retain every raw row")
    if finalization.incumbent_id != bundle.expected_output_id:
        raise ReplayIntegrityError("journal finalization incumbent does not match replay bundle")
    output_id = _functional(bundle, request.store, request.correctness)
    score = score_parity(bundle.suite, bundle.rows, bundle.campaign_identity, seed=bundle.score_seed)
    return ReplayResult(score, output_id)


def replay_tuning(request: TuningReplayRequest) -> ReplayResult:
    bundle = request.bundle
    if bundle.suite.phase is not SuitePhase.TUNING:
        raise ReplayIntegrityError("tuning replay requires a tuning suite")
    _validate_artifacts(bundle, request.context, request.store)
    rows = request.remeasure()
    replayed = ReplayBundle(
        bundle.campaign_id,
        bundle.identity,
        bundle.environment,
        bundle.suite,
        bundle.report,
        bundle.campaign_identity,
        rows,
        (),
        bundle.score_seed,
        bundle.expected_output_id,
    )
    _validate_rows(replayed, request.store, retained=False)
    output_id = _functional(bundle, request.store, request.correctness)
    score = score_parity(bundle.suite, rows, bundle.campaign_identity, seed=bundle.score_seed)
    return ReplayResult(score, output_id)
