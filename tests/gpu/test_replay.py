from __future__ import annotations

import inspect
from dataclasses import dataclass, replace

import pytest

from opop.gpu.artifacts import (
    ArtifactIntegrityError,
    ArtifactKind,
    ArtifactStore,
    AttemptId,
    AttemptJournal,
    AttemptRecord,
    AttemptStatus,
    CacheIdentity,
    CampaignId,
    DriftError,
    DuplicateRowsError,
    FunctionalResult,
    IncompleteFinalizationError,
    MissingRowsError,
    RejectedRowError,
    ReplayBundle,
    ReplayContext,
    ReplayIdentity,
    SealedReplayRequest,
    TuningReplayRequest,
    measured_case_bytes,
    replay_sealed,
    replay_tuning,
)
from opop.gpu.bench import CampaignIdentity, MeasuredCase, ParityVerdict
from opop.gpu.contracts import (
    Backend,
    CheckStatus,
    ContentId,
    EnvironmentId,
    EnvironmentManifest,
    Measurement,
    MeasurementId,
    MeasurementStatus,
    PairOrder,
    SuiteCase,
    SuiteCaseId,
    SuiteId,
    SuiteManifest,
    SuitePhase,
    TimingPair,
    VerificationCheck,
    VerificationReport,
    VerificationReportId,
    VerificationStatus,
    encode_contract,
)


def _raw_digest(data: bytes) -> ContentId:
    import hashlib

    return ContentId(f"sha256:{hashlib.sha256(data).hexdigest()}")


def _pairs() -> tuple[TimingPair, ...]:
    return tuple(
        TimingPair(PairOrder.AB if index < 25 else PairOrder.BA, 1_100, 1_000)
        for index in range(50)
    )


@dataclass(frozen=True, slots=True)
class ReplayFixture:
    request: SealedReplayRequest


def _fixture(tmp_path, phase: SuitePhase = SuitePhase.FINAL) -> ReplayFixture:
    store = ArtifactStore(tmp_path / "objects")
    binary = b"synthetic-binary"
    environment = EnvironmentManifest(
        EnvironmentId("environment.synthetic"), "3.12", "cpu-fixture", 89, "driver", "cuda", (), ()
    )
    suite = SuiteManifest(
        SuiteId("suite.synthetic"),
        phase,
        _raw_digest(b"protocol"),
        (
            SuiteCase(SuiteCaseId("case.one"), "region.one", 1),
            SuiteCase(SuiteCaseId("case.two"), "region.two", 2),
        ),
    )
    report = VerificationReport(
        VerificationReportId("verification.synthetic"),
        "candidate.synthetic",
        environment.id,
        suite.id,
        VerificationStatus.PASS,
        (VerificationCheck("correctness", CheckStatus.PASS, _raw_digest(b"evidence")),),
        _raw_digest(b"reference"),
        _raw_digest(binary),
        _raw_digest(b"tolerance"),
    )
    semantic_id = store.add(ArtifactKind.MANIFEST, b"semantic")
    schedule_id = store.add(ArtifactKind.PROPOSAL, b"schedule")
    environment_id = store.add(ArtifactKind.MANIFEST, encode_contract(environment))
    compiler_id = store.add(ArtifactKind.COMPILER_LOG, b"compiler-1")
    input_id = store.add(ArtifactKind.MANIFEST, b"inputs")
    backend_id = store.add(ArtifactKind.MANIFEST, b"triton")
    suite_id = store.add(ArtifactKind.MANIFEST, encode_contract(suite))
    source_id = store.add(ArtifactKind.SOURCE, b"source")
    binary_id = store.add(ArtifactKind.BINARY, binary)
    report_id = store.add(ArtifactKind.VERIFICATION_REPORT, encode_contract(report))
    baseline_id = store.add(ArtifactKind.BINARY, b"baseline")
    output_id = store.add(ArtifactKind.INCUMBENT, b"correct-output")
    replay_identity = ReplayIdentity(
        semantic_id,
        schedule_id,
        environment_id,
        compiler_id,
        input_id,
        backend_id,
        suite_id,
        source_id,
        binary_id,
        baseline_id,
        report_id,
    )
    campaign_identity = CampaignIdentity(
        suite.id,
        environment.id,
        Backend.TRITON,
        _raw_digest(b"baseline"),
        _raw_digest(binary),
    )
    rows = tuple(
        MeasuredCase(
            case.id,
            Measurement(
                MeasurementId(f"measurement.{case.id}"),
                "candidate.synthetic",
                suite.id,
                environment.id,
                MeasurementStatus.COMPLETE,
                _pairs(),
                1.1,
                1.0,
                1,
            ),
            campaign_identity,
            1,
            None,
        )
        for case in suite.cases
    )
    row_ids = tuple(store.add(ArtifactKind.RAW_MEASUREMENT, measured_case_bytes(row)) for row in rows)
    cache_identity = CacheIdentity(
        semantic_id, schedule_id, environment_id, compiler_id, input_id, backend_id
    )
    journal = AttemptJournal(tmp_path / "attempts.jsonl")
    for index, row_id in enumerate(row_ids):
        journal.append(
            AttemptRecord(
                index,
                AttemptId(f"attempt.{index}"),
                cache_identity,
                AttemptStatus.SUCCEEDED,
                (row_id,),
                (row_id,),
                None,
            ),
        )
    if phase is SuitePhase.FINAL:
        journal.finalize(CampaignId("campaign.synthetic"), output_id)
    bundle = ReplayBundle(
        CampaignId("campaign.synthetic"),
        replay_identity,
        environment,
        suite,
        report,
        campaign_identity,
        rows,
        row_ids,
        17,
        output_id,
    )
    def correctness() -> FunctionalResult:
        return FunctionalResult(b"correct-output", True)

    return ReplayFixture(SealedReplayRequest(bundle, ReplayContext(replay_identity), store, journal, correctness))


def test_sealed_replay_is_deterministic_functional_only_and_recomputes_score(tmp_path) -> None:
    # Given a complete sealed campaign whose replay API exposes no timing callback.
    fixture = _fixture(tmp_path)

    # When sealed replay is performed without exposing a timing seam.
    first = replay_sealed(fixture.request)
    second = replay_sealed(fixture.request)

    # Then functional output and raw-pair score are deterministic and timing was never called.
    assert first == second
    assert first.score.verdict is ParityVerdict.PASS
    assert first.score.point_estimate == pytest.approx(1.1)
    assert "remeasure" not in inspect.signature(replay_sealed).parameters


def test_tuning_replay_may_remeasure_through_injected_callback(tmp_path) -> None:
    # Given an unsealed tuning campaign and a synthetic remeasurement callback.
    fixture = _fixture(tmp_path, SuitePhase.TUNING)
    calls: list[int] = []

    def remeasure() -> tuple[MeasuredCase, ...]:
        calls.append(1)
        return fixture.request.bundle.rows

    request = TuningReplayRequest(
        fixture.request.bundle,
        fixture.request.context,
        fixture.request.store,
        fixture.request.correctness,
        remeasure,
    )

    # When tuning replay is requested, then the callback supplies the scored rows.
    result = replay_tuning(request)
    assert result.score.verdict is ParityVerdict.PASS
    assert calls == [1]


@pytest.mark.parametrize(
    ("field", "kind"),
    [
        ("environment_id", ArtifactKind.MANIFEST),
        ("compiler_id", ArtifactKind.COMPILER_LOG),
        ("suite_id", ArtifactKind.MANIFEST),
    ],
)
def test_sealed_replay_rejects_environment_compiler_and_suite_drift(tmp_path, field, kind) -> None:
    # Given a sealed bundle whose live replay identity drifts.
    fixture = _fixture(tmp_path / "drift")
    changed = fixture.request.store.add(kind, f"changed-{field}".encode("ascii"))
    context = ReplayContext(replace(fixture.request.context.identity, **{field: changed}))

    # When replay validates the live context, then the named drift is explicit.
    with pytest.raises(DriftError, match=field.removesuffix("_id")):
        replay_sealed(replace(fixture.request, context=context))


def test_sealed_replay_rejects_incomplete_finalization(tmp_path) -> None:
    # Given the same final bundle without a finalization journal entry.
    fixture = _fixture(tmp_path)
    unfinalized = AttemptJournal(tmp_path / "unfinished.jsonl")
    with pytest.raises(IncompleteFinalizationError):
        replay_sealed(replace(fixture.request, journal=unfinalized))


@pytest.mark.parametrize("field", ["source_id", "binary_id", "report_id"])
def test_sealed_replay_rejects_altered_source_binary_and_report_bytes(tmp_path, field) -> None:
    # Given a sealed campaign whose retained artifact bytes are modified under their original ID.
    fixture = _fixture(tmp_path)
    artifact_id = getattr(fixture.request.bundle.identity, field)
    fixture.request.store.object_path(artifact_id).write_bytes(b"altered")

    # When strict replay loads the object, then its immutable hash is enforced.
    with pytest.raises(ArtifactIntegrityError):
        replay_sealed(fixture.request)


def test_sealed_replay_rejects_missing_duplicate_and_rejected_rows(tmp_path) -> None:
    # Given a valid sealed replay bundle.
    fixture = _fixture(tmp_path)
    bundle = fixture.request.bundle

    # When rows are missing, duplicated, or carry a rejected measurement status.
    with pytest.raises(MissingRowsError):
        replay_sealed(replace(fixture.request, bundle=replace(bundle, rows=bundle.rows[:-1])))
    with pytest.raises(DuplicateRowsError):
        replay_sealed(
            replace(fixture.request, bundle=replace(bundle, rows=(bundle.rows[0], bundle.rows[0])))
        )
    rejected_measurement = replace(
        bundle.rows[0].measurement,
        status=MeasurementStatus.CANDIDATE_FAILURE,
        pairs=(),
        throughput_ratio=0.0,
    )
    rejected = replace(bundle.rows[0], measurement=rejected_measurement)
    with pytest.raises(RejectedRowError):
        replay_sealed(replace(fixture.request, bundle=replace(bundle, rows=(rejected, bundle.rows[1]))))
