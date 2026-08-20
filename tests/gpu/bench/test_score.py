from __future__ import annotations

import math

import random

import pytest

import opop.gpu.bench as bench
from opop.gpu.bench import (
    BenchmarkIdentity,
    CaseRecord,
    DuplicateCaseError,
    IdentityMismatchError,
    IncompleteCaseError,
    MissingCaseError,
    ParityVerdict,
    UnknownCaseError,
    bootstrap_ratios,
    case_mean_log_ratio,
    score_campaign,
)
from opop.gpu.contracts import (
    Backend,
    CandidateId,
    ContentId,
    EnvironmentId,
    Measurement,
    MeasurementId,
    MeasurementStatus,
    PairOrder,
    RegionId,
    SuiteCase,
    SuiteCaseId,
    SuiteId,
    SuiteManifest,
    SuitePhase,
    TimingPair,
)


def _digest(character: str) -> ContentId:
    return ContentId(f"sha256:{character * 64}")


IDENTITY = BenchmarkIdentity(SuiteId("suite.one"), EnvironmentId("environment.one"), Backend.TRITON, _digest("a"), _digest("b"))


def _suite() -> SuiteManifest:
    return SuiteManifest(
        SuiteId("suite.one"),
        SuitePhase.FINAL,
        _digest("f"),
        (
            SuiteCase(SuiteCaseId("case.one"), RegionId("region.one"), 1),
            SuiteCase(SuiteCaseId("case.two"), RegionId("region.two"), 2),
        ),
    )


def _pairs(ratio: float) -> tuple[TimingPair, ...]:
    orders = [PairOrder.AB] * 25 + [PairOrder.BA] * 25
    return tuple(TimingPair(order, round(1_000 * ratio), 1_000) for order in orders)


def _record(
    case_id: str,
    ratio: float = 1.0,
    status: MeasurementStatus = MeasurementStatus.COMPLETE,
    *,
    identity: BenchmarkIdentity = IDENTITY,
) -> CaseRecord:
    pairs = _pairs(ratio) if status is MeasurementStatus.COMPLETE else ()
    measured_ratio = ratio if status is MeasurementStatus.COMPLETE else 0.0
    measurement = Measurement(
        MeasurementId(f"measurement.{case_id}"),
        CandidateId("candidate.one"),
        SuiteId("suite.one"),
        EnvironmentId("environment.one"),
        status,
        pairs,
        measured_ratio,
        1.0 if pairs else 0.0,
        1 if pairs else 0,
    )
    return CaseRecord(SuiteCaseId(case_id), measurement, identity, 1, None)


def test_log_ratio_case_mean_and_geometric_campaign_formula() -> None:
    # Given two complete cases with generated throughput ratios two and eight.
    records = (_record("case.one", 2.0), _record("case.two", 8.0))

    # When campaign parity is scored.
    result = score_campaign(_suite(), records, IDENTITY, seed=29)

    # Then r, mu, and R follow the preregistered logarithmic formulas.
    assert case_mean_log_ratio(records[0].measurement.pairs) == pytest.approx(math.log(2.0))
    assert result.point_estimate == pytest.approx(math.exp((math.log(2.0) + math.log(8.0)) / 2))


def test_bootstrap_is_deterministic_independent_per_case_and_uses_index_499() -> None:
    # Given heterogeneous within-case samples whose independent resampling is observable.
    first = tuple(TimingPair(PairOrder.AB if index < 25 else PairOrder.BA, 100 + index, 100) for index in range(50))
    second = tuple(TimingPair(PairOrder.AB if index < 25 else PairOrder.BA, 200 - index, 100) for index in range(50))

    # When 10,000 seeded bootstrap aggregates are generated.
    observed = bootstrap_ratios((first, second), seed=43)
    repeated = bootstrap_ratios((first, second), seed=43)
    generator = random.Random(43)
    expected = []
    for _ in range(10_000):
        means = []
        for pairs in (first, second):
            sample = tuple(pairs[generator.randrange(50)] for _ in range(50))
            means.append(case_mean_log_ratio(sample))
        expected.append(math.exp(sum(means) / 2))
    expected.sort()

    # Then every replicate is reproducible, each case has its own draws, and LCB is index 499.
    assert observed == repeated
    assert observed == tuple(expected)
    result = score_campaign(_suite(), (_record("case.one"), _record("case.two")), IDENTITY, seed=43)
    assert result.lower_confidence_bound == bootstrap_ratios((_pairs(1.0), _pairs(1.0)), seed=43)[499]


@pytest.mark.parametrize(
    "status",
    [MeasurementStatus.CANDIDATE_FAILURE],
)
def test_candidate_zero_propagates_to_both_estimates_and_fail_verdict(status: MeasurementStatus) -> None:
    # Given one candidate-failed cell in an otherwise complete campaign.
    records = (_record("case.one", status=status), _record("case.two"))

    # When scored, then the zero cell forces both estimates and the verdict.
    result = score_campaign(_suite(), records, IDENTITY, seed=17)
    assert result.point_estimate == 0.0
    assert result.lower_confidence_bound == 0.0
    assert result.verdict is ParityVerdict.FAIL


def test_candidate_zero_takes_precedence_over_environmental_invalidation() -> None:
    # Given environmental invalidation and candidate failure coexist.
    records = (
        _record("case.one", status=MeasurementStatus.CANDIDATE_FAILURE),
        _record("case.two", status=MeasurementStatus.ENVIRONMENT_INVALID),
    )

    # When scored, then candidate failure forces a fail regardless of environmental evidence.
    result = score_campaign(_suite(), records, IDENTITY, seed=17)
    assert result.point_estimate == 0.0
    assert result.lower_confidence_bound == 0.0
    assert result.verdict is ParityVerdict.FAIL


def test_approved_public_api_and_statistical_wrappers_are_available() -> None:
    # Given the approved Todo 9 public surface and one complete synthetic case.
    approved = (
        "MeasurementPolicy",
        "CaseIdentity",
        "PairSample",
        "WarmupReport",
        "PairTimer",
        "EnvironmentProbe",
        "MeasuredCase",
        "ParityScore",
        "CampaignIdentity",
        "score_parity",
        "BootstrapSummary",
        "REPLICATE_COUNT",
        "LCB_INDEX",
        "log_ratio",
        "case_mu",
        "replicate_aggregates",
        "bootstrap_summary",
        "pair_schedule",
        "within_pair_clock_cv",
    )

    # When the package surface and deterministic wrappers are inspected.
    missing = tuple(name for name in approved if not hasattr(bench, name))

    # Then every approved name is public and the wrappers preserve registered behavior.
    assert missing == ()
    assert bench.pair_schedule(17, 3) == bench.pair_orders(17, 3)
    assert bench.within_pair_clock_cv((900.0, 1_100.0)) == pytest.approx(0.1)
    assert bench.REPLICATE_COUNT == 10_000
    assert bench.LCB_INDEX == 499
    assert bench.BenchmarkIdentity is bench.CampaignIdentity
    assert bench.CompletePair is bench.PairSample
    assert bench.CaseRecord is bench.MeasuredCase
    assert bench.CampaignScore is bench.ParityScore
    assert bench.score_campaign is bench.score_parity
    summary = bench.bootstrap_summary((_pairs(1.0),), seed=11)
    assert summary.point_estimate == pytest.approx(1.0)
    assert summary.lower_confidence_bound == summary.replicates[bench.LCB_INDEX]


def test_parity_requires_point_and_lower_bound_at_least_one() -> None:
    # Given exact parity and a valid but slower campaign.
    parity = score_campaign(_suite(), (_record("case.one"), _record("case.two")), IDENTITY, seed=17)
    slower = score_campaign(_suite(), (_record("case.one", 0.99), _record("case.two", 0.99)), IDENTITY, seed=17)

    # When classified, then only both estimates at least one pass.
    assert parity.verdict is ParityVerdict.PASS
    assert slower.verdict is ParityVerdict.FAIL


@pytest.mark.parametrize(
    ("records", "error"),
    [
        ((_record("case.one"),), MissingCaseError),
        ((_record("case.one"), _record("case.two"), _record("case.extra")), UnknownCaseError),
        ((_record("case.one"), _record("case.one"), _record("case.two")), DuplicateCaseError),
    ],
)
def test_case_set_must_match_manifest_exactly(records: tuple[CaseRecord, ...], error: type[Exception]) -> None:
    # Given a missing, unknown, or duplicate suite cell.
    # When scored, then the package-local typed integrity error is raised.
    with pytest.raises(error):
        score_campaign(_suite(), records, IDENTITY, seed=17)


def test_complete_case_rejects_wrong_pair_counts_and_identity_drift() -> None:
    # Given a nominally complete case with only 49 pairs.
    record = _record("case.one")
    short = Measurement(
        record.measurement.id,
        record.measurement.candidate_id,
        record.measurement.suite_id,
        record.measurement.environment_id,
        MeasurementStatus.COMPLETE,
        record.measurement.pairs[:-1],
        1.0,
        1.0,
        1,
    )

    # When validated for scoring, then incomplete samples and identity mismatches fail closed.
    with pytest.raises(IncompleteCaseError):
        score_campaign(_suite(), (CaseRecord(record.case_id, short, IDENTITY, 1, None), _record("case.two")), IDENTITY, seed=17)
    wrong = BenchmarkIdentity(SuiteId("suite.one"), EnvironmentId("environment.other"), Backend.TRITON, _digest("a"), _digest("b"))
    with pytest.raises(IdentityMismatchError):
        score_campaign(_suite(), (_record("case.one", identity=wrong), _record("case.two")), IDENTITY, seed=17)


def test_complete_case_rejects_wrong_ab_ba_balance() -> None:
    # Given fifty complete pairs with 26 AB and 24 BA.
    record = _record("case.one")
    pairs = (TimingPair(PairOrder.AB, 1_000, 1_000),) + record.measurement.pairs[:-1]
    measurement = Measurement(record.measurement.id, record.measurement.candidate_id, record.measurement.suite_id, record.measurement.environment_id, MeasurementStatus.COMPLETE, pairs, 1.0, 1.0, 1)

    # When scored, then ordering imbalance cannot be hidden by a valid total count.
    with pytest.raises(IncompleteCaseError):
        score_campaign(_suite(), (CaseRecord(record.case_id, measurement, IDENTITY, 1, None), _record("case.two")), IDENTITY, seed=17)
