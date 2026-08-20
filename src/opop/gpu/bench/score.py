from __future__ import annotations

import math
from collections import Counter
from typing import assert_never

from opop.gpu.contracts import MeasurementStatus, PairOrder, SuiteCaseId, SuiteManifest, TimingPair

from .errors import (
    BackendIdentityMismatchError,
    BinaryIdentityMismatchError,
    DuplicateCaseError,
    EnvironmentIdentityMismatchError,
    IncompleteCaseError,
    MissingCaseError,
    SuiteIdentityMismatchError,
    UnknownCaseError,
)
from .records import CampaignIdentity, MeasuredCase, ParityScore, ParityVerdict
from .stats import bootstrap_summary, case_mu


def _require_record_identity(record: MeasuredCase, expected: CampaignIdentity) -> None:
    actual = record.identity
    if actual.suite_id != expected.suite_id or record.measurement.suite_id != expected.suite_id:
        raise SuiteIdentityMismatchError("suite_id", expected.suite_id, actual.suite_id)
    if actual.backend is not expected.backend:
        raise BackendIdentityMismatchError("backend", expected.backend, actual.backend)
    if actual.environment_id != expected.environment_id or record.measurement.environment_id != expected.environment_id:
        raise EnvironmentIdentityMismatchError("environment_id", expected.environment_id, actual.environment_id)
    if actual.baseline_binary_id != expected.baseline_binary_id:
        raise BinaryIdentityMismatchError("baseline_binary_id", expected.baseline_binary_id, actual.baseline_binary_id)
    if actual.candidate_binary_id != expected.candidate_binary_id:
        raise BinaryIdentityMismatchError("candidate_binary_id", expected.candidate_binary_id, actual.candidate_binary_id)


def _ordered_records(suite: SuiteManifest, records: tuple[MeasuredCase, ...]) -> tuple[MeasuredCase, ...]:
    counts = Counter(record.case_id for record in records)
    duplicates = tuple(sorted(SuiteCaseId(case_id) for case_id, count in counts.items() if count > 1))
    if duplicates:
        raise DuplicateCaseError(duplicates)
    expected = {case.id for case in suite.cases}
    actual = set(counts)
    unknown = tuple(sorted(actual - expected))
    if unknown:
        raise UnknownCaseError(unknown)
    missing = tuple(sorted(expected - actual))
    if missing:
        raise MissingCaseError(missing)
    by_id = {record.case_id: record for record in records}
    return tuple(by_id[case.id] for case in suite.cases)


def _validate_complete(record: MeasuredCase) -> None:
    pairs = record.measurement.pairs
    if len(pairs) != 50:
        raise IncompleteCaseError(record.case_id, "must contain exactly 50 complete pairs")
    orders = Counter(pair.order for pair in pairs)
    if orders[PairOrder.AB] != 25 or orders[PairOrder.BA] != 25:
        raise IncompleteCaseError(record.case_id, "must contain exactly 25 AB and 25 BA pairs")
    expected_ratio = math.exp(case_mu(pairs))
    if not math.isclose(record.measurement.throughput_ratio, expected_ratio, rel_tol=1e-12):
        raise IncompleteCaseError(record.case_id, "reported ratio does not match raw pairs")


def score_parity(
    suite: SuiteManifest,
    records: tuple[MeasuredCase, ...],
    identity: CampaignIdentity,
    *,
    seed: int,
) -> ParityScore:
    if suite.id != identity.suite_id:
        raise SuiteIdentityMismatchError("suite_id", suite.id, identity.suite_id)
    ordered = _ordered_records(suite, records)
    has_environment_invalid = False
    has_candidate_failure = False
    valid_pairs: list[tuple[TimingPair, ...]] = []
    for record in ordered:
        _require_record_identity(record, identity)
        match record.measurement.status:
            case MeasurementStatus.COMPLETE:
                _validate_complete(record)
                valid_pairs.append(record.measurement.pairs)
            case MeasurementStatus.CANDIDATE_FAILURE:
                has_candidate_failure = True
            case MeasurementStatus.ENVIRONMENT_INVALID:
                has_environment_invalid = True
            case unreachable:
                assert_never(unreachable)
    if has_candidate_failure:
        return ParityScore(0.0, 0.0, ParityVerdict.FAIL)
    if has_environment_invalid:
        return ParityScore(0.0, 0.0, ParityVerdict.INCONCLUSIVE)
    summary = bootstrap_summary(tuple(valid_pairs), seed)
    verdict = (
        ParityVerdict.PASS
        if summary.point_estimate >= 1.0 and summary.lower_confidence_bound >= 1.0
        else ParityVerdict.FAIL
    )
    return ParityScore(summary.point_estimate, summary.lower_confidence_bound, verdict)


score_campaign = score_parity
