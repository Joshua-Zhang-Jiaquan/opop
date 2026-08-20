from __future__ import annotations

from dataclasses import replace

import pytest

from opop.gpu.bench import CampaignIdentity
from opop.gpu.contracts import Backend, DispatchRule, DType, RuleId, ShapeRange, VerificationStatus, content_id
from opop.gpu.verify import (
    BindingMismatchError,
    GateOutcome,
    GateRequest,
    ReportForgedError,
    ReportNotPassingError,
    ReportTamperedError,
    admit_promotion,
    admit_timing,
    verify_candidate,
)

from .conftest import CorrectExecutor, OutputPerturbingExecutor, candidate, digest, environment, sanitizer_evidence, sdpa_region, suite


def _verified() -> tuple[GateRequest, GateOutcome]:
    region = sdpa_region()
    request = GateRequest(region, candidate(region), environment(), suite(region), sanitizer_evidence())
    return request, verify_candidate(request, CorrectExecutor())


def _identity(request: GateRequest) -> CampaignIdentity:
    assert request.candidate.binary_id is not None
    return CampaignIdentity(request.suite.id, request.environment.id, Backend.TRITON, digest("f"), request.candidate.binary_id)


def test_timing_and_promotion_accept_only_the_exact_verified_identity() -> None:
    # Given a genuine passing outcome and matching campaign/dispatch identities.
    request, outcome = _verified()
    identity = _identity(request)
    rule = DispatchRule(
        RuleId("rule.synthetic"), request.candidate.id, outcome.report.id, request.region.kind,
        DType.FP32, 89, (ShapeRange("Q", 1, 8),), 0,
    )

    # When timing and promotion admission validate ground truth.
    timing = admit_timing(outcome, candidate=request.candidate, environment=request.environment, suite=request.suite, region=request.region, policy=request.policy, identity=identity)
    promotion = admit_promotion(outcome, rule, candidate=request.candidate, environment=request.environment, suite=request.suite, region=request.region, policy=request.policy)

    # Then opaque admission tokens bind the verified report.
    assert timing.report_id == outcome.report.id
    assert promotion.rule_id == rule.id


def test_admission_rejects_before_timing_for_failure_tamper_forgery_and_staleness() -> None:
    # Given a genuine report plus failed, tampered, forged, and stale variants.
    request, outcome = _verified()
    identity = _identity(request)
    failed = verify_candidate(request, OutputPerturbingExecutor())
    tampered_report = replace(outcome.report, checks=tuple(reversed(outcome.report.checks)))
    tampered = replace(outcome, report=tampered_report)
    forged = GateOutcome(outcome.report, content_id(outcome.report), "0" * 64, outcome.reference_id, outcome.corpus_id)
    stale_suite = replace(request.suite, protocol_id=digest("9"))

    # When admission is attempted, then rejection happens before any caller can time.
    with pytest.raises(ReportNotPassingError):
        admit_timing(failed, candidate=request.candidate, environment=request.environment, suite=request.suite, region=request.region, policy=request.policy, identity=identity)
    with pytest.raises(ReportTamperedError):
        admit_timing(tampered, candidate=request.candidate, environment=request.environment, suite=request.suite, region=request.region, policy=request.policy, identity=identity)
    with pytest.raises(ReportForgedError):
        admit_timing(forged, candidate=request.candidate, environment=request.environment, suite=request.suite, region=request.region, policy=request.policy, identity=identity)
    with pytest.raises(BindingMismatchError):
        admit_timing(outcome, candidate=request.candidate, environment=request.environment, suite=stale_suite, region=request.region, policy=request.policy, identity=replace(identity, suite_id=stale_suite.id))
    assert failed.report.status is VerificationStatus.FAIL
