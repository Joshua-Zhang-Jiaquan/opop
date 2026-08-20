from __future__ import annotations

from dataclasses import replace

from opop.gpu.contracts import CandidateMode, Capability, CapabilityMode, VerificationStatus, content_id
from opop.gpu.verify import GateRequest, attestation_valid, verify_candidate

from .conftest import (
    CorrectExecutor,
    NonfiniteExecutor,
    OutputPerturbingExecutor,
    candidate,
    environment,
    sanitizer_evidence,
    sdpa_region,
    suite,
)


def _request(**changes: object) -> GateRequest:
    region = sdpa_region()
    base = GateRequest(region, candidate(region), environment(), suite(region), sanitizer_evidence())
    return replace(base, **changes)


def test_correct_candidate_produces_content_bound_attested_pass_report() -> None:
    # Given a correct synthetic candidate and complete prerequisite evidence.
    request = _request()

    # When the fail-closed gate verifies it.
    outcome = verify_candidate(request, CorrectExecutor())

    # Then every check has evidence and the complete report is attested.
    assert outcome.report.status is VerificationStatus.PASS
    assert all(check.evidence_id is not None for check in outcome.report.checks)
    assert outcome.report_digest == content_id(outcome.report)
    assert attestation_valid(outcome.report_digest, outcome.attestation)
    assert not attestation_valid(outcome.report_digest, "0" * 64)


def test_wrong_or_nonfinite_outputs_fail_and_change_report_identity() -> None:
    # Given identical bindings with correct, incorrect, and nonfinite execution.
    request = _request()

    # When each execution is verified.
    good = verify_candidate(request, CorrectExecutor())
    wrong = verify_candidate(request, OutputPerturbingExecutor())
    nonfinite = verify_candidate(request, NonfiniteExecutor())

    # Then proven defects fail and are visible in the report identity.
    assert wrong.report.status is VerificationStatus.FAIL
    assert nonfinite.report.status is VerificationStatus.FAIL
    assert wrong.report.id != good.report.id
    assert nonfinite.report.id != good.report.id


def test_ineligible_prerequisites_skip_candidate_execution() -> None:
    # Given emit-only candidate and missing sandbox capability.
    request = _request()
    emit_only = replace(request.candidate, mode=CandidateMode.EMIT_ONLY, binary_id=None)
    no_sandbox = replace(request.environment, capabilities=(Capability("triton", CapabilityMode.EXECUTE),))

    class ForbiddenExecutor(CorrectExecutor):
        def execute(self, region: object, case: object, inputs: object) -> object:
            raise AssertionError("ineligible candidates must never execute")

    # When both requests reach the gate, then both fail closed before execution.
    assert verify_candidate(replace(request, candidate=emit_only), ForbiddenExecutor()).report.status is VerificationStatus.INELIGIBLE
    assert verify_candidate(replace(request, environment=no_sandbox), ForbiddenExecutor()).report.status is VerificationStatus.INELIGIBLE
