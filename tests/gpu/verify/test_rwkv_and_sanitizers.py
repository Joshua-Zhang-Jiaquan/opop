from __future__ import annotations

from dataclasses import replace

import pytest

from opop.gpu.contracts import VerificationStatus
from opop.gpu.verify import GateRequest, SanitizerEvidence, SanitizerKind, VerificationInputError, sanitizer_checks, verify_candidate

from .conftest import TracePerturbingExecutor, candidate, digest, environment, rwkv_region, sanitizer_evidence, suite


def test_intermediate_rwkv_state_trace_mismatch_fails() -> None:
    # Given a candidate that only corrupts one intermediate recurrent state.
    region = rwkv_region()
    request = GateRequest(region, candidate(region), environment(), suite(region), sanitizer_evidence())

    # When verified end to end.
    outcome = verify_candidate(request, TracePerturbingExecutor())

    # Then the state differential catches the hidden intermediate mismatch.
    assert outcome.report.status is VerificationStatus.FAIL
    assert next(check for check in outcome.report.checks if check.name == "differential.state").status.value == "fail"


def test_sanitizer_absence_is_unavailable_and_dirty_evidence_fails() -> None:
    # Given absent race evidence and dirty memcheck evidence.
    memcheck = SanitizerEvidence(SanitizerKind.MEMCHECK, "synthetic", True, digest("d"))
    dirty = replace(memcheck, clean=False)

    # When sanitizer checks are assembled, then absence and defects fail closed.
    absent = sanitizer_checks((memcheck,))
    assert next(check for check in absent if check.name.endswith("racecheck")).status.value == "unavailable"
    assert next(check for check in sanitizer_checks((dirty,)) if check.name.endswith("memcheck")).status.value == "fail"
    with pytest.raises(VerificationInputError):
        sanitizer_checks((memcheck, memcheck))
