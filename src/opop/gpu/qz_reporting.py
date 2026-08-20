from __future__ import annotations

from typing import assert_never

from .qz_evidence_types import QzFinalState, Task24ProfileEvidence, Task25ProfileEvidence, Task26ProfileEvidence, TaskEvidence
from .qz_models import ProfileReport, State, TaskNumber


def _profile_evidence(report: ProfileReport, task: TaskNumber) -> Task24ProfileEvidence | Task25ProfileEvidence | Task26ProfileEvidence:
    state = _final_state(report.state)
    if task == "24":
        return {"state": state, "missing_fields": list(report.missing_fields)}
    return {"state": state, "confirmation_received": False, "submitted": False}


def _final_state(state: State) -> QzFinalState:
    match state:
        case State.NOT_CONFIGURED:
            return "not_configured"
        case State.NOT_AUTHORIZED:
            return "not_authorized"
        case State.PASS:
            return "pass"
        case State.FAIL:
            return "fail"
        case State.INCONCLUSIVE:
            return "inconclusive"
        case State.PREPARED:
            return "not_authorized"
        case unreachable:
            assert_never(unreachable)


def evidence_for_tasks(reports: tuple[ProfileReport, ...]) -> dict[str, TaskEvidence]:
    from .qz_evidence import evidence_for_tasks as build_evidence

    return dict(build_evidence(reports))
