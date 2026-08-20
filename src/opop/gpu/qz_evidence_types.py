from __future__ import annotations

from typing import Literal, TypedDict


QzFinalState = Literal["not_configured", "not_authorized", "pass", "fail", "inconclusive"]


class Task24ProfileEvidence(TypedDict):
    state: QzFinalState
    missing_fields: list[str]


class Task25ProfileEvidence(TypedDict):
    state: QzFinalState
    confirmation_received: bool
    submitted: bool


class Task26ProfileEvidence(TypedDict):
    state: QzFinalState
    confirmation_received: bool
    submitted: bool


class TaskEvidence(TypedDict):
    task: str
    status: str
    code_config_sha256: str
    profiles: dict[str, Task24ProfileEvidence | Task25ProfileEvidence | Task26ProfileEvidence]
