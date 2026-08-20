from __future__ import annotations

import hashlib
from typing import Final

from .qz_models import ProfileReport, TASK24_FIELDS, TASK_NUMBERS
from .qz_reporting import _profile_evidence
from .qz_evidence_types import TaskEvidence


_CONFIG_HASH: Final = hashlib.sha256("\n".join(TASK24_FIELDS).encode("ascii")).hexdigest()


def evidence_for_tasks(reports: tuple[ProfileReport, ...]) -> dict[str, TaskEvidence]:
    return {
        task: {
            "task": task,
            "status": "not_configured",
            "code_config_sha256": _CONFIG_HASH,
            "profiles": {report.profile.value: _profile_evidence(report, task) for report in reports},
        }
        for task in TASK_NUMBERS
    }
