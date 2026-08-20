from __future__ import annotations

from .qz_clients import _NoClient
from .qz_models import (
    ClientSignal, DryRunEvidence, DryRunReceipt, LaunchInputs, Mount, Profile, ProfileReport, QzClient,
    QzPreparationError, ResourceEvidence, SchemaEvidence, State, TASK24_FIELDS, TASK_NUMBERS, TaskNumber,
)
from .qz_payload import canonical_payload_bytes, parse_launch_inputs
from .qz_reporting import _final_state, _profile_evidence, evidence_for_tasks
from .qz_submission import PreparedSubmission, normalize_final, prepare_profile, prepare_profiles, prepare_submission, submit

__all__ = (
    "ClientSignal", "DryRunEvidence", "DryRunReceipt", "LaunchInputs", "Mount", "PreparedSubmission", "Profile",
    "ProfileReport", "QzClient", "QzPreparationError", "ResourceEvidence", "SchemaEvidence", "State",
    "TASK24_FIELDS", "TASK_NUMBERS", "TaskNumber", "_NoClient", "_final_state", "_profile_evidence",
    "canonical_payload_bytes", "evidence_for_tasks", "normalize_final", "parse_launch_inputs", "prepare_profile",
    "prepare_profiles", "prepare_submission", "submit",
)


def main(argv: tuple[str, ...] | list[str] | None = None) -> int:
    from .qz_cli import main as cli_main

    return int(cli_main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
