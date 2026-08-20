from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from reporting_core import ALLOWED_QZ_STATES, EvidenceError, load_index, report_data


def _baseline(path: Path) -> None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EvidenceError("CO/IP baseline is missing or malformed") from error
    if not isinstance(value, dict):
        raise EvidenceError("CO/IP baseline must be an object")
    task = value.get("task")
    identifier = task.get("id") if isinstance(task, dict) else task
    if identifier in {1, "1"}:
        baseline = value.get("baseline")
        if isinstance(baseline, dict) and baseline.get("verify") == {
            "preserved": True,
            "status": "preserved",
        }:
            return
        raise EvidenceError("CO/IP baseline is not preserved")
    dependency_lock = value.get("dependency_lock")
    if isinstance(dependency_lock, dict) and dependency_lock.get("path") == "requirements.txt":
        return
    raise EvidenceError("CO/IP baseline is not Task 1 evidence or a verifier manifest")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit Task27 scope and scientific fidelity.")
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    arguments = parser.parse_args(argv)
    try:
        _baseline(arguments.baseline)
        if not arguments.plan.is_file():
            raise EvidenceError("plan is missing")
        report = report_data(load_index(arguments.artifacts))
        qz = report["qz_profiles"]
        if not isinstance(qz, dict) or set(qz) != {"H100", "H200"}:
            raise EvidenceError("QZ profiles are incomplete")
        if any(state not in ALLOWED_QZ_STATES for state in qz.values()):
            raise EvidenceError("QZ state is transient or ambiguous")
        if report["architectures"] != {
            "sm89": {"performance_rows": 0, "parity": "not_established"},
            "laces": {"performance_rows": 0, "parity": "not_established"},
            "sdpa": {"performance_rows": 0, "parity": "not_established"},
        }:
            raise EvidenceError("architecture performance rows or parity were promoted")
        print(json.dumps({"scope_fidelity": "approved", "scientific_parity": "not_established"}, sort_keys=True))
        return 0
    except EvidenceError as error:
        print(json.dumps({"scope_fidelity": "rejected", "reason": str(error)}, sort_keys=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
