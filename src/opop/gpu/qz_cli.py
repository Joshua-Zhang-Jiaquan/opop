from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Final, Mapping, Sequence

from .qz import LaunchInputs, ProfileReport, _NoClient, prepare_profiles
from .qz_evidence import evidence_for_tasks
from .qz_evidence_types import TaskEvidence


_EVIDENCE_ROOT: Final = Path(__file__).resolve().parents[4] / ".omo" / "evidence" / "opop-gpu-program-optimizer"


def _write_evidence(documents: Mapping[str, TaskEvidence], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for task, document in documents.items():
        encoded = json.dumps(document, allow_nan=False, indent=2, sort_keys=True) + "\n"
        (output / f"task-{task}-opop-gpu-program-optimizer.json").write_text(encoded, encoding="utf-8")


def _output(reports: tuple[ProfileReport, ...]) -> str:
    return json.dumps({"profiles": {report.profile.value: report.state.value for report in reports}}, sort_keys=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="opop.gpu.qz")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "status"):
        command = commands.add_parser(name)
        command.add_argument("--out", type=Path, default=_EVIDENCE_ROOT)
    arguments = parser.parse_args(argv)
    reports = prepare_profiles(LaunchInputs(), _NoClient())
    _write_evidence(evidence_for_tasks(reports), arguments.out)
    print(_output(reports))
    return 0
