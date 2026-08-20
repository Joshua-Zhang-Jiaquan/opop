# /// script
# requires-python = ">=3.12"
# ///
"""Probe the reviewed GPU sandbox boundary without inventing execution capability."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TypeAlias

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

JsonScalar: TypeAlias = None | bool | int | float | str
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]


def _report() -> JsonObject:
    from opop.gpu.runtime import ProbeCase, SandboxRuntime, assess_capability

    capability = assess_capability(SandboxRuntime.emit_only())
    return {
        "schema_version": 1,
        "status": "unavailable",
        "mode": capability.mode.value,
        "reason": capability.reason.value if capability.reason is not None else None,
        "bwrap_version": capability.bwrap_version,
        "non_setuid": capability.non_setuid,
        "execution_attempted": False,
        "cases": [case.value for case in ProbeCase],
    }


def _write_report(path: Path, report: JsonObject) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", required=True)
    parser.add_argument("--json", type=Path, required=True)
    arguments = parser.parse_args()
    report = _report()
    _write_report(arguments.json, report)
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
