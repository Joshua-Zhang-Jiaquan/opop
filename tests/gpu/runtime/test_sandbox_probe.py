from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from opop.gpu.contracts import CapabilityMode

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "gpu" / "sandbox_probe.py"


def test_probe_reports_local_unavailability_as_emit_only(tmp_path: Path) -> None:
    # Given the real local host, for which no reviewed execution capability is supplied.
    report_path = tmp_path / "sandbox.json"

    # When the probe is driven through its CLI surface without executing GPU work.
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--all", "--json", str(report_path)],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )

    # Then it succeeds as a probe while explicitly refusing to claim a sandbox execution.
    assert result.returncode == 0, result.stderr
    stdout_report = json.loads(result.stdout)
    file_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert stdout_report == file_report
    assert file_report["status"] == "unavailable"
    assert file_report["mode"] == CapabilityMode.EMIT_ONLY
    assert file_report["reason"]
    assert file_report["execution_attempted"] is False
