from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "gpu" / "coip_baseline.py"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
    )


def test_capture_and_verify_preserve_coip_contract_without_gpu_package(tmp_path: Path) -> None:
    # Given an untouched CO/IP tree.
    manifest = tmp_path / "coip-baseline.json"

    # When the baseline is captured and then verified.
    captured = _run("capture", "--out", str(manifest))
    verified = _run("verify", "--manifest", str(manifest))

    # Then the observable CLI contract reports preservation and excludes this suite.
    assert captured.returncode == 0, captured.stderr
    assert verified.returncode == 0, verified.stderr
    report = json.loads(verified.stdout)
    baseline = json.loads(manifest.read_text(encoding="utf-8"))
    assert report["preserved"] is True
    assert baseline["preexisting_tests"]["file_count"] > 0
    assert all(not path.startswith("tests/gpu/") for path in baseline["preexisting_tests"]["hashes"])
    assert {"phi", "delta", "milp"} == set(baseline["representative_json"])


def test_verify_rejects_tampered_copied_manifest(tmp_path: Path) -> None:
    # Given a valid captured manifest copied away from product files.
    manifest = tmp_path / "coip-baseline.json"
    assert _run("capture", "--out", str(manifest)).returncode == 0
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["representative_json"]["phi"]["m"] = "tampered"
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    # When the copied manifest is verified.
    result = _run("verify", "--manifest", str(manifest))

    # Then both the process status and machine-readable result reject the mismatch.
    assert result.returncode != 0
    assert json.loads(result.stdout)["status"] == "contract_mismatch"
