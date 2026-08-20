from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[2]
GPU_BENCHMARKS = REPO / "benchmarks" / "gpu"
SCRIPT = REPO / "scripts" / "gpu" / "seal_sdpa_suites.py"
sys.path.insert(0, str(GPU_BENCHMARKS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sdpa_vault_fixture import canonical_bytes, synthetic_vault, write_external_lock  # noqa: E402


def _protocol() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sdpa_protocol", GPU_BENCHMARKS / "sdpa_protocol.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(final_in: Path, lock_in: Path, final_out: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--final-in",
            str(final_in),
            "--lock-in",
            str(lock_in),
            "--final-out",
            str(final_out),
            "--check",
        ],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
    )


def test_cli_requires_external_input() -> None:
    # Given no evaluator-held input arguments.
    # When the sealer CLI is invoked with only a destination.
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--final-out", "unused", "--check"],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
    )

    # Then argparse rejects generation from nothing.
    assert result.returncode != 0
    assert "--final-in" in result.stderr


def test_cli_imports_exact_verified_external_bytes(tmp_path: Path) -> None:
    # Given opaque external bytes and their external acceptance lock.
    protocol = _protocol()
    final_bytes = canonical_bytes(synthetic_vault(protocol))
    final_in = tmp_path / "source" / "final.vault"
    final_in.parent.mkdir()
    final_in.write_bytes(final_bytes)
    lock_in = tmp_path / "source" / "final.lock"
    write_external_lock(lock_in, protocol, final_bytes)
    final_out = tmp_path / "destination" / "final.vault"

    # When the sealer imports them.
    result = _run(final_in, lock_in, final_out)

    # Then exact bytes are preserved and no records or paths are reported.
    assert result.returncode == 0, result.stderr
    assert final_out.read_bytes() == final_bytes
    report = json.loads(result.stdout)
    assert report["status"] == "sealed"
    assert report["final_vault_sha256"] == json.loads(lock_in.read_text())["final_vault_sha256"]
    assert "cases" not in report
    assert "final_in" not in report
    assert "final_out" not in report


def test_cli_rejects_repository_destination(tmp_path: Path) -> None:
    # Given valid external source material and a repository destination.
    protocol = _protocol()
    final_bytes = canonical_bytes(synthetic_vault(protocol))
    final_in = tmp_path / "final.vault"
    final_in.write_bytes(final_bytes)
    lock_in = tmp_path / "final.lock"
    write_external_lock(lock_in, protocol, final_bytes)
    final_out = GPU_BENCHMARKS / "forbidden-final.json"

    # When import is requested.
    result = _run(final_in, lock_in, final_out)

    # Then leakage is rejected without creating a repository vault.
    assert result.returncode != 0
    assert not final_out.exists()
    assert json.loads(result.stdout)["status"] == "held_out_leakage"


def test_cli_rejects_tampered_external_input(tmp_path: Path) -> None:
    # Given a lock for canonical bytes and a subsequently tampered input.
    protocol = _protocol()
    final_bytes = canonical_bytes(synthetic_vault(protocol))
    final_in = tmp_path / "final.vault"
    final_in.write_bytes(final_bytes + b" ")
    lock_in = tmp_path / "final.lock"
    write_external_lock(lock_in, protocol, final_bytes)
    final_out = tmp_path / "sealed" / "final.vault"

    # When import is requested.
    result = _run(final_in, lock_in, final_out)

    # Then the generic integrity boundary rejects it without output.
    assert result.returncode != 0
    assert not final_out.exists()
    assert json.loads(result.stdout)["status"] == "suite_integrity_error"
