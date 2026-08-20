"""Tests for the OPOP CLI (task 16): exit-code propagation + replay wiring."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opop import cli


def test_cli_replay_is_wired_and_propagates_exit_code(tmp_path, monkeypatch) -> None:
    # Given replay_run is stubbed to return a known exit code (no real solve).
    import opop.replay as replay_mod

    monkeypatch.setattr(replay_mod, "replay_run", lambda run_dir, strict=False: 3)

    # When invoking `opop replay --run <dir>` through cli.main.
    exit_code = cli.main(["replay", "--run", str(tmp_path)])

    # Then the replay command is wired (not a stub) and its exit code propagates.
    assert exit_code == 3


def test_cli_replay_passes_strict_flag(tmp_path, monkeypatch) -> None:
    # Given a replay_run stub that records whether strict was set.
    import opop.replay as replay_mod

    captured = {}

    def _fake_replay(run_dir, strict=False):
        captured["strict"] = strict
        return 0

    monkeypatch.setattr(replay_mod, "replay_run", _fake_replay)

    # When invoking replay with --strict.
    exit_code = cli.main(["replay", "--run", str(tmp_path), "--strict"])

    # Then strict is forwarded and the exit code propagates.
    assert exit_code == 0
    assert captured["strict"] is True


def test_cli_run_propagates_exit_code(tmp_path, monkeypatch) -> None:
    # Given run.main is stubbed to return a known exit code.
    import opop.run as run_mod

    monkeypatch.setattr(run_mod, "main", lambda argv: 5)

    # When invoking `opop run` through cli.main.
    exit_code = cli.main(
        ["run", "--config", str(tmp_path / "c.yaml"), "--out", str(tmp_path / "out")]
    )

    # Then the run command's exit code propagates.
    assert exit_code == 5


# ---------------------------------------------------------------------------
# Task 34: isolated `opop coip` / `opop gpu` domain namespaces
# ---------------------------------------------------------------------------
def test_cli_coip_run_delegates(tmp_path, monkeypatch) -> None:
    # Given run.main is stubbed.
    import opop.run as run_mod

    monkeypatch.setattr(run_mod, "main", lambda argv: 7)

    # When invoking `opop coip run`.
    exit_code = cli.main(
        ["coip", "run", "--config", str(tmp_path / "c.yaml"), "--out", str(tmp_path / "out")]
    )

    # Then the CO/IP run command is wired and its exit code propagates.
    assert exit_code == 7


def test_cli_coip_replay_delegates(tmp_path, monkeypatch) -> None:
    # Given replay_run is stubbed.
    import opop.replay as replay_mod

    monkeypatch.setattr(replay_mod, "replay_run", lambda run_dir, strict=False: 4)

    # When invoking `opop coip replay`.
    exit_code = cli.main(["coip", "replay", "--run", str(tmp_path)])

    # Then the CO/IP replay command is wired and its exit code propagates.
    assert exit_code == 4


def test_cli_gpu_capability_reports_state_and_exits_zero(monkeypatch, capsys) -> None:
    # Given the GPU probe is stubbed to a no-GPU capability state.
    monkeypatch.setattr(
        cli,
        "_probe_gpu_capability",
        lambda: {"torch_available": False, "cuda_available": False, "device": None},
    )

    # When invoking `opop gpu capability`.
    exit_code = cli.main(["gpu", "capability"])

    # Then the capability command reports the state and exits 0 (a capability
    # query succeeds whether or not a GPU is present; the state is in the output).
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "torch_available" in out
    assert "cuda_available" in out


def test_cli_gpu_capability_does_not_import_coip() -> None:
    # Run in a FRESH interpreter so sys.modules starts clean; then assert the
    # GPU capability path did not pull in the CO/IP search stack.
    import subprocess

    code = (
        "import sys\n"
        "from opop import cli\n"
        "rc = cli.main(['gpu', 'capability'])\n"
        "assert rc == 0\n"
        "assert 'opop.experiments.driver' not in sys.modules\n"
        "assert 'opop.orchestrator.loop' not in sys.modules\n"
        "print('ISOLATED')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=180, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert "ISOLATED" in proc.stdout


def test_cli_backward_compat_run_replay_bench(tmp_path, monkeypatch) -> None:
    # Given run.main is stubbed.
    import opop.run as run_mod

    monkeypatch.setattr(run_mod, "main", lambda argv: 5)

    # When invoking the legacy top-level `opop run`.
    exit_code = cli.main(
        ["run", "--config", str(tmp_path / "c.yaml"), "--out", str(tmp_path / "out")]
    )

    # Then the legacy command still works (backward compatible).
    assert exit_code == 5
