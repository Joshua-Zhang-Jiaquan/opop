"""Tests for subprocess isolation of native solver calls (task 15).

These prove the containment guarantee: a native abort in the child is converted
to a typed :class:`NativeSolverCrash` in the parent, so a single bad model can
never kill the whole test suite / campaign.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from opop.solver.isolated import NativeSolverCrash, run_isolated


def _double(x: int) -> int:
    return x * 2


def _abort_child() -> None:
    import os

    os.abort()


def _raise_value_error() -> None:
    raise ValueError("deliberate test error")


def _sleep_a_long_time() -> None:
    time.sleep(3600)


def test_run_isolated_returns_child_result() -> None:
    # Given a normal picklable function.
    # When run isolated.
    result = run_isolated(_double, 21, timeout_s=60)
    # Then the child's result is returned.
    assert result == 42


def test_run_isolated_contains_native_abort() -> None:
    # Given a child that aborts natively (SIGABRT).
    # When run isolated, the parent must NOT die.
    with pytest.raises(NativeSolverCrash):
        run_isolated(_abort_child, timeout_s=60)


def test_run_isolated_reraises_python_exception() -> None:
    # Given a child that raises a Python exception.
    # When run isolated, the exception is re-raised in the parent (typed).
    with pytest.raises(ValueError, match="deliberate test error"):
        run_isolated(_raise_value_error, timeout_s=60)


def test_run_isolated_times_out() -> None:
    # Given a child that hangs.
    # When the watchdog fires, a NativeSolverCrash is raised and the child reaped.
    with pytest.raises(NativeSolverCrash, match="timed out"):
        run_isolated(_sleep_a_long_time, timeout_s=1)
