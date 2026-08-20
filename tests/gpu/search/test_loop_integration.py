from __future__ import annotations

import subprocess
import sys
from os import environ
from pathlib import Path

from opop.gpu.search import DeterministicSyntheticEvaluator


def test_deterministic_evaluator_is_a_public_search_surface() -> None:
    # Given callers need a no-GPU evaluator for end-to-end search tests.
    # When the public search package is imported.
    evaluator = DeterministicSyntheticEvaluator()

    # Then the evaluator is constructible without optional solver imports.
    assert evaluator.backend_id == "synthetic"


def test_search_import_does_not_cross_held_out_or_controller_boundaries() -> None:
    # Given a fresh Python interpreter with no prior package imports.
    command = "import opop.gpu.search,sys;print(' '.join(sys.modules))"

    # When only the GPU search surface is imported.
    source_root = Path(__file__).parents[3] / "src"
    completed = subprocess.run(
        (sys.executable, "-c", command),
        check=True,
        capture_output=True,
        text=True,
        env={**environ, "PYTHONPATH": str(source_root)},
    )

    # Then prohibited execution, final-evaluation, and controller modules stay unloaded.
    assert all(token not in completed.stdout for token in ("AutoResearch", "opop.controller", "opop.orchestrator", "opop.verify", "vault"))
