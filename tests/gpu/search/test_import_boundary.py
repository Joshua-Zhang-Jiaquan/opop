from __future__ import annotations

import subprocess
import sys
from os import environ
from pathlib import Path


def test_search_import_has_no_final_evaluation_or_controller_dependencies() -> None:
    # Given a clean interpreter with only the source root available.
    source_root = Path(__file__).parents[3] / "src"
    command = "import opop.gpu.search,sys; print(' '.join(sys.modules))"

    # When the public search package is imported.
    completed = subprocess.run(
        (sys.executable, "-c", command),
        check=True,
        capture_output=True,
        text=True,
        env={**environ, "PYTHONPATH": str(source_root)},
    )

    # Then no prohibited controller, verification, final evaluator, or vault module is loaded.
    forbidden = ("opop.controller", "opop.orchestrator", "opop.verify", "AutoResearch", "opop.bench", "vault")
    assert all(module not in completed.stdout for module in forbidden)


def test_search_public_api_excludes_obsolete_v1_names() -> None:
    # Given the v2 search package.
    import opop.gpu.search as search

    # When its public API is inspected.
    # Then no obsolete v1 compatibility surface remains.
    assert all(not hasattr(search, name) for name in ("SearchProblem", "Score", "can_start", "charge", "_within_budget", "choose_candidate"))
