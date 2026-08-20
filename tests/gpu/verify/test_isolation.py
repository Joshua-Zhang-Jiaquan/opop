from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_verify_import_hygiene_excludes_runtime_and_coip_modules() -> None:
    # Given a fresh interpreter rather than the suite's shared imports.
    probe = (
        "import sys; import opop.gpu.verify; "
        "forbidden=('opop.gpu.runtime','opop.model','opop.solver','opop.verify'); "
        "assert not any(name == prefix or name.startswith(prefix + '.') "
        "for prefix in forbidden for name in sys.modules)"
    )

    # When imported in isolation, no forbidden package may enter sys.modules.
    result = subprocess.run(
        [sys.executable, "-c", probe],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[3] / "src")},
    )
    assert result.returncode == 0, result.stderr
