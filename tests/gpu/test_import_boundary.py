"""Import-boundary guard for the isolated ``opop.gpu`` product (plan task 26).

The GPU domain is an isolated optimizer domain: until CO/IP compatibility is
explicitly proven, (a) no ``opop.gpu`` module may import a CO/IP module, and
(b) the root ``opop`` package must NOT re-export ``opop.gpu``. Each check runs in
a FRESH interpreter (subprocess) so module-import side effects cannot leak across
tests.
"""

from __future__ import annotations

import subprocess
import sys

#: CO/IP module prefixes the GPU domain must not import.
_COIP_PREFIXES = (
    "opop.bench",
    "opop.experiments",
    "opop.solver",
    "opop.analyzer",
    "opop.proposer",
    "opop.controller",
    "opop.evaluator",
    "opop.orchestrator",
    "opop.verify",
    "opop.model",
    "opop.llm",
    "opop.eval",
)


def _run_fresh(code: str) -> tuple[int, str, str]:
    """Run ``code`` in a fresh interpreter; return (exit, stdout, stderr)."""
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=180, check=False
    )
    return proc.returncode, proc.stdout, proc.stderr


def test_gpu_imports_no_coip_modules() -> None:
    code = (
        "import sys\n"
        "import opop.gpu\n"
        f"prefixes = {_COIP_PREFIXES!r}\n"
        "loaded = sorted(m for m in sys.modules if m.startswith(prefixes))\n"
        "assert not loaded, loaded\n"
        "print('BOUNDARY_OK')\n"
    )
    rc, out, err = _run_fresh(code)
    assert rc == 0, f"import opop.gpu failed: {err}"
    assert "BOUNDARY_OK" in out


def test_root_opop_does_not_reexport_gpu() -> None:
    code = (
        "import opop\n"
        "import sys\n"
        "assert 'opop.gpu' not in sys.modules\n"
        "try:\n"
        "    opop.gpu\n"
        "except AttributeError:\n"
        "    print('NO_REEXPORT')\n"
        "else:\n"
        "    raise AssertionError('root opop re-exports opop.gpu')\n"
    )
    rc, out, err = _run_fresh(code)
    assert rc == 0, f"probe failed: {err}"
    assert "NO_REEXPORT" in out


def test_gpu_imports_standalone() -> None:
    code = "import opop.gpu\nprint('IMPORTED')\n"
    rc, out, err = _run_fresh(code)
    assert rc == 0, f"opop.gpu must import standalone: {err}"
    assert "IMPORTED" in out
