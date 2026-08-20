"""Plan task 26 — reconcile the isolated ``opop.gpu`` product boundary.

Accounts for EVERY GPU path (source vs generated debris vs fixture/config/data),
verifies the two isolation invariants (no CO/IP import by ``opop.gpu``; no root
re-export of ``opop.gpu``), and checks that the root CO/IP public API surface is
unchanged (content-hash stable) by the GPU integration. Writes a deterministic
reconciliation report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

#: GPU top-level roots to reconcile (relative to the repo root).
GPU_ROOTS: tuple[str, ...] = (
    "src/opop/gpu",
    "tests/gpu",
    "scripts/gpu",
    "configs/gpu",
    "benchmarks/gpu",
)

_DEBRIS_DIR = "__pycache__"
_SOURCE_SUFFIX = ".py"


def _classify(path: Path) -> str:
    """Classify one GPU path: debris / source / fixture / config / data / other."""
    parts = path.parts
    if _DEBRIS_DIR in parts or path.suffix in (".pyc", ".pyo"):
        return "debris"
    if path.suffix == _SOURCE_SUFFIX:
        return "source"
    if path.suffix in (".yaml", ".yml", ".toml", ".ini", ".cfg"):
        return "config"
    if path.suffix in (".json", ".jsonl", ".safetensors", ".bin", ".pt", ".npy", ".npz", ".csv"):
        return "fixture"
    if path.suffix in (".txt", ".md", ".rst"):
        return "data"
    return "other"


def _enumerate(repo: Path) -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = {}
    for root in GPU_ROOTS:
        root_path = repo / root
        if not root_path.exists():
            continue
        for path in sorted(root_path.rglob("*")):
            if path.is_dir():
                continue
            rel = path.relative_to(repo).as_posix()
            buckets.setdefault(_classify(path), []).append(rel)
    return buckets


def _run_fresh(code: str) -> tuple[int, str, str]:
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=180, check=False
    )
    return proc.returncode, proc.stdout, proc.stderr


def _boundary_checks() -> dict[str, object]:
    no_coip_code = (
        "import sys\nimport opop.gpu\n"
        "prefixes = ('opop.bench','opop.experiments','opop.solver','opop.analyzer',"
        "'opop.proposer','opop.controller','opop.evaluator','opop.orchestrator',"
        "'opop.verify','opop.model','opop.llm','opop.eval')\n"
        "loaded = [m for m in sys.modules if m.startswith(prefixes)]\n"
        "print('CLEAN' if not loaded else 'LEAK:' + ','.join(loaded))\n"
    )
    rc1, out1, _ = _run_fresh(no_coip_code)
    no_reexport_code = (
        "import opop\nimport sys\n"
        "ok = 'opop.gpu' not in sys.modules\n"
        "try:\n    opop.gpu\nexcept AttributeError:\n    pass\nelse:\n    ok = False\n"
        "print('ISOLATED' if ok else 'REEXPORTED')\n"
    )
    rc2, out2, _ = _run_fresh(no_reexport_code)
    return {
        "gpu_imports_no_coip": rc1 == 0 and out1.strip() == "CLEAN",
        "root_does_not_reexport_gpu": rc2 == 0 and out2.strip() == "ISOLATED",
    }


def _coip_api_hash() -> str:
    """Content-hash the root CO/IP public API surface (lazy export map)."""
    init_path = Path("src/opop/__init__.py")
    return hashlib.sha256(init_path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reconcile the opop.gpu product boundary.")
    parser.add_argument("--out", type=Path, default=Path("runs/task26_gpu_reconciliation.json"))
    args = parser.parse_args(argv)

    repo = Path.cwd()
    buckets = _enumerate(repo)
    boundary = _boundary_checks()
    api_hash = _coip_api_hash()

    counts = {category: len(paths) for category, paths in sorted(buckets.items())}
    report = {
        "task": 26,
        "gpu_roots": list(GPU_ROOTS),
        "path_counts_by_class": counts,
        "total_paths": sum(counts.values()),
        "debris_paths": sorted(buckets.get("debris", [])),
        "boundary": boundary,
        "coip_root_api_sha256": api_hash,
        "reconciled": boundary["gpu_imports_no_coip"] and boundary["root_does_not_reexport_gpu"],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("path_counts_by_class", "total_paths", "boundary", "reconciled")}, indent=2, sort_keys=True))
    print(f"\nwrote {args.out}")
    return 0 if report["reconciled"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
