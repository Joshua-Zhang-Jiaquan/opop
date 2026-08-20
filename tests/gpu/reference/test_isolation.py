from __future__ import annotations

import ast
from pathlib import Path


REFERENCE = Path(__file__).resolve().parents[3] / "src" / "opop" / "gpu" / "reference"
BANNED_PREFIXES = ("triton", "flash_attn", "fla", "opop.model", "opop.solver")


def test_reference_package_uses_only_pytorch_from_gpu_stacks() -> None:
    violations: list[str] = []
    for path in sorted(REFERENCE.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            module = node.module if isinstance(node, ast.ImportFrom) else None
            if module is not None and module.startswith(BANNED_PREFIXES):
                violations.append(f"{path.name}: {module}")
            if isinstance(node, ast.Import):
                violations.extend(
                    f"{path.name}: {alias.name}"
                    for alias in node.names
                    if alias.name.startswith(BANNED_PREFIXES)
                )
    assert violations == []
