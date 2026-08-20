from __future__ import annotations

import ast
from pathlib import Path


FRONTENDS = Path(__file__).resolve().parents[3] / "src" / "opop" / "gpu" / "frontends"
BANNED_PREFIXES = ("torch", "triton", "flash_attn", "opop.model", "opop.solver")


def test_frontends_are_torch_free_and_domain_isolated() -> None:
    violations: list[str] = []
    paths = sorted(FRONTENDS.glob("*.py"))
    assert paths
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                violations.extend(
                    f"{path.name}: {alias.name}"
                    for alias in node.names
                    if alias.name.startswith(BANNED_PREFIXES)
                )
            if isinstance(node, ast.ImportFrom) and node.module is not None:
                if node.module.startswith(BANNED_PREFIXES):
                    violations.append(f"{path.name}: {node.module}")

    assert violations == []
