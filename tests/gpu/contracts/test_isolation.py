from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[3]
CONTRACTS = REPO / "src" / "opop" / "gpu" / "contracts"
BANNED_MODULE_PREFIXES = (
    "opop.analyzer",
    "opop.controller",
    "opop.model",
    "opop.orchestrator",
    "opop.proposer",
    "opop.solver",
    "opop.verify",
    "torch",
    "triton",
    "flash_attn",
    "cutlass",
    "cuda",
)
BANNED_NAMES = {"Phi", "Delta", "DeltaClass", "MILP", "SolveTrace", "ProblemState"}


class _IsolationVisitor(ast.NodeVisitor):
    def __init__(self, filename: str) -> None:
        self.filename = filename
        self.violations: list[str] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.startswith(BANNED_MODULE_PREFIXES):
                self.violations.append(f"{self.filename}: import {alias.name}")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module is not None and node.module.startswith(BANNED_MODULE_PREFIXES):
            self.violations.append(f"{self.filename}: from {node.module}")
        for alias in node.names:
            if alias.name in BANNED_NAMES:
                self.violations.append(f"{self.filename}: imported {alias.name}")

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in BANNED_NAMES:
            self.violations.append(f"{self.filename}: referenced {node.id}")


def test_contract_package_has_no_cross_domain_or_gpu_dependency_imports() -> None:
    # Given every Python source file in the isolated contract package.
    paths = sorted(CONTRACTS.rglob("*.py"))
    assert paths

    # When import edges and referenced names are inspected statically.
    violations: list[str] = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        visitor = _IsolationVisitor(path.name)
        visitor.visit(tree)
        violations.extend(visitor.violations)

    # Then the package remains independent of CO/IP state, controllers, and GPU runtimes.
    assert violations == []


@pytest.mark.parametrize("name", sorted(BANNED_NAMES))
def test_contract_package_does_not_expose_coip_symbol(name: str) -> None:
    # Given the isolated package loaded through its public package-local surface.
    contracts = importlib.import_module("opop.gpu.contracts")

    # When a caller asks for a CO/IP symbol through either package exposure path.
    # Then neither an exported attribute nor an alias module exists.
    with pytest.raises(AttributeError):
        getattr(contracts, name)
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"opop.gpu.contracts.{name}")
