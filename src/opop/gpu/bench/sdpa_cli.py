from __future__ import annotations

import argparse
import json
from pathlib import Path

from .sdpa import ArtifactInputs, FINAL_CASE_COUNT, PermissionState, freeze_portfolio


def _tune() -> int:
    print(json.dumps({"final_cases": FINAL_CASE_COUNT, "final_vault_access": False, "state": "tuning_only"}, sort_keys=True))
    return 0


def _freeze_portfolio(arguments: argparse.Namespace) -> int:
    proof = freeze_portfolio(
        ArtifactInputs(
            arguments.portfolio,
            arguments.source,
            arguments.registry,
            arguments.config,
            arguments.environment,
            arguments.report,
            arguments.binary,
            arguments.journal,
        )
    )
    print(json.dumps({"digest": proof.digest, "promotion_closed": proof.promotion_closed}, sort_keys=True))
    return 0


def _evaluate_final() -> int:
    print(json.dumps({"state": PermissionState.AWAITING_EXTERNAL_EVALUATOR_INPUTS.value, "vault_io": False}, sort_keys=True))
    return 0


def _paths(parser: argparse.ArgumentParser) -> None:
    for name in ("portfolio", "source", "registry", "config", "environment", "report", "binary", "journal"):
        parser.add_argument(f"--{name}", required=True, type=Path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="opop.gpu.bench.sdpa")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tune")
    freeze = commands.add_parser("freeze-portfolio")
    _paths(freeze)
    commands.add_parser("evaluate-final")
    arguments = parser.parse_args(argv)
    match arguments.command:
        case "tune":
            return _tune()
        case "freeze-portfolio":
            return _freeze_portfolio(arguments)
        case "evaluate-final":
            return _evaluate_final()
        case unexpected:
            raise RuntimeError(f"unknown command: {unexpected}")
