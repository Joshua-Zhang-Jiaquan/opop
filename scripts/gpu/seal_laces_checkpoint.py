#!/usr/bin/env python3
"""Seal an audited LACES checkpoint in a CPU-only Bubblewrap worker."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
def _json_object(path: Path) -> dict[str, int | str | float | bool | None]:
    from opop.gpu.integrations.laces_checkpoint import CheckpointSealError

    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not all(
        isinstance(key, str) and isinstance(item, (int, str, float, bool, type(None)))
        for key, item in value.items()
    ):
        raise CheckpointSealError(f"{path.name} must be a scalar JSON object")
    return value


def _vocabulary(path: Path) -> dict[str, int]:
    value = _json_object(path)
    vocabulary: dict[str, int] = {}
    for key, item in value.items():
        if not isinstance(item, int) or isinstance(item, bool):
            from opop.gpu.integrations.laces_checkpoint import CheckpointSealError

            raise CheckpointSealError(f"{path.name} must map tokens to integer ids")
        vocabulary[key] = item
    return vocabulary


def _worker(args: argparse.Namespace) -> int:
    from opop.gpu.integrations.laces_checkpoint import CheckpointSealError
    raise CheckpointSealError("awaiting_approved_cpu_runtime_closure: direct worker execution is unavailable")


def _outer(args: argparse.Namespace) -> int:
    from opop.gpu.integrations.laces_checkpoint import CheckpointSealError
    from opop.gpu.integrations.laces_sandbox_profile import (
        SandboxProfileError,
        validate_approved_bwrap,
    )

    try:
        validate_approved_bwrap(args.bwrap)
    except SandboxProfileError as error:
        raise CheckpointSealError(f"cpu_sandbox_unavailable: {error}") from None
    raise CheckpointSealError("awaiting_approved_cpu_runtime_closure")


def main() -> int:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from opop.gpu.integrations.laces_checkpoint import CheckpointSealError, ManifestSchemaError
    from opop.gpu.integrations.laces_publication import PublicationError
    from opop.gpu.integrations.laces_sandbox_profile import SandboxProfileError

    parser = argparse.ArgumentParser(description="CPU-only, weights-only LACES checkpoint sealer")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bwrap", type=Path, default=Path("/usr/bin/bwrap"))
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    try:
        return _worker(args) if args.worker else _outer(args)
    except (CheckpointSealError, ManifestSchemaError, PublicationError, SandboxProfileError, OSError, json.JSONDecodeError) as error:
        print(json.dumps({"sealed": False, "status": str(error)}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
