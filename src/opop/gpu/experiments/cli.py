from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .audit import audit_freeze
from .domain import ConfigError, load_config, run_campaigns
from .freeze import FrozenCampaign, freeze_campaign


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="opop-gpu-experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--synthetic", action="store_true", required=True)
    run.add_argument("--budget-equal", action="store_true", required=True)
    run.add_argument("--config", type=Path)
    run.add_argument("--out", type=Path, required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("--freeze", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        try:
            config = load_config(args.config) if args.config else None
            frozen = freeze_campaign(run_campaigns(config), args.out, config)
        except (ConfigError, FileExistsError):
            return 1
        print(f"FROZEN {frozen.manifest_hash}")
        return 0
    manifest = args.freeze / "freeze-manifest.json"
    if not manifest.is_file():
        return 1
    sidecar = args.freeze / "freeze-manifest.sha256"
    if not sidecar.is_file():
        return 1
    result = audit_freeze(FrozenCampaign(args.freeze, sidecar.read_text(encoding="ascii").strip()))
    print("AUDIT PASS" if result.valid else f"AUDIT FAIL: {result.reason}")
    return 0 if result.valid else 1
