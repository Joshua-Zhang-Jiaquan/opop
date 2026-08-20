from __future__ import annotations

import json
import tempfile
from pathlib import Path

from opop.gpu.experiments.audit import audit_freeze
from opop.gpu.experiments.domain import done_claim, load_config, run_campaigns
from opop.gpu.experiments.freeze import freeze_campaign


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_config(root / "configs" / "gpu" / "ablations-v1.yaml")
    with tempfile.TemporaryDirectory(prefix="opop-task22-") as temporary:
        receipts = run_campaigns(config)
        frozen = freeze_campaign(receipts, Path(temporary) / "freeze", config)
        report = audit_freeze(frozen)
        if not report.valid:
            raise RuntimeError(report.reason)
        print(json.dumps({"campaign_receipts": done_claim(receipts).receipt_count, "done_claim": "synthetic-only freeze and strict audit passed", "manifest_sha256": frozen.manifest_hash}, sort_keys=True))


if __name__ == "__main__":
    main()
