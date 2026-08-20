"""Plan task 24 — freeze the CO/IP harness, methods, splits, and one-shot entitlement.

Gathers the real bound values (accepted harness ID from the task-18 campaign
journal, method module hashes, the calibrated matrix factors, the registry lock,
the thesis thresholds, the dependency/toolchain versions, and the claim schema),
builds ONE immutable freeze record, writes it as canonical JSON, and reloads it to
prove the byte-identical, drift-sensitive freeze contract. The held-out
entitlement ledger path is recorded but NOT consumed here — consumption is the
one-shot final evaluation's act (task 25).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

from opop.bench.sources.phase1_set import LOCK_PATH
from opop.experiments.coip_freeze import build_freeze, load_freeze, write_freeze

#: Canonical capability-isolation ablations frozen for the final evaluation.
CANONICAL_ABLATIONS: tuple[str, ...] = (
    "scip_default",
    "params_only",
    "analyzer_cuts_only",
    "params_plus_cuts",
    "full_opop",
)
#: Preregistered seeds and per-solve budgets (from the task-23 calibration).
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
BUDGETS: tuple[float, ...] = (30.0, 300.0, 1800.0)
#: Thesis thresholds (eval/theses.py): T1/T4 relative-improvement floor, T2
#: sample-efficiency floor.
THRESHOLDS: dict[str, float] = {
    "T1_relative_improvement_min": 0.10,
    "T2_sample_efficiency_min": 0.30,
    "T4_relative_improvement_min": 0.10,
}
CLAIM_SCHEMA = "opop.thesis.claims.v1"

#: Source modules whose code is frozen as the method definition.
_METHOD_MODULES: dict[str, str] = {
    "driver": "src/opop/experiments/driver.py",
    "matrix": "src/opop/experiments/matrix.py",
    "baselines": "src/opop/experiments/baselines.py",
    "baselines_34": "src/opop/experiments/baselines_34.py",
    "baselines_56": "src/opop/experiments/baselines_56.py",
    "runner": "src/opop/experiments/runner.py",
}


def _sha256_file(path: Path) -> str:
    import hashlib

    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _accepted_harness_id(journal: Path) -> str:
    """Return the final accepted state ID from the task-18 campaign journal."""
    last_accepted = ""
    for line in journal.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("tag") == "AcceptedState":
            last_accepted = str(record.get("payload", {}).get("state_id", ""))
    if not last_accepted:
        raise SystemExit(f"no AcceptedState record found in {journal}")
    return last_accepted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze the CO/IP final-evaluation contract.")
    parser.add_argument("--out", type=Path, default=Path("runs/task24_freeze/coip_freeze.json"))
    parser.add_argument(
        "--journal", type=Path, default=Path("runs/task18_two_rounds/campaign.journal.jsonl")
    )
    parser.add_argument(
        "--entitlement",
        type=Path,
        default=Path("runs/task24_freeze/heldout_entitlement.json"),
    )
    args = parser.parse_args(argv)

    bound = {
        "accepted_harness_id": _accepted_harness_id(args.journal),
        "method_hashes": {
            name: _sha256_file(Path(rel)) for name, rel in _METHOD_MODULES.items()
        },
        "matrix_factors": {
            "ablations": list(CANONICAL_ABLATIONS),
            "seeds": list(SEEDS),
            "time_limits": list(BUDGETS),
        },
        "registry_lock": "sha256:"
        + json.loads(LOCK_PATH.read_text(encoding="utf-8"))["hash"],
        "thresholds": THRESHOLDS,
        "dependencies": {
            "python": sys.version.split()[0],
            "pyscipopt": importlib.metadata.version("pyscipopt"),
        },
        "claim_schema": CLAIM_SCHEMA,
    }

    freeze = build_freeze(bound)
    write_freeze(freeze, args.out)
    reloaded = load_freeze(args.out)  # proves byte-identical + drift-sensitive reload
    assert reloaded == freeze

    summary = {
        "freeze_id": freeze["freeze_id"],
        "freeze_path": str(args.out),
        "entitlement_ledger": str(args.entitlement),
        "entitlement_consumed": args.entitlement.exists(),
        "accepted_harness_id": bound["accepted_harness_id"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"\nwrote {args.out} (freeze_id={freeze['freeze_id']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
