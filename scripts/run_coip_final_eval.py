"""Plan task 25 — execute the one-shot CO/IP test/ood campaign + T1-T4 analysis.

Consumes the held-out entitlement EXACTLY ONCE (before any held-out data access),
runs the frozen cells on the test split, retains censored/failure cells, runs the
leakage audit, and writes ``thesis_report.json`` (T1-T4). A second invocation fails
at the entitlement gate before touching any held-out data.

The freeze (task 24) is validated first; if the frozen contract has drifted the
campaign refuses to run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from opop.bench.audit import audit_leakage
from opop.bench.materialize import materialize_split
from opop.bench.registry import HELD_SPLITS
from opop.bench.sources.phase1_set import REGISTRY_PATH
from opop.eval.theses import evaluate_theses
from opop.experiments.coip_freeze import (
    EntitlementConsumedError,
    FreezeError,
    consume_entitlement,
    load_freeze,
)
from opop.experiments.driver import MatrixDriver
from opop.experiments.matrix import ExperimentMatrix

#: Frozen ablations evaluated on the held-out MILP instances (T1/T2/T4). The
#: LLM-dependent and tuning ablations are excluded from the one-shot MILP eval.
FINAL_ABLATIONS: tuple[str, ...] = ("scip_default", "params_only", "full_opop")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Task-25 one-shot CO/IP final evaluation.")
    parser.add_argument("--out", type=Path, default=Path("runs/task25_final"))
    parser.add_argument("--freeze", type=Path, default=Path("runs/task24_freeze/coip_freeze.json"))
    parser.add_argument(
        "--entitlement", type=Path, default=Path("runs/task24_freeze/heldout_entitlement.json")
    )
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=Path("runs/task23_calib"),
        help="task-23 calibration dir whose matrix runs are audited for held-out leakage",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--time-limit", type=float, default=30.0)
    parser.add_argument("--trials", type=int, default=2)
    args = parser.parse_args(argv)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    one_shot = args.split in HELD_SPLITS

    freeze_id = ""
    if one_shot:
        # -- 1. Validate the frozen contract (refuse on drift) ---------------
        try:
            freeze = load_freeze(args.freeze)
        except FreezeError as exc:
            raise SystemExit(f"FREEZE INVALID — refusing to run final eval: {exc}")
        freeze_id = freeze["freeze_id"]

        # -- 2. Consume the one-shot entitlement BEFORE held-out data access --
        try:
            consume_entitlement(freeze_id, args.entitlement)
        except EntitlementConsumedError as exc:
            raise SystemExit(f"ONE-SHOT ENTITLEMENT ALREADY CONSUMED — refusing: {exc}")

    # -- 3. Materialize the held-out MILP instances --------------------------
    report = materialize_split(
        args.split, one_shot_final=one_shot, sources=("miplib2017",), allow_download=True
    )
    by_id = {m.instance_id: m.ir for m in report.instances}
    if not by_id:
        raise SystemExit("no held-out MILP instances available for the final eval")

    # -- 4. Run the frozen cells (retain censored/failure cells) -------------
    matrix = ExperimentMatrix(
        instances=tuple(by_id),
        methods=("matrix",),
        ablations=FINAL_ABLATIONS,
        seeds=tuple(args.seeds),
        time_limits=(args.time_limit,),
    )
    driver = MatrixDriver(
        matrix,
        out_dir=out,
        split=args.split,
        one_shot_final=one_shot,
        trials=args.trials,
        instances=by_id,
    )
    results_path = driver.run()

    # -- 5. Leakage audit ----------------------------------------------------
    # The leakage policy applies to METHOD SELECTION (the task-23 calibration on
    # dev): no held-out instance may enter a tuning/proposal path there. The
    # one-shot final evaluation legitimately RUNS the frozen method on test
    # instances, so we audit the calibration matrix runs, not this run.
    calibration_runs = sorted(
        p for p in args.calibration_dir.glob("matrix_*") if (p / "events.jsonl").is_file()
    )
    audits: dict[str, Any] = {}
    total_violations = 0
    for run_dir in calibration_runs:
        rep = audit_leakage(run_dir, REGISTRY_PATH)
        audits[str(run_dir)] = rep
        total_violations += int(rep.get("n_violations", 0))
    audit = {
        "status": "fail" if total_violations else "pass",
        "n_violations": total_violations,
        "audited_calibration_runs": [str(p) for p in calibration_runs],
        "reports": audits,
        "note": (
            "audits the task-23 calibration (method selection on dev); the one-shot "
            "final evaluation legitimately runs the frozen method on test instances"
        ),
    }
    (out / "leakage_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # -- 6. Thesis report (T1-T4) -------------------------------------------
    thesis_report = evaluate_theses(
        results_path, split=args.split, one_shot_final=one_shot, registry_path=REGISTRY_PATH
    )
    thesis_report.write(out / "thesis_report.json")

    summary = {
        "task": 25,
        "split": args.split,
        "one_shot": one_shot,
        "freeze_id": freeze_id,
        "entitlement_ledger": str(args.entitlement) if one_shot else "",
        "instances": sorted(by_id),
        "blocked": [b.instance_id for b in report.blocked],
        "ablations": list(FINAL_ABLATIONS),
        "seeds": list(args.seeds),
        "time_limit": args.time_limit,
        "results": str(results_path),
        "leakage_violations": audit.get("n_violations", -1),
        "thesis_verdicts": {
            t: thesis_report.verdicts[t].verdict for t in ("T1", "T2", "T3", "T4")
        },
    }
    (out / "task25_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"\nwrote {out / 'thesis_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
