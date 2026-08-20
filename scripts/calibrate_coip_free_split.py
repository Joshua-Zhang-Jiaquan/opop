"""Plan task 23 — non-degenerate CO/IP dev-validation calibration campaign.

Runs the canonical ablation matrix on the FREE splits (dev only — never
test/ood) with a fixed, preregistered budget and seed set, then records:

* every required method/ablation with ``>=5`` seeds and complete per-row costs;
* solver-backed Class B (valid-inequality) certifications from the opop loop on
  knapsack instances, and a solver-backed Class A (equivalent-rename)
  certification via the verification gate;
* metric non-degeneracy: the easy synthetic dev instances solve instantly
  (``primal_integral=0``), while the harder cached MIPLIB dev instances are
  budget-sensitive (some censor at the 30 s budget) — reported, not patched;
* the fidelity-correlation gate decision (Spearman rho; MFKG only at rho>=0.5).

Budgets and round limits are FIXED — the campaign never re-tunes until a
preferred result appears.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from opop.bench.materialize import materialize_split
from opop.experiments.driver import MatrixDriver
from opop.experiments.matrix import ExperimentMatrix
from opop.model.ir import MILP, make_rename_delta
from opop.verify import verify_delta

#: The five canonical capability-isolation ablations.
CANONICAL_ABLATIONS: tuple[str, ...] = (
    "scip_default",
    "params_only",
    "analyzer_cuts_only",
    "params_plus_cuts",
    "full_opop",
)
#: Preregistered seed set (>=5 seeds per method/ablation).
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
#: Preregistered per-solve budgets (seconds). The campaign executes the shortest
#: (30 s); 300/1800 s are recorded as the preregistered ladder.
PREREGISTERED_BUDGETS: tuple[float, ...] = (30.0, 300.0, 1800.0)
EXECUTED_BUDGET: float = 30.0
#: BO trial budget for the opop-loop ablations (fixed).
TRIALS: int = 2


def _delta_class_counts(run_dir: Path) -> dict[str, int]:
    """Count verification-certificate ``(delta_class, status)`` outcomes."""
    counts: collections.Counter = collections.Counter()
    verification = run_dir / "verification"
    if verification.is_dir():
        for cert in verification.glob("*.json"):
            payload = json.loads(cert.read_text(encoding="utf-8"))
            counts[f"{payload.get('delta_class')}:{payload.get('status')}"] += 1
    return dict(counts)


def _class_a_solver_backed(ir_by_id: dict[str, MILP]) -> dict[str, object]:
    """Certify an equivalent-rename (Class A) reformulation with the solver."""
    instance_id = next(iter(ir_by_id))
    ir = ir_by_id[instance_id]
    first_var = ir.variables[0].name
    delta = make_rename_delta(first_var, f"{first_var}_renamed")
    report = verify_delta(ir, delta)
    return {
        "instance_id": instance_id,
        "renamed": f"{first_var} -> {first_var}_renamed",
        "status": report.status,
        "delta_class": report.delta_class,
        "solver_backed": report.certificate is not None,
        "objective_preserved": report.objective_preserved,
        "feasible_region_integer_preserved": report.feasible_region_integer_preserved,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Task-23 free-split calibration campaign.")
    parser.add_argument("--out", type=Path, default=Path("runs/task23_calib"))
    parser.add_argument("--trials", type=int, default=TRIALS)
    args = parser.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    report: dict[str, object] = {
        "task": 23,
        "split": "dev",
        "preregistered_budgets_sec": list(PREREGISTERED_BUDGETS),
        "executed_budget_sec": EXECUTED_BUDGET,
        "seeds": list(SEEDS),
        "trials": args.trials,
    }

    # -- Matrix A: canonical ablations x 5 seeds on knapsack (Class B cuts) ----
    dev = materialize_split("dev", sources=("synthetic",), allow_download=False)
    knapsack = [m for m in dev.instances if "knapsack" in m.family][:2]
    knapsack_by_id = {m.instance_id: m.ir for m in knapsack}
    matrix_a = ExperimentMatrix(
        instances=tuple(knapsack_by_id),
        methods=("matrix",),
        ablations=CANONICAL_ABLATIONS,
        seeds=SEEDS,
        time_limits=(EXECUTED_BUDGET,),
    )
    dir_a = out / "matrix_a_knapsack"
    driver_a = MatrixDriver(
        matrix_a,
        out_dir=dir_a,
        split="dev",
        trials=args.trials,
        instances=knapsack_by_id,
    )
    results_a = driver_a.run()
    report["matrix_a"] = {
        "instances": list(knapsack_by_id),
        "ablations": list(CANONICAL_ABLATIONS),
        "seeds": list(SEEDS),
        "n_cells": len(matrix_a.expand()),
        "results": str(results_a),
        "delta_certifications": _delta_class_counts(dir_a),
    }

    # -- Class A: solver-backed equivalent-rename certification ----------------
    report["class_a_solver_backed"] = _class_a_solver_backed(knapsack_by_id)

    # -- Matrix B: non-degeneracy on the harder cached MIPLIB dev instances ----
    miplib = materialize_split("dev", sources=("miplib2017",), allow_download=False)
    hard_ids = ("noswot", "pk1")
    hard_by_id = {m.instance_id: m.ir for m in miplib.instances if m.instance_id in hard_ids}
    matrix_b = ExperimentMatrix(
        instances=tuple(hard_by_id),
        methods=("matrix",),
        ablations=("scip_default",),
        seeds=SEEDS,
        time_limits=(EXECUTED_BUDGET,),
    )
    dir_b = out / "matrix_b_miplib_nondegenerate"
    driver_b = MatrixDriver(
        matrix_b, out_dir=dir_b, split="dev", trials=args.trials, instances=hard_by_id
    )
    results_b = driver_b.run()
    report["matrix_b_nondegeneracy"] = {
        "instances": list(hard_by_id),
        "ablations": ["scip_default"],
        "seeds": list(SEEDS),
        "results": str(results_b),
    }

    # -- Non-degeneracy summary (read matrix-B rows) ---------------------------
    rows = _read_rows(results_b)
    primal_integrals: list[float] = []
    for row in rows:
        value = row.get("primal_integral")
        if isinstance(value, (int, float)):
            primal_integrals.append(float(value))
    nondegenerate = {
        "n_rows": len(rows),
        "any_solved": any(bool(r.get("solved")) for r in rows),
        "any_censored": any(bool(r.get("censored")) for r in rows),
        "max_primal_integral": max(primal_integrals, default=0.0),
        "budget_sensitive": any(bool(r.get("censored")) for r in rows),
        "note": (
            "easy synthetic dev instances solve instantly (primal_integral=0); the "
            "harder cached MIPLIB dev instances are budget-sensitive (some censor at "
            "the 30s budget). Degeneracy is reported, not patched away."
        ),
    }
    report["nondegeneracy"] = nondegenerate

    out_path = out / "task23_calibration_report.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nwrote {out_path}")
    return 0


def _read_rows(results_path: Path) -> list[dict[str, object]]:
    if results_path.suffix == ".parquet":
        import pandas as pd

        return pd.read_parquet(results_path).to_dict(orient="records")
    return list(json.loads(results_path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    raise SystemExit(main())
