"""Tests for the experiment-matrix driver (plan task 39, chunk 2).

Pure (offline, no-solver) tests cover: the audit gate (held-out split blocked,
unsealed lock refused), unknown-ablation rejection, the dry-run plan listing, the
resume layer (pre-written ``ok`` markers are skipped — the work_fn never runs), and
the consolidated ``results.parquet`` schema. A SCIP-backed ``@pytest.mark.slow`` /
``integration`` test drives a tiny real sweep (1 instance x 2 ablations x 1 seed)
and checks the per-ablation method tags + aggregated artifacts.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from opop.experiments.audit_gate import MatrixAuditError
from opop.experiments.driver import (
    MATRIX_RESULT_COLUMNS,
    MatrixDriver,
    MatrixDriverError,
    run_matrix,
)
from opop.experiments.fairness import FairnessError
from opop.experiments.matrix import (
    BASELINE_ABLATIONS,
    AblationRow,
    ExperimentMatrix,
    MatrixCell,
    write_cell_marker,
)


def _matrix(
    *,
    instances: tuple[str, ...] = ("inst0",),
    ablations: tuple[str, ...] = ("scip_default", "full_opop"),
    seeds: tuple[int, ...] = (0,),
    time_limits: tuple[float, ...] = (5.0,),
) -> ExperimentMatrix:
    return ExperimentMatrix(
        instances=instances,
        methods=("matrix",),
        ablations=ablations,
        seeds=seeds,
        time_limits=time_limits,
    )


def _fake_row(cell: MatrixCell, *, primal: float) -> dict[str, Any]:
    """A pre-baked canonical result row (sentinel ``primal`` proves the skip)."""
    return {
        "instance_id": cell.instance_id,
        "method": "fake",
        "ablation": str(cell.ablation),
        "seed": int(cell.seed),
        "time_limit": float(cell.time_limit),
        "primal_integral": primal,
        "gap": 0.0,
        "time": 0.1,
        "solved": True,
        "censored": False,
        "n_accepted": 0,
    }


def _write_unsealed_registry(tmp_path: Path) -> Path:
    """Write a schema-valid registry with a deliberately WRONG lock."""
    data = {
        "benchmarks": [
            {
                "name": "tmp_fam",
                "problem_type": "MILP",
                "source": "synthetic",
                "split": {"dev": ["tmp_001"], "validation": [], "test": [], "ood_test": []},
                "license": "MIT",
                "instance_count": 1,
                "time_limit_sec": 30,
                "baseline_set": "scip_default",
                "leakage_group": "tmp_fam",
                "checksum": "sha256:" + "0" * 64,
                "phase": 1,
                "thesis": "T1",
            }
        ]
    }
    reg = tmp_path / "registry.yaml"
    reg.write_text(yaml.safe_dump(data), encoding="utf-8")
    (tmp_path / "split_manifest.lock").write_text(
        json.dumps({"hash": "0" * 64, "algorithm": "sha256"}) + "\n", encoding="utf-8"
    )
    return reg


def _read_rows(path: Path) -> list[dict[str, Any]]:
    """Read the consolidated rows from a parquet (pandas) or JSON-fallback file."""
    if path.suffix == ".parquet":
        pd = pytest.importorskip("pandas")
        frame = pd.read_parquet(path)
        records: list[dict[str, Any]] = frame.to_dict(orient="records")
        return records
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    return list(raw)


# ---------------------------------------------------------------------------
# Schema contract
# ---------------------------------------------------------------------------
def test_result_columns_contract() -> None:
    required = {
        "instance_id",
        "method",
        "ablation",
        "seed",
        "time_limit",
        "primal_integral",
        "gap",
        "time",
        "solved",
        "censored",
        "n_accepted",
    }
    assert required <= set(MATRIX_RESULT_COLUMNS)


# ---------------------------------------------------------------------------
# Audit gate
# ---------------------------------------------------------------------------
def test_leakage_guard_blocks_test_split(tmp_path: Path) -> None:
    driver = MatrixDriver(
        _matrix(ablations=("full_opop",)),
        out_dir=tmp_path / "run",
        split="test",
        one_shot_final=False,
    )
    with pytest.raises(MatrixAuditError, match="held-out"):
        driver.run()
    assert not (tmp_path / "run" / "results.parquet").exists()


def test_unsealed_lock_raises(tmp_path: Path) -> None:
    reg = _write_unsealed_registry(tmp_path)
    driver = MatrixDriver(
        _matrix(ablations=("full_opop",)),
        out_dir=tmp_path / "run",
        split="dev",
        registry_path=reg,
    )
    with pytest.raises(MatrixAuditError, match="lock"):
        driver.run()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def test_unknown_ablation_raises_value_error(tmp_path: Path) -> None:
    driver = MatrixDriver(
        _matrix(ablations=("bogus_ablation",)),
        out_dir=tmp_path / "run",
        split="dev",
        runner_kind="dry-run",
    )
    with pytest.raises(ValueError, match="unknown ablation"):
        driver.run()


def test_missing_instance_raises(tmp_path: Path) -> None:
    driver = MatrixDriver(
        _matrix(instances=("not_a_real_instance",), ablations=("full_opop",)),
        out_dir=tmp_path / "run",
        split="dev",
        instances={"some_other_id": object()},
    )
    with pytest.raises(MatrixDriverError, match="unmaterialised"):
        driver.run()


# ---------------------------------------------------------------------------
# Dry run (no solver)
# ---------------------------------------------------------------------------
def test_dry_run_lists_plan_without_solving(tmp_path: Path) -> None:
    matrix = _matrix(
        instances=("inst0", "inst1"),
        ablations=("scip_default", "full_opop"),
        seeds=(0, 1),
    )
    driver = MatrixDriver(matrix, out_dir=tmp_path, split="dev", runner_kind="dry-run")
    path = driver.run()

    assert path.name == "matrix_plan.json"
    plan: Any = json.loads(path.read_text(encoding="utf-8"))
    assert plan["n_jobs"] == len(matrix.expand())  # 2 x 1 x 2 x 2 x 1 == 8
    assert len(plan["jobs"]) == plan["n_jobs"]
    assert all(job["runner_kind"] == "dry-run" for job in plan["jobs"])
    assert not (tmp_path / "results.parquet").exists()
    assert not (tmp_path / "results.json").exists()


def test_run_matrix_dry_run(tmp_path: Path) -> None:
    path = run_matrix(
        out_dir=tmp_path,
        split="dev",
        ablations=("scip_default", "params_only", "full_opop"),
        instance_limit=2,
        seeds=(0,),
        time_limits=(5.0,),
        runner_kind="dry-run",
    )
    assert path.name == "matrix_plan.json"
    plan: Any = json.loads(path.read_text(encoding="utf-8"))
    # 2 synthetic instances x 3 ablations x 1 seed x 1 time-limit == 6 jobs.
    assert plan["n_jobs"] == 6


# ---------------------------------------------------------------------------
# Registry-driven materialization (plan task 19)
# ---------------------------------------------------------------------------
def test_driver_materializes_miplib_from_registry(tmp_path: Path) -> None:
    """``_materialize`` is registry-driven: a cached MIPLIB instance (non-
    synthetic) materializes and runs without the old synthetic-only refusal.
    The pre-written ``ok`` marker keeps this offline (no solve)."""
    matrix = _matrix(instances=("flugpl",), ablations=("scip_default",))
    for cell in matrix.expand():
        write_cell_marker(
            cell, tmp_path, status="ok", result=_fake_row(cell, primal=7.0), runner="pretest"
        )
    driver = MatrixDriver(matrix, out_dir=tmp_path, split="dev")  # instances=None
    path = driver.run()
    rows = _read_rows(path)
    assert len(rows) == 1
    assert rows[0]["instance_id"] == "flugpl"


# ---------------------------------------------------------------------------
# Six fair baseline families routed through the matrix (plan task 20)
# ---------------------------------------------------------------------------
def test_baseline_ablation_rows_defined() -> None:
    """All six fair baseline families exist as ablation rows."""
    assert BASELINE_ABLATIONS == (
        AblationRow.SCIP_DEFAULT,
        AblationRow.SMAC_TUNED,
        AblationRow.PARAMS_ONLY,
        AblationRow.MODELING_AGENT_ONLY,
        AblationRow.MATHEURISTIC,
        AblationRow.LLM_ENHANCED,
    )


def test_dry_run_lists_all_baseline_methods(tmp_path: Path) -> None:
    """The dry-run plan includes every fair baseline family (no solver needed)."""
    matrix = _matrix(
        instances=("synth_set_cover_000",),
        ablations=tuple(str(a) for a in BASELINE_ABLATIONS),
        seeds=(0,),
        time_limits=(5.0,),
    )
    driver = MatrixDriver(matrix, out_dir=tmp_path, split="dev", runner_kind="dry-run")
    path = driver.run()
    plan: Any = json.loads(path.read_text(encoding="utf-8"))
    ablations_in_plan = {job["cell"]["ablation"] for job in plan["jobs"]}
    assert ablations_in_plan == {str(a) for a in BASELINE_ABLATIONS}


def test_tuning_baseline_refused_on_held_out_split(tmp_path: Path) -> None:
    """A tuning baseline (smac_tuned) must not run on a held-out split."""
    matrix = _matrix(
        instances=("synth_set_cover_000",),
        ablations=(str(AblationRow.SMAC_TUNED),),
    )
    driver = MatrixDriver(
        matrix, out_dir=tmp_path, split="test", one_shot_final=True, runner_kind="dry-run"
    )
    with pytest.raises(FairnessError, match="held-out"):
        driver.run()


def test_llm_baseline_without_llm_is_explicit(tmp_path: Path) -> None:
    """An LLM-dependent baseline with no LLM fails loudly (no silent fallback)."""
    matrix = _matrix(
        instances=("synth_set_cover_000",),
        ablations=(str(AblationRow.MODELING_AGENT_ONLY),),
    )
    driver = MatrixDriver(matrix, out_dir=tmp_path, split="dev", runner_kind="local")
    with pytest.raises(MatrixDriverError, match="[Ll][Ll][Mm]"):
        driver.run()


@pytest.mark.integration
@pytest.mark.slow
def test_matheuristic_baseline_executes(
    tmp_path: Path, solver_skip_if_missing: Callable[[str], None]
) -> None:
    """The standalone matheuristic route runs end-to-end and tags its row."""
    solver_skip_if_missing("scip")
    path = run_matrix(
        out_dir=tmp_path,
        split="dev",
        ablations=(str(AblationRow.MATHEURISTIC),),
        instance_limit=1,
        seeds=(0,),
        time_limits=(3.0,),
        runner_kind="local",
    )
    rows = _read_rows(path)
    assert len(rows) == 1
    assert rows[0]["method"] == "matheuristic"
    assert rows[0]["ablation"] == "matheuristic"


# ---------------------------------------------------------------------------
# Complete cost + solve attribution in the result schema (plan task 21)
# ---------------------------------------------------------------------------
def test_result_columns_carry_cost_and_attribution() -> None:
    """Every row schema carries split/problem_type, n_solves, and all cost fields."""
    from opop.bench.cost import COST_FIELDS

    required = {"instance_id", "method", "seed", "split", "problem_type", "n_solves", "censored"}
    assert required <= set(MATRIX_RESULT_COLUMNS)
    assert set(COST_FIELDS) <= set(MATRIX_RESULT_COLUMNS)
    assert "total_wall_time" in MATRIX_RESULT_COLUMNS
    assert "solver_wall_time" in MATRIX_RESULT_COLUMNS


@pytest.mark.integration
@pytest.mark.slow
def test_rows_carry_cost_and_events_are_method_tagged(
    tmp_path: Path, solver_skip_if_missing: Callable[[str], None]
) -> None:
    """Result rows carry honest cost (total>=solver>=0) and aggregated events are
    method/seed/split-tagged so thesis T2 can attribute solves."""
    solver_skip_if_missing("scip")
    path = run_matrix(
        out_dir=tmp_path,
        split="dev",
        ablations=("full_opop",),
        instance_limit=1,
        seeds=(0,),
        time_limits=(2.0,),
        trials=1,
        runner_kind="local",
    )
    rows = _read_rows(path)
    assert len(rows) == 1
    row = rows[0]
    assert float(row["solver_wall_time"]) >= 0.0
    assert float(row["total_wall_time"]) >= float(row["solver_wall_time"])
    assert row["split"] == "dev"
    assert row["problem_type"] == "MILP"
    assert int(row["n_solves"]) >= 1

    events_path = tmp_path / "events.jsonl"
    assert events_path.is_file()
    events = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert events, "expected aggregated events"
    for event in events:
        assert event.get("method") == "opop"
        assert event.get("seed") == 0
        assert event.get("split") == "dev"
        assert event.get("instance_id")


# ---------------------------------------------------------------------------
# Resume + consolidated schema (no solver: pre-written markers are skipped)
# ---------------------------------------------------------------------------
def test_resume_skips_completed_cells_and_writes_schema(tmp_path: Path) -> None:
    matrix = _matrix(ablations=("scip_default", "full_opop"), time_limits=(3.0,))
    cells = matrix.expand()
    sentinel = 123.456
    for cell in cells:
        write_cell_marker(
            cell, tmp_path, status="ok", result=_fake_row(cell, primal=sentinel), runner="pretest"
        )

    # ``instances`` value is never used: every cell has an ``ok`` marker, so the
    # work_fn (which would solve) is never invoked — proving resume + offline.
    driver = MatrixDriver(matrix, out_dir=tmp_path, split="dev", instances={"inst0": object()})
    path = driver.run()

    rows = _read_rows(path)
    assert len(rows) == len(cells)
    assert all(set(MATRIX_RESULT_COLUMNS) <= set(row) for row in rows)
    # The sentinel survived -> the pre-written marker was reused (cell skipped).
    assert all(float(row["primal_integral"]) == pytest.approx(sentinel) for row in rows)

    manifest: Any = json.loads((tmp_path / "repro_manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_cells"] == len(cells)
    assert manifest["status"]["n_done"] == len(cells)
    assert manifest["status"]["n_pending"] == 0


# ---------------------------------------------------------------------------
# Integration: a tiny real local sweep (SCIP-gated, slow)
# ---------------------------------------------------------------------------
@pytest.mark.integration
@pytest.mark.slow
def test_local_sweep_produces_results(
    tmp_path: Path, solver_skip_if_missing: Callable[[str], None]
) -> None:
    solver_skip_if_missing("scip")
    path = run_matrix(
        out_dir=tmp_path,
        split="dev",
        ablations=("scip_default", "full_opop"),
        instance_limit=1,
        seeds=(0,),
        time_limits=(3.0,),
        trials=2,
        runner_kind="local",
    )

    rows = _read_rows(path)
    assert len(rows) == 2  # 1 instance x 2 ablations x 1 seed x 1 time-limit.
    assert all(set(MATRIX_RESULT_COLUMNS) <= set(row) for row in rows)
    assert {str(row["ablation"]) for row in rows} == {"scip_default", "full_opop"}
    assert {str(row["method"]) for row in rows} == {"scip-default", "opop"}
    assert (tmp_path / "repro_manifest.json").is_file()
    # full_opop runs the closed loop -> its events are aggregated to the top level.
    assert (tmp_path / "events.jsonl").is_file()
