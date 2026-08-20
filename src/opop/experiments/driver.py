"""Experiment-matrix driver: wire the sweep to real OPOP + baseline runners (task 39).

:class:`MatrixDriver` turns an :class:`~opop.experiments.matrix.ExperimentMatrix`
into a consolidated ``results.parquet`` by routing each cell to a real runner
keyed on its ``ablation``:

* ``scip_default``       → :class:`opop.experiments.baselines.DefaultRunner` (one
  default SCIP solve). Method tag ``scip-default``.
* ``params_only``        → :func:`opop.experiments.baselines_34.run_params_only_baseline`
  (the S0 opop loop). Method tag ``opop-params-only``.
* ``analyzer_cuts_only`` → the opop closed loop with a CUT-ONLY proposer (S1, with
  ``param`` deltas dropped). Method tag ``opop-analyzer-cuts-only``.
* ``params_plus_cuts``   → the opop loop with the S1 proposer. Method tag
  ``opop-params-plus-cuts``.
* ``full_opop``          → the opop loop with the default (S4) proposer. Method
  tag ``opop``.
* ``S0``–``S4``          → the opop loop with the matching
  :class:`opop.proposer.stages.Stage`. Method tag ``opop-<stage>`` (lowercased).

The driver calls :func:`opop.experiments.audit_gate.assert_can_run_split` BEFORE
any work (sealed-lock + held-out guard), reuses the resume-safe
:class:`opop.experiments.runner.LocalRunner` for execution (a completed cell with
an ``ok`` ``cell_done.json`` marker is skipped), writes per-cell artifacts under
``<out_dir>/cells/<slug>/``, aggregates every cell's ``events.jsonl`` +
``verification/*.json`` to the top level, and emits a deterministic
``repro_manifest.json``.

``python -m opop.experiments.driver --out runs/matrix --split dev --instances 2
--ablations full_opop params_only scip_default --seeds 0 1 --time-limits 5`` runs a
small offline sweep over the registry-materialised dev set.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, final

from opop.bench.cost import COST_FIELDS, empty_cost
from opop.bench.materialize import materialize_split
from opop.bench.sources.phase1_set import REGISTRY_PATH
from opop.config import BudgetConfig, RunConfig, load_config
from opop.experiments.audit_gate import assert_can_run_split
from opop.experiments.fairness import FairnessError, assert_tunable_split
from opop.experiments.matrix import (
    CANONICAL_ABLATIONS,
    ExperimentMatrix,
    MatrixCell,
    MatrixStatus,
    cell_marker_path,
    cell_out_dir,
)
from opop.experiments.runner import Job, runner_for
from opop.model.state import ProblemState
from opop.proposer import KIND_PARAM, Stage, delta_kind, propose

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from opop.analyzer.report import AnalysisReport
    from opop.llm.client import LLMClient
    from opop.model.state import Delta
    from opop.orchestrator.result import RunResult

    Proposer = Callable[..., list[Delta]]

__all__ = [
    "MATRIX_RESULT_COLUMNS",
    "MatrixDriver",
    "MatrixDriverError",
    "main",
    "run_matrix",
]

#: Per-solve memory ceiling (MiB); mirrors :data:`opop.run.MEMORY_LIMIT_MB`.
MEMORY_LIMIT_MB: int = 4096

#: The consolidated ``results.parquet`` columns the driver emits for every cell.
#: Carries the full per-row cost breakdown (:data:`opop.bench.cost.COST_FIELDS`)
#: plus solve-count / split / problem-type attribution so downstream thesis
#: evaluation (T2 solve counts, cost honesty ``total >= solver``) never has to
#: guess a missing field.
MATRIX_RESULT_COLUMNS: tuple[str, ...] = (
    "instance_id",
    "method",
    "ablation",
    "seed",
    "split",
    "problem_type",
    "time_limit",
    "primal_integral",
    "gap",
    "time",
    "solved",
    "censored",
    "n_accepted",
    "n_solves",
    "n_llm_calls",
    *COST_FIELDS,
)

#: Placeholder ``method`` factor used when building a matrix from factor lists
#: (the comparison-method tag in each row is derived from the cell's ablation).
_MATRIX_METHOD = "matrix"

#: Method tag emitted per ablation (the ``method`` column in the result rows).
_METHOD_BY_ABLATION: dict[str, str] = {
    "scip_default": "scip-default",
    "params_only": "opop-params-only",
    "analyzer_cuts_only": "opop-analyzer-cuts-only",
    "params_plus_cuts": "opop-params-plus-cuts",
    "full_opop": "opop",
    "smac_tuned": "scip-smac",
    "modeling_agent_only": "modeling-agent",
    "matheuristic": "matheuristic",
    "llm_enhanced": "llm-heuristic",
    "S0": "opop-s0",
    "S1": "opop-s1",
    "S2": "opop-s2",
    "S3": "opop-s3",
    "S4": "opop-s4",
}

#: opop-closed-loop ablations and the :class:`Stage` each runs the proposer at.
_STAGE_BY_ABLATION: dict[str, Stage] = {
    "params_plus_cuts": Stage.S1,
    "full_opop": Stage.S4,
    "S0": Stage.S0,
    "S1": Stage.S1,
    "S2": Stage.S2,
    "S3": Stage.S3,
    "S4": Stage.S4,
}

#: Ablations routed through the opop closed loop (``run_loop``).
_OPOP_LOOP_ABLATIONS: frozenset[str] = frozenset(_STAGE_BY_ABLATION) | {"analyzer_cuts_only"}

#: Ablations that require an LLM client (refused loudly when none is provided —
#: never silently replaced by a rule-based fallback, which would contaminate the
#: baseline comparison).
_LLM_ABLATIONS: frozenset[str] = frozenset({"modeling_agent_only", "llm_enhanced"})

#: Ablations that tune solver hyper-parameters on the instances (forbidden on
#: held-out splits — that would leak test/ood information into the search).
_TUNING_ABLATIONS: frozenset[str] = frozenset({"smac_tuned"})

#: Every ablation the driver knows how to run.
_KNOWN_ABLATIONS: frozenset[str] = (
    frozenset({"scip_default", "params_only"}) | _OPOP_LOOP_ABLATIONS | _LLM_ABLATIONS
    | _TUNING_ABLATIONS | {"matheuristic"}
)


class MatrixDriverError(RuntimeError):
    """Raised when the matrix cannot be run (no instances / missing instance id)."""


def _method_for(ablation: str) -> str:
    """Return the comparison ``method`` tag for an ``ablation``."""
    if ablation not in _METHOD_BY_ABLATION:
        raise ValueError(f"unknown ablation {ablation!r}; known: {sorted(_KNOWN_ABLATIONS)}")
    return _METHOD_BY_ABLATION[ablation]


# ---------------------------------------------------------------------------
# Proposer wrappers (match the orchestrator ProposerProto signature)
# ---------------------------------------------------------------------------
def _staged_proposer(stage: Stage) -> Proposer:
    """Return a proposer that restricts the candidate pool to ``stage``."""

    def _proposer(
        state: ProblemState,
        report: AnalysisReport,
        *,
        llm: LLMClient | None = None,
        max_deltas: int = 5,
    ) -> list[Delta]:
        return propose(state, report, llm=llm, max_deltas=max_deltas, stage=stage)

    return _proposer


def _cut_only_proposer(
    state: ProblemState,
    report: AnalysisReport,
    *,
    llm: LLMClient | None = None,
    max_deltas: int = 5,
) -> list[Delta]:
    """Propose at S1 then drop every ``param`` delta — analyzer cuts only."""
    deltas = propose(state, report, llm=llm, max_deltas=max_deltas, stage=Stage.S1)
    return [delta for delta in deltas if delta_kind(delta) != KIND_PARAM]


def _proposer_for(ablation: str) -> Proposer:
    """Return the proposer wrapper for an opop-loop ``ablation``."""
    if ablation == "analyzer_cuts_only":
        return _cut_only_proposer
    return _staged_proposer(_STAGE_BY_ABLATION.get(ablation, Stage.S4))


# ---------------------------------------------------------------------------
# Row assembly
# ---------------------------------------------------------------------------
#: Cost columns that are integer counts (the rest are float seconds / USD).
_INT_COST_FIELDS: frozenset[str] = frozenset({"llm_tokens_in", "llm_tokens_out"})


def _book_solver_time(base: dict[str, Any]) -> None:
    """Book a runner's ``solver_time_sec`` as the row's solver / total wall time.

    The :mod:`opop.experiments.baselines` runners report a single solver-time
    figure with no per-phase breakdown; booking it as both ``solver_wall_time``
    and ``total_wall_time`` keeps the ``total >= solver`` cost-honesty invariant
    true for those rows (their non-solver overhead is genuinely unmeasured).
    """
    solver_t = float(base.get("solver_time_sec", base.get("time", 0.0)))
    base.setdefault("solver_wall_time", solver_t)
    base.setdefault("total_wall_time", solver_t)


def _opop_cell_attribution(cell_dir: Path) -> dict[str, Any]:
    """Read an opop-loop cell's honest cost + solve count from its own artifacts.

    ``cost_run_total`` (the loop's authoritative per-phase cost) comes from
    ``result.json``; ``n_solves`` counts the cell's solve-evaluation events
    (each carries a ``solver_wall_time``), so thesis T2's sample-efficiency
    comparison reads real solve counts rather than a fabricated column.
    """
    attribution: dict[str, Any] = {**empty_cost(), "n_solves": 0}
    result_path = cell_dir / "result.json"
    if result_path.is_file():
        try:
            raw: Any = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = None
        if isinstance(raw, dict):
            block = raw.get("cost_run_total")
            if isinstance(block, dict):
                for key in COST_FIELDS:
                    if key in block:
                        attribution[key] = block[key]
    events_path = cell_dir / "events.jsonl"
    if events_path.is_file():
        n_solves = 0
        for line in events_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and "solver_wall_time" in event:
                n_solves += 1
        attribution["n_solves"] = n_solves
    return attribution


def _matrix_row(
    cell: MatrixCell,
    method: str,
    base: dict[str, Any],
    *,
    split: str = "",
    problem_type: str = "MILP",
) -> dict[str, object]:
    """Normalise a runner's row ``base`` to the canonical matrix-row schema.

    Fills the split / problem-type attribution, the solve / LLM-call counts, and
    the full per-row cost breakdown, enforcing the cost-honesty invariants: every
    cost is finite and ``>= 0``, and ``total_wall_time >= solver_wall_time`` (a
    compute-efficiency claim must never rest on solver-only time).
    """
    row: dict[str, object] = {
        "instance_id": cell.instance_id,
        "method": method,
        "ablation": str(cell.ablation),
        "seed": int(cell.seed),
        "split": split,
        "problem_type": problem_type,
        "time_limit": float(cell.time_limit),
        "primal_integral": float(base.get("primal_integral", float("nan"))),
        "gap": float(base.get("gap", 1.0)),
        "time": float(base.get("time", cell.time_limit)),
        "solved": bool(base.get("solved", False)),
        "censored": bool(base.get("censored", False)),
        "n_accepted": int(base.get("n_accepted", 0)),
        "n_solves": int(base.get("n_solves", 0)),
        "n_llm_calls": int(base.get("n_llm_calls", 0)),
    }
    solver_wall = 0.0
    total_wall = 0.0
    for field_name in COST_FIELDS:
        value = base.get(field_name, 0)
        if field_name in _INT_COST_FIELDS:
            row[field_name] = max(0, int(value))
            continue
        coerced = max(0.0, float(value))
        row[field_name] = coerced
        if field_name == "solver_wall_time":
            solver_wall = coerced
        elif field_name == "total_wall_time":
            total_wall = coerced
    if total_wall < solver_wall:
        row["total_wall_time"] = solver_wall
    return row


def _opop_metrics(result: RunResult, time_limit: float) -> dict[str, Any]:
    """Extract the canonical metrics from an opop ``RunResult`` (cf. ``opop.run``)."""
    if result.incumbent is not None:
        metrics = result.incumbent.score.metrics
        return {
            "primal_integral": metrics.get("primal_integral", float("nan")),
            "gap": metrics.get("gap", 1.0),
            "time": metrics.get("solve_time", time_limit),
            "solved": bool(metrics.get("optimal", 0.0)),
            "censored": bool(metrics.get("censored", 0.0)),
            "n_accepted": result.n_accepted,
        }
    return {
        "primal_integral": float("nan"),
        "gap": 1.0,
        "time": float(time_limit),
        "solved": False,
        "censored": True,
        "n_accepted": result.n_accepted,
    }


# ---------------------------------------------------------------------------
# Artifact aggregation (mirrors opop.run._append_events / _collect_verification)
# ---------------------------------------------------------------------------
def _tag_event(line: str, cell: MatrixCell, split: str) -> str:
    """Tag one event JSON line with its method / seed / split / instance attribution.

    The closed-loop journal is not method-tagged at the source, so the matrix
    driver stamps the attribution when aggregating; this is what lets thesis T2
    count solves per ``(instance_id, seed, method)`` from the top-level journal.
    Non-JSON lines pass through untouched.
    """
    try:
        event = json.loads(line)
    except ValueError:
        return line
    if not isinstance(event, dict):
        return line
    record: dict[str, Any] = event
    record.setdefault("method", _METHOD_BY_ABLATION.get(str(cell.ablation), cell.method))
    record.setdefault("ablation", str(cell.ablation))
    record.setdefault("seed", int(cell.seed))
    record.setdefault("split", split)
    record.setdefault("instance_id", cell.instance_id)
    return json.dumps(record, sort_keys=True)


def _append_events(cell_events: Path, top_events: Path, *, cell: MatrixCell, split: str) -> None:
    """Append a cell's ``events.jsonl`` rows onto the top-level journal (tagged)."""
    if not cell_events.is_file():
        return
    with top_events.open("a", encoding="utf-8") as out:
        for line in cell_events.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.write(_tag_event(line, cell, split) + "\n")


def _collect_verification(cell_dir: Path, top_verification: Path, prefix: str) -> int:
    """Copy a cell's verification certificates up under a namespaced prefix."""
    source = cell_dir / "verification"
    if not source.is_dir():
        return 0
    top_verification.mkdir(parents=True, exist_ok=True)
    copied = 0
    for report in sorted(source.glob("*.json")):
        shutil.copy2(report, top_verification / f"{prefix}_{report.name}")
        copied += 1
    return copied


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
@final
class MatrixDriver:
    """Run an :class:`ExperimentMatrix` through real OPOP / baseline runners.

    Args:
        matrix: The sweep to run.
        out_dir: Top-level output directory.
        split: Dataset split (gated by :func:`assert_can_run_split`).
        runner_kind: ``local`` (execute) or ``dry-run`` (list jobs only).
        trials: BO trial budget for the opop-loop / params-only ablations.
        memory_limit_mb: Per-solve memory ceiling.
        one_shot_final: Required ``True`` to run on a held-out split.
        registry_path: Registry whose lock must be sealed.
        instances: Optional pre-materialised ``{instance_id: MILP}`` (skips the
            internal materialisation).
        allow_download: Allow registry loaders to download uncached network
            instances during materialisation (default off: offline-safe).
        llm: Optional LLM client for the LLM-dependent baseline ablations
            (``modeling_agent_only`` / ``llm_enhanced``); those ablations are
            refused loudly when it is ``None``.
    """

    def __init__(
        self,
        matrix: ExperimentMatrix,
        *,
        out_dir: str | Path,
        split: str = "dev",
        runner_kind: str = "local",
        trials: int = 2,
        memory_limit_mb: int = MEMORY_LIMIT_MB,
        one_shot_final: bool = False,
        registry_path: str | Path = REGISTRY_PATH,
        instances: dict[str, Any] | None = None,
        allow_download: bool = False,
        llm: LLMClient | None = None,
    ) -> None:
        self.matrix = matrix
        self.out_dir = Path(out_dir)
        self.split = split
        self.runner_kind = runner_kind
        self.trials = int(trials)
        self.memory_limit_mb = int(memory_limit_mb)
        self.one_shot_final = one_shot_final
        self.registry_path = registry_path
        self._instances = instances
        self.allow_download = bool(allow_download)
        self.llm = llm
        self._problem_types: dict[str, str] = {}

    def run(self) -> Path:
        """Run the matrix; return the path to ``results.parquet`` (or the plan)."""
        assert_can_run_split(
            self.split, registry_path=self.registry_path, one_shot_final=self.one_shot_final
        )
        cells = self.matrix.expand()
        self._validate_ablations(cells)
        self._assert_fair(cells)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        runner = runner_for(self.runner_kind)
        if self.runner_kind == "dry-run":
            return self._write_plan(runner.submit_jobs(cells))

        self._require_llm(cells)
        by_id = self._instances if self._instances is not None else self._materialize()
        self._validate_instances(cells, by_id)
        runner.submit_jobs(cells, work_fn=self._make_work_fn(by_id), out_dir=self.out_dir)
        return self._consolidate(cells)

    # -- validation ---------------------------------------------------------
    @staticmethod
    def _validate_ablations(cells: Sequence[MatrixCell]) -> None:
        unknown = sorted({str(c.ablation) for c in cells} - _KNOWN_ABLATIONS)
        if unknown:
            raise ValueError(
                f"unknown ablation(s) {unknown}; known: {sorted(_KNOWN_ABLATIONS)}"
            )

    def _assert_fair(self, cells: Sequence[MatrixCell]) -> None:
        """Fairness guard: identical budgets per method; no tuning on held-out.

        Every ablation must run under the SAME seeds and per-solve time limits
        (the matrix factors guarantee this for a well-formed sweep; this check
        fails closed on any hand-built unequal budget), and any hyper-parameter
        TUNING ablation is refused on a held-out split (test/ood leakage).
        """
        ablations = sorted({str(c.ablation) for c in cells})
        if _TUNING_ABLATIONS & set(ablations):
            assert_tunable_split(self.split)
        per_ablation: dict[str, tuple[tuple[int, ...], tuple[float, ...]]] = {}
        for ablation in ablations:
            ab_cells = [c for c in cells if str(c.ablation) == ablation]
            per_ablation[ablation] = (
                tuple(sorted({int(c.seed) for c in ab_cells})),
                tuple(sorted({float(c.time_limit) for c in ab_cells})),
            )
        reference = per_ablation[ablations[0]]
        for ablation, budget in per_ablation.items():
            if budget != reference:
                raise FairnessError(
                    f"ablation {ablation!r} runs under a different budget "
                    f"(seeds={budget[0]}, time_limits={budget[1]}) than "
                    f"{ablations[0]!r} (seeds={reference[0]}, time_limits={reference[1]})"
                )

    def _require_llm(self, cells: Sequence[MatrixCell]) -> None:
        """Refuse LLM-dependent ablations when no LLM client was provided.

        Loud refusal (never a silent rule-based fallback) keeps the baseline
        comparison free of fallback contamination.
        """
        wanted = sorted(_LLM_ABLATIONS & {str(c.ablation) for c in cells})
        if wanted and self.llm is None:
            raise MatrixDriverError(
                f"LLM-dependent ablation(s) {wanted} require an LLM client, but "
                "llm=None; refusing to substitute a rule-based fallback "
                "(that would contaminate the baseline comparison)"
            )

    def _materialize(self) -> dict[str, Any]:
        report = materialize_split(
            self.split,
            one_shot_final=self.one_shot_final,
            registry_path=self.registry_path,
            allow_download=self.allow_download,
        )
        by_id = report.by_id
        if not by_id:
            raise MatrixDriverError(
                f"no materialisable instances for split {self.split!r} "
                f"({len(report.blocked)} blocked)"
            )
        self._problem_types = {m.instance_id: m.problem_type for m in report.instances}
        return by_id

    def _problem_type_for(self, instance_id: str) -> str:
        """Return the registry problem-type tag for ``instance_id`` (MILP default)."""
        return self._problem_types.get(instance_id, "MILP")

    def _attribution(self, cell: MatrixCell) -> dict[str, str]:
        """Return the split / problem-type attribution kwargs for a row."""
        return {"split": self.split, "problem_type": self._problem_type_for(cell.instance_id)}

    @staticmethod
    def _validate_instances(cells: Sequence[MatrixCell], by_id: dict[str, Any]) -> None:
        missing = sorted({c.instance_id for c in cells} - set(by_id))
        if missing:
            raise MatrixDriverError(f"matrix references unmaterialised instances: {missing}")

    # -- per-cell work ------------------------------------------------------
    def _make_work_fn(self, by_id: dict[str, Any]) -> Callable[[MatrixCell], dict[str, object]]:
        def _work(cell: MatrixCell) -> dict[str, object]:
            return self._dispatch(cell, by_id)

        return _work

    def _dispatch(self, cell: MatrixCell, by_id: dict[str, Any]) -> dict[str, object]:
        ablation = str(cell.ablation)
        ir = by_id[cell.instance_id]
        if ablation == "scip_default":
            return self._scip_default_row(ir, cell)
        if ablation == "params_only":
            return self._params_only_row(ir, cell)
        if ablation == "smac_tuned":
            return self._smac_tuned_row(ir, cell)
        if ablation == "modeling_agent_only":
            return self._modeling_agent_row(ir, cell)
        if ablation == "matheuristic":
            return self._matheuristic_row(ir, cell)
        if ablation == "llm_enhanced":
            return self._llm_enhanced_row(ir, cell)
        if ablation in _OPOP_LOOP_ABLATIONS:
            return self._opop_loop_row(ir, cell, ablation)
        raise ValueError(f"unknown ablation {ablation!r}")

    def _scip_default_row(self, ir: Any, cell: MatrixCell) -> dict[str, object]:
        from opop.experiments.baselines import DefaultRunner
        from opop.solver.scip import ScipKernel

        runner = DefaultRunner(ScipKernel(), method_name="scip-default")
        base = runner.solve_one(
            ir, int(cell.seed), trials=1, time_limit=float(cell.time_limit)
        )
        _book_solver_time(base)
        return _matrix_row(cell, "scip-default", base, **self._attribution(cell))

    def _params_only_row(self, ir: Any, cell: MatrixCell) -> dict[str, object]:
        from opop.experiments.baselines_34 import run_params_only_baseline

        outcome = run_params_only_baseline(
            ir,
            seed=int(cell.seed),
            trials=self.trials,
            time_limit=float(cell.time_limit),
            out_dir=cell_out_dir(cell, self.out_dir),
            memory_limit_mb=self.memory_limit_mb,
        )
        return _matrix_row(cell, outcome.method, outcome.to_row(), **self._attribution(cell))

    def _smac_tuned_row(self, ir: Any, cell: MatrixCell) -> dict[str, object]:
        from opop.experiments.baselines import SMACTunedRunner
        from opop.solver.scip import ScipKernel

        runner = SMACTunedRunner(
            ScipKernel(), method_name="scip-smac", memory_limit_mb=self.memory_limit_mb
        )
        base = runner.solve_one(
            ir, int(cell.seed), trials=self.trials, time_limit=float(cell.time_limit)
        )
        _book_solver_time(base)
        return _matrix_row(cell, "scip-smac", base, **self._attribution(cell))

    def _modeling_agent_row(self, ir: Any, cell: MatrixCell) -> dict[str, object]:
        from opop.experiments.baselines_34 import run_modeling_agent_baseline

        if self.llm is None:
            raise MatrixDriverError("modeling_agent_only requires an LLM client")
        outcome = run_modeling_agent_baseline(
            ir,
            self.llm,
            seed=int(cell.seed),
            time_limit=float(cell.time_limit),
            memory_limit_mb=self.memory_limit_mb,
        )
        return _matrix_row(cell, outcome.method, outcome.to_row(), **self._attribution(cell))

    def _matheuristic_row(self, ir: Any, cell: MatrixCell) -> dict[str, object]:
        from opop.experiments.baselines_56 import run_matheuristic_baseline
        from opop.experiments.heuristic_selector import DEFAULT_HEURISTIC

        outcome = run_matheuristic_baseline(
            ir,
            DEFAULT_HEURISTIC,
            seed=int(cell.seed),
            time_limit=float(cell.time_limit),
            memory_limit_mb=self.memory_limit_mb,
        )
        return _matrix_row(cell, outcome.method, outcome.to_row(), **self._attribution(cell))

    def _llm_enhanced_row(self, ir: Any, cell: MatrixCell) -> dict[str, object]:
        from opop.experiments.baselines_56 import run_llm_enhanced_baseline

        if self.llm is None:
            raise MatrixDriverError("llm_enhanced requires an LLM client")
        outcome = run_llm_enhanced_baseline(
            ir,
            self.llm,
            seed=int(cell.seed),
            time_limit=float(cell.time_limit),
            memory_limit_mb=self.memory_limit_mb,
        )
        return _matrix_row(cell, outcome.method, outcome.to_row(), **self._attribution(cell))

    def _opop_loop_row(self, ir: Any, cell: MatrixCell, ablation: str) -> dict[str, object]:
        from opop.analyzer.api import analyze
        from opop.controller.encoder import default_phase1_space
        from opop.controller.phase1 import Phase1Controller
        from opop.evaluator import evaluate
        from opop.orchestrator.loop import run_loop
        from opop.solver.scip import ScipKernel
        from opop.verify.gate import verify_delta

        seed = int(cell.seed)
        time_limit = float(cell.time_limit)
        n_trials = max(1, self.trials)
        controller = Phase1Controller.bo(
            default_phase1_space(),
            n_trials=n_trials,
            n_init=min(3, n_trials),
            n_candidates=64,
            seed=seed,
        )
        state = ProblemState(instance_id=ir.name, task_family="MILP", budget_state={"ir": ir})
        config = RunConfig(
            seeds=[seed], budget=BudgetConfig(trials=n_trials, time_limit_sec=time_limit)
        )
        cell_dir = cell_out_dir(cell, self.out_dir)
        result = run_loop(
            state,
            config,
            kernel=ScipKernel(),
            proposer=_proposer_for(ablation),
            analyzer=analyze,
            verifier=verify_delta,
            evaluator=evaluate,
            controller=controller,
            out_dir=cell_dir,
            reference_optimum=None,
            memory_limit_mb=self.memory_limit_mb,
            instance_id=ir.name,
        )
        base = _opop_metrics(result, time_limit)
        base.update(_opop_cell_attribution(cell_dir))
        return _matrix_row(cell, _method_for(ablation), base, **self._attribution(cell))

    # -- consolidation ------------------------------------------------------
    def _write_plan(self, jobs: Sequence[Job]) -> Path:
        plan_path = self.out_dir / "matrix_plan.json"
        payload = {
            "split": self.split,
            "runner_kind": self.runner_kind,
            "n_jobs": len(jobs),
            "jobs": [job.to_dict() for job in jobs],
        }
        plan_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return plan_path

    def _collect_rows(self, cells: Sequence[MatrixCell]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for cell in cells:
            marker = cell_marker_path(cell, self.out_dir)
            if not marker.is_file():
                continue
            try:
                data: Any = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and data.get("status") == "ok":
                result = data.get("result")
                if isinstance(result, dict):
                    rows.append(cast("dict[str, Any]", result))
        return rows

    def _write_results(self, rows: Sequence[dict[str, Any]]) -> Path:
        parquet_path = self.out_dir / "results.parquet"
        records = [{col: row.get(col) for col in MATRIX_RESULT_COLUMNS} for row in rows]
        try:
            import pandas as pd  # pyright: ignore[reportMissingTypeStubs]

            pd.DataFrame(records).reindex(columns=list(MATRIX_RESULT_COLUMNS)).to_parquet(
                parquet_path
            )
        except ImportError:
            json_path = self.out_dir / "results.json"
            json_path.write_text(
                json.dumps(records, indent=2, sort_keys=True, default=str) + "\n",
                encoding="utf-8",
            )
            return json_path
        return parquet_path

    def _aggregate_artifacts(self, cells: Sequence[MatrixCell]) -> None:
        top_events = self.out_dir / "events.jsonl"
        top_events.write_text("", encoding="utf-8")
        top_verification = self.out_dir / "verification"
        for cell in cells:
            cdir = cell_out_dir(cell, self.out_dir)
            _append_events(cdir / "events.jsonl", top_events, cell=cell, split=self.split)
            _collect_verification(cdir, top_verification, cell.slug)

    def _write_manifest(
        self, cells: Sequence[MatrixCell], n_rows: int, results_path: Path
    ) -> None:
        status = MatrixStatus.scan(cells, self.out_dir)
        manifest = {
            "split": self.split,
            "runner_kind": self.runner_kind,
            "one_shot_final": self.one_shot_final,
            "trials": self.trials,
            "matrix": {
                "instances": list(self.matrix.instances),
                "methods": list(self.matrix.methods),
                "ablations": list(self.matrix.ablations),
                "seeds": list(self.matrix.seeds),
                "time_limits": list(self.matrix.time_limits),
            },
            "n_cells": len(cells),
            "n_rows": n_rows,
            "results": results_path.name,
            "status": status.to_dict(),
            "created_at": datetime.now(UTC).isoformat(),
        }
        (self.out_dir / "repro_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def _consolidate(self, cells: Sequence[MatrixCell]) -> Path:
        rows = self._collect_rows(cells)
        results_path = self._write_results(rows)
        self._aggregate_artifacts(cells)
        self._write_manifest(cells, len(rows), results_path)
        return results_path


# ---------------------------------------------------------------------------
# High-level helper + CLI
# ---------------------------------------------------------------------------
def run_matrix(
    *,
    out_dir: str | Path,
    split: str = "dev",
    ablations: Sequence[str] = CANONICAL_ABLATIONS,
    instance_limit: int = 2,
    seeds: Sequence[int] = (0,),
    time_limits: Sequence[float] = (5.0,),
    trials: int = 2,
    runner_kind: str = "local",
    one_shot_final: bool = False,
    memory_limit_mb: int = MEMORY_LIMIT_MB,
    registry_path: str | Path = REGISTRY_PATH,
    allow_download: bool = False,
    llm: LLMClient | None = None,
) -> Path:
    """Build a matrix over the registry-materialised ``split`` instances and run it.

    Gates the split FIRST (so a held-out split is blocked before any
    materialisation), materialises the first ``instance_limit`` instances via the
    registry-driven loader dispatch (every registered source; uncached network
    instances are declared blocked and skipped when ``allow_download`` is false),
    builds an :class:`ExperimentMatrix` over them, and runs a
    :class:`MatrixDriver`. Returns the consolidated ``results.parquet`` path (or
    the plan path for ``runner_kind="dry-run"``).
    """
    assert_can_run_split(split, registry_path=registry_path, one_shot_final=one_shot_final)
    report = materialize_split(
        split,
        one_shot_final=one_shot_final,
        registry_path=registry_path,
        allow_download=allow_download,
    )
    materialized = list(report.instances)[: max(0, int(instance_limit))]
    if not materialized:
        raise MatrixDriverError(
            f"no materialisable instances for split {split!r} "
            f"({len(report.blocked)} blocked)"
        )
    by_id = {m.instance_id: m.ir for m in materialized}
    matrix = ExperimentMatrix(
        instances=tuple(by_id),
        methods=(_MATRIX_METHOD,),
        ablations=tuple(str(a) for a in ablations),
        seeds=tuple(int(s) for s in seeds),
        time_limits=tuple(float(t) for t in time_limits),
    )
    driver = MatrixDriver(
        matrix,
        out_dir=out_dir,
        split=split,
        runner_kind=runner_kind,
        trials=trials,
        memory_limit_mb=memory_limit_mb,
        one_shot_final=one_shot_final,
        registry_path=registry_path,
        instances=by_id,
        allow_download=allow_download,
        llm=llm,
    )
    return driver.run()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="opop.experiments.driver",
        description="Run the OPOP experiment matrix (ablation sweep) on a registry split.",
    )
    parser.add_argument("--config", type=Path, default=None, help="run config (.yaml/.json)")
    parser.add_argument("--out", required=True, type=Path, help="output run directory")
    parser.add_argument("--split", default=None, help="dataset split (default: dev / config)")
    parser.add_argument("--instances", type=int, default=None, help="instance cap (first N)")
    parser.add_argument("--ablations", nargs="+", default=None, help="ablation rows to run")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="seeds")
    parser.add_argument("--time-limits", nargs="+", type=float, default=None, help="per-solve budgets")
    parser.add_argument("--trials", type=int, default=None, help="BO trial budget per loop cell")
    parser.add_argument("--runner", default="local", help="runner kind (local / dry-run)")
    parser.add_argument(
        "--one-shot-final", action="store_true", help="permit a held-out split (final eval)"
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="let registry loaders fetch uncached network instances",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: build the sweep from flags / config and run it."""
    args = _build_parser().parse_args(argv)
    config = load_config(args.config) if args.config is not None else None

    split = args.split or (config.split if config is not None else "dev")
    if args.instances is not None:
        instance_limit = args.instances
    elif config is not None and config.instance_limit is not None:
        instance_limit = config.instance_limit
    else:
        instance_limit = 2
    ablations = args.ablations or ["full_opop", "params_only", "scip_default"]
    seeds = args.seeds if args.seeds is not None else (list(config.seeds) if config is not None else [0])
    if args.time_limits is not None:
        time_limits = args.time_limits
    elif config is not None:
        time_limits = [config.budget.time_limit_sec]
    else:
        time_limits = [5.0]
    trials = args.trials if args.trials is not None else (config.budget.trials if config is not None else 2)

    path = run_matrix(
        out_dir=args.out,
        split=split,
        ablations=ablations,
        instance_limit=instance_limit,
        seeds=seeds,
        time_limits=time_limits,
        trials=trials,
        runner_kind=args.runner,
        one_shot_final=args.one_shot_final,
        allow_download=args.allow_download,
    )
    print(f"matrix driver: wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
