"""Pluggable job runners for the OPOP experiment matrix (plan task 39).

A :class:`Runner` turns a sweep (an :class:`~opop.experiments.matrix.ExperimentMatrix`
or a sequence of :class:`~opop.experiments.matrix.MatrixCell`) into :class:`Job`
records. Every runner can :meth:`Runner.plan_jobs` (a side-effect-free listing of
``(cell, command)`` jobs — the "dry-run listing") and :meth:`Runner.submit_jobs`
(the act):

* :class:`LocalRunner` — runs each cell in-process via a ``work_fn`` callable,
  sequentially, **resume-safe** (skips any cell whose ``cell_done.json`` marker
  records ``"status": "ok"``) and error-tolerant (a raising cell is recorded as
  ``"error"`` and the sweep continues).
* :class:`DryRunRunner` — :meth:`submit_jobs` simply returns the listing; it never
  executes a ``work_fn`` or writes a marker.
* :class:`SlurmRunner` / :class:`QzRunner` — cluster stubs: they satisfy the
  :class:`Runner` Protocol and support dry-run listing via :meth:`plan_jobs`, but
  :meth:`submit_jobs` raises :class:`NotImplementedError` (actual scheduler
  submission is wired in chunk 2).

:func:`runner_for` is the ``kind`` -> runner factory (``"local"`` / ``"slurm"`` /
``"qz"`` / ``"dry-run"``). This module executes NO solver itself — the per-cell
work is entirely the caller's ``work_fn``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, final, runtime_checkable

from opop.experiments.matrix import (
    ExperimentMatrix,
    MatrixCell,
    as_cells,
    cell_out_dir,
    is_cell_done,
    write_cell_marker,
)

__all__ = [
    "RECEIPT_NAME",
    "SUPPORTED_RUNNERS",
    "ClusterResource",
    "ClusterSubmitError",
    "ConfirmationRequiredError",
    "DryRunRunner",
    "Job",
    "LocalRunner",
    "QzRunner",
    "ReceiptMismatchError",
    "Runner",
    "SlurmRunner",
    "WorkFn",
    "cell_payload",
    "payload_hash",
    "runner_for",
]

#: A per-cell work function: takes a cell, returns a JSON-friendly result row.
WorkFn = Callable[[MatrixCell], dict[str, object]]

#: Recognised runner kinds (the :func:`runner_for` factory keys).
SUPPORTED_RUNNERS: tuple[str, ...] = ("local", "slurm", "qz", "dry-run")

#: Job statuses.
STATUS_PLANNED = "planned"
STATUS_DRY_RUN = "dry-run"
STATUS_OK = "ok"
STATUS_ERROR = "error"
STATUS_SKIPPED = "skipped"

#: Per-cell cluster submission receipt file name (under the cell's output dir).
RECEIPT_NAME = "submission_receipt.json"


@dataclass(frozen=True, slots=True)
class ClusterResource:
    """The scheduler resources one cluster job requests.

    Attributes:
        partition: Scheduler partition / account label.
        gpu_type: GPU model requested (``""`` = CPU-only).
        n_gpus: Number of GPUs requested.
        time_limit_min: Wall-clock limit in minutes.
        mem_mb: Memory ceiling in MiB.
    """

    partition: str = "cpu"
    gpu_type: str = ""
    n_gpus: int = 0
    time_limit_min: int = 60
    mem_mb: int = 4096

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping of the resource request."""
        return {
            "partition": self.partition,
            "gpu_type": self.gpu_type,
            "n_gpus": int(self.n_gpus),
            "time_limit_min": int(self.time_limit_min),
            "mem_mb": int(self.mem_mb),
        }


#: GPU models this runner must NEVER auto-submit (they require explicit manual
#: action outside the harness — an accidental H100/H200 job is a cost incident).
_FORBIDDEN_AUTO_GPU: frozenset[str] = frozenset({"h100", "h200"})


class ClusterSubmitError(RuntimeError):
    """Raised when a cluster submission cannot proceed (resource / backend)."""


class ConfirmationRequiredError(ClusterSubmitError):
    """Raised when a real submission lacks the exact typed confirmation token."""


class ReceiptMismatchError(ClusterSubmitError):
    """Raised when a collected result's payload hash does not match its receipt."""


def cell_payload(cell: MatrixCell, resource: ClusterResource, kind: str) -> dict[str, Any]:
    """Return the immutable, deterministic submission payload for one cell."""
    return {
        "runner_kind": kind,
        "cell": cell.to_dict(),
        "resource": resource.to_dict(),
    }


def payload_hash(payload: Mapping[str, Any]) -> str:
    """Return the canonical SHA-256 of ``payload`` (sorted, compact JSON)."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Job:
    """One runner job: a cell paired with its command/tag and outcome status.

    Attributes:
        cell: The :class:`~opop.experiments.matrix.MatrixCell` this job runs.
        command: The command or tag that would run / did run the cell.
        runner_kind: The runner that produced the job (``local`` / ``slurm`` / …).
        status: ``planned`` / ``dry-run`` / ``ok`` / ``error`` / ``skipped``.
        detail: Optional human-readable note (e.g. an error message).
    """

    cell: MatrixCell
    command: str
    runner_kind: str
    status: str = STATUS_PLANNED
    detail: str = ""

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly mapping of this job."""
        return {
            "cell": self.cell.to_dict(),
            "command": self.command,
            "runner_kind": self.runner_kind,
            "status": self.status,
            "detail": self.detail,
        }


def _command_for(kind: str, cell: MatrixCell) -> str:
    """Return the command/tag a ``kind`` runner would use for ``cell``.

    A descriptive tag keyed on the cell slug; chunk 2 materialises the concrete
    submission command (``sbatch`` / ``qz train``) for the cluster runners.
    """
    return f"{kind}:{cell.slug}"


@runtime_checkable
class Runner(Protocol):
    """Contract every job runner satisfies.

    ``plan_jobs`` is a pure listing (no execution, no I/O); ``submit_jobs`` is the
    act — executing (local), listing (dry-run), or submitting (cluster). Cells may
    be passed as an :class:`~opop.experiments.matrix.ExperimentMatrix` or an
    already-expanded sequence.
    """

    kind: str

    def plan_jobs(self, cells: ExperimentMatrix | Sequence[MatrixCell]) -> list[Job]:
        """Return the ``(cell, command)`` job listing without side effects."""
        ...

    def submit_jobs(
        self,
        cells: ExperimentMatrix | Sequence[MatrixCell],
        *,
        work_fn: WorkFn | None = None,
        out_dir: str | Path | None = None,
    ) -> list[Job]:
        """Act on the cells (execute / list / submit) and return the jobs."""
        ...


@final
class LocalRunner:
    """Run each cell in-process, sequentially, resume-safe and error-tolerant."""

    kind: str = "local"

    def plan_jobs(self, cells: ExperimentMatrix | Sequence[MatrixCell]) -> list[Job]:
        """List the local jobs without executing any ``work_fn``."""
        return [
            Job(cell, _command_for(self.kind, cell), self.kind, status=STATUS_PLANNED)
            for cell in as_cells(cells)
        ]

    def submit_jobs(
        self,
        cells: ExperimentMatrix | Sequence[MatrixCell],
        *,
        work_fn: WorkFn | None = None,
        out_dir: str | Path | None = None,
    ) -> list[Job]:
        """Run every cell via ``work_fn`` sequentially; skip completed cells.

        A cell with an ``ok`` ``cell_done.json`` marker (under ``out_dir``) is
        skipped. A cell whose ``work_fn`` raises is recorded as ``error`` (marker
        written when ``out_dir`` is given) and the sweep continues. Requires
        ``work_fn`` (the local runner executes the work itself).

        Raises:
            ValueError: If ``work_fn`` is ``None``.
        """
        if work_fn is None:
            raise ValueError("LocalRunner.submit_jobs requires a work_fn to execute each cell")

        jobs: list[Job] = []
        for cell in as_cells(cells):
            command = _command_for(self.kind, cell)
            if out_dir is not None and is_cell_done(cell, out_dir):
                jobs.append(
                    Job(cell, command, self.kind, status=STATUS_SKIPPED, detail="cell_done.json ok")
                )
                continue
            try:
                result = dict(work_fn(cell))
            except Exception as exc:  # noqa: BLE001 (record + continue; one bad cell never aborts the sweep)
                detail = f"{type(exc).__name__}: {exc}"
                if out_dir is not None:
                    write_cell_marker(cell, out_dir, status=STATUS_ERROR, error=detail, runner=self.kind)
                jobs.append(Job(cell, command, self.kind, status=STATUS_ERROR, detail=detail))
                continue
            if out_dir is not None:
                write_cell_marker(cell, out_dir, status=STATUS_OK, result=result, runner=self.kind)
            jobs.append(Job(cell, command, self.kind, status=STATUS_OK))
        return jobs


@final
class DryRunRunner:
    """List the sweep's jobs without executing or submitting anything."""

    kind: str = "dry-run"

    def plan_jobs(self, cells: ExperimentMatrix | Sequence[MatrixCell]) -> list[Job]:
        """Return the ``(cell, command)`` listing for every cell."""
        return [
            Job(cell, _command_for(self.kind, cell), self.kind, status=STATUS_DRY_RUN)
            for cell in as_cells(cells)
        ]

    def submit_jobs(
        self,
        cells: ExperimentMatrix | Sequence[MatrixCell],
        *,
        work_fn: WorkFn | None = None,
        out_dir: str | Path | None = None,
    ) -> list[Job]:
        """Return the dry-run listing; never executes ``work_fn`` or writes I/O."""
        del work_fn, out_dir
        return self.plan_jobs(cells)


class _ClusterRunner:
    """Functional cluster runner: deterministic payloads, gated real submission.

    Every cell maps to an immutable :func:`cell_payload` whose canonical
    :func:`payload_hash` rides along in the dry-run listing, the submission
    receipt, and the result-collection check — so a stale or forged result is
    rejected the moment its hash no longer matches. Real submission (no injected
    ``scheduler``) is refused without the EXACT typed confirmation token
    (:meth:`expected_confirmation`), and a forbidden GPU type is never
    auto-submitted. An injected ``scheduler`` (a ``payload -> job_id`` callable)
    is the fake/test backend that actually records submissions.
    """

    kind: str = "cluster"
    _command_prefix: str = "submit"

    def __init__(
        self,
        *,
        resource: ClusterResource | None = None,
        scheduler: Callable[[dict[str, Any]], str] | None = None,
    ) -> None:
        self.resource = resource if resource is not None else ClusterResource()
        self.scheduler = scheduler

    def _command(self, cell: MatrixCell) -> str:
        return f"{self._command_prefix} {cell.slug}"

    def _validate_resource(self) -> None:
        gpu = self.resource.gpu_type.strip().lower()
        if gpu in _FORBIDDEN_AUTO_GPU:
            raise ClusterSubmitError(
                f"refusing to auto-submit GPU type {self.resource.gpu_type!r}; "
                + "H100/H200 runs require explicit manual action outside this runner"
            )

    def expected_confirmation(self, cells: ExperimentMatrix | Sequence[MatrixCell]) -> str:
        """Return the exact typed confirmation token for a real submission."""
        payloads = {
            cell.slug: cell_payload(cell, self.resource, self.kind) for cell in as_cells(cells)
        }
        aggregate = payload_hash({slug: payloads[slug] for slug in sorted(payloads)})
        return f"SUBMIT {self.kind} {aggregate}"

    def plan_jobs(self, cells: ExperimentMatrix | Sequence[MatrixCell]) -> list[Job]:
        """List the submission jobs with their deterministic payload hashes."""
        jobs: list[Job] = []
        for cell in as_cells(cells):
            digest = payload_hash(cell_payload(cell, self.resource, self.kind))
            jobs.append(
                Job(cell, self._command(cell), self.kind, STATUS_PLANNED, detail=f"sha256:{digest}")
            )
        return jobs

    @staticmethod
    def _receipt_path(cell: MatrixCell, out_dir: str | Path) -> Path:
        return cell_out_dir(cell, out_dir) / RECEIPT_NAME

    def submit_jobs(
        self,
        cells: ExperimentMatrix | Sequence[MatrixCell],
        *,
        work_fn: WorkFn | None = None,
        out_dir: str | Path | None = None,
        confirmation: str | None = None,
    ) -> list[Job]:
        """Submit every cell (or skip already-receipted cells on resume).

        Real submission (no injected ``scheduler``) requires ``confirmation`` to
        equal :meth:`expected_confirmation` exactly; a forbidden GPU type is
        refused before anything is submitted. With an injected ``scheduler`` the
        payloads are handed to it and a per-cell receipt is written under
        ``out_dir``.
        """
        del work_fn
        self._validate_resource()
        cell_list = as_cells(cells)
        scheduler = self.scheduler
        if scheduler is None and confirmation != self.expected_confirmation(cell_list):
            raise ConfirmationRequiredError(
                f"{type(self).__name__} real submission requires the exact typed "
                f"confirmation {self.expected_confirmation(cell_list)!r}"
            )
        jobs: list[Job] = []
        for cell in cell_list:
            receipt_path = self._receipt_path(cell, out_dir) if out_dir is not None else None
            if receipt_path is not None and receipt_path.is_file():
                jobs.append(
                    Job(cell, self._command(cell), self.kind, STATUS_SKIPPED, "receipt exists (resume)")
                )
                continue
            payload = cell_payload(cell, self.resource, self.kind)
            digest = payload_hash(payload)
            if scheduler is None:
                raise ClusterSubmitError(
                    "no real scheduler backend is configured in this environment; "
                    "inject a scheduler callable to submit"
                )
            job_id = scheduler(payload)
            if receipt_path is not None:
                receipt_path.parent.mkdir(parents=True, exist_ok=True)
                receipt_path.write_text(
                    json.dumps(
                        {
                            "cell_slug": cell.slug,
                            "payload_sha256": digest,
                            "job_id": str(job_id),
                            "runner_kind": self.kind,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            jobs.append(
                Job(cell, self._command(cell), self.kind, STATUS_OK, f"job_id={job_id} sha256:{digest}")
            )
        return jobs

    def collect_results(
        self, results: Mapping[str, Mapping[str, Any]], *, out_dir: str | Path
    ) -> list[dict[str, Any]]:
        """Match collected ``results`` against their receipts; reject any mismatch.

        ``results`` maps ``cell.slug`` to ``{"payload_sha256": ..., "row": ...}``.
        A result whose ``payload_sha256`` does not equal its receipt's (or with no
        receipt) is refused as stale / forged.
        """
        collected: list[dict[str, Any]] = []
        for slug, entry in results.items():
            receipt_path = Path(out_dir) / "cells" / slug / RECEIPT_NAME
            if not receipt_path.is_file():
                raise ReceiptMismatchError(f"{slug}: no submission receipt at {receipt_path}")
            receipt: Any = json.loads(receipt_path.read_text(encoding="utf-8"))
            recorded = receipt.get("payload_sha256") if isinstance(receipt, dict) else None
            provided = str(entry.get("payload_sha256", ""))
            if provided != recorded:
                raise ReceiptMismatchError(
                    f"{slug}: result payload_sha256 {provided!r} != receipt {recorded!r} "
                    "(stale or forged result)"
                )
            row = entry.get("row")
            collected.append(dict(row) if isinstance(row, Mapping) else {})
        return collected


@final
class SlurmRunner(_ClusterRunner):
    """Slurm cluster runner (deterministic ``sbatch`` payloads, gated submission)."""

    kind: str = "slurm"
    _command_prefix: str = "sbatch"


@final
class QzRunner(_ClusterRunner):
    """Inspire/SII ``qz`` cluster runner (deterministic payloads, gated submission)."""

    kind: str = "qz"
    _command_prefix: str = "qz submit"


def runner_for(
    kind: str,
    *,
    resource: ClusterResource | None = None,
    scheduler: Callable[[dict[str, Any]], str] | None = None,
) -> Runner:
    """Return a fresh :class:`Runner` for ``kind``.

    Args:
        kind: One of :data:`SUPPORTED_RUNNERS` (``local`` / ``slurm`` / ``qz`` /
            ``dry-run``).
        resource: Cluster resource request (cluster runners only).
        scheduler: Injectable ``payload -> job_id`` backend (cluster runners;
            ``None`` = real submission, which requires typed confirmation).

    Raises:
        ValueError: If ``kind`` is not a recognised runner kind.
    """
    if kind == "local":
        return LocalRunner()
    if kind == "dry-run":
        return DryRunRunner()
    if kind == "slurm":
        return SlurmRunner(resource=resource, scheduler=scheduler)
    if kind == "qz":
        return QzRunner(resource=resource, scheduler=scheduler)
    raise ValueError(f"unknown runner kind {kind!r}; supported: {list(SUPPORTED_RUNNERS)}")
