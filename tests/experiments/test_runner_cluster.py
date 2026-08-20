"""Tests for the functional Slurm/Qz matrix runners (plan task 22).

Offline coverage of the cluster runners' scientific-integrity contract:
deterministic per-cell payloads + dry-run hashing, a forbidden-GPU auto-submit
refusal, an exact typed-confirmation gate for real submission, a fake-scheduler
submit/resume roundtrip with receipts, and result collection that rejects a
stale / forged (payload-hash-mismatched) result.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from opop.experiments.matrix import ExperimentMatrix
from opop.experiments.runner import (
    ClusterResource,
    ClusterSubmitError,
    ConfirmationRequiredError,
    QzRunner,
    ReceiptMismatchError,
    SlurmRunner,
    cell_payload,
    payload_hash,
)


def _matrix() -> ExperimentMatrix:
    return ExperimentMatrix(
        instances=("inst0", "inst1"),
        methods=("matrix",),
        ablations=("scip_default",),
        seeds=(0,),
        time_limits=(5.0,),
    )


class _FakeScheduler:
    """A test scheduler: records submitted payloads, returns deterministic job ids."""

    def __init__(self) -> None:
        self.submitted: list[dict] = []

    def __call__(self, payload: dict) -> str:
        self.submitted.append(payload)
        return f"job-{len(self.submitted)}"


# ---------------------------------------------------------------------------
# Deterministic payloads + dry-run hashing
# ---------------------------------------------------------------------------
def test_payload_is_deterministic() -> None:
    cell = _matrix().expand()[0]
    resource = ClusterResource(partition="cpu")
    a = cell_payload(cell, resource, "slurm")
    b = cell_payload(cell, resource, "slurm")
    assert a == b
    assert payload_hash(a) == payload_hash(b)
    assert a["cell"]["instance_id"] == "inst0"
    assert a["resource"]["partition"] == "cpu"


def test_plan_jobs_dry_run_is_deterministic() -> None:
    runner = SlurmRunner(resource=ClusterResource(partition="cpu"))
    first = [j.to_dict() for j in runner.plan_jobs(_matrix())]
    second = [j.to_dict() for j in runner.plan_jobs(_matrix())]
    assert first == second
    assert len(first) == 2
    assert all(j["command"].startswith("sbatch") for j in first)
    assert all(j["detail"].startswith("sha256:") for j in first)


def test_qz_plan_jobs_uses_qz_command() -> None:
    runner = QzRunner(resource=ClusterResource(partition="gpu"))
    jobs = runner.plan_jobs(_matrix())
    assert all(j.command.startswith("qz") for j in jobs)


# ---------------------------------------------------------------------------
# Resource validation: never auto-submit H100/H200
# ---------------------------------------------------------------------------
def test_forbidden_gpu_auto_submit_refused() -> None:
    runner = SlurmRunner(
        resource=ClusterResource(partition="gpu", gpu_type="h100", n_gpus=1),
        scheduler=_FakeScheduler(),
    )
    with pytest.raises(ClusterSubmitError, match="[Hh]100"):
        runner.submit_jobs(_matrix())


# ---------------------------------------------------------------------------
# Real submission requires the exact typed confirmation
# ---------------------------------------------------------------------------
def test_real_submission_requires_confirmation() -> None:
    runner = SlurmRunner(resource=ClusterResource(partition="cpu"))
    with pytest.raises(ConfirmationRequiredError):
        runner.submit_jobs(_matrix())  # no scheduler, no confirmation


def test_real_submission_wrong_confirmation_refused() -> None:
    runner = SlurmRunner(resource=ClusterResource(partition="cpu"))
    with pytest.raises(ConfirmationRequiredError):
        runner.submit_jobs(_matrix(), confirmation="SUBMIT slurm not-the-right-token")


# ---------------------------------------------------------------------------
# Fake-scheduler submit / resume roundtrip with receipts
# ---------------------------------------------------------------------------
def test_fake_scheduler_roundtrip_and_resume(tmp_path: Path) -> None:
    scheduler = _FakeScheduler()
    runner = SlurmRunner(resource=ClusterResource(partition="cpu"), scheduler=scheduler)
    matrix = _matrix()

    jobs = runner.submit_jobs(matrix, out_dir=tmp_path)
    assert len(jobs) == 2
    assert all(j.status == "ok" for j in jobs)
    assert len(scheduler.submitted) == 2
    # A submission receipt was written per cell.
    for cell in matrix.expand():
        receipt = tmp_path / "cells" / cell.slug / "submission_receipt.json"
        assert receipt.is_file()

    # Resume: re-submitting skips the already-receipted cells (no new submissions).
    scheduler2 = _FakeScheduler()
    runner2 = SlurmRunner(resource=ClusterResource(partition="cpu"), scheduler=scheduler2)
    jobs2 = runner2.submit_jobs(matrix, out_dir=tmp_path)
    assert all(j.status == "skipped" for j in jobs2)
    assert scheduler2.submitted == []


# ---------------------------------------------------------------------------
# Result collection rejects a forged / stale result
# ---------------------------------------------------------------------------
def test_collect_results_rejects_payload_mismatch(tmp_path: Path) -> None:
    scheduler = _FakeScheduler()
    runner = SlurmRunner(resource=ClusterResource(partition="cpu"), scheduler=scheduler)
    matrix = _matrix()
    runner.submit_jobs(matrix, out_dir=tmp_path)

    cells = matrix.expand()
    good_hash = payload_hash(cell_payload(cells[0], runner.resource, runner.kind))
    results = {
        cells[0].slug: {"payload_sha256": "forged-" + "0" * 57, "row": {"instance_id": "inst0"}},
    }
    with pytest.raises(ReceiptMismatchError):
        runner.collect_results(results, out_dir=tmp_path)

    collected = runner.collect_results(
        {cells[0].slug: {"payload_sha256": good_hash, "row": {"instance_id": "inst0"}}},
        out_dir=tmp_path,
    )
    assert collected == [{"instance_id": "inst0"}]
