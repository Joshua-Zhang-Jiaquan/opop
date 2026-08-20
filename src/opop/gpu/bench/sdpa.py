from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Final

from .sdpa_capability import (
    AtomicResultSink,
    CampaignToken,
    ExternalEvaluatorPermission,
    FinalEvaluatorLaunch,
    FinalEvaluatorLaunchRequest,
    SinkReceipt,
    consume_sink_capability,
    launch_final_evaluator,
    read_sink_receipt,
    write_final_result,
)
from .sdpa_authorization import IsolationProof, PermissionState
from .sdpa_freeze import ArtifactInputs, FinalProtocolError, FreezeProof, freeze_portfolio, validate_freeze_proof
from .sdpa_vault import BASELINE_BUILD_ID, FINAL_CASE_COUNT, ExternalVault, VaultCase, public_final_cases
from .stats import bootstrap_summary

WARMUP_COUNT: Final = 10
PAIR_COUNT: Final = 50


@dataclass(frozen=True, slots=True)
class FinalRow:
    case_id: str
    warmups: int
    pairs: int
    score: float


@dataclass(frozen=True, slots=True)
class FinalReport:
    state: PermissionState
    rows: tuple[FinalRow, ...]
    score: float
    lower_confidence_bound: float
    raw_vault_sha256: str | None
    promotion_feedback: None = None

    @property
    def completed(self) -> bool:
        return self.state is PermissionState.AVAILABLE and len(self.rows) == FINAL_CASE_COUNT and self.score > 0.0

    @property
    def awaiting_external_evaluator_inputs(self) -> bool:
        return self.state is PermissionState.AWAITING_EXTERNAL_EVALUATOR_INPUTS


@dataclass(frozen=True, slots=True)
class FinalEvaluation:
    artifacts: ArtifactInputs
    proof: FreezeProof
    token: CampaignToken
    permission: ExternalEvaluatorPermission
    vault: ExternalVault
    sink: AtomicResultSink


def _rows(cases: tuple[VaultCase, ...]) -> tuple[FinalRow, ...] | None:
    if any(case.failure is not None or not case.generated_fp32 or not case.baseline_fp32 for case in cases):
        return None
    summary = bootstrap_summary(tuple(case.pairs for case in cases), seed=0)
    if not all(value > 0.0 for value in (summary.point_estimate, summary.lower_confidence_bound)):
        return None
    return tuple(FinalRow(case.case_id, case.warmups, len(case.pairs), summary.point_estimate) for case in cases)


def _report_bytes(report: FinalReport) -> bytes:
    return (
        json.dumps(
            {
                "lcb": report.lower_confidence_bound,
                "raw_vault_sha256": report.raw_vault_sha256,
                "rows": [{"case_id": row.case_id, "pairs": row.pairs, "score": row.score, "warmups": row.warmups} for row in report.rows],
                "score": report.score,
                "state": report.state.value,
            },
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("ascii")


def evaluate_final(evaluation: FinalEvaluation) -> FinalReport:
    if evaluation.permission.state is PermissionState.AWAITING_EXTERNAL_EVALUATOR_INPUTS:
        return FinalReport(PermissionState.AWAITING_EXTERNAL_EVALUATOR_INPUTS, (), 0.0, 0.0, None)
    if not isinstance(evaluation.vault, ExternalVault) or not isinstance(evaluation.sink, AtomicResultSink):
        raise FinalProtocolError("evaluator requires owned external capabilities")
    consume_sink_capability(evaluation)
    validate_freeze_proof(evaluation.proof, evaluation.artifacts)
    evaluation.token.consume()
    vault = evaluation.vault.consume(evaluation.proof)
    rows = _rows(vault.cases)
    if rows is None:
        report = FinalReport(PermissionState.AVAILABLE, (), 0.0, 0.0, vault.raw_sha256)
    else:
        report = FinalReport(PermissionState.AVAILABLE, rows, rows[0].score, bootstrap_summary(tuple(case.pairs for case in vault.cases), seed=0).lower_confidence_bound, vault.raw_sha256)
    write_final_result(evaluation.sink, _report_bytes(report))
    return report


def replay_functional(raw: bytes, proof: FreezeProof, artifacts: ArtifactInputs) -> FinalReport:
    validate_freeze_proof(proof, artifacts)
    vault = ExternalVault(raw).consume(proof)
    rows = _rows(vault.cases)
    if rows is None:
        return FinalReport(PermissionState.AVAILABLE, (), 0.0, 0.0, vault.raw_sha256)
    summary = bootstrap_summary(tuple(case.pairs for case in vault.cases), seed=0)
    return FinalReport(PermissionState.AVAILABLE, rows, summary.point_estimate, summary.lower_confidence_bound, vault.raw_sha256)


__all__ = (
    "ArtifactInputs", "AtomicResultSink", "BASELINE_BUILD_ID", "CampaignToken", "ExternalEvaluatorPermission",
    "ExternalVault", "FINAL_CASE_COUNT", "FinalEvaluation", "FinalEvaluatorLaunch", "FinalEvaluatorLaunchRequest", "FinalProtocolError", "FinalReport", "FinalRow",
    "FreezeProof", "IsolationProof", "PAIR_COUNT", "PermissionState", "SinkReceipt", "WARMUP_COUNT",
    "evaluate_final", "freeze_portfolio", "launch_final_evaluator", "public_final_cases", "read_sink_receipt",
    "replay_functional",
)


if __name__ == "__main__":
    from .sdpa_cli import main

    raise SystemExit(main())
