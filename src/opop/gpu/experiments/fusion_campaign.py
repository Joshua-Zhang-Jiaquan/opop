"""Fusion analytical campaign (plan todo 16).

Roofline-driven fuse-or-not + schedule decisions over the fusion suite's
TUNING split (the held-out split is untouched until the GPU-gated A/B, todo
17). For every tuning case the campaign compares the fused roofline time
(1 kernel, fused traffic) against the eager roofline time (N kernels, eager
traffic with materialized intermediates) and decides fuse-or-not; SDPA
flagship cases additionally pick the wave-optimal block_m. Each decision is
journaled (canonical JSONL) and strictly replayed; the campaign summary is
sealed by SHA-256.

Evidence tier: T2 analytical (preregistration claim-tier cap). The decisions
are roofline estimates — the fuse-or-not VERDICT with real timing is todo 17
(GPU-gated), and this campaign never claims a measured speedup.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from math import ceil
from pathlib import Path
from typing import Final

from opop.gpu.contracts import DType
from opop.gpu.evaluator import NUM_SMS_SM89
from opop.gpu.frontends import EpilogueProblem, LacesRwkv7Problem, SdpaProblem
from opop.gpu.search.roofline import (
    SM89_SPEC,
    epilogue_flops,
    roofline_cost,
    rwkv7_flops,
    sdpa_forward_flops,
)

from . import fusion_suite

__all__ = [
    "DECISION_EAGER",
    "DECISION_FUSE",
    "FUSION_CAMPAIGN_SCHEMA",
    "FusionCampaignError",
    "FusionDecision",
    "decide_case",
    "eager_roofline_seconds",
    "fused_roofline_seconds",
    "replay_fusion_campaign",
    "run_fusion_campaign",
    "schedule_block_m_for",
    "seal_fusion_campaign_summary",
]

FUSION_CAMPAIGN_SCHEMA: Final = "opop-gpu-fa.fusion-campaign.v1"

DECISION_FUSE: Final = "fuse"
DECISION_EAGER: Final = "eager"

_BLOCK_M_CHOICES: Final[tuple[int, ...]] = (16, 32, 64, 128)


class FusionCampaignError(ValueError):
    """Raised when the fusion campaign or its replay fails integrity checks."""


@dataclass(frozen=True, slots=True)
class FusionDecision:
    """One roofline-driven fuse-or-not decision for one tuning case."""

    case_id: str
    chain: str
    fused_kernel_count: int
    eager_kernel_count: int
    fused_roofline_seconds: float
    eager_roofline_seconds: float
    analytical_speedup: float
    decision: str
    schedule_block_m: int | None


def _chain_flops(case: fusion_suite.FusionCase) -> float:
    problem = case.problem
    if isinstance(problem, SdpaProblem):
        return sdpa_forward_flops(problem)
    if isinstance(problem, EpilogueProblem):
        return epilogue_flops(problem)
    if isinstance(problem, LacesRwkv7Problem):
        return rwkv7_flops(problem)
    raise FusionCampaignError(f"unknown fusion chain problem for case {case.case_id}")


def _dtype(case: fusion_suite.FusionCase) -> DType:
    return case.problem.dtype


def fused_roofline_seconds(case: fusion_suite.FusionCase) -> float:
    """Analytical fused time: one kernel, fused traffic (roofline bound + launch)."""
    cost = roofline_cost(
        _chain_flops(case), fusion_suite.fused_bytes_for(case), 1, _dtype(case), SM89_SPEC
    )
    return cost.roofline_seconds


def eager_roofline_seconds(case: fusion_suite.FusionCase) -> float:
    """Analytical eager time: one kernel per op, eager traffic with materialized
    intermediates (roofline bound + per-kernel launch overhead)."""
    plan = fusion_suite.eager_plan_for(case)
    cost = roofline_cost(
        _chain_flops(case),
        fusion_suite.eager_bytes_for(case),
        plan.kernel_count,
        _dtype(case),
        SM89_SPEC,
    )
    return cost.roofline_seconds


def schedule_block_m_for(case: fusion_suite.FusionCase) -> int | None:
    """Wave-optimal block_m for SDPA flagship cases (None for the other chains).

    Grid = ceil(Q/block_m) * batch * query_heads blocks over NUM_SMS_SM89 SMs;
    the chosen block_m minimizes fused roofline time + wave overhead.
    """
    problem = case.problem
    if not isinstance(problem, SdpaProblem):
        return None
    fused = fused_roofline_seconds(case)
    best_block_m: int | None = None
    best_time = float("inf")
    for block_m in _BLOCK_M_CHOICES:
        blocks = ceil(problem.query_length / block_m) * problem.batch * problem.query_heads
        waves = ceil(blocks / NUM_SMS_SM89)
        time = fused + waves * SM89_SPEC.launch_overhead_seconds
        if time < best_time:
            best_block_m, best_time = block_m, time
    return best_block_m


def decide_case(case: fusion_suite.FusionCase) -> FusionDecision:
    """Roofline-driven fuse-or-not decision for one case (deterministic)."""
    fused = fused_roofline_seconds(case)
    eager = eager_roofline_seconds(case)
    plan = fusion_suite.eager_plan_for(case)
    decision = DECISION_FUSE if fused < eager else DECISION_EAGER
    return FusionDecision(
        case.case_id,
        case.chain,
        1,
        plan.kernel_count,
        fused,
        eager,
        eager / fused,
        decision,
        schedule_block_m_for(case),
    )


def _canonical_line(decision: FusionDecision) -> bytes:
    return (
        json.dumps(asdict(decision), allow_nan=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def run_fusion_campaign(journal_path: Path) -> tuple[FusionDecision, ...]:
    """Decide every tuning case and journal the decisions (canonical JSONL)."""
    if journal_path.exists():
        raise FusionCampaignError(f"fusion campaign journal must be fresh: {journal_path}")
    tuning = tuple(
        case for case in fusion_suite.fusion_cases() if case.split == fusion_suite.SPLIT_TUNING
    )
    if not tuning:
        raise FusionCampaignError("fusion campaign requires tuning cases")
    decisions = tuple(decide_case(case) for case in tuning)
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    with journal_path.open("wb") as stream:
        for decision in decisions:
            stream.write(_canonical_line(decision))
    return decisions


def replay_fusion_campaign(journal_path: Path) -> tuple[FusionDecision, ...]:
    """Strict replay: recompute every decision and require byte-identical lines."""
    if not journal_path.is_file():
        raise FusionCampaignError(f"fusion campaign journal is missing: {journal_path}")
    recorded = journal_path.read_bytes().splitlines(keepends=True)
    tuning = tuple(
        case for case in fusion_suite.fusion_cases() if case.split == fusion_suite.SPLIT_TUNING
    )
    if len(recorded) != len(tuning):
        raise FusionCampaignError(
            f"fusion campaign journal has {len(recorded)} lines for {len(tuning)} cases"
        )
    decisions: list[FusionDecision] = []
    for case, line in zip(tuning, recorded, strict=True):
        decision = decide_case(case)
        if _canonical_line(decision) != line:
            raise FusionCampaignError(f"fusion campaign replay drifted at {case.case_id}")
        decisions.append(decision)
    return tuple(decisions)


def seal_fusion_campaign_summary(
    decisions: tuple[FusionDecision, ...], suite_hash: str
) -> tuple[dict[str, object], str]:
    """Sealed T2 summary: decisions + suite binding (no performance claim)."""
    if not decisions:
        raise FusionCampaignError("cannot seal an empty fusion campaign")
    summary: dict[str, object] = {
        "schema": FUSION_CAMPAIGN_SCHEMA,
        "evidence_tier": "T2 analytical (roofline-driven decisions, no measured timing)",
        "suite_hash": suite_hash,
        "case_count": len(decisions),
        "fuse_count": sum(1 for decision in decisions if decision.decision == DECISION_FUSE),
        "eager_count": sum(1 for decision in decisions if decision.decision == DECISION_EAGER),
        "decisions": [asdict(decision) for decision in decisions],
    }
    payload = (
        json.dumps(summary, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    return summary, hashlib.sha256(payload).hexdigest()
