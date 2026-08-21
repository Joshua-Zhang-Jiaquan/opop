"""FA analytical search campaign (plan todo 12).

Runs the pre-registered analytical search campaign for the flash-attention
generation direction: :func:`opop.gpu.search.loop.run_search` driven by the
:class:`~opop.gpu.evaluator.AnalyticalScheduleEvaluator` (real emit->static
STATIC stage, analytically degraded GPU stages, roofline score), across the
acquisition ablations EI / UCB / RANDOM / ANALYTICAL_ONLY and the
pre-registered seeds, each campaign journaled and strictly replayed.

Evidence tier: T2/T3 analytical protocol evidence (preregistration claim-tier
cap). No GPU timing is performed; scores are roofline-derived analytical
estimates and can NEVER back a performance claim.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

from opop.gpu.artifacts import ArtifactKind, ArtifactStore
from opop.gpu.contracts import DType, EnvironmentManifest, SuiteManifest
from opop.gpu.evaluator import AnalyticalScheduleEvaluator
from opop.gpu.frontends import SdpaPhase, SdpaProblem
from opop.gpu.search.analytical import DeterministicAnalyticalAdapter
from opop.gpu.search.domain import (
    Architecture,
    CandidateParameters,
    OperationFamily,
    SearchBudget,
    SearchSuite,
)
from opop.gpu.search.identity import CampaignContext, SearchContext
from opop.gpu.search.journal import CampaignJournal
from opop.gpu.search.loop import SearchArtifacts, SearchConfig, run_search
from opop.gpu.search.mutation import RegisteredRewrite, RewriteKind, mixed_rewrites
from opop.gpu.search.replay import CampaignReplayRequest, replay_search
from opop.gpu.search.surrogate import AblationMode, AcquisitionKind, AcquisitionParameters

from . import fa_split, preregistration

__all__ = [
    "ABLATION_ANALYTICAL_ONLY",
    "ABLATION_EI",
    "ABLATION_RANDOM",
    "ABLATION_UCB",
    "FA_ABLATIONS",
    "FA_AVAILABLE_VRAM_BYTES",
    "FaCampaignOutcome",
    "FaSearchError",
    "fa_acquisition",
    "fa_campaign_summary",
    "fa_campaign_summary_hash",
    "flagship_problem",
    "run_fa_campaign",
    "run_fa_campaigns",
]

FA_SEARCH_SCHEMA: Final = "opop-gpu-fa.search.v1"

#: RTX 4090 (sm89) memory: the sole preregistered architecture.
FA_AVAILABLE_VRAM_BYTES: Final[int] = 24 * 1024**3

ABLATION_EI: Final = "ei"
ABLATION_UCB: Final = "ucb"
ABLATION_RANDOM: Final = "random"
ABLATION_ANALYTICAL_ONLY: Final = "analytical_only"
FA_ABLATIONS: Final[tuple[str, ...]] = (
    ABLATION_EI,
    ABLATION_UCB,
    ABLATION_RANDOM,
    ABLATION_ANALYTICAL_ONLY,
)


class FaSearchError(ValueError):
    """Raised when the FA analytical campaign fails its integrity checks."""


def fa_acquisition(ablation: str, seed: int) -> AcquisitionParameters:
    if ablation == ABLATION_EI:
        return AcquisitionParameters(AcquisitionKind.EI, seed=seed, mode=AblationMode.HYBRID)
    if ablation == ABLATION_UCB:
        return AcquisitionParameters(AcquisitionKind.UCB, seed=seed, mode=AblationMode.HYBRID)
    if ablation == ABLATION_RANDOM:
        return AcquisitionParameters(AcquisitionKind.RANDOM, seed=seed, mode=AblationMode.HYBRID)
    if ablation == ABLATION_ANALYTICAL_ONLY:
        return AcquisitionParameters(
            AcquisitionKind.ANALYTICAL, seed=seed, mode=AblationMode.ANALYTICAL_ONLY
        )
    raise FaSearchError(f"unknown FA acquisition ablation: {ablation}")


def flagship_problem() -> SdpaProblem:
    """The FA flagship shape (a tuning-suite axis point): GQA causal forward."""
    return SdpaProblem(1, 1024, 1024, 16, 4, 128, DType.FP16, True, SdpaPhase.FORWARD)


def fa_roots() -> tuple[CandidateParameters, ...]:
    return (
        CandidateParameters("fa-root-small", 32, 32, 2),
        CandidateParameters("fa-root-mid", 64, 32, 2),
        CandidateParameters("fa-root-wide", 32, 64, 3),
    )


def fa_rewrites() -> tuple[RegisteredRewrite, ...]:
    return tuple(
        rewrite for kind in RewriteKind for rewrite in mixed_rewrites(kind)
    )


@dataclass(frozen=True, slots=True)
class FaCampaignOutcome:
    ablation: str
    seed: int
    stop_reason: str
    proposals: int
    compiles: int
    micro: int
    representative: int
    full_evaluations: int
    gpu_seconds: float
    incumbent_id: str | None
    incumbent_score: float | None
    replay_digest: str
    journal_sha256: str


def run_fa_campaign(
    ablation: str,
    seed: int,
    root: Path,
    problem: SdpaProblem,
    environment: EnvironmentManifest,
    suite: SuiteManifest,
    split: fa_split.SplitManifest,
) -> FaCampaignOutcome:
    """Run one ablation x seed campaign with journal + strict replay."""
    store = ArtifactStore(root / "objects")
    context = SearchContext(
        *(
            store.add(ArtifactKind.MANIFEST, value.encode("utf-8"))
            for value in (
                f"policy:{preregistration.sealed_hash()}",
                f"ablation:{ablation}",
                f"family:{OperationFamily.ATTENTION.value}",
                f"architecture:{Architecture.SM89.value}",
                f"environment:{environment.id}",
                f"input:{fa_split.sealed_hash(split)}",
                f"suite:{suite.id}",
                "campaign:fa-search-v1",
            )
        )
    )
    campaign = CampaignContext(
        context,
        seed,
        OperationFamily.ATTENTION,
        Architecture.SM89,
        SearchSuite.TUNING,
        SearchBudget(*preregistration.FUSION_FA_BUDGETS),
        fa_acquisition(ablation, seed),
        fa_rewrites(),
        fa_roots(),
        FA_AVAILABLE_VRAM_BYTES,
    )
    evaluator = AnalyticalScheduleEvaluator(problem, environment, suite, FA_AVAILABLE_VRAM_BYTES)
    analytical = DeterministicAnalyticalAdapter(FA_AVAILABLE_VRAM_BYTES)
    result = run_search(
        SearchConfig(
            campaign, evaluator, analytical, store,
            SearchArtifacts(root / "cache", root / "journal.jsonl"),
        )
    )
    replay = replay_search(
        CampaignReplayRequest(
            CampaignJournal(result.journal_path),
            campaign,
            store,
            root / "cache",
            DeterministicAnalyticalAdapter(FA_AVAILABLE_VRAM_BYTES),
        )
    )
    if replay.counters != result.counters:
        raise FaSearchError(f"FA campaign replay counters drifted ({ablation}, seed {seed})")
    journal_sha256 = hashlib.sha256(root.joinpath("journal.jsonl").read_bytes()).hexdigest()
    counters = result.counters
    return FaCampaignOutcome(
        ablation,
        seed,
        result.stop_reason.value,
        counters.proposals,
        counters.compiles,
        counters.micro,
        counters.representative,
        counters.full_evaluations,
        counters.gpu_seconds,
        None if result.incumbent is None else result.incumbent.candidate.id,
        None if result.incumbent is None else result.incumbent.score,
        replay.digest(),
        journal_sha256,
    )


def run_fa_campaigns(
    base_root: Path,
    problem: SdpaProblem,
    environment: EnvironmentManifest,
    suite: SuiteManifest,
    split: fa_split.SplitManifest,
    ablations: tuple[str, ...] = FA_ABLATIONS,
    seeds: tuple[int, ...] = preregistration.FUSION_FA_SEEDS,
) -> tuple[FaCampaignOutcome, ...]:
    return tuple(
        run_fa_campaign(
            ablation, seed, base_root / ablation / str(seed),
            problem, environment, suite, split,
        )
        for ablation in ablations
        for seed in seeds
    )


def fa_campaign_summary(
    outcomes: tuple[FaCampaignOutcome, ...],
    split: fa_split.SplitManifest,
    problem: SdpaProblem,
    environment: EnvironmentManifest,
    census_hash: str,
) -> dict[str, object]:
    """Sealed T2/T3 summary of the analytical campaign (no performance claim)."""
    if not outcomes:
        raise FaSearchError("cannot summarize an empty campaign set")
    return {
        "schema": FA_SEARCH_SCHEMA,
        "evidence_tier": "T2/T3 analytical protocol evidence (no GPU timing)",
        "preregistration_hash": preregistration.sealed_hash(),
        "split_hash": fa_split.sealed_hash(split),
        "census_hash": census_hash,
        "environment_id": str(environment.id),
        "target_sm": environment.target_sm,
        "problem": {
            "batch": problem.batch,
            "query_length": problem.query_length,
            "key_length": problem.key_length,
            "query_heads": problem.query_heads,
            "key_value_heads": problem.key_value_heads,
            "head_dim": problem.head_dim,
            "dtype": problem.dtype.value,
            "causal": problem.causal,
            "phase": problem.phase.value,
        },
        "available_vram_bytes": FA_AVAILABLE_VRAM_BYTES,
        "campaigns": [asdict(outcome) for outcome in outcomes],
    }


def fa_campaign_summary_hash(summary: dict[str, object]) -> str:
    payload = (
        json.dumps(summary, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
