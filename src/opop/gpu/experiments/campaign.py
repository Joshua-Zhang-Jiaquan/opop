from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from opop.gpu.artifacts import ArtifactKind, ArtifactStore
from opop.gpu.search.analytical import DeterministicAnalyticalAdapter
from opop.gpu.search.domain import Architecture, CandidateParameters, Counters, EvaluationFailure, OperationFamily, SearchBudget, SearchSuite
from opop.gpu.search.evaluator import DeterministicSyntheticEvaluator
from opop.gpu.search.identity import CampaignContext, SearchCacheIdentity, SearchContext
from opop.gpu.search.journal import CampaignJournal
from opop.gpu.search.loop import SearchArtifacts, SearchConfig, run_search
from opop.gpu.search.mutation import RegisteredRewrite, RewriteKind, mixed_rewrites
from opop.gpu.search.replay import CampaignReplayRequest, replay_search
from opop.gpu.search.surrogate import AblationMode, AcquisitionKind, AcquisitionParameters

from .domain import CampaignReceipt, ExperimentConfig, Method
from .methods import StrategySpy, strategy_for
from .task21 import Task21Evidence, load_task21_evidence


class _TracingEvaluator(DeterministicSyntheticEvaluator):
    def __init__(self, trace: list[str], fail_first: bool, available_vram_bytes: int | None = None) -> None:
        super().__init__(score=lambda item: float(item.tile_m * item.tile_n + item.stages), available_vram_bytes=available_vram_bytes)
        self.trace = trace
        self.fail_first = fail_first

    def estimate(self, identity: SearchCacheIdentity, candidate: CandidateParameters):
        self.trace.append("evaluator.estimate")
        return super().estimate(identity, candidate)

    def evaluate(self, identity: SearchCacheIdentity, candidate: CandidateParameters, reservation):
        self.trace.append("evaluator.evaluate")
        return super().evaluate(identity, candidate, reservation)

    def _failure(self, stage):
        if self.fail_first and self.call_count == 1:
            return EvaluationFailure.REJECTED
        return None


@dataclass(slots=True)
class _TracingAnalytical:
    delegate: DeterministicAnalyticalAdapter
    trace: list[str]

    @property
    def available_vram_bytes(self) -> int:
        return self.delegate.available_vram_bytes

    def feasible(self, candidate: CandidateParameters) -> bool:
        self.trace.append("analytical.feasible")
        return self.delegate.feasible(candidate)


def _parameters(method: Method, seed: int) -> AcquisitionParameters:
    match method:
        case Method.FULL_AUTORESEARCH:
            return AcquisitionParameters(AcquisitionKind.UCB, seed=seed, mode=AblationMode.HYBRID)
        case Method.FULL_NO_AUTORESEARCH:
            return AcquisitionParameters(AcquisitionKind.EI, seed=seed, mode=AblationMode.HYBRID)
        case Method.ANALYTICAL_ONLY:
            return AcquisitionParameters(AcquisitionKind.ANALYTICAL, seed=seed, mode=AblationMode.ANALYTICAL_ONLY)
        case Method.NUMERICAL_ONLY:
            return AcquisitionParameters(AcquisitionKind.EI, seed=seed, mode=AblationMode.NUMERICAL_ONLY)
        case Method.FLAT_EVOLUTION:
            return AcquisitionParameters(AcquisitionKind.RANDOM, seed=seed, mode=AblationMode.NUMERICAL_ONLY)
        case Method.RANDOM_SEARCH | Method.TRITON_AUTOTUNE:
            return AcquisitionParameters(AcquisitionKind.RANDOM, seed=seed, mode=AblationMode.HYBRID)


def _rewrites(method: Method) -> tuple[RegisteredRewrite, ...]:
    match method:
        case Method.ANALYTICAL_ONLY:
            return mixed_rewrites(RewriteKind.TILE_M)
        case Method.NUMERICAL_ONLY | Method.RANDOM_SEARCH:
            return mixed_rewrites(RewriteKind.TILE_N)
        case Method.FLAT_EVOLUTION:
            return mixed_rewrites(RewriteKind.STAGES)
        case Method.FULL_AUTORESEARCH | Method.FULL_NO_AUTORESEARCH | Method.TRITON_AUTOTUNE:
            return tuple(rewrite for kind in RewriteKind for rewrite in mixed_rewrites(kind))


def _context(store: ArtifactStore, method: Method, family: OperationFamily, architecture: Architecture, task21: Task21Evidence | None) -> SearchContext:
    policy = task21.selected_policy if task21 is not None else method.value
    values = (f"policy:{policy}", f"method:{method.value}", f"family:{family.value}", f"architecture:{architecture.value}", "environment:synthetic", "input:tuning", "suite:task17", "campaign:synthetic")
    identifiers = tuple(store.add(ArtifactKind.MANIFEST, value.encode("utf-8")) for value in values)
    return SearchContext(*identifiers)


def _failure(method: Method) -> bool:
    match method:
        case Method.FLAT_EVOLUTION:
            return True
        case Method.TRITON_AUTOTUNE:
            return True
        case Method.FULL_AUTORESEARCH | Method.FULL_NO_AUTORESEARCH | Method.ANALYTICAL_ONLY | Method.NUMERICAL_ONLY | Method.RANDOM_SEARCH:
            return False


def run_campaign(config: ExperimentConfig, method: Method, seed: int, family: OperationFamily, architecture: Architecture, root: Path) -> CampaignReceipt:
    task21 = load_task21_evidence(config.task21_evidence_path) if method is Method.FULL_AUTORESEARCH else None
    store = ArtifactStore(root / "objects")
    trace: list[str] = []
    strategy_for(method).run(StrategySpy(trace))
    trace.append(f"acquisition.{method.value}")
    analytical = _TracingAnalytical(DeterministicAnalyticalAdapter(), trace)
    evaluator = _TracingEvaluator(trace, _failure(method), available_vram_bytes=analytical.available_vram_bytes)
    campaign = CampaignContext(_context(store, method, family, architecture, task21), seed, family, architecture, SearchSuite.TUNING, SearchBudget(*config.task17_budgets), _parameters(method, seed), _rewrites(method), (CandidateParameters("root-a", 2, 2, 1), CandidateParameters("root-b", 3, 2, 1), CandidateParameters("root-c", 524288, 2, 1)))
    result = run_search(SearchConfig(campaign, evaluator, analytical, store, SearchArtifacts(root / "cache", root / "journal.jsonl")))
    replay = replay_search(CampaignReplayRequest(CampaignJournal(result.journal_path), campaign, store, root / "cache", DeterministicAnalyticalAdapter()))
    if replay.counters != result.counters:
        raise RuntimeError("Task17 replay counters drifted")
    trace.extend(f"rewrite.{row.lineage.rewrite}" for row in result.journal)
    failures = tuple(row.failure.value for row in result.journal if row.failure is not None)
    unused = _unused(config.task17_budgets, result.counters)
    return CampaignReceipt(method, seed, family.value, architecture.value, config.task17_budgets, unused, result.counters, result.stop_reason.value, len(result.journal), sum(len(row.fidelities) for row in result.journal), failures, replay.digest(), None if result.incumbent is None else result.incumbent.candidate.id, tuple(trace), str(root), str(result.journal_path), task21.receipt_hash if task21 is not None else None, task21.selected_policy if task21 is not None else None)


def _unused(entitlements: tuple[int, int, int, int, int, int], counters: Counters) -> tuple[float, float, float, float, float, float]:
    return (
        float(entitlements[0] - counters.proposals),
        float(entitlements[1] - counters.compiles),
        float(entitlements[2] - counters.micro),
        float(entitlements[3] - counters.representative),
        float(entitlements[4] - counters.full_evaluations),
        float(entitlements[5] - counters.gpu_seconds),
    )


def run_all(config: ExperimentConfig) -> tuple[CampaignReceipt, ...]:
    root = Path(tempfile.mkdtemp(prefix="opop-task22-"))
    return tuple(run_campaign(config, method, seed, OperationFamily(family), Architecture(architecture), root / method.value / str(seed) / family / architecture) for method in config.methods for seed in config.seeds for family in config.fixture_families for architecture in config.architectures)
