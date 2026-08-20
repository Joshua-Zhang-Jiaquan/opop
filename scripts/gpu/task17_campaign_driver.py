from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

from opop.gpu.artifacts import ArtifactKind, ArtifactStore, CacheCollisionError, canonical_json_bytes
from opop.gpu.search.analytical import DeterministicAnalyticalAdapter
from opop.gpu.search.domain import Architecture, CandidateParameters, Fidelity, GpuSearchError, OperationFamily, SearchBudget, SearchSuite
from opop.gpu.search.evaluator import DeterministicSyntheticEvaluator
from opop.gpu.search.identity import CampaignContext, SearchCacheIdentity, SearchContext, candidate_id, schedule_id
from opop.gpu.search.journal import CampaignJournal, StageCompleted
from opop.gpu.search.loop import SearchArtifacts, SearchConfig, run_search
from opop.gpu.search.mutation import RegisteredRewrite, RewriteKind
from opop.gpu.search.replay import CampaignReplayRequest, replay_search
from opop.gpu.search.stage_cache import SearchEvaluatorCache
from opop.gpu.search.surrogate import AcquisitionKind, AcquisitionParameters


def _campaign(store: ArtifactStore, *, suite: SearchSuite = SearchSuite.TUNING) -> CampaignContext:
    identifiers = tuple(store.add(ArtifactKind.MANIFEST, f"context.{index}".encode()) for index in range(8))
    return CampaignContext(
        SearchContext(*identifiers),
        17,
        OperationFamily.MATMUL,
        Architecture.H100,
        suite,
        SearchBudget(proposals=12, compiles=12, micro=12, representative=12, full_evaluations=12, gpu_seconds=120.0),
        AcquisitionParameters(AcquisitionKind.RANDOM, seed=17),
        (RegisteredRewrite(RewriteKind.TILE_M, 1),),
        (CandidateParameters("root", 2, 2, 1),),
    )


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="opop-task17-") as temporary:
        root = Path(temporary)
        store = ArtifactStore(root / "objects")
        campaign = _campaign(store)
        cache_root = root / "cache"
        cold_path = root / "cold.jsonl"
        cold_evaluator = DeterministicSyntheticEvaluator(score=lambda candidate: float(candidate.tile_m))
        cold = run_search(SearchConfig(campaign, cold_evaluator, DeterministicAnalyticalAdapter(), store, SearchArtifacts(cache_root, cold_path)))
        warm_path = root / "warm.jsonl"
        warm_evaluator = DeterministicSyntheticEvaluator(score=lambda _: -1.0)
        warm = run_search(SearchConfig(campaign, warm_evaluator, DeterministicAnalyticalAdapter(), store, SearchArtifacts(cache_root, warm_path)))
        replay = replay_search(CampaignReplayRequest(CampaignJournal(cold_path), campaign, store, cache_root))
        if len(cold.journal) < 12 or cold_evaluator.call_count != 60 or warm_evaluator.call_count != 0:
            raise RuntimeError("cold/warm evaluator accounting failed")
        if cold.journal != warm.journal or cold.counters != warm.counters or cold.counters != replay.counters:
            raise RuntimeError("warm or replay semantic state drifted")
        if not all(event.source == "CACHE_HIT" for event in CampaignJournal(warm_path).records() if isinstance(event, StageCompleted)):
            raise RuntimeError("warm campaign contains a non-cache stage")
        cache = SearchEvaluatorCache(cache_root, store)
        candidate = campaign.roots[0]
        identity = SearchCacheIdentity(campaign.context, campaign.seed, campaign.operation_family, campaign.architecture, campaign.suite, schedule_id(candidate), candidate_id(candidate), Fidelity.STATIC)
        cache._path(cache.key(identity)).write_bytes(b"{}")
        try:
            cache.get(identity)
        except CacheCollisionError:
            cache_tamper = "CacheCollisionError"
        else:
            raise RuntimeError("cache tampering did not fail closed")
        try:
            _campaign(store, suite=SearchSuite.HELD_OUT)
        except GpuSearchError:
            held_out = "GpuSearchError"
        else:
            raise RuntimeError("held-out campaign was accepted")
        try:
            run_search(SearchConfig(campaign, DeterministicSyntheticEvaluator(), DeterministicAnalyticalAdapter(0), store, SearchArtifacts(root / "infeasible-cache", root / "infeasible.jsonl")))
        except GpuSearchError:
            infeasible = "GpuSearchError"
        else:
            raise RuntimeError("infeasible campaign was accepted")
        print(canonical_json_bytes({"cache_tamper": cache_tamper, "cold_calls": cold_evaluator.call_count, "cold_journal_sha256": _digest(cold_path), "cold_state": replay.digest(), "held_out": held_out, "infeasible": infeasible, "warm_calls": warm_evaluator.call_count, "warm_journal_sha256": _digest(warm_path)}).decode())
if __name__ == "__main__":
    main()
