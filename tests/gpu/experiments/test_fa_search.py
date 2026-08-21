"""Tests for the FA analytical search campaign runner (plan todo 12):
ablation wiring, flagship binding to the tuning grid, run+replay agreement,
and summary sealing. Budgets are monkeypatched small for mechanism speed; the
production runner always reads the preregistered budgets at call time."""

from __future__ import annotations

from pathlib import Path

import pytest

from opop.gpu.contracts import SuiteManifest
from opop.gpu.experiments import fa_search, fa_split, preregistration
from opop.gpu.experiments.fa_census import default_cpu_environment
from opop.gpu.experiments.fa_search import FaSearchError
from opop.gpu.search.surrogate import AblationMode, AcquisitionKind

_SMALL_BUDGETS = (8, 8, 8, 8, 8, 60.0)


@pytest.fixture()
def small_budgets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fa_search.preregistration, "FUSION_FA_BUDGETS", _SMALL_BUDGETS)


@pytest.fixture(scope="module")
def suite_and_split() -> tuple[fa_split.SplitManifest, SuiteManifest]:
    split = fa_split.split_manifest(preregistration.sealed_hash())
    return split, fa_split.tuning_suite_manifest(split)


def test_fa_acquisition_ablations_are_wired() -> None:
    ei = fa_search.fa_acquisition(fa_search.ABLATION_EI, 17)
    ucb = fa_search.fa_acquisition(fa_search.ABLATION_UCB, 17)
    random = fa_search.fa_acquisition(fa_search.ABLATION_RANDOM, 17)
    analytical = fa_search.fa_acquisition(fa_search.ABLATION_ANALYTICAL_ONLY, 17)
    assert (ei.kind, ei.mode) == (AcquisitionKind.EI, AblationMode.HYBRID)
    assert (ucb.kind, ucb.mode) == (AcquisitionKind.UCB, AblationMode.HYBRID)
    assert (random.kind, random.mode) == (AcquisitionKind.RANDOM, AblationMode.HYBRID)
    assert (analytical.kind, analytical.mode) == (
        AcquisitionKind.ANALYTICAL,
        AblationMode.ANALYTICAL_ONLY,
    )
    with pytest.raises(FaSearchError, match="unknown FA acquisition ablation"):
        fa_search.fa_acquisition("bogus", 17)


def test_flagship_problem_is_a_tuning_case(
    suite_and_split: tuple[fa_split.SplitManifest, SuiteManifest],
) -> None:
    del suite_and_split
    flagship = fa_search.flagship_problem()
    tuning_problems = {case.problem for case in fa_split.tuning_cases()}
    assert flagship in tuning_problems


def test_run_fa_campaign_completes_with_replay_agreement(
    small_budgets: None, suite_and_split: tuple[fa_split.SplitManifest, SuiteManifest], tmp_path: Path
) -> None:
    split, suite = suite_and_split
    outcome = fa_search.run_fa_campaign(
        fa_search.ABLATION_EI, 17, tmp_path / "ei" / "17",
        fa_search.flagship_problem(), default_cpu_environment(), suite, split,
    )
    assert outcome.ablation == fa_search.ABLATION_EI
    assert outcome.seed == 17
    assert outcome.proposals >= 1
    assert outcome.gpu_seconds == 0.0
    assert outcome.incumbent_id is not None
    assert outcome.incumbent_score is not None
    assert len(outcome.replay_digest) == 71
    assert len(outcome.journal_sha256) == 64
    assert (tmp_path / "ei" / "17" / "journal.jsonl").is_file()


def test_run_fa_campaigns_runs_the_ablation_by_seed_grid(
    small_budgets: None, suite_and_split: tuple[fa_split.SplitManifest, SuiteManifest], tmp_path: Path
) -> None:
    split, suite = suite_and_split
    outcomes = fa_search.run_fa_campaigns(
        tmp_path, fa_search.flagship_problem(), default_cpu_environment(), suite, split,
        ablations=(fa_search.ABLATION_RANDOM, fa_search.ABLATION_ANALYTICAL_ONLY), seeds=(17,),
    )
    assert [(outcome.ablation, outcome.seed) for outcome in outcomes] == [
        (fa_search.ABLATION_RANDOM, 17),
        (fa_search.ABLATION_ANALYTICAL_ONLY, 17),
    ]


def test_summary_seals_and_rejects_drift_and_emptiness(
    small_budgets: None, suite_and_split: tuple[fa_split.SplitManifest, SuiteManifest], tmp_path: Path
) -> None:
    split, suite = suite_and_split
    outcomes = fa_search.run_fa_campaigns(
        tmp_path, fa_search.flagship_problem(), default_cpu_environment(), suite, split,
        ablations=(fa_search.ABLATION_EI,), seeds=(17,),
    )
    summary = fa_search.fa_campaign_summary(
        outcomes, split, fa_search.flagship_problem(), default_cpu_environment(), "census-hash"
    )
    assert summary["schema"] == "opop-gpu-fa.search.v1"
    assert summary["split_hash"] == fa_split.sealed_hash(split)
    assert summary["preregistration_hash"] == preregistration.sealed_hash()
    first = fa_search.fa_campaign_summary_hash(summary)
    assert first == fa_search.fa_campaign_summary_hash(dict(summary))
    drifted = dict(summary, census_hash="other")
    assert fa_search.fa_campaign_summary_hash(drifted) != first
    with pytest.raises(FaSearchError, match="empty campaign set"):
        fa_search.fa_campaign_summary((), split, fa_search.flagship_problem(), default_cpu_environment(), "x")
