"""Tests for the fusion analytical campaign (plan todo 16): roofline-driven
fuse-or-not decisions, wave-optimal schedule choice, journal + strict replay,
and sealed T2 summary."""

from __future__ import annotations

from pathlib import Path

import pytest

from opop.gpu.experiments import fusion_campaign, fusion_suite
from opop.gpu.experiments.fusion_campaign import FusionCampaignError


def _tuning_cases() -> tuple[fusion_suite.FusionCase, ...]:
    return tuple(
        case for case in fusion_suite.fusion_cases() if case.split == fusion_suite.SPLIT_TUNING
    )


def test_every_tuning_case_decides_fuse_analytically() -> None:
    cases = _tuning_cases()
    assert len(cases) == 10
    for case in cases:
        decision = fusion_campaign.decide_case(case)
        assert decision.case_id == case.case_id
        assert decision.chain == case.chain
        assert decision.fused_kernel_count == 1
        assert decision.eager_kernel_count == fusion_suite.eager_plan_for(case).kernel_count
        assert decision.fused_roofline_seconds > 0
        assert decision.eager_roofline_seconds > 0
        # Fusion removes both HBM traffic and kernel launches, so the roofline
        # model always prefers it analytically (the measured verdict is todo 17).
        assert decision.fused_roofline_seconds < decision.eager_roofline_seconds
        assert decision.decision == fusion_campaign.DECISION_FUSE
        assert decision.analytical_speedup == pytest.approx(
            decision.eager_roofline_seconds / decision.fused_roofline_seconds
        )
        assert decision.analytical_speedup > 1.0


def test_schedule_block_m_is_wave_optimal_for_sdpa_flagship_only() -> None:
    for case in _tuning_cases():
        decision = fusion_campaign.decide_case(case)
        if case.chain == fusion_suite.CHAIN_SDPA_FLAGSHIP:
            assert decision.schedule_block_m in (16, 32, 64, 128)
        else:
            assert decision.schedule_block_m is None


def test_run_fusion_campaign_journals_every_tuning_case(tmp_path: Path) -> None:
    journal = tmp_path / "journal.jsonl"
    decisions = fusion_campaign.run_fusion_campaign(journal)
    assert len(decisions) == 10
    lines = journal.read_bytes().splitlines(keepends=True)
    assert len(lines) == 10
    with pytest.raises(FusionCampaignError, match="must be fresh"):
        fusion_campaign.run_fusion_campaign(journal)


def test_replay_matches_a_fresh_journal_and_rejects_drift(tmp_path: Path) -> None:
    journal = tmp_path / "journal.jsonl"
    decisions = fusion_campaign.run_fusion_campaign(journal)
    assert fusion_campaign.replay_fusion_campaign(journal) == decisions
    tampered = journal.read_bytes().replace(b'"decision":"fuse"', b'"decision":"eager"', 1)
    journal.write_bytes(tampered)
    with pytest.raises(FusionCampaignError, match="drifted"):
        fusion_campaign.replay_fusion_campaign(journal)


def test_replay_rejects_missing_and_truncated_journals(tmp_path: Path) -> None:
    with pytest.raises(FusionCampaignError, match="missing"):
        fusion_campaign.replay_fusion_campaign(tmp_path / "absent.jsonl")
    journal = tmp_path / "journal.jsonl"
    fusion_campaign.run_fusion_campaign(journal)
    lines = journal.read_bytes().splitlines(keepends=True)
    journal.write_bytes(b"".join(lines[:-1]))
    with pytest.raises(FusionCampaignError, match="lines for"):
        fusion_campaign.replay_fusion_campaign(journal)


def test_sealed_summary_binds_suite_and_counts(tmp_path: Path) -> None:
    journal = tmp_path / "journal.jsonl"
    decisions = fusion_campaign.run_fusion_campaign(journal)
    suite_hash = fusion_suite.fusion_suite_sealed_hash(fusion_suite.fusion_suite_manifest())
    summary, digest = fusion_campaign.seal_fusion_campaign_summary(decisions, suite_hash)
    assert summary["schema"] == "opop-gpu-fa.fusion-campaign.v1"
    assert summary["suite_hash"] == suite_hash
    assert summary["case_count"] == 10
    assert summary["fuse_count"] == 10
    assert summary["eager_count"] == 0
    assert len(digest) == 64
    _, digest_again = fusion_campaign.seal_fusion_campaign_summary(decisions, suite_hash)
    assert digest_again == digest
    _, drifted = fusion_campaign.seal_fusion_campaign_summary(decisions, "other-suite-hash")
    assert drifted != digest


def test_seal_rejects_an_empty_campaign() -> None:
    with pytest.raises(FusionCampaignError, match="empty"):
        fusion_campaign.seal_fusion_campaign_summary((), "suite-hash")
