from __future__ import annotations

import pytest

from opop.gpu.contracts import (
    ClaimScope,
    EvidenceTier,
    PerformanceClaimClass,
    max_performance_claim,
    performance_claim_allowed,
    scope_tiers,
    tier_rank,
)


def test_evidence_tier_ranks_increase_strictly_from_t0_to_t8() -> None:
    # Given all nine evidence tiers in declared order.
    tiers = tuple(EvidenceTier)

    # When their ranks are computed.
    ranks = tuple(tier_rank(tier) for tier in tiers)

    # Then ranks are exactly 0..8 in strictly increasing order.
    assert ranks == tuple(range(9))


@pytest.mark.parametrize(
    ("tier", "expected"),
    [
        (EvidenceTier.T0, PerformanceClaimClass.NONE),
        (EvidenceTier.T1, PerformanceClaimClass.NONE),
        (EvidenceTier.T2, PerformanceClaimClass.NONE),
        (EvidenceTier.T3, PerformanceClaimClass.NONE),
        (EvidenceTier.T4, PerformanceClaimClass.NONE),
        (EvidenceTier.T5, PerformanceClaimClass.EXPLORATORY),
        (EvidenceTier.T6, PerformanceClaimClass.EXPLORATORY),
        (EvidenceTier.T7, PerformanceClaimClass.EXPLORATORY),
        (EvidenceTier.T8, PerformanceClaimClass.PRODUCTION),
    ],
)
def test_max_performance_claim_caps_each_tier(tier: EvidenceTier, expected: PerformanceClaimClass) -> None:
    # Given an evidence tier.
    # When the maximum representable performance claim is requested.
    # Then only T8 admits a production claim and only T5+ admits exploratory claims.
    assert max_performance_claim(tier) is expected


@pytest.mark.parametrize(
    ("tier", "claim", "allowed"),
    [
        (EvidenceTier.T0, PerformanceClaimClass.NONE, True),
        (EvidenceTier.T2, PerformanceClaimClass.EXPLORATORY, False),
        (EvidenceTier.T4, PerformanceClaimClass.EXPLORATORY, False),
        (EvidenceTier.T5, PerformanceClaimClass.EXPLORATORY, True),
        (EvidenceTier.T7, PerformanceClaimClass.PRODUCTION, False),
        (EvidenceTier.T8, PerformanceClaimClass.PRODUCTION, True),
    ],
)
def test_performance_claim_allowed_enforces_tier_cap(
    tier: EvidenceTier,
    claim: PerformanceClaimClass,
    allowed: bool,
) -> None:
    # Given a tier and a desired performance claim class.
    # When admissibility is checked.
    # Then claims above the tier cap are refused.
    assert performance_claim_allowed(tier, claim) is allowed


@pytest.mark.parametrize(
    ("scope", "tiers"),
    [
        (ClaimScope.SCHEMA, (EvidenceTier.T0, EvidenceTier.T1)),
        (ClaimScope.FIXTURE, (EvidenceTier.T2,)),
        (ClaimScope.LOCAL, (EvidenceTier.T3, EvidenceTier.T4, EvidenceTier.T5)),
        (ClaimScope.TARGET, (EvidenceTier.T6, EvidenceTier.T7)),
        (ClaimScope.PRODUCTION, (EvidenceTier.T8,)),
    ],
)
def test_claim_scope_maps_to_exact_tier_set(scope: ClaimScope, tiers: tuple[EvidenceTier, ...]) -> None:
    # Given a claim scope.
    # When its admissible tiers are listed.
    # Then the mapping is exhaustive and matches the plan's tier semantics.
    assert scope_tiers(scope) == tiers
