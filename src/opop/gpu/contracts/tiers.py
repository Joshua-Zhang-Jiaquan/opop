from __future__ import annotations

from enum import StrEnum, unique
from typing import Final, assert_never


@unique
class EvidenceTier(StrEnum):
    T0 = "t0"
    T1 = "t1"
    T2 = "t2"
    T3 = "t3"
    T4 = "t4"
    T5 = "t5"
    T6 = "t6"
    T7 = "t7"
    T8 = "t8"


@unique
class ClaimScope(StrEnum):
    SCHEMA = "schema"
    FIXTURE = "fixture"
    LOCAL = "local"
    TARGET = "target"
    PRODUCTION = "production"


@unique
class PerformanceClaimClass(StrEnum):
    NONE = "none"
    EXPLORATORY = "exploratory"
    PRODUCTION = "production"


@unique
class IsolationTier(StrEnum):
    PROCESS = "process"
    SUBPROCESS = "subprocess"
    SANDBOX = "sandbox"
    SEALED = "sealed"


_TIER_ORDER: Final = tuple(EvidenceTier)
_CLAIM_ORDER: Final = tuple(PerformanceClaimClass)


def tier_rank(tier: EvidenceTier) -> int:
    return _TIER_ORDER.index(tier)


def scope_tiers(scope: ClaimScope) -> tuple[EvidenceTier, ...]:
    match scope:
        case ClaimScope.SCHEMA:
            return (EvidenceTier.T0, EvidenceTier.T1)
        case ClaimScope.FIXTURE:
            return (EvidenceTier.T2,)
        case ClaimScope.LOCAL:
            return (EvidenceTier.T3, EvidenceTier.T4, EvidenceTier.T5)
        case ClaimScope.TARGET:
            return (EvidenceTier.T6, EvidenceTier.T7)
        case ClaimScope.PRODUCTION:
            return (EvidenceTier.T8,)
        case unreachable:
            assert_never(unreachable)


def max_performance_claim(tier: EvidenceTier) -> PerformanceClaimClass:
    match tier:
        case (
            EvidenceTier.T0
            | EvidenceTier.T1
            | EvidenceTier.T2
            | EvidenceTier.T3
            | EvidenceTier.T4
        ):
            return PerformanceClaimClass.NONE
        case EvidenceTier.T5 | EvidenceTier.T6 | EvidenceTier.T7:
            return PerformanceClaimClass.EXPLORATORY
        case EvidenceTier.T8:
            return PerformanceClaimClass.PRODUCTION
        case unreachable:
            assert_never(unreachable)


def performance_claim_allowed(tier: EvidenceTier, claim: PerformanceClaimClass) -> bool:
    return _CLAIM_ORDER.index(claim) <= _CLAIM_ORDER.index(max_performance_claim(tier))
