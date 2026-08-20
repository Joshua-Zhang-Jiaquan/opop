from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique
from typing import Final, assert_never

from .domain import CandidateParameters, GpuSearchError


@unique
class RewriteKind(StrEnum):
    TILE_M = "tile_m"
    TILE_N = "tile_n"
    STAGES = "stages"


@unique
class RewriteMode(StrEnum):
    ADDITIVE = "additive"
    MULTIPLICATIVE = "multiplicative"


REGISTERED_REWRITES: Final[tuple[RewriteKind, ...]] = tuple(RewriteKind)
_MAX_DELTA: Final[int] = 64
_GEOMETRIC_FACTORS: Final[tuple[int, ...]] = (2, 4, 8, 16, 32, 64)


@dataclass(frozen=True, slots=True)
class GeneratedCandidate:
    candidate: CandidateParameters
    parent_id: str
    rewrite: RewriteKind


@dataclass(frozen=True, slots=True)
class RegisteredRewrite:
    kind: RewriteKind
    delta: int
    mode: RewriteMode = RewriteMode.ADDITIVE

    def __post_init__(self) -> None:
        if not -_MAX_DELTA <= self.delta <= _MAX_DELTA or self.delta == 0:
            raise GpuSearchError("rewrite delta must be nonzero and bounded")
        if self.mode is RewriteMode.MULTIPLICATIVE and self.delta < 2:
            raise GpuSearchError("multiplicative rewrite requires a factor of at least two")

    @classmethod
    def from_id(cls, rewrite_id: str, delta: int) -> RegisteredRewrite:
        try:
            kind = RewriteKind(rewrite_id)
        except ValueError as error:
            raise GpuSearchError(f"unknown rewrite ID: {rewrite_id}") from error
        return cls(kind, delta)

    def apply(self, candidate: CandidateParameters) -> CandidateParameters:
        candidate_id = f"{candidate.id}:{self.kind.value}:{self.delta:+d}:{self.mode.value}"
        match self.kind:
            case RewriteKind.TILE_M:
                value = candidate.tile_m + self.delta if self.mode is RewriteMode.ADDITIVE else candidate.tile_m * self.delta
                rewritten = CandidateParameters(candidate_id, max(1, value), candidate.tile_n, candidate.stages)
            case RewriteKind.TILE_N:
                value = candidate.tile_n + self.delta if self.mode is RewriteMode.ADDITIVE else candidate.tile_n * self.delta
                rewritten = CandidateParameters(candidate_id, candidate.tile_m, max(1, value), candidate.stages)
            case RewriteKind.STAGES:
                value = candidate.stages + self.delta if self.mode is RewriteMode.ADDITIVE else candidate.stages * self.delta
                rewritten = CandidateParameters(candidate_id, candidate.tile_m, candidate.tile_n, max(1, value))
            case unreachable:
                assert_never(unreachable)
        if rewritten == candidate:
            raise GpuSearchError("rewrite must change candidate content")
        return rewritten

    def generate(self, candidate: CandidateParameters) -> GeneratedCandidate:
        return GeneratedCandidate(self.apply(candidate), candidate.id, self.kind)


def expand_registered(
    candidate: CandidateParameters, rewrites: tuple[RegisteredRewrite, ...]
) -> tuple[GeneratedCandidate, ...]:
    return tuple(rewrite.generate(candidate) for rewrite in rewrites)


def geometric_rewrites(
    kind: RewriteKind, factors: tuple[int, ...] = _GEOMETRIC_FACTORS
) -> tuple[RegisteredRewrite, ...]:
    """Build the power-of-two growth ladder for one rewrite kind.

    Each factor multiplies the candidate dimension, so one frontier expansion fans out
    tile sizes 2x, 4x, ..., 64x instead of crawling by a single unit. Real autotuners
    enumerate exactly this power-of-two schedule (16, 32, 64, 128, ...).
    """
    if not factors or any(not isinstance(factor, int) or factor < 2 for factor in factors):
        raise GpuSearchError("geometric rewrite factors must be integers of at least two")
    if len(set(factors)) != len(factors):
        raise GpuSearchError("geometric rewrite factors must be unique")
    return tuple(RegisteredRewrite(kind, factor, RewriteMode.MULTIPLICATIVE) for factor in factors)


_REFINEMENT_DELTAS: Final[tuple[int, ...]] = (1, 2, 4, 8)


def mixed_rewrites(
    kind: RewriteKind, deltas: tuple[int, ...] = _REFINEMENT_DELTAS, factors: tuple[int, ...] = _GEOMETRIC_FACTORS
) -> tuple[RegisteredRewrite, ...]:
    """Build a mixed ladder: additive refinement near the current size plus geometric growth.

    A pure multiplicative ladder jumps straight from the seed to huge tiles and skips the
    mid-range entirely (2 -> 8 -> 512). Real autotuners need both: small steps to fine-tune
    the local optimum AND power-of-two jumps to escape to larger blocks. This ladder emits
    additive deltas first, then multiplicative factors, so one frontier expansion covers
    near and far sizes together.
    """
    if not deltas or any(not isinstance(delta, int) or delta == 0 or abs(delta) > _MAX_DELTA for delta in deltas):
        raise GpuSearchError("refinement deltas must be nonzero integers within the delta bound")
    if len(set(deltas)) != len(deltas):
        raise GpuSearchError("refinement deltas must be unique")
    additive = tuple(RegisteredRewrite(kind, delta) for delta in deltas)
    return additive + geometric_rewrites(kind, factors)
