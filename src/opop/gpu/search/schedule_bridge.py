"""Schedule bridge between the search space and Triton schedule space (plan todo 7).

Maps :class:`~opop.gpu.search.domain.CandidateParameters` (the generic tile
search space: ``tile_m``/``tile_n``/``stages``) to the backend schedule types
(:class:`SdpaSchedule`, :class:`Rwkv7Schedule`) and back, and decides rewrite
eligibility through the existing ``assess_*_schedule`` resource gates.

Conventions (fail-closed; an unmappable candidate is a typed
:class:`ScheduleBridgeError`, never a silent approximation):

* ``block_m``/``block_k`` = ``tile_m``, ``block_n``/``block_v`` = ``tile_n``,
  ``num_stages`` = ``stages``. Values outside the schedule's allowed discrete
  sets are rejected (the schedule constructors are the single source of truth).
* ``num_warps`` is the fixed bridge default ``BRIDGE_NUM_WARPS`` — the candidate
  space carries no warp dimension.
* SDPA ``head_dim_tile`` is the smallest allowed tile >= ``problem.head_dim``
  (the same convention as ``enumerate_sdpa_schedules``); ``head_dim > 256`` is
  rejected.
* RWKV7 ``kind`` is RECURRENT when ``problem.sequence == 1`` else CHUNK; the
  CHUNK size is the smallest of {16, 32, 64} >= the sequence length (clamped at
  64), matching the ``enumerate_rwkv7_schedules`` ladder.

Round-trip guarantee: ``candidate -> schedule -> candidate`` is the identity for
every candidate in the bridge domain. ``schedule -> candidate -> schedule``
preserves the block fields and ``num_stages``; ``num_warps``,
``head_dim_tile``, and the chunk fields are re-derived by convention.

The bridge is additive: it changes nothing in the existing search domain, so all
pre-existing search behavior (mutations, budgets, journals, replay) is unchanged.
"""

from __future__ import annotations

from typing import Final

from opop.gpu.backends.triton.errors import ScheduleValidationError
from opop.gpu.backends.triton.schedules import (
    Rwkv7Schedule,
    Rwkv7ScheduleKind,
    ScheduleAssessment,
    SdpaSchedule,
    assess_rwkv7_schedule,
    assess_sdpa_schedule,
)
from opop.gpu.frontends import LacesRwkv7Problem, SdpaProblem

from .domain import CandidateParameters, GpuSearchError

__all__ = [
    "BRIDGE_NUM_WARPS",
    "ScheduleBridgeError",
    "assess_rwkv7_rewrite",
    "assess_sdpa_rewrite",
    "candidate_from_rwkv7_schedule",
    "candidate_from_sdpa_schedule",
    "rwkv7_rewrite_eligible",
    "rwkv7_schedule_from_candidate",
    "sdpa_rewrite_eligible",
    "sdpa_schedule_from_candidate",
]

BRIDGE_NUM_WARPS: Final[int] = 4
_HEAD_DIM_TILES: Final[tuple[int, ...]] = (16, 32, 64, 128, 256)
_CHUNK_SIZES: Final[tuple[int, ...]] = (16, 32, 64)


class ScheduleBridgeError(GpuSearchError):
    """Typed rejection of a candidate/schedule the bridge cannot map."""


def _require_type(value: object, expected: type, name: str) -> None:
    if type(value) is not expected:
        raise ScheduleBridgeError(f"{name} must be a {expected.__name__}")


def _head_dim_tile(head_dim: int) -> int:
    for tile in _HEAD_DIM_TILES:
        if tile >= head_dim:
            return tile
    raise ScheduleBridgeError(
        f"head_dim {head_dim} exceeds the largest bridge head-dim tile {_HEAD_DIM_TILES[-1]}"
    )


def _chunk_size(sequence: int) -> int:
    for size in _CHUNK_SIZES:
        if sequence <= size:
            return size
    return _CHUNK_SIZES[-1]


def sdpa_schedule_from_candidate(
    candidate: CandidateParameters, problem: SdpaProblem
) -> SdpaSchedule:
    """Map a search candidate to an SdpaSchedule (fail-closed)."""
    _require_type(candidate, CandidateParameters, "candidate")
    _require_type(problem, SdpaProblem, "problem")
    try:
        return SdpaSchedule(
            candidate.tile_m,
            candidate.tile_n,
            _head_dim_tile(problem.head_dim),
            BRIDGE_NUM_WARPS,
            candidate.stages,
        )
    except ScheduleValidationError as error:
        raise ScheduleBridgeError(
            f"candidate {candidate.id} cannot map to an SdpaSchedule: {error}"
        ) from error


def candidate_from_sdpa_schedule(
    schedule: SdpaSchedule, candidate_id: str
) -> CandidateParameters:
    """Map an SdpaSchedule back to the search space (block fields + stages)."""
    _require_type(schedule, SdpaSchedule, "schedule")
    if not candidate_id:
        raise ScheduleBridgeError("candidate_id must be nonempty")
    return CandidateParameters(candidate_id, schedule.block_m, schedule.block_n, schedule.num_stages)


def assess_sdpa_rewrite(
    candidate: CandidateParameters, problem: SdpaProblem, target_sm: int
) -> ScheduleAssessment:
    """Resource-assess the candidate's SDPA schedule (raises if unmappable)."""
    schedule = sdpa_schedule_from_candidate(candidate, problem)
    return assess_sdpa_schedule(problem, schedule, target_sm)


def sdpa_rewrite_eligible(
    candidate: CandidateParameters, problem: SdpaProblem, target_sm: int
) -> bool:
    """True iff the candidate maps to an SDPA schedule that passes the SM gate."""
    try:
        return assess_sdpa_rewrite(candidate, problem, target_sm).eligible
    except ScheduleBridgeError:
        return False


def rwkv7_schedule_from_candidate(
    candidate: CandidateParameters, problem: LacesRwkv7Problem
) -> Rwkv7Schedule:
    """Map a search candidate to an Rwkv7Schedule (fail-closed)."""
    _require_type(candidate, CandidateParameters, "candidate")
    _require_type(problem, LacesRwkv7Problem, "problem")
    kind = Rwkv7ScheduleKind.RECURRENT if problem.sequence == 1 else Rwkv7ScheduleKind.CHUNK
    chunk_size = 1 if kind is Rwkv7ScheduleKind.RECURRENT else _chunk_size(problem.sequence)
    try:
        return Rwkv7Schedule(
            kind,
            candidate.tile_m,
            candidate.tile_n,
            chunk_size,
            BRIDGE_NUM_WARPS,
            candidate.stages,
        )
    except ScheduleValidationError as error:
        raise ScheduleBridgeError(
            f"candidate {candidate.id} cannot map to an Rwkv7Schedule: {error}"
        ) from error


def candidate_from_rwkv7_schedule(
    schedule: Rwkv7Schedule, candidate_id: str
) -> CandidateParameters:
    """Map an Rwkv7Schedule back to the search space (block fields + stages)."""
    _require_type(schedule, Rwkv7Schedule, "schedule")
    if not candidate_id:
        raise ScheduleBridgeError("candidate_id must be nonempty")
    return CandidateParameters(candidate_id, schedule.block_k, schedule.block_v, schedule.num_stages)


def assess_rwkv7_rewrite(
    candidate: CandidateParameters, problem: LacesRwkv7Problem, target_sm: int
) -> ScheduleAssessment:
    """Resource-assess the candidate's RWKV7 schedule (raises if unmappable)."""
    schedule = rwkv7_schedule_from_candidate(candidate, problem)
    return assess_rwkv7_schedule(problem, schedule, target_sm)


def rwkv7_rewrite_eligible(
    candidate: CandidateParameters, problem: LacesRwkv7Problem, target_sm: int
) -> bool:
    """True iff the candidate maps to an RWKV7 schedule that passes the SM gate."""
    try:
        return assess_rwkv7_rewrite(candidate, problem, target_sm).eligible
    except ScheduleBridgeError:
        return False
