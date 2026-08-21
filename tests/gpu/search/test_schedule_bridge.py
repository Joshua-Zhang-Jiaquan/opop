"""Tests for the search<->schedule bridge (plan todo 7): roundtrip identity,
fail-closed rejection of unmappable candidates, and rewrite eligibility via the
existing assess_*_schedule resource gates."""

from __future__ import annotations

import pytest

from opop.gpu.backends.triton.schedules import (
    Rwkv7Schedule,
    Rwkv7ScheduleKind,
    SdpaSchedule,
    assess_rwkv7_schedule,
    assess_sdpa_schedule,
)
from opop.gpu.contracts import DType
from opop.gpu.frontends import LacesRwkv7Problem, SdpaPhase, SdpaProblem
from opop.gpu.search import CandidateParameters
from opop.gpu.search.schedule_bridge import (
    BRIDGE_NUM_WARPS,
    ScheduleBridgeError,
    assess_rwkv7_rewrite,
    assess_sdpa_rewrite,
    candidate_from_rwkv7_schedule,
    candidate_from_sdpa_schedule,
    rwkv7_rewrite_eligible,
    rwkv7_schedule_from_candidate,
    sdpa_rewrite_eligible,
    sdpa_schedule_from_candidate,
)


def _sdpa_problem(head_dim: int = 16) -> SdpaProblem:
    return SdpaProblem(1, 16, 16, 1, 1, head_dim, DType.FP16, False, SdpaPhase.FORWARD)


def _rwkv7_problem(sequence: int) -> LacesRwkv7Problem:
    return LacesRwkv7Problem(1, sequence, 1, 16, 16, DType.FP16, False)


def test_sdpa_mapping_uses_tile_fields_and_conventional_warps() -> None:
    candidate = CandidateParameters("c.sdpa", 32, 64, 3)
    schedule = sdpa_schedule_from_candidate(candidate, _sdpa_problem())
    assert schedule == SdpaSchedule(32, 64, 16, BRIDGE_NUM_WARPS, 3)


def test_sdpa_head_dim_tile_is_smallest_covering_tile() -> None:
    candidate = CandidateParameters("c.sdpa", 16, 16, 2)
    assert sdpa_schedule_from_candidate(candidate, _sdpa_problem(64)).head_dim_tile == 64
    assert sdpa_schedule_from_candidate(candidate, _sdpa_problem(100)).head_dim_tile == 128
    assert sdpa_schedule_from_candidate(candidate, _sdpa_problem(256)).head_dim_tile == 256


def test_sdpa_roundtrip_is_identity() -> None:
    candidate = CandidateParameters("c.sdpa", 32, 64, 3)
    schedule = sdpa_schedule_from_candidate(candidate, _sdpa_problem())
    assert candidate_from_sdpa_schedule(schedule, "c.sdpa") == candidate


@pytest.mark.parametrize(
    "tile_m,tile_n,stages",
    [
        (17, 64, 3),  # block_m not in the allowed discrete set
        (32, 20, 3),  # block_n not in the allowed discrete set
        (32, 64, 5),  # num_stages outside {2, 3, 4}
        (32, 64, 1),  # num_stages outside {2, 3, 4}
    ],
)
def test_sdpa_mapping_rejects_unmappable_candidates(
    tile_m: int, tile_n: int, stages: int
) -> None:
    candidate = CandidateParameters("c.bad", tile_m, tile_n, stages)
    with pytest.raises(ScheduleBridgeError):
        sdpa_schedule_from_candidate(candidate, _sdpa_problem())


def test_sdpa_mapping_rejects_oversized_head_dim() -> None:
    candidate = CandidateParameters("c.sdpa", 16, 16, 2)
    with pytest.raises(ScheduleBridgeError):
        sdpa_schedule_from_candidate(candidate, _sdpa_problem(300))


def test_sdpa_rewrite_assessment_matches_direct_schedule_assessment() -> None:
    problem = _sdpa_problem()
    for candidate in (
        CandidateParameters("c.small", 16, 16, 2),
        CandidateParameters("c.big", 128, 128, 2),
    ):
        schedule = sdpa_schedule_from_candidate(candidate, problem)
        assert assess_sdpa_rewrite(candidate, problem, 89) == assess_sdpa_schedule(
            problem, schedule, 89
        )


def test_sdpa_rewrite_eligibility_gates_on_resources_and_mapping() -> None:
    problem = _sdpa_problem()
    assert sdpa_rewrite_eligible(CandidateParameters("c.small", 16, 16, 2), problem, 89)
    # shared = (128 + 2*128) * 256 * 2 = 196608 > 101376 sm89 limit
    oversized = CandidateParameters("c.big", 128, 128, 2)
    assert not sdpa_rewrite_eligible(oversized, _sdpa_problem(256), 89)
    assert not sdpa_rewrite_eligible(CandidateParameters("c.bad", 17, 16, 2), problem, 89)
    assert not sdpa_rewrite_eligible(CandidateParameters("c.sm", 16, 16, 2), problem, 99)


def test_rwkv7_kind_and_chunk_follow_sequence_length() -> None:
    candidate = CandidateParameters("c.rwkv7", 16, 16, 1)
    recurrent = rwkv7_schedule_from_candidate(candidate, _rwkv7_problem(1))
    assert recurrent.kind is Rwkv7ScheduleKind.RECURRENT
    assert recurrent.chunk_size == 1
    for sequence, chunk in ((16, 16), (20, 32), (32, 32), (100, 64)):
        schedule = rwkv7_schedule_from_candidate(candidate, _rwkv7_problem(sequence))
        assert schedule.kind is Rwkv7ScheduleKind.CHUNK
        assert schedule.chunk_size == chunk


def test_rwkv7_roundtrip_is_identity() -> None:
    candidate = CandidateParameters("c.rwkv7", 32, 64, 2)
    schedule = rwkv7_schedule_from_candidate(candidate, _rwkv7_problem(32))
    assert schedule == Rwkv7Schedule(Rwkv7ScheduleKind.CHUNK, 32, 64, 32, BRIDGE_NUM_WARPS, 2)
    assert candidate_from_rwkv7_schedule(schedule, "c.rwkv7") == candidate


@pytest.mark.parametrize("tile_m,stages", [(20, 2), (16, 4)])
def test_rwkv7_mapping_rejects_unmappable_candidates(tile_m: int, stages: int) -> None:
    candidate = CandidateParameters("c.bad", tile_m, 16, stages)
    with pytest.raises(ScheduleBridgeError):
        rwkv7_schedule_from_candidate(candidate, _rwkv7_problem(32))


def test_rwkv7_rewrite_eligibility_gates_on_resources_and_mapping() -> None:
    problem = _rwkv7_problem(32)
    assert rwkv7_rewrite_eligible(CandidateParameters("c.small", 16, 16, 2), problem, 89)
    assert not rwkv7_rewrite_eligible(CandidateParameters("c.bad", 20, 16, 2), problem, 89)
    assessment = assess_rwkv7_rewrite(CandidateParameters("c.small", 16, 16, 2), problem, 89)
    assert assessment == assess_rwkv7_schedule(
        problem, rwkv7_schedule_from_candidate(CandidateParameters("c.small", 16, 16, 2), problem), 89
    )


def test_bridge_rejects_wrong_types_and_empty_ids() -> None:
    candidate = CandidateParameters("c.sdpa", 16, 16, 2)
    schedule = sdpa_schedule_from_candidate(candidate, _sdpa_problem())
    with pytest.raises(ScheduleBridgeError):
        candidate_from_sdpa_schedule(schedule, "")
    with pytest.raises(ScheduleBridgeError):
        sdpa_schedule_from_candidate(candidate, _rwkv7_problem(4))  # type: ignore[arg-type]
    with pytest.raises(ScheduleBridgeError):
        rwkv7_schedule_from_candidate(candidate, _sdpa_problem())  # type: ignore[arg-type]
    with pytest.raises(ScheduleBridgeError):
        candidate_from_rwkv7_schedule(schedule, "c.id")  # type: ignore[arg-type]
