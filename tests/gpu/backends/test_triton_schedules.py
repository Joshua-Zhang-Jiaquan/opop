from __future__ import annotations

import pytest

from opop.gpu.backends.triton import (
    Rwkv7Schedule,
    Rwkv7ScheduleKind,
    ScheduleValidationError,
    SdpaSchedule,
    assess_sdpa_schedule,
    enumerate_rwkv7_schedules,
    enumerate_sdpa_schedules,
)
from opop.gpu.contracts import DType
from opop.gpu.frontends import LacesRwkv7Problem, SdpaPhase, SdpaProblem


def _sdpa() -> SdpaProblem:
    return SdpaProblem(2, 129, 193, 8, 2, 64, DType.BF16, True, SdpaPhase.FORWARD)


def _rwkv7() -> LacesRwkv7Problem:
    return LacesRwkv7Problem(2, 96, 4, 64, 64, DType.BF16, True)


def test_sdpa_schedule_enumeration_is_bounded_deterministic_and_safe() -> None:
    first = enumerate_sdpa_schedules(_sdpa(), 89)
    second = enumerate_sdpa_schedules(_sdpa(), 89)

    assert first == second
    assert 2 <= len(first) <= 36
    assert len(set(first)) == len(first)
    assert all(assess_sdpa_schedule(_sdpa(), schedule, 89).eligible for schedule in first)


def test_sdpa_resource_overflow_and_unknown_sm_are_ineligible() -> None:
    oversized = SdpaSchedule(128, 128, 256, 8, 4)

    overflow = assess_sdpa_schedule(_sdpa(), oversized, 89)
    unknown_sm = assess_sdpa_schedule(_sdpa(), oversized, 91)

    assert not overflow.eligible
    assert overflow.reason == "resource_limit_exceeded"
    assert not unknown_sm.eligible
    assert unknown_sm.reason == "unsupported_target_sm"


def test_rwkv7_enumeration_contains_bounded_recurrent_and_chunk_schedules() -> None:
    schedules = enumerate_rwkv7_schedules(_rwkv7(), 89)

    assert schedules == enumerate_rwkv7_schedules(_rwkv7(), 89)
    assert 2 <= len(schedules) <= 16
    assert {schedule.kind for schedule in schedules} == {
        Rwkv7ScheduleKind.RECURRENT,
        Rwkv7ScheduleKind.CHUNK,
    }
    assert all(schedule.chunk_size <= 64 for schedule in schedules)


def test_invalid_typed_schedule_parameters_are_rejected() -> None:
    with pytest.raises(ScheduleValidationError):
        SdpaSchedule(15, 32, 64, 4, 2)
    with pytest.raises(ScheduleValidationError):
        Rwkv7Schedule(Rwkv7ScheduleKind.RECURRENT, 32, 32, 16, 4, 1)
