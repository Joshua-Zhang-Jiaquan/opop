from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import fmean, pstdev
from typing import Final, Protocol, assert_never

from opop.gpu.contracts import Measurement, MeasurementStatus, PairOrder, SuiteCase

from .errors import (
    BackendIdentityMismatchError,
    BinaryIdentityMismatchError,
    EnvironmentIdentityMismatchError,
    IdentityMismatchError,
    InvalidObservationError,
    SuiteIdentityMismatchError,
)
from .records import (
    BenchmarkIdentity,
    CandidateFailure,
    CaseRecord,
    EnvironmentInvalid,
    EnvironmentSnapshot,
    MeasurementPolicy,
    MeasurementRequest,
    PairOutcome,
    PairSample,
    WarmupOutcome,
    WarmupReport,
)
from .stats import aggregate_ratio, case_mean_log_ratio

POLICY: Final = MeasurementPolicy()
WARMUPS: Final = POLICY.warmup_count
PAIRS: Final = POLICY.pair_count
COOLDOWN_SECONDS: Final = POLICY.cooldown_seconds
MAX_ATTEMPTS: Final = POLICY.max_attempts


class PairTimer(Protocol):
    def warmup(self, case: SuiteCase) -> WarmupOutcome: ...

    def measure_pair(self, case: SuiteCase, order: PairOrder) -> PairOutcome: ...


class EnvironmentProbe(Protocol):
    def observe_environment(self, case: SuiteCase) -> EnvironmentSnapshot: ...

    def cooldown(self, case: SuiteCase, max_seconds: int) -> EnvironmentSnapshot: ...


class BenchmarkRunner(PairTimer, EnvironmentProbe, Protocol):
    pass


@dataclass(frozen=True, slots=True)
class _AttemptResult:
    observations: tuple[PairSample, ...] | None
    failure: CandidateFailure | None
    gpu_seconds: float
    peak_memory_bytes: int


@dataclass(frozen=True, slots=True)
class _FailedResult:
    status: MeasurementStatus
    attempts: int
    failure: CandidateFailure | None
    gpu_seconds: float
    peak_memory_bytes: int


def pair_schedule(seed: int, case_seed: int = 0) -> tuple[PairOrder, ...]:
    orders = [PairOrder.AB] * POLICY.ab_pair_count + [PairOrder.BA] * POLICY.ba_pair_count
    random.Random((seed << 64) | case_seed).shuffle(orders)
    return tuple(orders)


pair_orders = pair_schedule


def within_pair_clock_cv(sm_clock_mhz: tuple[float, ...]) -> float:
    if not sm_clock_mhz or any(not math.isfinite(value) or value <= 0 for value in sm_clock_mhz):
        raise InvalidObservationError("sm_clock_mhz", "must contain positive finite samples")
    mean_clock = fmean(sm_clock_mhz)
    return pstdev(sm_clock_mhz, mu=mean_clock) / mean_clock


def _environment_ready(snapshot: EnvironmentSnapshot) -> bool:
    return (
        snapshot.utilization_percent < 5.0
        and snapshot.temperature_c < 65.0
        and not snapshot.reset_or_xid
        and not snapshot.competing_process
    )


def _pair_environment_valid(pair: PairSample) -> bool:
    return pair.maximum_temperature_c <= 87.0 and within_pair_clock_cv(pair.sm_clock_mhz) <= 0.10


def _require_identity(expected: BenchmarkIdentity, actual: BenchmarkIdentity) -> None:
    if actual.backend is not expected.backend:
        raise BackendIdentityMismatchError("backend", expected.backend, actual.backend)
    if actual.suite_id != expected.suite_id:
        raise SuiteIdentityMismatchError("suite_id", expected.suite_id, actual.suite_id)
    if actual.environment_id != expected.environment_id:
        raise EnvironmentIdentityMismatchError("environment_id", expected.environment_id, actual.environment_id)
    if actual.baseline_binary_id != expected.baseline_binary_id:
        raise BinaryIdentityMismatchError("baseline_binary_id", expected.baseline_binary_id, actual.baseline_binary_id)
    if actual.candidate_binary_id != expected.candidate_binary_id:
        raise BinaryIdentityMismatchError("candidate_binary_id", expected.candidate_binary_id, actual.candidate_binary_id)


def _failed_record(request: MeasurementRequest, case: SuiteCase, result: _FailedResult) -> CaseRecord:
    measurement = Measurement(
        request.measurement_id,
        request.candidate_id,
        request.identity.suite_id,
        request.identity.environment_id,
        result.status,
        (),
        0.0,
        result.gpu_seconds,
        result.peak_memory_bytes,
    )
    failure_kind = None if result.failure is None else result.failure.kind
    return CaseRecord(case.id, measurement, request.identity, result.attempts, failure_kind)


def _attempt_case(request: MeasurementRequest, case: SuiteCase, runner: BenchmarkRunner) -> _AttemptResult:
    gpu_seconds = 0.0
    peak_memory_bytes = 0
    snapshot = runner.observe_environment(case)
    if not _environment_ready(snapshot):
        snapshot = runner.cooldown(case, COOLDOWN_SECONDS)
    if not _environment_ready(snapshot):
        return _AttemptResult(None, None, gpu_seconds, peak_memory_bytes)
    for _ in range(WARMUPS):
        match runner.warmup(case):
            case WarmupReport() as report:
                gpu_seconds += report.gpu_seconds
                peak_memory_bytes = max(peak_memory_bytes, report.peak_memory_bytes)
            case CandidateFailure() as failure:
                gpu_seconds += failure.gpu_seconds
                peak_memory_bytes = max(peak_memory_bytes, failure.peak_memory_bytes)
                return _AttemptResult((), failure, gpu_seconds, peak_memory_bytes)
            case EnvironmentInvalid() as invalid:
                gpu_seconds += invalid.gpu_seconds
                peak_memory_bytes = max(peak_memory_bytes, invalid.peak_memory_bytes)
                return _AttemptResult(None, None, gpu_seconds, peak_memory_bytes)
            case None:
                pass
            case invalid_warmup:
                assert_never(invalid_warmup)
    observations: list[PairSample] = []
    for expected_order in pair_schedule(request.seed, case.seed):
        match runner.measure_pair(case, expected_order):
            case PairSample() as observation:
                _require_identity(request.identity, observation.identity)
                if observation.pair.order is not expected_order:
                    raise IdentityMismatchError("pair_order", expected_order, observation.pair.order)
                gpu_seconds += observation.gpu_seconds
                peak_memory_bytes = max(peak_memory_bytes, observation.peak_memory_bytes)
                if not _pair_environment_valid(observation):
                    return _AttemptResult(None, None, gpu_seconds, peak_memory_bytes)
                observations.append(observation)
            case CandidateFailure() as failure:
                gpu_seconds += failure.gpu_seconds
                peak_memory_bytes = max(peak_memory_bytes, failure.peak_memory_bytes)
                return _AttemptResult((), failure, gpu_seconds, peak_memory_bytes)
            case EnvironmentInvalid() as invalid:
                gpu_seconds += invalid.gpu_seconds
                peak_memory_bytes = max(peak_memory_bytes, invalid.peak_memory_bytes)
                return _AttemptResult(None, None, gpu_seconds, peak_memory_bytes)
            case invalid_pair:
                assert_never(invalid_pair)
    return _AttemptResult(tuple(observations), None, gpu_seconds, peak_memory_bytes)


def measure_case(request: MeasurementRequest, case: SuiteCase, runner: BenchmarkRunner) -> CaseRecord:
    gpu_seconds = 0.0
    peak_memory_bytes = 0
    for attempt in range(1, MAX_ATTEMPTS + 1):
        result = _attempt_case(request, case, runner)
        gpu_seconds += result.gpu_seconds
        peak_memory_bytes = max(peak_memory_bytes, result.peak_memory_bytes)
        if result.failure is not None:
            failed = _FailedResult(
                MeasurementStatus.CANDIDATE_FAILURE,
                attempt,
                result.failure,
                gpu_seconds,
                peak_memory_bytes,
            )
            return _failed_record(request, case, failed)
        if result.observations is None:
            continue
        pairs = tuple(observation.pair for observation in result.observations)
        measurement = Measurement(
            request.measurement_id,
            request.candidate_id,
            request.identity.suite_id,
            request.identity.environment_id,
            MeasurementStatus.COMPLETE,
            pairs,
            aggregate_ratio((case_mean_log_ratio(pairs),)),
            gpu_seconds,
            peak_memory_bytes,
        )
        return CaseRecord(case.id, measurement, request.identity, attempt, None)
    failed = _FailedResult(
        MeasurementStatus.ENVIRONMENT_INVALID,
        MAX_ATTEMPTS,
        None,
        gpu_seconds,
        peak_memory_bytes,
    )
    return _failed_record(request, case, failed)
