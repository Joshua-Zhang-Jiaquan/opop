from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import opop.gpu.bench as bench
from opop.gpu.bench import (
    BackendIdentityMismatchError,
    BenchmarkIdentity,
    CandidateFailure,
    CandidateFailureKind,
    CompletePair,
    EnvironmentInvalid,
    EnvironmentSnapshot,
    IdentityMismatchError,
    MeasurementRequest,
    PairOrder,
    measure_case,
    pair_orders,
)
from opop.gpu.contracts import (
    Backend,
    CandidateId,
    ContentId,
    EnvironmentId,
    MeasurementId,
    MeasurementStatus,
    RegionId,
    SuiteCase,
    SuiteCaseId,
    SuiteId,
    TimingPair,
)


def _digest(character: str) -> ContentId:
    return ContentId(f"sha256:{character * 64}")


def _identity(*, backend: Backend = Backend.TRITON) -> BenchmarkIdentity:
    return BenchmarkIdentity(
        suite_id=SuiteId("suite.sdpa"),
        environment_id=EnvironmentId("environment.sm89"),
        backend=backend,
        baseline_binary_id=_digest("a"),
        candidate_binary_id=_digest("b"),
    )


def _request() -> MeasurementRequest:
    return MeasurementRequest(
        measurement_id=MeasurementId("measurement.case.one"),
        candidate_id=CandidateId("candidate.one"),
        identity=_identity(),
        seed=17,
    )


class SyntheticRunner:
    def __init__(
        self,
        outcomes: list[CompletePair | CandidateFailure | EnvironmentInvalid],
        warmup_report: bench.WarmupReport | None = None,
    ) -> None:
        self.outcomes = outcomes
        self.warmup_report = warmup_report
        self.warmups = 0
        self.orders: list[PairOrder] = []
        self.cooldowns = 0
        self.snapshot = EnvironmentSnapshot(4.999, 64.999, False, False)

    def observe_environment(self, case: SuiteCase) -> EnvironmentSnapshot:
        return self.snapshot

    def cooldown(self, case: SuiteCase, max_seconds: int) -> EnvironmentSnapshot:
        assert max_seconds == 600
        self.cooldowns += 1
        return self.snapshot

    def warmup(self, case: SuiteCase) -> bench.WarmupReport | None:
        self.warmups += 1
        return self.warmup_report

    def measure_pair(self, case: SuiteCase, order: PairOrder) -> CompletePair | CandidateFailure | EnvironmentInvalid:
        self.orders.append(order)
        if self.outcomes:
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, CompletePair):
                return CompletePair(
                    TimingPair(order, outcome.pair.baseline_ns, outcome.pair.candidate_ns),
                    outcome.identity,
                    outcome.sm_clock_mhz,
                    outcome.maximum_temperature_c,
                    outcome.gpu_seconds,
                    outcome.peak_memory_bytes,
                )
            return outcome
        return CompletePair(
            pair=TimingPair(order, 200, 100),
            identity=_identity(),
            sm_clock_mhz=(2_000.0, 2_000.0),
            maximum_temperature_c=87.0,
            gpu_seconds=0.0000003,
            peak_memory_bytes=1_024,
        )


def _case() -> SuiteCase:
    return SuiteCase(SuiteCaseId("case.one"), RegionId("region.one"), 3)


def test_valid_case_uses_exact_protocol_and_records_contract_measurement() -> None:
    # Given a synthetic runner at every environmental boundary that remains valid.
    runner = SyntheticRunner([])

    # When one case is measured.
    record = measure_case(_request(), _case(), runner)

    # Then acquisition is exactly ten warmups and fifty balanced shuffled pairs.
    assert runner.warmups == 10
    assert len(record.measurement.pairs) == 50
    assert runner.orders == list(pair_orders(17, _case().seed))
    assert runner.orders.count(PairOrder.AB) == 25
    assert runner.orders.count(PairOrder.BA) == 25
    assert record.measurement.status is MeasurementStatus.COMPLETE
    assert record.measurement.throughput_ratio == pytest.approx(2.0)


def test_warmup_costs_contribute_to_measurement_resources() -> None:
    # Given every warmup consumes recorded GPU time and more memory than a timed pair.
    runner = SyntheticRunner([], bench.WarmupReport(gpu_seconds=0.5, peak_memory_bytes=2_048))

    # When one valid case is measured.
    record = measure_case(_request(), _case(), runner)

    # Then all ten warmups and fifty pairs contribute to the resource totals.
    assert record.measurement.gpu_seconds == pytest.approx(5.000015)
    assert record.measurement.peak_memory_bytes == 2_048


@pytest.mark.parametrize(
    ("snapshot", "valid"),
    [
        (EnvironmentSnapshot(4.999, 64.999, False, False), True),
        (EnvironmentSnapshot(5.0, 64.0, False, False), False),
        (EnvironmentSnapshot(4.0, 65.0, False, False), False),
        (EnvironmentSnapshot(0.0, 20.0, True, False), False),
        (EnvironmentSnapshot(0.0, 20.0, False, True), False),
    ],
)
def test_environment_gate_has_strict_utilization_and_temperature_boundaries(
    snapshot: EnvironmentSnapshot,
    valid: bool,
) -> None:
    # Given a boundary environment reading before a case.
    runner = SyntheticRunner([])
    runner.snapshot = snapshot

    # When the case is measured, then a persistently invalid gate retries once.
    record = measure_case(_request(), _case(), runner)
    assert (record.measurement.status is MeasurementStatus.COMPLETE) is valid
    assert runner.cooldowns == (0 if valid else 2)


@pytest.mark.parametrize(
    ("clocks", "temperature", "expected"),
    [
        ((900.0, 1_100.0), 87.0, MeasurementStatus.COMPLETE),
        ((899.0, 1_101.0), 87.0, MeasurementStatus.ENVIRONMENT_INVALID),
        ((1_000.0, 1_000.0), 87.001, MeasurementStatus.ENVIRONMENT_INVALID),
    ],
)
def test_pair_clock_cv_and_temperature_boundaries(
    clocks: tuple[float, ...],
    temperature: float,
    expected: MeasurementStatus,
) -> None:
    # Given both attempts observe the same post-pair environmental boundary.
    complete = CompletePair(TimingPair(PairOrder.AB, 100, 100), _identity(), clocks, temperature, 0.1, 1)
    runner = SyntheticRunner([complete, complete])

    # When measured, then CV exactly ten percent and temperature exactly 87 C are valid.
    record = measure_case(_request(), _case(), runner)
    assert record.measurement.status is expected


def test_environmental_group_is_retried_once_without_sample_repair() -> None:
    # Given the first pair of the first attempt is environmentally invalid.
    runner = SyntheticRunner([EnvironmentInvalid("xid", gpu_seconds=1.0, peak_memory_bytes=4_096)])

    # When the group is measured, then the whole group restarts and succeeds.
    record = measure_case(_request(), _case(), runner)
    assert runner.warmups == 20
    assert len(record.measurement.pairs) == 50
    assert record.attempts == 2
    assert record.measurement.gpu_seconds == pytest.approx(1.000015)
    assert record.measurement.peak_memory_bytes == 4_096


@pytest.mark.parametrize("kind", list(CandidateFailureKind))
def test_every_candidate_failure_kind_produces_zero_measurement(kind: CandidateFailureKind) -> None:
    # Given an unsupported, incorrect, OOM, timeout, or fallback outcome.
    runner = SyntheticRunner([CandidateFailure(kind)])

    # When measured, then no replacement sample is selected and the case is zero evidence.
    record = measure_case(_request(), _case(), runner)
    assert record.measurement.status is MeasurementStatus.CANDIDATE_FAILURE
    assert record.measurement.pairs == ()
    assert record.measurement.throughput_ratio == 0.0
    assert record.failure is kind


def test_observed_backend_and_binary_identity_must_match_request() -> None:
    # Given a pair attributed to the wrong backend.
    pair = CompletePair(TimingPair(PairOrder.AB, 100, 100), _identity(backend=Backend.CUDA), (1_000.0,), 60.0, 0.1, 1)

    # When acquisition sees it, then identity drift is rejected rather than scored.
    with pytest.raises(BackendIdentityMismatchError):
        measure_case(_request(), _case(), SyntheticRunner([pair]))

    wrong_binary = BenchmarkIdentity(SuiteId("suite.sdpa"), EnvironmentId("environment.sm89"), Backend.TRITON, _digest("a"), _digest("c"))
    pair = CompletePair(TimingPair(PairOrder.AB, 100, 100), wrong_binary, (1_000.0,), 60.0, 0.1, 1)
    with pytest.raises(IdentityMismatchError):
        measure_case(_request(), _case(), SyntheticRunner([pair]))


def test_benchmark_import_hygiene_excludes_runtime_and_heavy_gpu_packages() -> None:
    # Given a fresh interpreter rather than the full suite's shared imports.
    probe = (
        "import sys; import opop.gpu.bench; "
        "forbidden=('torch','opop.gpu.runtime','opop.model','opop.solver'); "
        "assert not any(name == prefix or name.startswith(prefix + '.') "
        "for prefix in forbidden for name in sys.modules)"
    )

    # When loaded in isolation, no forbidden package may enter sys.modules.
    result = subprocess.run(
        [sys.executable, "-c", probe],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[3] / "src"),
        },
    )
    assert result.returncode == 0, result.stderr
