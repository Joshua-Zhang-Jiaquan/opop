from __future__ import annotations

from collections.abc import Callable

import pytest

from opop.gpu.contracts import (
    Backend,
    CandidateId,
    Capability,
    CheckStatus,
    ContractValidationError,
    DispatchRule,
    DType,
    EnvironmentId,
    KernelCandidate,
    LaunchSpec,
    LayoutSpec,
    MalformedContractError,
    Measurement,
    MeasurementId,
    MeasurementStatus,
    MemoryBuffer,
    MemoryPlan,
    NamedInt,
    OperationId,
    OperationKind,
    PairOrder,
    RegionId,
    RegionKind,
    ResourceLimits,
    ResourceUsage,
    RuleId,
    ScheduleSpec,
    SemanticOperation,
    SemanticRegion,
    ShapeRange,
    SuiteCase,
    SuiteCaseId,
    SuiteId,
    SuiteManifest,
    TensorId,
    TensorRole,
    TensorSpec,
    TimingPair,
    VerificationCheck,
    VerificationReport,
    VerificationReportId,
    content_id,
    decode_contract,
    encode_contract,
)

EnumOwner = (
    Capability | DispatchRule | KernelCandidate | Measurement | MemoryBuffer
    | ScheduleSpec | SemanticOperation | SemanticRegion | SuiteManifest | TensorSpec
    | TimingPair | VerificationCheck | VerificationReport
)


def _digest(character: str) -> str:
    return f"sha256:{character * 64}"


def _enum_constructors() -> tuple[tuple[str, Callable[[], EnumOwner]], ...]:
    launch = LaunchSpec((1, 1, 1), (32, 1, 1), 1, 1)
    schedule = ScheduleSpec(Backend.TRITON, (NamedInt("tile", 16),), launch)
    layout = LayoutSpec(("N",), (1,))
    tensor = TensorSpec(TensorId("input"), (1,), DType.FP16, layout, TensorRole.INPUT)
    operation = SemanticOperation(OperationId("copy"), OperationKind.SCALE, (tensor.id,), (tensor.id,))
    check = VerificationCheck("forward", CheckStatus.PASS, None)
    suite_case = SuiteCase(SuiteCaseId("case.one"), RegionId("region.one"), 0)
    return (
        ("schedule.backend", lambda: ScheduleSpec("invalid", (), launch)),
        ("memory.buffer.space", lambda: MemoryBuffer("buffer", TensorId("input"), "invalid", 1, 1)),
        (
            "candidate.mode",
            lambda: KernelCandidate(
                CandidateId("candidate.one"),
                RegionId("region.one"),
                89,
                schedule,
                MemoryPlan((), 0),
                ResourceUsage(1, 0, 32),
                ResourceLimits(255, 49_152, 1_024),
                "invalid",
                None,
                None,
            ),
        ),
        ("tensor.dtype", lambda: TensorSpec(TensorId("input"), (1,), "invalid", layout, "input")),
        ("tensor.role", lambda: TensorSpec(TensorId("input"), (1,), DType.FP16, layout, "invalid")),
        ("operation.kind", lambda: SemanticOperation(OperationId("copy"), "invalid", (), (TensorId("input"),))),
        (
            "region.kind",
            lambda: SemanticRegion(
                RegionId("region.one"),
                "invalid",
                (tensor,),
                (operation,),
                (tensor.id,),
                (tensor.id,),
            ),
        ),
        ("capability.mode", lambda: Capability("triton", "invalid")),
        (
            "suite.phase",
            lambda: SuiteManifest(SuiteId("suite.one"), "invalid", _digest("1"), (suite_case,)),
        ),
        ("verification.check.status", lambda: VerificationCheck("forward", "invalid", None)),
        (
            "verification.status",
            lambda: VerificationReport(
                VerificationReportId("verification.one"),
                CandidateId("candidate.one"),
                EnvironmentId("environment.one"),
                SuiteId("suite.one"),
                "invalid",
                (check,),
                _digest("1"),
                _digest("2"),
                _digest("3"),
            ),
        ),
        ("timing.order", lambda: TimingPair("invalid", 1, 1)),
        (
            "measurement.status",
            lambda: Measurement(
                MeasurementId("measurement.one"),
                CandidateId("candidate.one"),
                SuiteId("suite.one"),
                EnvironmentId("environment.one"),
                "invalid",
                (),
                0.0,
                0.0,
                0,
            ),
        ),
        (
            "dispatch.rule.region_kind",
            lambda: DispatchRule(
                RuleId("rule.one"),
                CandidateId("candidate.one"),
                VerificationReportId("verification.one"),
                "invalid",
                DType.FP16,
                89,
                (ShapeRange("N", 1, 1),),
                0,
            ),
        ),
        (
            "dispatch.rule.dtype",
            lambda: DispatchRule(
                RuleId("rule.one"),
                CandidateId("candidate.one"),
                VerificationReportId("verification.one"),
                RegionKind.SDPA,
                "invalid",
                89,
                (ShapeRange("N", 1, 1),),
                0,
            ),
        ),
    )


@pytest.mark.parametrize(("path", "construct"), _enum_constructors())
def test_direct_construction_rejects_invalid_enum_values(
    path: str,
    construct: Callable[[], EnumOwner],
) -> None:
    # Given an invalid string at an enum-typed dataclass field.
    # When the owner is constructed directly.
    # Then the contract reports its typed validation path before other logic runs.
    with pytest.raises(ContractValidationError, match=path.replace(".", r"\.")):
        construct()


def _measurement() -> Measurement:
    return Measurement(
        MeasurementId("measurement.one"),
        CandidateId("candidate.one"),
        SuiteId("suite.one"),
        EnvironmentId("environment.one"),
        MeasurementStatus.COMPLETE,
        (TimingPair(PairOrder.AB, 10, 8),),
        1.25,
        0.5,
        1_024,
    )


@pytest.mark.parametrize(
    ("float_token", "integer_token", "path"),
    [
        (b'"throughput_ratio":1.25', b'"throughput_ratio":1', "throughput_ratio"),
        (b'"gpu_seconds":0.5', b'"gpu_seconds":1', "gpu_seconds"),
    ],
)
def test_decoder_rejects_integer_tokens_for_float_metrics(
    float_token: bytes,
    integer_token: bytes,
    path: str,
) -> None:
    # Given canonical measurement bytes with a JSON integer substituted for a float token.
    document = encode_contract(_measurement()).replace(float_token, integer_token)

    # When the document crosses the decoder.
    # Then it fails closed rather than normalizing the token and changing canonical bytes.
    with pytest.raises(MalformedContractError, match=path):
        decode_contract(document)


def test_valid_measurement_round_trip_preserves_bytes_and_content_id() -> None:
    # Given a valid measurement whose float metrics use canonical float tokens.
    measurement = _measurement()
    encoded = encode_contract(measurement)

    # When the canonical document is decoded and re-encoded.
    decoded = decode_contract(encoded)

    # Then both the serialized bytes and content identity remain stable.
    assert encode_contract(decoded) == encoded
    assert content_id(decoded) == content_id(measurement)
