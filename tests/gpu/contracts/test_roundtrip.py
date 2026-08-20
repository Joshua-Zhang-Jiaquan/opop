from __future__ import annotations

import json

import pytest

from opop.gpu.contracts import (
    Backend,
    CandidateId,
    CandidateMode,
    Capability,
    CapabilityMode,
    CheckStatus,
    CheckpointId,
    CheckpointManifest,
    ContentId,
    Contract,
    DispatchPortfolio,
    DispatchRule,
    DType,
    EnvironmentId,
    EnvironmentManifest,
    FileDigest,
    KernelCandidate,
    LaunchSpec,
    LineageManifest,
    Measurement,
    MeasurementId,
    MeasurementStatus,
    MemoryBuffer,
    MemoryPlan,
    MemorySpace,
    NamedInt,
    PackageVersion,
    PairOrder,
    PortfolioId,
    RegionKind,
    ResourceLimits,
    ResourceUsage,
    RuleId,
    ScheduleSpec,
    SemanticRegion,
    ShapeRange,
    SuiteCase,
    SuiteCaseId,
    SuiteId,
    SuiteManifest,
    SuitePhase,
    TensorId,
    TimingPair,
    VerificationCheck,
    VerificationReport,
    VerificationReportId,
    VerificationStatus,
    canonical_json_bytes,
    content_id,
    decode_contract,
    encode_contract,
)


def _digest(character: str) -> ContentId:
    return ContentId(f"sha256:{character * 64}")


@pytest.mark.parametrize("fixture_name", ["sdpa_region", "rwkv_region"])
def test_complete_region_round_trips_with_identical_content_id(
    fixture_name: str,
    request: pytest.FixtureRequest,
) -> None:
    # Given a complete semantic region for one supported operation family.
    region: SemanticRegion = request.getfixturevalue(fixture_name)

    # When it crosses the canonical schema boundary.
    encoded = encode_contract(region)
    decoded = decode_contract(encoded)

    # Then structure, canonical bytes, and the content-addressed identity agree.
    assert decoded == region
    assert encode_contract(decoded) == encoded
    assert content_id(decoded) == content_id(region)


def test_all_manifest_candidate_evidence_and_portfolio_roots_round_trip(
    sdpa_region: SemanticRegion,
    candidate_id: CandidateId,
) -> None:
    # Given one valid instance of every non-region root contract.
    source_id = _digest("1")
    binary_id = _digest("2")
    protocol_id = _digest("3")
    schedule = ScheduleSpec(
        backend=Backend.TRITON,
        tiles=(NamedInt("block_m", 64), NamedInt("block_n", 64)),
        launch=LaunchSpec(grid=(8, 1, 1), block=(128, 1, 1), num_warps=4, num_stages=3),
    )
    memory = MemoryPlan(
        buffers=(MemoryBuffer("q_tile", TensorId("q"), MemorySpace.SHARED, 16_384, 16),),
        peak_bytes=16_384,
    )
    candidate = KernelCandidate(
        id=candidate_id,
        region_id=sdpa_region.id,
        target_sm=89,
        schedule=schedule,
        memory_plan=memory,
        resources=ResourceUsage(64, 16_384, 128),
        limits=ResourceLimits(255, 99_000, 1_024),
        mode=CandidateMode.EXECUTE,
        source_id=source_id,
        binary_id=binary_id,
    )
    environment = EnvironmentManifest(
        id=EnvironmentId("environment.sm89"),
        python_version="3.12.3",
        platform="linux-x86_64",
        target_sm=89,
        driver_version="591.74",
        cuda_version="13.0",
        packages=(PackageVersion("triton", "3.7.1", _digest("4")),),
        capabilities=(Capability("triton", CapabilityMode.EXECUTE),),
    )
    checkpoint = CheckpointManifest(
        id=CheckpointId("checkpoint.rwkv7"),
        repository="SII-Jiaquan/StateDiffRWKV-2.9B-trajectory4096-pretrained",
        revision="2c1d07678f833f5525c8f8d225a5199bdc028bbf",
        files=(FileDigest("model.safetensors", 42, _digest("5")),),
        config_id=_digest("6"),
        code_id=_digest("7"),
    )
    suite = SuiteManifest(
        id=SuiteId("suite.sdpa.tuning"),
        phase=SuitePhase.TUNING,
        protocol_id=protocol_id,
        cases=(SuiteCase(SuiteCaseId("case.sdpa.001"), sdpa_region.id, 17),),
    )
    report = VerificationReport(
        id=VerificationReportId("verification.sdpa.001"),
        candidate_id=candidate_id,
        environment_id=environment.id,
        suite_id=suite.id,
        status=VerificationStatus.PASS,
        checks=(VerificationCheck("forward", CheckStatus.PASS, _digest("8")),),
        reference_id=_digest("9"),
        binary_id=binary_id,
        tolerance_id=_digest("a"),
    )
    measurement = Measurement(
        id=MeasurementId("measurement.sdpa.001"),
        candidate_id=candidate_id,
        suite_id=suite.id,
        environment_id=environment.id,
        status=MeasurementStatus.COMPLETE,
        pairs=(TimingPair(PairOrder.AB, 1_000, 800), TimingPair(PairOrder.BA, 1_010, 810)),
        throughput_ratio=1.25,
        gpu_seconds=0.01,
        peak_memory_bytes=1_048_576,
    )
    lineage = LineageManifest(candidate_id, (), ("seed",), 17, 0)
    portfolio = DispatchPortfolio(
        id=PortfolioId("portfolio.sdpa.sm89"),
        target_sm=89,
        rules=(
            DispatchRule(
                id=RuleId("rule.sdpa.fp16"),
                candidate_id=candidate_id,
                verification_report_id=report.id,
                region_kind=RegionKind.SDPA,
                dtype=DType.FP16,
                target_sm=89,
                shape_ranges=(ShapeRange("S", 1, 4096, 8),),
                priority=0,
            ),
        ),
        reference_fallback=None,
        frozen=True,
    )
    roots: tuple[Contract, ...] = (
        candidate,
        environment,
        checkpoint,
        suite,
        report,
        measurement,
        lineage,
        portfolio,
    )

    # When each root crosses the codec independently.
    decoded = tuple(decode_contract(encode_contract(root)) for root in roots)

    # Then every package-local type round-trips without sharing another domain schema.
    assert decoded == roots


def test_canonical_order_permutations_produce_identical_bytes_and_id() -> None:
    # Given two byte-distinct JSON documents with the same exact envelope and payload.
    first = '{"schema":"opop.gpu.contract","version":1,"kind":"lineage_manifest","payload":{"candidate_id":"candidate.vector","parent_ids":[],"transformations":["seed"],"seed":17,"generation":0}}'
    second = '{"payload":{"generation":0,"seed":17,"transformations":["seed"],"parent_ids":[],"candidate_id":"candidate.vector"},"kind":"lineage_manifest","version":1,"schema":"opop.gpu.contract"}'

    # When both documents are parsed and canonically re-encoded.
    first_contract = decode_contract(first)
    second_contract = decode_contract(second)

    # Then key order cannot alter canonical bytes or content identity.
    assert canonical_json_bytes(first_contract) == canonical_json_bytes(second_contract)
    assert content_id(first_contract) == content_id(second_contract)


def test_content_id_matches_known_sha256_vector() -> None:
    # Given a fixed lineage with a precomputed canonical JSON vector.
    lineage = LineageManifest(CandidateId("candidate.vector"), (), ("seed",), 17, 0)
    expected_bytes = b'{"kind":"lineage_manifest","payload":{"candidate_id":"candidate.vector","generation":0,"parent_ids":[],"seed":17,"transformations":["seed"]},"schema":"opop.gpu.contract","version":1}'

    # When canonical bytes and its content ID are requested.
    encoded = canonical_json_bytes(lineage)
    identifier = content_id(lineage)

    # Then the exact envelope and independently fixed digest remain stable.
    assert encoded == expected_bytes
    assert identifier == ContentId("sha256:3f874251f4e0a4905017a25fdbbda8315e7a127b4daa514eff503b3b11245527")
    assert json.loads(encoded) == json.loads(expected_bytes)
