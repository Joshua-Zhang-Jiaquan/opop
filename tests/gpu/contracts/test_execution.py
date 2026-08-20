from __future__ import annotations

import json
from dataclasses import replace

import pytest

from opop.gpu.contracts import (
    Backend,
    BuildManifest,
    ClaimScope,
    ContentId,
    ContractValidationError,
    Entrypoint,
    EnvironmentId,
    EvidenceTier,
    ExecutionRequest,
    ExecutionResult,
    FileDigest,
    IsolationTier,
    MalformedContractError,
    NamedInt,
    PackageManifest,
    PerformanceClaimClass,
    RequestId,
    RuntimeArtifact,
    SourceManifest,
    content_id,
    decode_contract,
    encode_contract,
)


def _digest(character: str) -> ContentId:
    return ContentId(f"sha256:{character * 64}")


def _entrypoint() -> Entrypoint:
    return Entrypoint(name="sdpa.forward", symbol="opop_kernels.sdpa:forward", backend=Backend.TRITON)


def _source() -> SourceManifest:
    return SourceManifest(
        files=(FileDigest("kernels/sdpa.py", 512, _digest("1")),),
        entrypoints=(_entrypoint(),),
        lineage_id=_digest("2"),
    )


def _build() -> BuildManifest:
    return BuildManifest(
        backend=Backend.TRITON,
        target_sm=89,
        source_id=_digest("3"),
        binary_id=_digest("4"),
        environment_id=EnvironmentId("environment.sm89"),
    )


def _runtime() -> RuntimeArtifact:
    return RuntimeArtifact(
        environment_id=EnvironmentId("environment.sm89"),
        isolation=IsolationTier.SUBPROCESS,
        timeout_seconds=30,
    )


def _package() -> PackageManifest:
    return PackageManifest(
        members=(FileDigest("kernels/sdpa.py", 512, _digest("1")),),
        entrypoints=(_entrypoint(),),
        source_id=_digest("3"),
        build_id=_digest("5"),
    )


def _request() -> ExecutionRequest:
    return ExecutionRequest(
        id=RequestId("request.sdpa.001"),
        package_id=_digest("6"),
        entrypoint="sdpa.forward",
        arguments=(NamedInt("sequence", 1024),),
        runtime=_runtime(),
        tier=EvidenceTier.T3,
    )


def _result() -> ExecutionResult:
    request = _request()
    return ExecutionResult(
        request_id=request.id,
        request_content_id=content_id(request),
        tier=EvidenceTier.T3,
        claim_scope=ClaimScope.LOCAL,
        performance_claim=PerformanceClaimClass.NONE,
        outputs=(FileDigest("outputs/stdout.txt", 64, _digest("7")),),
    )


def test_all_execution_roots_round_trip_with_identical_content_id() -> None:
    # Given one valid instance of every execution contract root.
    roots = (_source(), _build(), _package(), _request(), _result())

    # When each root crosses the canonical codec.
    decoded = tuple(decode_contract(encode_contract(root)) for root in roots)

    # Then structure, canonical bytes, and content identity are preserved.
    assert decoded == roots
    for root in roots:
        assert encode_contract(decode_contract(encode_contract(root))) == encode_contract(root)
        assert content_id(decode_contract(encode_contract(root))) == content_id(root)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("entrypoint", "sdpa.backward"),
        ("tier", EvidenceTier.T4),
        ("arguments", (NamedInt("sequence", 2048),)),
    ],
)
def test_single_field_drift_changes_request_identity(field: str, value: object) -> None:
    # Given a valid execution request.
    request = _request()

    # When exactly one field drifts.
    drifted = replace(request, **{field: value})

    # Then the content-addressed identity must change.
    assert content_id(drifted) != content_id(request)


def test_build_manifest_binds_source_identity() -> None:
    # Given a build manifest bound to a source content ID.
    build = _build()

    # When the referenced source identity changes.
    rebound = replace(build, source_id=_digest("9"))

    # Then the build's own identity changes; provenance cannot be swapped silently.
    assert content_id(rebound) != content_id(build)


@pytest.mark.parametrize(
    ("members", "match"),
    [
        ((), "package.members"),
        (
            (
                FileDigest("kernels/sdpa.py", 512, _digest("1")),
                FileDigest("kernels/sdpa.py", 512, _digest("1")),
            ),
            "package.members",
        ),
    ],
)
def test_package_rejects_empty_and_duplicate_members(members: tuple[FileDigest, ...], match: str) -> None:
    # Given a package with no members or a duplicated member path.
    # When the package is constructed.
    # Then member integrity fails closed.
    with pytest.raises(ContractValidationError, match=match):
        PackageManifest(members, (_entrypoint(),), _digest("3"), _digest("5"))


def test_package_rejects_duplicate_entrypoints() -> None:
    # Given two entrypoints sharing one dispatch name.
    entrypoints = (_entrypoint(), _entrypoint())

    # When the package is constructed.
    # Then dispatch ambiguity is rejected at the boundary.
    with pytest.raises(ContractValidationError, match="package.entrypoints"):
        PackageManifest((FileDigest("kernels/sdpa.py", 512, _digest("1")),), entrypoints, _digest("3"), _digest("5"))


@pytest.mark.parametrize("timeout_seconds", [0, -1])
def test_runtime_artifact_rejects_nonpositive_timeout(timeout_seconds: int) -> None:
    # Given a runtime artifact with a nonpositive execution deadline.
    # When it is constructed.
    # Then the request can never schedule an unbounded or instant run.
    with pytest.raises(ContractValidationError, match="timeout_seconds"):
        RuntimeArtifact(EnvironmentId("environment.sm89"), IsolationTier.SUBPROCESS, timeout_seconds)


@pytest.mark.parametrize(
    ("tier", "scope", "claim"),
    [
        (EvidenceTier.T2, ClaimScope.FIXTURE, PerformanceClaimClass.EXPLORATORY),
        (EvidenceTier.T5, ClaimScope.LOCAL, PerformanceClaimClass.PRODUCTION),
        (EvidenceTier.T7, ClaimScope.TARGET, PerformanceClaimClass.PRODUCTION),
        (EvidenceTier.T8, ClaimScope.LOCAL, PerformanceClaimClass.PRODUCTION),
        (EvidenceTier.T3, ClaimScope.PRODUCTION, PerformanceClaimClass.NONE),
    ],
)
def test_result_rejects_invalid_tier_claim_combinations(
    tier: EvidenceTier,
    scope: ClaimScope,
    claim: PerformanceClaimClass,
) -> None:
    # Given a tier/scope/claim combination that overstates the evidence.
    # When the result is constructed.
    # Then the contract refuses to represent the misleading success.
    with pytest.raises(ContractValidationError):
        ExecutionResult(RequestId("request.sdpa.001"), _digest("6"), tier, scope, claim, ())


def test_result_accepts_production_claim_only_at_t8() -> None:
    # Given a blinded sealed-final tier with production scope and claim.
    result = ExecutionResult(
        RequestId("request.sdpa.001"),
        _digest("6"),
        EvidenceTier.T8,
        ClaimScope.PRODUCTION,
        PerformanceClaimClass.PRODUCTION,
        (),
    )

    # When it round-trips through the codec.
    # Then the one legitimate production claim is representable and stable.
    assert decode_contract(encode_contract(result)) == result


def test_fixture_result_defaults_to_performance_ineligible() -> None:
    # Given the fixture/synthetic constructor.
    result = ExecutionResult.fixture(RequestId("request.fixture.001"), _digest("6"), ())

    # Then it is pinned to T2 fixture scope with no performance claim.
    assert result.tier is EvidenceTier.T2
    assert result.claim_scope is ClaimScope.FIXTURE
    assert result.performance_claim is PerformanceClaimClass.NONE


def test_decode_rejects_unknown_tier_value() -> None:
    # Given an encoded result whose tier string is not a known evidence tier.
    document = json.loads(encode_contract(_result()))
    document["payload"]["tier"] = "t9"

    # When the document crosses the decode boundary.
    # Then the unknown enum fails closed.
    with pytest.raises(MalformedContractError, match="tier"):
        decode_contract(json.dumps(document))


def test_decode_rejects_negative_timeout() -> None:
    # Given an encoded request whose runtime timeout was tampered negative.
    document = json.loads(encode_contract(_request()))
    document["payload"]["runtime"]["timeout_seconds"] = -5

    # When the document is decoded.
    # Then constructor validation rejects the stale state.
    with pytest.raises(ContractValidationError, match="timeout_seconds"):
        decode_contract(json.dumps(document))


def test_decode_rejects_duplicate_entrypoint_names() -> None:
    # Given an encoded package whose entrypoint list was duplicated in transit.
    document = json.loads(encode_contract(_package()))
    document["payload"]["entrypoints"].append(dict(document["payload"]["entrypoints"][0]))

    # When the document is decoded.
    # Then member integrity validation rejects it.
    with pytest.raises(ContractValidationError, match="package.entrypoints"):
        decode_contract(json.dumps(document))


def test_decode_rejects_tampered_digest() -> None:
    # Given an encoded package whose member digest was tampered to non-canonical hex.
    document = json.loads(encode_contract(_package()))
    document["payload"]["members"][0]["content_id"] = f"sha256:{'A' * 64}"

    # When the document is decoded.
    # Then the malformed content ID is rejected.
    with pytest.raises(ContractValidationError, match="content_id"):
        decode_contract(json.dumps(document))
