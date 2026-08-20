from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import pytest

from opop.gpu.backends.triton import (
    CompileArtifact,
    CompileRequest,
    CompileUnavailable,
    GenerationContext,
    GenerationReason,
    ScheduleValidationError,
    TemplateBindingError,
    TemplateId,
    generate_rwkv7_candidates,
    generate_sdpa_candidates,
    render_template,
)
from opop.gpu.backends.triton.emission import EmissionPlan, emit_candidate
from opop.gpu.contracts import (
    CandidateMode,
    Capability,
    CapabilityMode,
    ContentId,
    DType,
    EnvironmentId,
    EnvironmentManifest,
    ResourceUsage,
)
from opop.gpu.frontends import LacesRwkv7Problem, SdpaPhase, SdpaProblem
from opop.gpu.verify import SanitizerEvidence, SanitizerKind


def _digest(character: str) -> str:
    return f"sha256:{character * 64}"


def _environment(
    triton: CapabilityMode,
    sandbox: CapabilityMode = CapabilityMode.EXECUTE,
    *,
    target_sm: int = 89,
) -> EnvironmentManifest:
    return EnvironmentManifest(
        EnvironmentId("environment.synthetic"),
        "3.12",
        "synthetic-cpu",
        target_sm,
        "synthetic",
        "synthetic",
        (),
        (Capability("triton", triton), Capability("sandbox", sandbox)),
    )


def _sdpa() -> SdpaProblem:
    return SdpaProblem(1, 32, 32, 2, 1, 32, DType.FP16, True, SdpaPhase.FORWARD)


def _rwkv7() -> LacesRwkv7Problem:
    return LacesRwkv7Problem(1, 32, 2, 32, 32, DType.BF16, False)


@dataclass(frozen=True, slots=True)
class RecordingCompiler:
    response: CompileArtifact | CompileUnavailable
    calls: list[CompileRequest] = field(default_factory=list, init=False)

    def compile(self, request: CompileRequest) -> CompileArtifact | CompileUnavailable:
        self.calls.append(request)
        assert request.source_id == ContentId(
            f"sha256:{hashlib.sha256(request.source.encode('utf-8')).hexdigest()}",
        )
        return self.response


def _clean_artifact() -> CompileArtifact:
    return CompileArtifact(
        _digest("a"),
        _digest("b"),
        (
            SanitizerEvidence(SanitizerKind.MEMCHECK, "synthetic-1", True, ContentId(_digest("c"))),
            SanitizerEvidence(SanitizerKind.RACECHECK, "synthetic-1", True, ContentId(_digest("d"))),
        ),
    )


def test_capability_denial_emits_unavailable_without_invoking_compiler() -> None:
    compiler = RecordingCompiler(_clean_artifact())

    emissions = generate_sdpa_candidates(
        _sdpa(),
        GenerationContext(89, _environment(CapabilityMode.UNAVAILABLE), compiler),
    )

    assert compiler.calls == []
    assert emissions
    assert all(item.candidate.mode is CandidateMode.UNAVAILABLE for item in emissions)
    assert all(item.reason is GenerationReason.CAPABILITY_DENIED for item in emissions)


def test_missing_compiler_emits_stable_source_hashes_without_binary_claims() -> None:
    context = GenerationContext(89, _environment(CapabilityMode.EXECUTE))

    first = generate_sdpa_candidates(_sdpa(), context)
    second = generate_sdpa_candidates(_sdpa(), context)

    assert first == second
    assert all(item.candidate.mode is CandidateMode.EMIT_ONLY for item in first)
    assert all(item.candidate.binary_id is None and item.ptx_id is None for item in first)
    assert all(
        item.candidate.source_id
        == ContentId(f"sha256:{hashlib.sha256(item.source.encode('utf-8')).hexdigest()}")
        for item in first
        if item.source is not None
    )


def test_synthetic_compiler_is_never_called_or_promoted_to_execute() -> None:
    compiler = RecordingCompiler(_clean_artifact())

    emissions = generate_rwkv7_candidates(
        _rwkv7(),
        GenerationContext(89, _environment(CapabilityMode.EXECUTE), compiler),
    )

    assert compiler.calls == []
    assert all(item.candidate.mode is CandidateMode.EMIT_ONLY for item in emissions)
    assert all(item.candidate.binary_id is None for item in emissions)
    assert all(item.ptx_id is None for item in emissions)


def test_fabricated_compiler_hashes_are_ignored_and_never_promote() -> None:
    missing = RecordingCompiler(CompileArtifact(_digest("a"), _digest("b"), ()))
    invalid = RecordingCompiler(CompileArtifact("not-a-content-id", _digest("b"), _clean_artifact().sanitizers))

    missing_emissions = generate_sdpa_candidates(
        _sdpa(), GenerationContext(89, _environment(CapabilityMode.EXECUTE), missing),
    )
    invalid_emissions = generate_sdpa_candidates(
        _sdpa(), GenerationContext(89, _environment(CapabilityMode.EXECUTE), invalid),
    )

    assert missing.calls == []
    assert invalid.calls == []
    assert all(item.candidate.mode is CandidateMode.EMIT_ONLY for item in missing_emissions)
    assert all(item.candidate.binary_id is None and item.ptx_id is None for item in missing_emissions)
    assert all(item.candidate.mode is CandidateMode.EMIT_ONLY for item in invalid_emissions)
    assert all(item.candidate.binary_id is None and item.ptx_id is None for item in invalid_emissions)


def test_emit_candidate_rejects_raw_source_tampering() -> None:
    context = GenerationContext(89, _environment(CapabilityMode.EXECUTE))
    emission = generate_sdpa_candidates(_sdpa(), context)[0]
    rendered = render_template(
        TemplateId.SDPA_FORWARD,
        {
            "BLOCK_M": 16,
            "BLOCK_N": 16,
            "HEAD_DIM_TILE": 32,
            "NUM_WARPS": 2,
            "NUM_STAGES": 2,
            "CAUSAL": True,
        },
    )
    object.__setattr__(rendered, "source", rendered.source + "\n# tampered")
    tampered = EmissionPlan(
        emission.candidate.region_id,
        emission.candidate.schedule,
        emission.candidate.resources,
        rendered,
    )

    with pytest.raises(TemplateBindingError):
        emit_candidate(tampered, context)


def test_resource_overflow_is_rejected_before_candidate_construction() -> None:
    context = GenerationContext(89, _environment(CapabilityMode.EXECUTE))
    emission = generate_sdpa_candidates(_sdpa(), context)[0]
    rendered = render_template(
        TemplateId.SDPA_FORWARD,
        {
            "BLOCK_M": 16,
            "BLOCK_N": 16,
            "HEAD_DIM_TILE": 32,
            "NUM_WARPS": 2,
            "NUM_STAGES": 2,
            "CAUSAL": True,
        },
    )
    plan = EmissionPlan(
        emission.candidate.region_id,
        emission.candidate.schedule,
        ResourceUsage(10_000, 10_000_000, 10_000),
        rendered,
    )

    with pytest.raises(ScheduleValidationError):
        emit_candidate(plan, context)


def test_unsupported_sm_produces_no_candidates_or_compiler_calls() -> None:
    compiler = RecordingCompiler(_clean_artifact())

    emissions = generate_sdpa_candidates(
        _sdpa(),
        GenerationContext(91, _environment(CapabilityMode.EXECUTE, target_sm=91), compiler),
    )

    assert emissions == ()
    assert compiler.calls == []


def test_target_sm_mismatch_is_unavailable_and_compiler_is_not_invoked() -> None:
    compiler = RecordingCompiler(_clean_artifact())

    emissions = generate_rwkv7_candidates(
        _rwkv7(),
        GenerationContext(90, _environment(CapabilityMode.EXECUTE, target_sm=89), compiler),
    )

    assert compiler.calls == []
    assert all(item.candidate.mode is CandidateMode.UNAVAILABLE for item in emissions)
    assert all(item.reason is GenerationReason.TARGET_SM_MISMATCH for item in emissions)
