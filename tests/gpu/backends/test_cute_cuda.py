from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pytest

from opop.gpu.backends._emit_only import (
    BackendValidationError,
    CompilerRequest,
    EmissionPlan,
    GenerationContext,
    GenerationReason,
    TemplateBindingError,
    emit_candidate,
)
from opop.gpu.backends.cuda import (
    CUDA_METADATA,
    TemplateId as CudaTemplateId,
    generate_rwkv7_candidates as generate_cuda_rwkv7,
    generate_sdpa_candidates as generate_cuda_sdpa,
    render_template as render_cuda_template,
)
from opop.gpu.backends.cute import (
    CUTE_METADATA,
    TemplateId as CuteTemplateId,
    generate_rwkv7_candidates as generate_cute_rwkv7,
    generate_sdpa_candidates as generate_cute_sdpa,
    render_template as render_cute_template,
)
from opop.gpu.contracts import (
    Backend,
    CandidateMode,
    Capability,
    CapabilityMode,
    DType,
    EnvironmentId,
    EnvironmentManifest,
    ResourceUsage,
    ScheduleSpec,
)
from opop.gpu.frontends import LacesRwkv7Problem, SdpaPhase, SdpaProblem

REPO = Path(__file__).resolve().parents[3]
BACKENDS = REPO / "src" / "opop" / "gpu" / "backends"


def _environment(
    backend: Backend,
    mode: CapabilityMode = CapabilityMode.EXECUTE,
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
        (Capability(backend.value, mode), Capability("sandbox", sandbox)),
    )


def _sdpa() -> SdpaProblem:
    return SdpaProblem(1, 64, 64, 4, 2, 64, DType.FP16, True, SdpaPhase.FORWARD_BACKWARD)


def _rwkv7() -> LacesRwkv7Problem:
    return LacesRwkv7Problem(1, 32, 2, 32, 32, DType.BF16, True)


@dataclass(frozen=True, slots=True)
class RecordingCompiler:
    calls: list[CompilerRequest] = field(default_factory=list, init=False)

    def compile(self, request: CompilerRequest) -> str:
        self.calls.append(request)
        return "fabricated-artifact"


Generator = Callable[[SdpaProblem, GenerationContext], tuple]


@pytest.mark.parametrize(
    ("backend", "generate"),
    [(Backend.CUTE, generate_cute_sdpa), (Backend.CUDA, generate_cuda_sdpa)],
)
def test_emission_is_deterministic_and_backend_typed(backend: Backend, generate: Generator) -> None:
    context = GenerationContext(89, _environment(backend))

    first = generate(_sdpa(), context)
    second = generate(_sdpa(), context)

    assert first == second
    assert first
    assert all(item.candidate.schedule.backend is backend for item in first)
    assert all(item.candidate.mode is CandidateMode.EMIT_ONLY for item in first)
    assert all(item.candidate.binary_id is None and item.binary_id is None for item in first)


def test_static_toolchain_and_template_identities_are_pinned() -> None:
    assert CUTE_METADATA.toolchain_version == "4.6.1"
    assert str(CUTE_METADATA.artifact_id) == (
        "sha256:94b356f853ea409fb0aa857a962b18c0c756aee24947e430101bf4f2657c5247"
    )
    assert CUTE_METADATA.backend is Backend.CUTE
    assert CUDA_METADATA.backend is Backend.CUDA
    assert str(CUDA_METADATA.template_set_id).startswith("sha256:")
    assert CUTE_METADATA.template_set_id != CUDA_METADATA.template_set_id


@pytest.mark.parametrize(
    ("backend", "generate"),
    [(Backend.CUTE, generate_cute_rwkv7), (Backend.CUDA, generate_cuda_rwkv7)],
)
def test_capability_denial_is_unavailable(backend: Backend, generate: Callable) -> None:
    compiler = RecordingCompiler()

    emissions = generate(
        _rwkv7(),
        GenerationContext(89, _environment(backend, CapabilityMode.UNAVAILABLE), compiler, True),
    )

    assert compiler.calls == []
    assert all(item.candidate.mode is CandidateMode.UNAVAILABLE for item in emissions)
    assert all(item.reason is GenerationReason.CAPABILITY_DENIED for item in emissions)


@pytest.mark.parametrize(
    ("compiler", "sanitizer", "sandbox", "reason"),
    [
        (None, True, CapabilityMode.EXECUTE, GenerationReason.COMPILER_UNAVAILABLE),
        (RecordingCompiler(), False, CapabilityMode.EXECUTE, GenerationReason.SANITIZER_UNAVAILABLE),
        (RecordingCompiler(), True, CapabilityMode.UNAVAILABLE, GenerationReason.SANDBOX_UNAVAILABLE),
    ],
)
def test_missing_prerequisite_stays_emit_only(
    compiler: RecordingCompiler | None,
    sanitizer: bool,
    sandbox: CapabilityMode,
    reason: GenerationReason,
) -> None:
    context = GenerationContext(
        89,
        _environment(Backend.CUDA, sandbox=sandbox),
        compiler,
        sanitizer,
    )

    emissions = generate_cuda_rwkv7(_rwkv7(), context)

    assert emissions
    assert all(item.candidate.mode is CandidateMode.EMIT_ONLY for item in emissions)
    assert all(item.reason is reason for item in emissions)
    assert compiler is None or compiler.calls == []


def test_injected_compiler_is_never_called_or_promoted() -> None:
    compiler = RecordingCompiler()
    context = GenerationContext(89, _environment(Backend.CUTE), compiler, True)

    emissions = generate_cute_sdpa(_sdpa(), context)

    assert compiler.calls == []
    assert all(item.reason is GenerationReason.EXECUTION_DISABLED for item in emissions)
    assert all(item.candidate.mode is not CandidateMode.EXECUTE for item in emissions)
    assert all(item.ptx_id is None and item.binary_id is None for item in emissions)


def test_wrong_sm_is_unavailable_and_unknown_sm_emits_nothing() -> None:
    mismatch = generate_cute_rwkv7(
        _rwkv7(), GenerationContext(90, _environment(Backend.CUTE, target_sm=89)),
    )
    unsupported = generate_cuda_rwkv7(
        _rwkv7(), GenerationContext(91, _environment(Backend.CUDA, target_sm=91)),
    )

    assert all(item.candidate.mode is CandidateMode.UNAVAILABLE for item in mismatch)
    assert all(item.reason is GenerationReason.TARGET_SM_MISMATCH for item in mismatch)
    assert unsupported == ()


def test_tampered_source_is_rejected_before_compiler_seam() -> None:
    compiler = RecordingCompiler()
    rendered = render_cute_template(
        CuteTemplateId.SDPA_TENSOR_CORE,
        {"BLOCK_M": 64, "BLOCK_N": 64, "HEAD_DIM": 64, "NUM_WARPS": 4},
    )
    emission = generate_cute_sdpa(_sdpa(), GenerationContext(89, _environment(Backend.CUTE)))[0]
    object.__setattr__(rendered, "source", rendered.source + "\n// tampered")
    plan = EmissionPlan(
        emission.candidate.region_id,
        emission.candidate.schedule,
        emission.candidate.resources,
        rendered,
    )

    with pytest.raises(TemplateBindingError):
        emit_candidate(plan, GenerationContext(89, _environment(Backend.CUTE), compiler, True))
    assert compiler.calls == []


@pytest.mark.parametrize("payload", ["x; system('bad')", "$(shell)", "#include <cuda.h>", "@@ESCAPE@@"])
def test_template_bindings_reject_injection_tokens(payload: str) -> None:
    with pytest.raises(TemplateBindingError):
        render_cuda_template(
            CudaTemplateId.RWKV7_STATE_BOUNDARY,
            {"BLOCK_K": payload, "BLOCK_V": 32, "NUM_WARPS": 4},
        )


def test_invalid_schedule_and_resource_overflow_are_rejected() -> None:
    emission = generate_cuda_rwkv7(
        _rwkv7(), GenerationContext(89, _environment(Backend.CUDA)),
    )[0]
    rendered = render_cuda_template(
        CudaTemplateId.RWKV7_STATE_BOUNDARY,
        {"BLOCK_K": 32, "BLOCK_V": 32, "NUM_WARPS": 4},
    )
    wrong_schedule = ScheduleSpec(Backend.CUTE, emission.candidate.schedule.tiles, emission.candidate.schedule.launch)

    with pytest.raises(BackendValidationError):
        emit_candidate(
            EmissionPlan(emission.candidate.region_id, wrong_schedule, emission.candidate.resources, rendered),
            GenerationContext(89, _environment(Backend.CUDA)),
        )
    with pytest.raises(BackendValidationError):
        emit_candidate(
            EmissionPlan(
                emission.candidate.region_id,
                emission.candidate.schedule,
                ResourceUsage(10_000, 10_000_000, 10_000),
                rendered,
            ),
            GenerationContext(89, _environment(Backend.CUDA)),
        )


def test_plugins_have_no_gpu_toolchain_imports_and_stay_within_line_limit() -> None:
    banned = {"cuda", "cutlass", "cute", "nvcc", "torch", "triton"}
    paths = sorted((*BACKENDS.joinpath("cute").glob("*.py"), *BACKENDS.joinpath("cuda").glob("*.py")))

    assert paths
    for path in paths:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        imports = {
            alias.name.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in node.names
        }
        pure_lines = [line for line in source.splitlines() if line.strip() and not line.lstrip().startswith("#")]
        assert imports.isdisjoint(banned)
        assert len(pure_lines) <= 250
