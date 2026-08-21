"""Analytical roofline cost model (plan todo 6).

Deterministic FLOPs / bytes-moved / arithmetic-intensity / kernel-count /
launch-overhead estimates for the SDPA, epilogue, and RWKV7 regions and their
eager (unfused) plans. Every value here is ANALYTICAL-ONLY evidence: under the
preregistration claim-tier cap it can never back a performance claim by itself
(capped at T2/T3); only GPU timing (T5-T7) or the sealed vault (T8) may.

Conventions (all hand-verified in tests/gpu/search/test_roofline.py):

* ``mask_factor`` — causal problems count half the score-plane work
  (FlashAttention convention): ``0.5`` if causal else ``1.0``.
* Softmax — 5 ops per score element (max, sub, exp, sum, div).
* Scale — 1 op per score element; causal-mask compare — 1 op per score element.
* Matmul FLOPs — 2 per multiply-accumulate.
* RWKV7 recurrence — per step, head, batch: ``9*K*V`` mul/add ops (5 mul +
  4 add/reduce over the state) plus ``3*K`` elementwise ops (exp, neg, kk*a);
  dtype casts are free. Eager host composition launches
  ``RWKV7_EAGER_KERNELS_PER_STEP`` kernels per step (one per elementwise or
  reduction op in the reference loop body).
* Bytes — fused kernels move only region inputs/outputs through HBM; eager
  plans additionally write+read every materialized intermediate (fp32
  score-plane tensors for the epilogue, fp32 state per step for RWKV7).
* Peak rates — problem dtype selects the SM89 peak (fp32 vs dense fp16/bf16
  tensor rate); softmax fp32 accumulation does not change the peak selection.
* SM89 is the sole preregistered architecture; other architectures fail closed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum, unique
from typing import Final, assert_never

from opop.gpu.contracts import (
    DType,
    EagerPlanSpec,
    EagerPlanStep,
    FusionMetrics,
    TensorRole,
)
from opop.gpu.frontends import (
    EpilogueProblem,
    LacesRwkv7Problem,
    SdpaProblem,
    lower_epilogue,
)

from .domain import Architecture, GpuSearchError

__all__ = [
    "EVIDENCE_LABEL",
    "SM89_SPEC",
    "HardwareSpec",
    "RooflineBound",
    "RooflineCost",
    "RooflineError",
    "epilogue_eager_bytes",
    "epilogue_eager_cost",
    "epilogue_eager_plan",
    "epilogue_flops",
    "epilogue_fused_bytes",
    "epilogue_fused_cost",
    "epilogue_fusion_metrics",
    "peak_flops_for",
    "roofline_cost",
    "rwkv7_eager_bytes",
    "rwkv7_eager_cost",
    "rwkv7_flops",
    "rwkv7_fused_bytes",
    "rwkv7_fused_cost",
    "sdpa_forward_flops",
    "sdpa_fused_bytes",
    "sdpa_fused_cost",
    "spec_for_architecture",
]

EVIDENCE_LABEL: Final[str] = "analytical_only"

# NVIDIA RTX 4090 (sm89) published specifications.
SM89_FP32_PEAK_FLOPS: Final[float] = 82.58e12
SM89_TENSOR_FP16_PEAK_FLOPS: Final[float] = 165.15e12  # dense, fp32 accumulate
SM89_MEMORY_BANDWIDTH_BYTES_PER_SECOND: Final[float] = 1008e9
# Analytical assumption (not a hardware spec): typical CPU->GPU launch latency.
SM89_LAUNCH_OVERHEAD_SECONDS: Final[float] = 5e-6

SOFTMAX_FLOPS_PER_ELEMENT: Final[float] = 5.0
RWKV7_EAGER_KERNELS_PER_STEP: Final[int] = 10


class RooflineError(GpuSearchError):
    """Typed rejection of an unsupported or invalid roofline request."""


@unique
class RooflineBound(StrEnum):
    COMPUTE = "compute"
    MEMORY = "memory"


@dataclass(frozen=True, slots=True)
class HardwareSpec:
    architecture: Architecture
    fp32_peak_flops: float
    tensor_fp16_peak_flops: float
    memory_bandwidth_bytes_per_second: float
    launch_overhead_seconds: float

    def __post_init__(self) -> None:
        if type(self.architecture) is not Architecture:
            raise RooflineError("hardware_spec.architecture must be an Architecture")
        for name, value in (
            ("fp32_peak_flops", self.fp32_peak_flops),
            ("tensor_fp16_peak_flops", self.tensor_fp16_peak_flops),
            ("memory_bandwidth_bytes_per_second", self.memory_bandwidth_bytes_per_second),
            ("launch_overhead_seconds", self.launch_overhead_seconds),
        ):
            if not math.isfinite(value) or value <= 0:
                raise RooflineError(f"hardware_spec.{name} must be finite and positive")


SM89_SPEC: Final[HardwareSpec] = HardwareSpec(
    Architecture.SM89,
    SM89_FP32_PEAK_FLOPS,
    SM89_TENSOR_FP16_PEAK_FLOPS,
    SM89_MEMORY_BANDWIDTH_BYTES_PER_SECOND,
    SM89_LAUNCH_OVERHEAD_SECONDS,
)


@dataclass(frozen=True, slots=True)
class RooflineCost:
    flops: float
    bytes_moved: int
    kernel_count: int
    arithmetic_intensity: float
    compute_seconds: float
    memory_seconds: float
    launch_overhead_seconds: float
    roofline_seconds: float
    bound: RooflineBound
    evidence_label: str = EVIDENCE_LABEL


def spec_for_architecture(architecture: Architecture) -> HardwareSpec:
    match architecture:
        case Architecture.SM89:
            return SM89_SPEC
        case Architecture.H100 | Architecture.H200:
            raise RooflineError(
                f"architecture {architecture.value} is not preregistered; sm89 is the sole"
                " roofline architecture"
            )
        case unreachable:
            assert_never(unreachable)


def peak_flops_for(spec: HardwareSpec, dtype: DType) -> float:
    match dtype:
        case DType.FP32:
            return spec.fp32_peak_flops
        case DType.FP16 | DType.BF16:
            return spec.tensor_fp16_peak_flops
        case unreachable:
            assert_never(unreachable)


def _dtype_bytes(dtype: DType) -> int:
    match dtype:
        case DType.FP16 | DType.BF16:
            return 2
        case DType.FP32:
            return 4
        case unreachable:
            assert_never(unreachable)


def roofline_cost(
    flops: float,
    bytes_moved: int,
    kernel_count: int,
    dtype: DType,
    spec: HardwareSpec,
) -> RooflineCost:
    """Combine FLOPs/bytes/kernel-count into a roofline estimate (fail-closed)."""
    if not math.isfinite(flops) or flops < 0:
        raise RooflineError("flops must be finite and nonnegative")
    if type(bytes_moved) is not int or bytes_moved <= 0:
        raise RooflineError("bytes_moved must be a positive integer")
    if type(kernel_count) is not int or kernel_count < 1:
        raise RooflineError("kernel_count must be a positive integer")
    if type(dtype) is not DType:
        raise RooflineError("dtype must be a DType")
    if type(spec) is not HardwareSpec:
        raise RooflineError("spec must be a HardwareSpec")
    compute_seconds = flops / peak_flops_for(spec, dtype)
    memory_seconds = bytes_moved / spec.memory_bandwidth_bytes_per_second
    launch_overhead_seconds = kernel_count * spec.launch_overhead_seconds
    bound = RooflineBound.COMPUTE if compute_seconds >= memory_seconds else RooflineBound.MEMORY
    return RooflineCost(
        flops,
        bytes_moved,
        kernel_count,
        flops / bytes_moved,
        compute_seconds,
        memory_seconds,
        launch_overhead_seconds,
        max(compute_seconds, memory_seconds) + launch_overhead_seconds,
        bound,
    )


def _mask_factor(causal: bool) -> float:
    return 0.5 if causal else 1.0


def sdpa_forward_flops(problem: SdpaProblem) -> float:
    """Forward SDPA FLOPs: qk + pv matmuls (4*B*Hq*Q*K*D) and softmax (5 per
    score element), scaled by the causal mask factor."""
    score_elements = problem.batch * problem.query_heads * problem.query_length * problem.key_length
    matmul = 4.0 * score_elements * problem.head_dim
    elementwise = SOFTMAX_FLOPS_PER_ELEMENT * score_elements
    return (matmul + elementwise) * _mask_factor(problem.causal)


def sdpa_fused_bytes(problem: SdpaProblem) -> int:
    """HBM traffic of a fused SDPA kernel: read q, k, v; write o (GQA: k/v use
    key_value_heads). No score-plane materialization."""
    element = _dtype_bytes(problem.dtype)
    qo = problem.batch * problem.query_length * problem.query_heads * problem.head_dim
    kv = problem.batch * problem.key_length * problem.key_value_heads * problem.head_dim
    return element * (2 * qo + 2 * kv)


def sdpa_fused_cost(problem: SdpaProblem, spec: HardwareSpec = SM89_SPEC) -> RooflineCost:
    return roofline_cost(sdpa_forward_flops(problem), sdpa_fused_bytes(problem), 1, problem.dtype, spec)


def epilogue_flops(problem: EpilogueProblem) -> float:
    """Epilogue-chain FLOPs: qk matmul (2*B*Hq*Q*K*D) plus per-score-element
    ops (scale 1, causal-mask compare 1 if causal, softmax 5), causal-scaled."""
    score_elements = problem.batch * problem.query_heads * problem.query_length * problem.key_length
    matmul = 2.0 * score_elements * problem.head_dim
    per_element = SOFTMAX_FLOPS_PER_ELEMENT + 1.0 + (1.0 if problem.causal else 0.0)
    return (matmul + per_element * score_elements) * _mask_factor(problem.causal)


def _epilogue_score_plane_bytes(problem: EpilogueProblem) -> int:
    """Bytes of one fp32 score-plane intermediate (B, Hq, Q, K)."""
    return 4 * problem.batch * problem.query_heads * problem.query_length * problem.key_length


def epilogue_fused_bytes(problem: EpilogueProblem) -> int:
    """HBM traffic of a fused epilogue kernel: read q, k; write probabilities
    (fp32). The causal mask is generated in-kernel and adds no traffic."""
    element = _dtype_bytes(problem.dtype)
    q = problem.batch * problem.query_length * problem.query_heads * problem.head_dim
    k = problem.batch * problem.key_length * problem.key_value_heads * problem.head_dim
    return element * (q + k) + _epilogue_score_plane_bytes(problem)


def epilogue_eager_plan(problem: EpilogueProblem) -> EagerPlanSpec:
    """The eager (unfused) plan of the epilogue chain: one kernel per operation,
    every INTERMEDIATE tensor materialized to HBM (the traffic fusion removes)."""
    region = lower_epilogue(problem)
    roles = {tensor.id: tensor.role for tensor in region.tensors}
    steps = tuple(
        EagerPlanStep(
            operation.id,
            operation.kind,
            operation.outputs[0],
            roles[operation.outputs[0]] is TensorRole.INTERMEDIATE,
        )
        for operation in region.operations
    )
    return EagerPlanSpec(region.id, steps, len(steps))


def epilogue_eager_bytes(problem: EpilogueProblem) -> int:
    """HBM traffic of the eager epilogue plan: fused traffic plus write+read of
    every materialized fp32 intermediate (scores, scaled_scores, [masked_scores])."""
    plan = epilogue_eager_plan(problem)
    materialized = sum(1 for step in plan.steps if step.materializes_intermediate)
    return epilogue_fused_bytes(problem) + 2 * materialized * _epilogue_score_plane_bytes(problem)


def epilogue_fused_cost(problem: EpilogueProblem, spec: HardwareSpec = SM89_SPEC) -> RooflineCost:
    return roofline_cost(epilogue_flops(problem), epilogue_fused_bytes(problem), 1, problem.dtype, spec)


def epilogue_eager_cost(problem: EpilogueProblem, spec: HardwareSpec = SM89_SPEC) -> RooflineCost:
    plan = epilogue_eager_plan(problem)
    return roofline_cost(
        epilogue_flops(problem), epilogue_eager_bytes(problem), plan.kernel_count, problem.dtype, spec
    )


def epilogue_fusion_metrics(problem: EpilogueProblem) -> FusionMetrics:
    """Analytical fusion benefit of the epilogue chain: one fused kernel vs the
    eager plan, and the intermediate HBM traffic the fusion removes."""
    plan = epilogue_eager_plan(problem)
    removed = float(epilogue_eager_bytes(problem) - epilogue_fused_bytes(problem))
    return FusionMetrics(lower_epilogue(problem).id, 1, plan.kernel_count, removed)


def rwkv7_flops(problem: LacesRwkv7Problem) -> float:
    """RWKV7 recurrence-core FLOPs: per step, head, batch the reference loop
    performs 9*K*V state mul/add/reduce ops plus 3*K elementwise ops."""
    per_step = 9.0 * problem.key_dim * problem.value_dim + 3.0 * problem.key_dim
    return problem.batch * problem.heads * problem.sequence * per_step


def rwkv7_fused_bytes(problem: LacesRwkv7Problem) -> int:
    """HBM traffic of a fused RWKV7 kernel: read the six streams (r, w, k, kk,
    a key-shaped; v value-shaped) and the optional fp32 initial state; write the
    output stream and the fp32 final state once."""
    element = _dtype_bytes(problem.dtype)
    streams = problem.batch * problem.sequence * problem.heads
    state = problem.batch * problem.heads * problem.key_dim * problem.value_dim
    traffic = element * (streams * (5 * problem.key_dim + problem.value_dim))
    traffic += element * streams * problem.value_dim
    traffic += 4 * state
    if problem.has_initial_state:
        traffic += 4 * state
    return traffic


def rwkv7_eager_bytes(problem: LacesRwkv7Problem) -> int:
    """HBM traffic of the eager per-step host composition: every step reads its
    stream slices, reads and writes the fp32 state, and writes its output slice;
    the initial state (if any) is read once before step one."""
    element = _dtype_bytes(problem.dtype)
    state = problem.batch * problem.heads * problem.key_dim * problem.value_dim
    per_step = element * problem.batch * problem.heads * (5 * problem.key_dim + problem.value_dim)
    per_step += element * problem.batch * problem.heads * problem.value_dim
    per_step += 2 * 4 * state
    traffic = problem.sequence * per_step
    if problem.has_initial_state:
        traffic += 4 * state
    return traffic


def rwkv7_fused_cost(problem: LacesRwkv7Problem, spec: HardwareSpec = SM89_SPEC) -> RooflineCost:
    return roofline_cost(rwkv7_flops(problem), rwkv7_fused_bytes(problem), 1, problem.dtype, spec)


def rwkv7_eager_cost(problem: LacesRwkv7Problem, spec: HardwareSpec = SM89_SPEC) -> RooflineCost:
    kernel_count = RWKV7_EAGER_KERNELS_PER_STEP * problem.sequence
    return roofline_cost(
        rwkv7_flops(problem), rwkv7_eager_bytes(problem), kernel_count, problem.dtype, spec
    )
