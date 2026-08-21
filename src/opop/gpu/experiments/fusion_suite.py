"""Fusion suite + eager plans (plan todo 15).

Direction-1 (kernel fusion + schedule optimization) case suite: three fusion
chains, each pairing a fused semantic region with its eager (unfused)
decomposition — the baseline a fused kernel is compared against:

* ``sdpa_flagship`` — full forward SDPA; eager = qk, scale, [causal_mask],
  softmax, pv with every score-plane intermediate materialized.
* ``epilogue_chain`` — the matmul->scale->[mask]->softmax epilogue (todo 5);
  eager plan reuses :func:`opop.gpu.search.roofline.epilogue_eager_plan`.
* ``rwkv7_core`` — the RWKV7 recurrence vs per-step host composition; eager =
  the 10 elementwise/reduce kernels per step the eager runner executes.

The suite is split tuning / held-out with DISJOINT shape censuses (the FT1
held-out fusion suite); the manifest is sealed by SHA-256 over canonical bytes
and the split is audited fail-closed, mirroring the FA split machinery.

Everything here is analytical/contract-level: eager kernel counts and byte
estimates are models (T2/T3 tier), never measurements.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Final

from opop.gpu.artifacts.codec import JsonValue
from opop.gpu.contracts import (
    DType,
    EagerPlanSpec,
    EagerPlanStep,
    FusionMetrics,
    OperationId,
    OperationKind,
    TensorId,
)
from opop.gpu.frontends import (
    EpilogueProblem,
    LacesRwkv7Problem,
    SdpaPhase,
    SdpaProblem,
    lower_laces_rwkv7,
    lower_sdpa,
)
from opop.gpu.search.roofline import (
    epilogue_eager_bytes,
    epilogue_eager_plan,
    epilogue_fused_bytes,
    rwkv7_fused_bytes,
    sdpa_fused_bytes,
)

__all__ = [
    "CHAIN_EPILOGUE",
    "CHAIN_RWKV7_CORE",
    "CHAIN_SDPA_FLAGSHIP",
    "FUSION_SUITE_ID",
    "FusionCase",
    "FusionSuiteError",
    "FusionSuiteManifest",
    "audit_fusion_split_leakage",
    "eager_bytes_for",
    "eager_plan_for",
    "fused_bytes_for",
    "fusion_cases",
    "fusion_metrics_for",
    "fusion_suite_canonical_bytes",
    "fusion_suite_manifest",
    "fusion_suite_sealed_hash",
    "rwkv7_eager_bytes",
    "rwkv7_eager_plan",
    "sdpa_eager_bytes",
    "sdpa_eager_plan",
]

FUSION_SUITE_ID: Final = "fusion-suite-v1"

CHAIN_SDPA_FLAGSHIP: Final = "sdpa_flagship"
CHAIN_EPILOGUE: Final = "epilogue_chain"
CHAIN_RWKV7_CORE: Final = "rwkv7_core"

SPLIT_TUNING: Final = "tuning"
SPLIT_HELD_OUT: Final = "held_out"

# Disjoint shape censuses: tuning seqlens/sequences never appear held-out.
_SDPA_TUNING_SEQLENS: Final[tuple[int, ...]] = (256,)
_SDPA_HELD_OUT_SEQLENS: Final[tuple[int, ...]] = (512,)
_RWKV7_TUNING_SEQUENCES: Final[tuple[int, ...]] = (16,)
_RWKV7_HELD_OUT_SEQUENCES: Final[tuple[int, ...]] = (32,)

_HEAD_DIMS: Final[tuple[int, ...]] = (64, 128)
_FLAGS: Final[tuple[bool, ...]] = (False, True)

# Per-step eager decomposition of the RWKV7 recurrence core, in execution
# order — exactly the kernels the eager runner (bench/eager.py) launches.
RWKV7_EAGER_STEP_OPS: Final[tuple[str, ...]] = (
    "exp_w",
    "decay",
    "gate_state",
    "projection_sum",
    "gate_mul",
    "state_update",
    "outer",
    "state_add",
    "read_mul",
    "out_sum",
)


class FusionSuiteError(ValueError):
    """Raised when the fusion suite or its split audit is invalid."""


@dataclass(frozen=True, slots=True)
class FusionCase:
    """One fusion-suite case: a chain, a split, and its semantic problem."""

    case_id: str
    chain: str
    split: str
    problem: SdpaProblem | EpilogueProblem | LacesRwkv7Problem


def sdpa_eager_plan(problem: SdpaProblem) -> EagerPlanSpec:
    """Eager decomposition of forward SDPA: qk, scale, [mask], softmax, pv.

    Every score-plane tensor is materialized, INCLUDING probabilities (the pv
    matmul consumes it, so in the full chain it is an intermediate, unlike in
    the standalone epilogue chain where it is the output).
    """
    steps = [
        EagerPlanStep(OperationId("qk"), OperationKind.MATMUL, TensorId("scores"), True),
        EagerPlanStep(OperationId("scale"), OperationKind.SCALE, TensorId("scaled_scores"), True),
    ]
    if problem.causal:
        steps.append(
            EagerPlanStep(
                OperationId("causal_mask"), OperationKind.CAUSAL_MASK,
                TensorId("masked_scores"), True,
            )
        )
    steps.append(
        EagerPlanStep(OperationId("softmax"), OperationKind.SOFTMAX, TensorId("probabilities"), True)
    )
    steps.append(
        EagerPlanStep(OperationId("pv"), OperationKind.MATMUL, TensorId("output"), False)
    )
    return EagerPlanSpec(lower_sdpa(problem).id, tuple(steps), len(steps))


def rwkv7_eager_plan(problem: LacesRwkv7Problem) -> EagerPlanSpec:
    """Eager per-step host composition of the recurrence core.

    Ten kernels per step (RWKV7_EAGER_STEP_OPS); every step materializes its
    state and intermediates except the output-slice write, which a fused kernel
    also performs.
    """
    steps: list[EagerPlanStep] = []
    for index in range(problem.sequence):
        for op in RWKV7_EAGER_STEP_OPS:
            steps.append(
                EagerPlanStep(
                    OperationId(f"t{index:03d}.{op}"),
                    OperationKind.RECURRENCE,
                    TensorId("pre_norm_y" if op == "out_sum" else "state"),
                    op != "out_sum",
                )
            )
    return EagerPlanSpec(lower_laces_rwkv7(problem).id, tuple(steps), len(steps))


def sdpa_eager_bytes(problem: SdpaProblem) -> int:
    """Eager HBM traffic for full SDPA: fused traffic plus write+read of every
    materialized fp32 score-plane intermediate (scores, scaled_scores,
    [masked_scores], probabilities)."""
    intermediates = 3 + (1 if problem.causal else 0)
    score_plane = problem.batch * problem.query_heads * problem.query_length * problem.key_length
    return sdpa_fused_bytes(problem) + 2 * 4 * score_plane * intermediates


def rwkv7_eager_bytes(problem: LacesRwkv7Problem) -> int:
    """Eager HBM traffic for the host composition: fused traffic plus the fp32
    state written and re-read at every step (the traffic fusion removes)."""
    state = problem.batch * problem.heads * problem.key_dim * problem.value_dim
    return rwkv7_fused_bytes(problem) + 2 * 4 * state * problem.sequence


def _require_chain(case: FusionCase, expected_chain: str) -> None:
    if case.chain != expected_chain:
        raise FusionSuiteError(
            f"fusion case {case.case_id} chain {case.chain} does not match its problem type"
        )


def eager_plan_for(case: FusionCase) -> EagerPlanSpec:
    problem = case.problem
    if isinstance(problem, SdpaProblem):
        _require_chain(case, CHAIN_SDPA_FLAGSHIP)
        return sdpa_eager_plan(problem)
    if isinstance(problem, EpilogueProblem):
        _require_chain(case, CHAIN_EPILOGUE)
        return epilogue_eager_plan(problem)
    if isinstance(problem, LacesRwkv7Problem):
        _require_chain(case, CHAIN_RWKV7_CORE)
        return rwkv7_eager_plan(problem)
    raise FusionSuiteError(f"unknown fusion chain problem for case {case.case_id}")


def fused_bytes_for(case: FusionCase) -> int:
    problem = case.problem
    if isinstance(problem, SdpaProblem):
        _require_chain(case, CHAIN_SDPA_FLAGSHIP)
        return sdpa_fused_bytes(problem)
    if isinstance(problem, EpilogueProblem):
        _require_chain(case, CHAIN_EPILOGUE)
        return epilogue_fused_bytes(problem)
    if isinstance(problem, LacesRwkv7Problem):
        _require_chain(case, CHAIN_RWKV7_CORE)
        return rwkv7_fused_bytes(problem)
    raise FusionSuiteError(f"unknown fusion chain problem for case {case.case_id}")


def eager_bytes_for(case: FusionCase) -> int:
    problem = case.problem
    if isinstance(problem, SdpaProblem):
        _require_chain(case, CHAIN_SDPA_FLAGSHIP)
        return sdpa_eager_bytes(problem)
    if isinstance(problem, EpilogueProblem):
        _require_chain(case, CHAIN_EPILOGUE)
        return epilogue_eager_bytes(problem)
    if isinstance(problem, LacesRwkv7Problem):
        _require_chain(case, CHAIN_RWKV7_CORE)
        return rwkv7_eager_bytes(problem)
    raise FusionSuiteError(f"unknown fusion chain problem for case {case.case_id}")


def fusion_metrics_for(case: FusionCase) -> FusionMetrics:
    """Analytical fusion benefit of one case (todo-4 contract)."""
    plan = eager_plan_for(case)
    return FusionMetrics(
        plan.region_id, 1, plan.kernel_count, float(eager_bytes_for(case) - fused_bytes_for(case))
    )


def _epilogue_problem(problem: SdpaProblem) -> EpilogueProblem:
    return EpilogueProblem(
        problem.batch, problem.query_length, problem.key_length,
        problem.query_heads, problem.key_value_heads, problem.head_dim,
        problem.dtype, problem.causal,
    )


def _sdpa_cases(seqlens: tuple[int, ...], split: str, start: int) -> list[FusionCase]:
    cases: list[FusionCase] = []
    for seqlen in seqlens:
        for head_dim in _HEAD_DIMS:
            for causal in _FLAGS:
                sdpa = SdpaProblem(
                    1, seqlen, seqlen, 16, 4, head_dim, DType.FP16, causal, SdpaPhase.FORWARD
                )
                cases.append(
                    FusionCase(
                        f"{FUSION_SUITE_ID}-{start + len(cases):03d}",
                        CHAIN_SDPA_FLAGSHIP, split, sdpa,
                    )
                )
                cases.append(
                    FusionCase(
                        f"{FUSION_SUITE_ID}-{start + len(cases):03d}",
                        CHAIN_EPILOGUE, split, _epilogue_problem(sdpa),
                    )
                )
    return cases


def _rwkv7_cases(sequences: tuple[int, ...], split: str, start: int) -> list[FusionCase]:
    cases: list[FusionCase] = []
    for sequence in sequences:
        for has_state in _FLAGS:
            cases.append(
                FusionCase(
                    f"{FUSION_SUITE_ID}-{start + len(cases):03d}",
                    CHAIN_RWKV7_CORE,
                    split,
                    LacesRwkv7Problem(1, sequence, 2, 16, 16, DType.FP16, has_state),
                )
            )
    return cases


def fusion_cases() -> tuple[FusionCase, ...]:
    """All 20 cases: 10 tuning + 10 held-out, stable enumeration order."""
    tuning_sdpa = _sdpa_cases(_SDPA_TUNING_SEQLENS, SPLIT_TUNING, 0)
    tuning_rwkv7 = _rwkv7_cases(_RWKV7_TUNING_SEQUENCES, SPLIT_TUNING, len(tuning_sdpa))
    held_sdpa = _sdpa_cases(
        _SDPA_HELD_OUT_SEQLENS, SPLIT_HELD_OUT, len(tuning_sdpa) + len(tuning_rwkv7)
    )
    held_rwkv7 = _rwkv7_cases(
        _RWKV7_HELD_OUT_SEQUENCES, SPLIT_HELD_OUT,
        len(tuning_sdpa) + len(tuning_rwkv7) + len(held_sdpa),
    )
    return tuple(tuning_sdpa + tuning_rwkv7 + held_sdpa + held_rwkv7)


def _axes(case: FusionCase) -> dict[str, JsonValue]:
    problem = case.problem
    if isinstance(problem, LacesRwkv7Problem):
        return {
            "batch": problem.batch,
            "dtype": problem.dtype.value,
            "has_initial_state": problem.has_initial_state,
            "heads": problem.heads,
            "key_dim": problem.key_dim,
            "sequence": problem.sequence,
            "value_dim": problem.value_dim,
        }
    return {
        "batch": problem.batch,
        "causal": problem.causal,
        "dtype": problem.dtype.value,
        "head_dim": problem.head_dim,
        "key_value_heads": problem.key_value_heads,
        "query_heads": problem.query_heads,
        "seqlen": problem.query_length,
    }


@dataclass(frozen=True, slots=True)
class FusionSuiteManifest:
    """Sealed binding of the fusion suite: cases, chains, and the split."""

    suite_id: str
    tuning_case_count: int
    held_out_case_count: int
    chains: tuple[str, ...]
    tuning_seqlens: tuple[int, ...]
    held_out_seqlens: tuple[int, ...]
    tuning_sequences: tuple[int, ...]
    held_out_sequences: tuple[int, ...]
    cases: tuple[dict[str, JsonValue], ...]


def fusion_suite_manifest() -> FusionSuiteManifest:
    cases = fusion_cases()
    tuning = tuple(case for case in cases if case.split == SPLIT_TUNING)
    held_out = tuple(case for case in cases if case.split == SPLIT_HELD_OUT)
    return FusionSuiteManifest(
        FUSION_SUITE_ID,
        len(tuning),
        len(held_out),
        (CHAIN_SDPA_FLAGSHIP, CHAIN_EPILOGUE, CHAIN_RWKV7_CORE),
        _SDPA_TUNING_SEQLENS,
        _SDPA_HELD_OUT_SEQLENS,
        _RWKV7_TUNING_SEQUENCES,
        _RWKV7_HELD_OUT_SEQUENCES,
        tuple(
            {
                "axes": _axes(case),
                "case_id": case.case_id,
                "chain": case.chain,
                "split": case.split,
            }
            for case in cases
        ),
    )


def fusion_suite_canonical_bytes(manifest: FusionSuiteManifest) -> bytes:
    return (
        json.dumps(asdict(manifest), allow_nan=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def fusion_suite_sealed_hash(manifest: FusionSuiteManifest) -> str:
    return hashlib.sha256(fusion_suite_canonical_bytes(manifest)).hexdigest()


def _case_axes(case: dict[str, JsonValue]) -> dict[str, JsonValue]:
    axes = case.get("axes")
    if not isinstance(axes, dict):
        raise FusionSuiteError(f"fusion case {case.get('case_id')} has malformed axes")
    return axes


def _int_axis(axes: dict[str, JsonValue], name: str) -> int | None:
    value = axes.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def audit_fusion_split_leakage(manifest: FusionSuiteManifest) -> tuple[tuple[str, bool], ...]:
    """Fail-closed split audit: disjoint shape censuses + coherent counts."""
    tuning_shapes: set[tuple[int, int]] = set()
    held_out_shapes: set[tuple[int, int]] = set()
    tuning_sequences: set[int] = set()
    held_out_sequences: set[int] = set()
    for case in manifest.cases:
        axes = _case_axes(case)
        batch = _int_axis(axes, "batch")
        seqlen = _int_axis(axes, "seqlen")
        sequence = _int_axis(axes, "sequence")
        if batch is not None and seqlen is not None:
            if case.get("split") == SPLIT_TUNING:
                tuning_shapes.add((batch, seqlen))
            else:
                held_out_shapes.add((batch, seqlen))
        if sequence is not None:
            if case.get("split") == SPLIT_TUNING:
                tuning_sequences.add(sequence)
            else:
                held_out_sequences.add(sequence)
    tuning_count = sum(1 for case in manifest.cases if case.get("split") == SPLIT_TUNING)
    held_out_count = sum(1 for case in manifest.cases if case.get("split") == SPLIT_HELD_OUT)
    return (
        ("sdpa_shape_census_disjoint", not tuning_shapes & held_out_shapes),
        ("rwkv7_sequence_census_disjoint", not tuning_sequences & held_out_sequences),
        (
            "case_counts_coherent",
            manifest.tuning_case_count == tuning_count
            and manifest.held_out_case_count == held_out_count
            and tuning_count + held_out_count == len(manifest.cases),
        ),
        (
            "case_ids_unique",
            len({case.get("case_id") for case in manifest.cases}) == len(manifest.cases),
        ),
    )
