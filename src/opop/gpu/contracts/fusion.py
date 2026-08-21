"""Fusion contracts for the kernel-fusion research direction (plan todo 4).

Two contract types describe the fusion baseline and its analytical benefit:

* :class:`EagerPlanSpec` — the EAGER (unfused) execution plan for a semantic
  region: the ordered per-operation steps, each materializing its intermediate to
  global memory, and the resulting kernel-launch count. This is the baseline the
  fused kernel is compared against.
* :class:`FusionMetrics` — the analytical fusion benefit: the fused kernel-launch
  count, the eager kernel-launch count, the kernel-count reduction, and the
  estimated bytes of intermediate traffic the fusion removes.

Both are analytical / contract-level records. They carry NO measured performance
and can never back a performance claim by themselves (see the preregistration
claim-tier cap).
"""

from __future__ import annotations

from dataclasses import dataclass

from ._validation import require, require_enum, require_finite, require_unique
from .enums import OperationKind
from .ids import OperationId, RegionId, TensorId, validate_identifier

__all__ = ["EagerPlanSpec", "EagerPlanStep", "FusionMetrics"]


@dataclass(frozen=True, slots=True)
class EagerPlanStep:
    """One operation step of an eager (unfused) execution plan.

    Attributes:
        operation_id: The semantic operation this step executes.
        kind: The operation kind.
        output: The intermediate tensor this step materializes to global memory.
        materializes_intermediate: Whether this step writes an intermediate that a
            fused kernel would keep in registers/shared memory (the traffic the
            fusion removes).
    """

    operation_id: OperationId
    kind: OperationKind
    output: TensorId
    materializes_intermediate: bool

    def __post_init__(self) -> None:
        validate_identifier(self.operation_id, "eager_plan_step.operation_id")
        require_enum(self.kind, OperationKind, "eager_plan_step.kind")
        validate_identifier(self.output, "eager_plan_step.output")
        require(
            type(self.materializes_intermediate) is bool,
            "eager_plan_step.materializes_intermediate",
            "must be boolean",
        )


@dataclass(frozen=True, slots=True)
class EagerPlanSpec:
    """The eager (unfused) execution plan for a semantic region.

    Attributes:
        region_id: The semantic region this plan executes.
        steps: The ordered eager operation steps.
        kernel_count: The number of kernel launches the eager plan requires
            (one per step that materializes an intermediate or is a distinct
            kernel). Must equal the number of steps.
    """

    region_id: RegionId
    steps: tuple[EagerPlanStep, ...]
    kernel_count: int

    def __post_init__(self) -> None:
        validate_identifier(self.region_id, "eager_plan.region_id")
        require(len(self.steps) > 0, "eager_plan.steps", "must not be empty")
        require_unique(
            tuple(step.operation_id for step in self.steps), "eager_plan.steps"
        )
        require(
            type(self.kernel_count) is int and not isinstance(self.kernel_count, bool),
            "eager_plan.kernel_count",
            "must be an integer",
        )
        require(
            self.kernel_count >= 1, "eager_plan.kernel_count", "must be >= 1"
        )


@dataclass(frozen=True, slots=True)
class FusionMetrics:
    """Analytical fusion benefit for a region (no measured performance).

    Attributes:
        region_id: The semantic region these metrics describe.
        fused_kernel_count: Kernel launches after fusion (>= 1).
        eager_kernel_count: Kernel launches of the eager baseline (>= fused).
        estimated_bytes_moved_removed: Estimated bytes of intermediate traffic
            the fusion removes (>= 0, finite).
    """

    region_id: RegionId
    fused_kernel_count: int
    eager_kernel_count: int
    estimated_bytes_moved_removed: float

    def __post_init__(self) -> None:
        validate_identifier(self.region_id, "fusion_metrics.region_id")
        require(
            type(self.fused_kernel_count) is int
            and not isinstance(self.fused_kernel_count, bool),
            "fusion_metrics.fused_kernel_count",
            "must be an integer",
        )
        require(
            type(self.eager_kernel_count) is int
            and not isinstance(self.eager_kernel_count, bool),
            "fusion_metrics.eager_kernel_count",
            "must be an integer",
        )
        require(
            self.fused_kernel_count >= 1,
            "fusion_metrics.fused_kernel_count",
            "must be >= 1",
        )
        require(
            self.eager_kernel_count >= self.fused_kernel_count,
            "fusion_metrics.eager_kernel_count",
            "must be >= fused_kernel_count",
        )
        require_finite(self.estimated_bytes_moved_removed, "fusion_metrics.estimated_bytes_moved_removed")
        require(
            self.estimated_bytes_moved_removed >= 0.0,
            "fusion_metrics.estimated_bytes_moved_removed",
            "must be >= 0",
        )
