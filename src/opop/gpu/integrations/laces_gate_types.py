from __future__ import annotations

from typing import Final, Literal

GateName = Literal[
    "core_recurrence_state",
    "host_composition",
    "autograd",
    "sgd_update",
    "inference_blend",
    "effective_variant",
    "checkpoint",
    "dispatch",
    "provenance",
]
GATES: Final[tuple[GateName, ...]] = (
    "core_recurrence_state",
    "host_composition",
    "autograd",
    "sgd_update",
    "inference_blend",
    "effective_variant",
    "checkpoint",
    "dispatch",
    "provenance",
)
