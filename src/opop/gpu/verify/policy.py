from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from opop.gpu.contracts import ContentId, DType

from ._hashing import JsonValue, digest_json
from .errors import VerificationInputError


@dataclass(frozen=True, slots=True)
class ToleranceSpec:
    rtol: float
    atol: float

    def __post_init__(self) -> None:
        for field, value in (("rtol", self.rtol), ("atol", self.atol)):
            if not math.isfinite(value) or value < 0:
                raise VerificationInputError(f"tolerance.{field}", "must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class TolerancePolicy:
    output: Mapping[DType, ToleranceSpec]
    gradient: Mapping[DType, ToleranceSpec]
    learning_rate: float

    def __post_init__(self) -> None:
        expected = set(DType)
        if set(self.output) != expected or set(self.gradient) != expected:
            raise VerificationInputError("tolerance.dtype", "all supported dtypes are required")
        if not math.isfinite(self.learning_rate) or self.learning_rate < 0:
            raise VerificationInputError("tolerance.learning_rate", "must be finite and nonnegative")


DEFAULT_TOLERANCES = TolerancePolicy(
    output=MappingProxyType(
        {
            DType.FP16: ToleranceSpec(1e-2, 1e-2),
            DType.BF16: ToleranceSpec(3e-2, 3e-2),
            DType.FP32: ToleranceSpec(1e-5, 1e-5),
        },
    ),
    gradient=MappingProxyType(
        {
            DType.FP16: ToleranceSpec(2e-2, 2e-2),
            DType.BF16: ToleranceSpec(5e-2, 5e-2),
            DType.FP32: ToleranceSpec(1e-4, 1e-4),
        },
    ),
    learning_rate=1e-3,
)


@dataclass(frozen=True, slots=True)
class SmLimit:
    registers_per_thread: int
    shared_memory_bytes: int
    threads_per_block: int


SM_LIMITS = MappingProxyType(
    {
        89: SmLimit(255, 101_376, 1_024),
        90: SmLimit(255, 232_448, 1_024),
    },
)


def tolerance_digest(policy: TolerancePolicy) -> ContentId:
    def table(values: Mapping[DType, ToleranceSpec]) -> dict[str, JsonValue]:
        return {
            dtype.value: {"atol": spec.atol, "rtol": spec.rtol}
            for dtype, spec in sorted(values.items(), key=lambda item: item[0].value)
        }

    return digest_json(
        "opop.gpu.verify.tolerance",
        {"gradient": table(policy.gradient), "learning_rate": policy.learning_rate, "output": table(policy.output)},
    )


def limits_for_sm(sm: int) -> SmLimit | None:
    return SM_LIMITS.get(sm)
