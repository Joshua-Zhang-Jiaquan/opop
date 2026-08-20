from __future__ import annotations

import math
from collections.abc import Sequence
from enum import StrEnum
from typing import TypeVar

from .errors import ContractValidationError

EnumValue = TypeVar("EnumValue", bound=StrEnum)


def require(condition: bool, path: str, detail: str) -> None:
    if not condition:
        raise ContractValidationError(path, detail)


def require_finite(value: float, path: str) -> None:
    require(math.isfinite(value), path, "must be finite")


def require_enum(value: EnumValue, enum_type: type[EnumValue], path: str) -> None:
    require(isinstance(value, enum_type), path, f"must be a {enum_type.__name__} value")


def require_target_sm(value: int, path: str = "target_sm") -> None:
    require(50 <= value <= 999, path, "must identify a supported CUDA SM number")


def require_unique(values: Sequence[str], path: str) -> None:
    require(len(values) == len(set(values)), path, "values must be unique")
