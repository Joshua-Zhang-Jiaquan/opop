from __future__ import annotations

from dataclasses import dataclass


class TritonBackendError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ScheduleValidationError(TritonBackendError):
    field: str
    detail: str

    def __str__(self) -> str:
        return f"invalid Triton schedule {self.field}: {self.detail}"


@dataclass(frozen=True, slots=True)
class TemplateBindingError(TritonBackendError):
    detail: str

    def __str__(self) -> str:
        return f"invalid Triton template binding: {self.detail}"
