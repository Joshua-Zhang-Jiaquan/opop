from __future__ import annotations

from dataclasses import dataclass


class EmitOnlyBackendError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class BackendValidationError(EmitOnlyBackendError):
    field: str
    detail: str

    def __str__(self) -> str:
        return f"invalid emit-only backend {self.field}: {self.detail}"


@dataclass(frozen=True, slots=True)
class TemplateBindingError(EmitOnlyBackendError):
    detail: str

    def __str__(self) -> str:
        return f"invalid emit-only template binding: {self.detail}"
