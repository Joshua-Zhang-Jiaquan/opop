from __future__ import annotations

from dataclasses import dataclass


class GpuVerifyError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class VerificationInputError(GpuVerifyError):
    field: str
    detail: str

    def __str__(self) -> str:
        return f"invalid verification {self.field}: {self.detail}"


class AdmissionRejectedError(GpuVerifyError):
    pass


class ReportTamperedError(AdmissionRejectedError):
    pass


class ReportForgedError(AdmissionRejectedError):
    pass


class ReportNotPassingError(AdmissionRejectedError):
    pass


class AdmissionIdentityError(AdmissionRejectedError):
    pass


class MissingRequiredCheckError(AdmissionRejectedError):
    pass


class EvidenceMissingError(AdmissionRejectedError):
    pass


@dataclass(frozen=True, slots=True)
class BindingMismatchError(AdmissionRejectedError):
    binding_name: str
    expected: str
    actual: str

    def __str__(self) -> str:
        return f"verification binding {self.binding_name} expected {self.expected}, got {self.actual}"
