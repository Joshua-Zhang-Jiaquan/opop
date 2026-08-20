from __future__ import annotations

from dataclasses import dataclass


class GpuContractError(Exception):
    pass


class ContractDecodeError(GpuContractError):
    pass


@dataclass(frozen=True, slots=True)
class ContractValidationError(GpuContractError):
    path: str
    detail: str

    def __str__(self) -> str:
        return f"invalid {self.path}: {self.detail}"


@dataclass(frozen=True, slots=True)
class MalformedContractError(ContractDecodeError):
    detail: str

    def __str__(self) -> str:
        return f"malformed GPU contract: {self.detail}"


@dataclass(frozen=True, slots=True)
class UnknownFieldError(ContractDecodeError):
    path: str
    fields: tuple[str, ...]

    def __str__(self) -> str:
        return f"unknown fields at {self.path}: {', '.join(self.fields)}"


@dataclass(frozen=True, slots=True)
class SchemaMismatchError(ContractDecodeError):
    expected: str
    actual: str

    def __str__(self) -> str:
        return f"schema mismatch: expected {self.expected!r}, received {self.actual!r}"


@dataclass(frozen=True, slots=True)
class UnsupportedVersionError(ContractDecodeError):
    schema: str
    version: int
    supported: tuple[int, ...]

    def __str__(self) -> str:
        return f"unsupported {self.schema} version {self.version}; supported={self.supported}"


@dataclass(frozen=True, slots=True)
class NonFiniteNumberError(ContractDecodeError):
    path: str
    value: str

    def __str__(self) -> str:
        return f"nonfinite number at {self.path}: {self.value}"


@dataclass(frozen=True, slots=True)
class MigrationRejectedError(GpuContractError):
    from_version: int
    target_version: int

    def __str__(self) -> str:
        return f"GPU contract migration is unsupported: {self.from_version} -> {self.target_version}"
