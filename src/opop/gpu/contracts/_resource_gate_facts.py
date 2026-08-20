from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique
from pathlib import PurePosixPath

from ._validation import require, require_enum
from .enums import CapabilityMode
from .ids import ContentId, validate_content_id, validate_identifier


@unique
class TargetHardware(StrEnum):
    H100 = "H100"
    H200 = "H200"


def _require_relative_path(value: str, path: str) -> None:
    parsed = PurePosixPath(value)
    require(value != "", path, "must not be empty")
    require(not parsed.is_absolute(), path, "must be relative")
    require(".." not in parsed.parts, path, "parent traversal is forbidden")
    require("\\" not in value, path, "must use canonical POSIX separators")


@dataclass(frozen=True, slots=True)
class LocalExecutionFact:
    mode: CapabilityMode

    def __post_init__(self) -> None:
        require_enum(self.mode, CapabilityMode, "local_execution.mode")


@dataclass(frozen=True, slots=True)
class CheckoutFact:
    path: str
    expected_revision: str
    observed_revision: str | None

    def __post_init__(self) -> None:
        _require_relative_path(self.path, "checkout.path")
        require(self.expected_revision != "", "checkout.expected_revision", "must not be empty")
        if self.observed_revision is not None:
            require(self.observed_revision != "", "checkout.observed_revision", "must not be empty")


@dataclass(frozen=True, slots=True)
class AssetFact:
    path: str
    expected_digest: ContentId
    observed_digest: ContentId | None

    def __post_init__(self) -> None:
        _require_relative_path(self.path, "asset.path")
        validate_content_id(self.expected_digest, "asset.expected_digest")
        if self.observed_digest is not None:
            validate_content_id(self.observed_digest, "asset.observed_digest")


@dataclass(frozen=True, slots=True)
class LacesAuditFact:
    audit_id: str
    pinned_revision: str
    observed_revision: str
    gates_passed: bool

    def __post_init__(self) -> None:
        validate_identifier(self.audit_id, "laces_audit.audit_id")
        require(self.pinned_revision != "", "laces_audit.pinned_revision", "must not be empty")
        require(self.observed_revision != "", "laces_audit.observed_revision", "must not be empty")


@dataclass(frozen=True, slots=True)
class VaultCeremonyFact:
    vault_id: str
    sealed: bool
    key_ceremony_complete: bool

    def __post_init__(self) -> None:
        validate_identifier(self.vault_id, "vault.vault_id")


@dataclass(frozen=True, slots=True)
class TargetAccessFact:
    target: TargetHardware | None
    authorized: bool

    def __post_init__(self) -> None:
        if self.target is not None:
            require_enum(self.target, TargetHardware, "target_hardware.target")


@dataclass(frozen=True, slots=True)
class ResourceGateInputs:
    local_execution: LocalExecutionFact
    kernelbench_checkout: CheckoutFact
    laces_audit: LacesAuditFact
    magiattention_asset: AssetFact
    sealed_vault: VaultCeremonyFact
    target_hardware: TargetAccessFact
