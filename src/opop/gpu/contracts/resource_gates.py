from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique
from typing import assert_never

from ._resource_gate_facts import (
    AssetFact as AssetFact,
    CheckoutFact as CheckoutFact,
    LacesAuditFact as LacesAuditFact,
    LocalExecutionFact as LocalExecutionFact,
    ResourceGateInputs as ResourceGateInputs,
    TargetAccessFact as TargetAccessFact,
    TargetHardware as TargetHardware,
    VaultCeremonyFact as VaultCeremonyFact,
)
from ._validation import require, require_enum
from .enums import CapabilityMode
from .ids import validate_identifier


@unique
class ResourceGateId(StrEnum):
    LOCAL_EXECUTION = "RG-0"
    KERNELBENCH_CHECKOUT = "RG-1"
    AUDITED_LACES = "RG-2"
    MAGIATTENTION_ASSET = "RG-3"
    SEALED_VAULT = "RG-4"
    TARGET_HARDWARE = "RG-5"


@unique
class ResourceGateStatus(StrEnum):
    OPEN = "open"
    CLOSED = "closed"


@unique
class ResourceGateClosedReason(StrEnum):
    LOCAL_EXECUTION_UNAVAILABLE = "LOCAL_EXECUTION_UNAVAILABLE"
    KERNELBENCH_UNAVAILABLE = "KERNELBENCH_UNAVAILABLE"
    LACES_AUDIT_UNAVAILABLE = "LACES_AUDIT_UNAVAILABLE"
    MAGIATTENTION_ASSET_UNAVAILABLE = "MAGIATTENTION_ASSET_UNAVAILABLE"
    SEALED_VAULT_UNAVAILABLE = "SEALED_VAULT_UNAVAILABLE"
    TARGET_HARDWARE_UNAVAILABLE = "TARGET_HARDWARE_UNAVAILABLE"


@unique
class ResourceClaimCeiling(StrEnum):
    NONE = "none"
    CONTRACT = "contract"
    LOCAL_EXPLORATORY = "local_exploratory"
    PRODUCTION = "production"


@dataclass(frozen=True, slots=True)
class ResourceGateSpec:
    gate: ResourceGateId
    resource: str
    closed_reason: ResourceGateClosedReason
    closed_ceiling: ResourceClaimCeiling
    open_ceiling: ResourceClaimCeiling

    def __post_init__(self) -> None:
        require_enum(self.gate, ResourceGateId, "gate_spec.gate")
        require_enum(self.closed_reason, ResourceGateClosedReason, "gate_spec.closed_reason")
        require_enum(self.closed_ceiling, ResourceClaimCeiling, "gate_spec.closed_ceiling")
        require_enum(self.open_ceiling, ResourceClaimCeiling, "gate_spec.open_ceiling")
        validate_identifier(self.resource, "gate_spec.resource")


def gate_spec(gate: ResourceGateId) -> ResourceGateSpec:
    match gate:
        case ResourceGateId.LOCAL_EXECUTION:
            return ResourceGateSpec(
                gate,
                "local_execution",
                ResourceGateClosedReason.LOCAL_EXECUTION_UNAVAILABLE,
                ResourceClaimCeiling.CONTRACT,
                ResourceClaimCeiling.LOCAL_EXPLORATORY,
            )
        case ResourceGateId.KERNELBENCH_CHECKOUT:
            return ResourceGateSpec(
                gate,
                "kernelbench_checkout",
                ResourceGateClosedReason.KERNELBENCH_UNAVAILABLE,
                ResourceClaimCeiling.NONE,
                ResourceClaimCeiling.CONTRACT,
            )
        case ResourceGateId.AUDITED_LACES:
            return ResourceGateSpec(
                gate,
                "laces_audit",
                ResourceGateClosedReason.LACES_AUDIT_UNAVAILABLE,
                ResourceClaimCeiling.NONE,
                ResourceClaimCeiling.CONTRACT,
            )
        case ResourceGateId.MAGIATTENTION_ASSET:
            return ResourceGateSpec(
                gate,
                "magiattention_asset",
                ResourceGateClosedReason.MAGIATTENTION_ASSET_UNAVAILABLE,
                ResourceClaimCeiling.NONE,
                ResourceClaimCeiling.CONTRACT,
            )
        case ResourceGateId.SEALED_VAULT:
            return ResourceGateSpec(
                gate,
                "sealed_vault",
                ResourceGateClosedReason.SEALED_VAULT_UNAVAILABLE,
                ResourceClaimCeiling.LOCAL_EXPLORATORY,
                ResourceClaimCeiling.PRODUCTION,
            )
        case ResourceGateId.TARGET_HARDWARE:
            return ResourceGateSpec(
                gate,
                "target_hardware",
                ResourceGateClosedReason.TARGET_HARDWARE_UNAVAILABLE,
                ResourceClaimCeiling.LOCAL_EXPLORATORY,
                ResourceClaimCeiling.PRODUCTION,
            )
        case unreachable:
            assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class ResourceGateResult:
    gate: ResourceGateId
    status: ResourceGateStatus
    reason: ResourceGateClosedReason | None
    detail: str
    claim_ceiling: ResourceClaimCeiling

    def __post_init__(self) -> None:
        require_enum(self.gate, ResourceGateId, "gate_result.gate")
        require_enum(self.status, ResourceGateStatus, "gate_result.status")
        require_enum(self.claim_ceiling, ResourceClaimCeiling, "gate_result.claim_ceiling")
        if self.reason is not None:
            require_enum(self.reason, ResourceGateClosedReason, "gate_result.reason")
        spec = gate_spec(self.gate)
        match self.status:
            case ResourceGateStatus.OPEN:
                require(self.reason is None, "gate_result.reason", "must be null for an open gate")
                require(self.detail == "", "gate_result.detail", "must be empty for an open gate")
                require(
                    self.claim_ceiling is spec.open_ceiling,
                    "gate_result.claim_ceiling",
                    "must equal the gate's open claim ceiling",
                )
            case ResourceGateStatus.CLOSED:
                require(
                    self.reason is not None and self.reason is spec.closed_reason,
                    "gate_result.reason",
                    "must equal the gate's closed reason",
                )
                require(self.detail != "", "gate_result.detail", "must explain the closed outcome")
                require(
                    self.claim_ceiling is spec.closed_ceiling,
                    "gate_result.claim_ceiling",
                    "must equal the gate's closed claim ceiling",
                )
            case unreachable:
                assert_never(unreachable)


def _resolve(gate: ResourceGateId, available: bool, detail: str) -> ResourceGateResult:
    spec = gate_spec(gate)
    if available:
        return ResourceGateResult(gate, ResourceGateStatus.OPEN, None, "", spec.open_ceiling)
    return ResourceGateResult(
        gate, ResourceGateStatus.CLOSED, spec.closed_reason, detail, spec.closed_ceiling
    )


def probe_local_execution(fact: LocalExecutionFact) -> ResourceGateResult:
    available = fact.mode is CapabilityMode.EXECUTE
    detail = (
        "" if available else f"local capability mode {fact.mode.value!r} does not permit execution"
    )
    return _resolve(ResourceGateId.LOCAL_EXECUTION, available, detail)


def probe_kernelbench_checkout(fact: CheckoutFact) -> ResourceGateResult:
    match fact.observed_revision:
        case None:
            detail = f"KernelBench checkout missing at {fact.path}"
            return _resolve(ResourceGateId.KERNELBENCH_CHECKOUT, False, detail)
        case str() as observed:
            available = observed == fact.expected_revision
            detail = (
                ""
                if available
                else f"KernelBench checkout at {fact.path} has revision {observed!r};"
                f" expected {fact.expected_revision!r}"
            )
            return _resolve(ResourceGateId.KERNELBENCH_CHECKOUT, available, detail)
        case unreachable:
            assert_never(unreachable)


def probe_laces_audit(fact: LacesAuditFact) -> ResourceGateResult:
    if fact.observed_revision != fact.pinned_revision:
        detail = (
            f"LACES audit {fact.audit_id} covers revision {fact.observed_revision!r};"
            f" expected {fact.pinned_revision!r}"
        )
        return _resolve(ResourceGateId.AUDITED_LACES, False, detail)
    available = fact.gates_passed
    detail = "" if available else f"LACES audit {fact.audit_id} did not pass all gates"
    return _resolve(ResourceGateId.AUDITED_LACES, available, detail)


def probe_magiattention_asset(fact: AssetFact) -> ResourceGateResult:
    match fact.observed_digest:
        case None:
            detail = f"MagiAttention asset missing at {fact.path}"
            return _resolve(ResourceGateId.MAGIATTENTION_ASSET, False, detail)
        case str() as observed:
            available = observed == fact.expected_digest
            detail = "" if available else f"MagiAttention asset digest mismatch at {fact.path}"
            return _resolve(ResourceGateId.MAGIATTENTION_ASSET, available, detail)
        case unreachable:
            assert_never(unreachable)


def probe_vault_ceremony(fact: VaultCeremonyFact) -> ResourceGateResult:
    if not fact.sealed:
        return _resolve(ResourceGateId.SEALED_VAULT, False, f"vault {fact.vault_id} is not sealed")
    available = fact.key_ceremony_complete
    detail = "" if available else f"key ceremony incomplete for vault {fact.vault_id}"
    return _resolve(ResourceGateId.SEALED_VAULT, available, detail)


def probe_target_hardware(fact: TargetAccessFact) -> ResourceGateResult:
    match fact.target:
        case None:
            return _resolve(
                ResourceGateId.TARGET_HARDWARE, False, "no authorized H100/H200 target supplied"
            )
        case TargetHardware() as target:
            available = fact.authorized
            detail = "" if available else f"{target.value} access is not authorized"
            return _resolve(ResourceGateId.TARGET_HARDWARE, available, detail)
        case unreachable:
            assert_never(unreachable)


def evaluate_gate(gate: ResourceGateId, inputs: ResourceGateInputs) -> ResourceGateResult:
    match gate:
        case ResourceGateId.LOCAL_EXECUTION:
            return probe_local_execution(inputs.local_execution)
        case ResourceGateId.KERNELBENCH_CHECKOUT:
            return probe_kernelbench_checkout(inputs.kernelbench_checkout)
        case ResourceGateId.AUDITED_LACES:
            return probe_laces_audit(inputs.laces_audit)
        case ResourceGateId.MAGIATTENTION_ASSET:
            return probe_magiattention_asset(inputs.magiattention_asset)
        case ResourceGateId.SEALED_VAULT:
            return probe_vault_ceremony(inputs.sealed_vault)
        case ResourceGateId.TARGET_HARDWARE:
            return probe_target_hardware(inputs.target_hardware)
        case unreachable:
            assert_never(unreachable)


def evaluate_all_gates(inputs: ResourceGateInputs) -> tuple[ResourceGateResult, ...]:
    return tuple(evaluate_gate(gate, inputs) for gate in ResourceGateId)
