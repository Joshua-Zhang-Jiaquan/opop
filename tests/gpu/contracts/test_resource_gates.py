from __future__ import annotations

import builtins
import os
import socket
from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import Final, NoReturn, TypeAlias

import pytest

from opop.gpu.contracts import (
    CapabilityMode,
    ContentId,
    ContractValidationError,
    MalformedContractError,
    UnknownFieldError,
)
from opop.gpu.contracts._resource_gate_codec import (
    decode_gate_result,
    gate_result_id,
    gate_result_json_bytes,
)
from opop.gpu.contracts.resource_gates import (
    AssetFact,
    CheckoutFact,
    LacesAuditFact,
    LocalExecutionFact,
    ResourceClaimCeiling,
    ResourceGateClosedReason,
    ResourceGateId,
    ResourceGateInputs,
    ResourceGateStatus,
    TargetAccessFact,
    TargetHardware,
    VaultCeremonyFact,
    evaluate_all_gates,
    evaluate_gate,
    gate_spec,
    probe_kernelbench_checkout,
    probe_laces_audit,
    probe_local_execution,
    probe_magiattention_asset,
    probe_target_hardware,
    probe_vault_ceremony,
)

Fact: TypeAlias = (
    LocalExecutionFact
    | CheckoutFact
    | LacesAuditFact
    | AssetFact
    | VaultCeremonyFact
    | TargetAccessFact
)

_GATE_FACT_FIELDS: Final = (
    (ResourceGateId.LOCAL_EXECUTION, "local_execution"),
    (ResourceGateId.KERNELBENCH_CHECKOUT, "kernelbench_checkout"),
    (ResourceGateId.AUDITED_LACES, "laces_audit"),
    (ResourceGateId.MAGIATTENTION_ASSET, "magiattention_asset"),
    (ResourceGateId.SEALED_VAULT, "sealed_vault"),
    (ResourceGateId.TARGET_HARDWARE, "target_hardware"),
)


def _digest(character: str) -> ContentId:
    return ContentId(f"sha256:{character * 64}")


def _open_inputs() -> ResourceGateInputs:
    return ResourceGateInputs(
        local_execution=LocalExecutionFact(CapabilityMode.EXECUTE),
        kernelbench_checkout=CheckoutFact("third_party/kernelbench", "9f4b2c1", "9f4b2c1"),
        laces_audit=LacesAuditFact("audit.laces.q3", "laces-1.4.2", "laces-1.4.2", True),
        magiattention_asset=AssetFact(
            "assets/magiattention/kernel.bin", _digest("a"), _digest("a")
        ),
        sealed_vault=VaultCeremonyFact("vault.sdpa.final", True, True),
        target_hardware=TargetAccessFact(TargetHardware.H100, True),
    )


def _with_fact(field: str, fact: Fact) -> ResourceGateInputs:
    inputs = _open_inputs()
    match (field, fact):
        case ("local_execution", LocalExecutionFact()):
            return replace(inputs, local_execution=fact)
        case ("kernelbench_checkout", CheckoutFact()):
            return replace(inputs, kernelbench_checkout=fact)
        case ("laces_audit", LacesAuditFact()):
            return replace(inputs, laces_audit=fact)
        case ("magiattention_asset", AssetFact()):
            return replace(inputs, magiattention_asset=fact)
        case ("sealed_vault", VaultCeremonyFact()):
            return replace(inputs, sealed_vault=fact)
        case ("target_hardware", TargetAccessFact()):
            return replace(inputs, target_hardware=fact)
        case _:
            raise AssertionError(f"unknown gate fact field {field!r}")


def _explode(*args: object, **kwargs: object) -> NoReturn:
    raise AssertionError("resource gate probe performed I/O")


def test_gate_ids_are_rg0_through_rg5_in_declaration_order() -> None:
    # Given the resource gate enum consumed by downstream tier and outcome contracts.
    # When every member is enumerated.
    observed = tuple((member.name, member.value) for member in ResourceGateId)

    # Then the gate ids are exactly the plan's RG-0..RG-5 in stable order.
    assert observed == (
        ("LOCAL_EXECUTION", "RG-0"),
        ("KERNELBENCH_CHECKOUT", "RG-1"),
        ("AUDITED_LACES", "RG-2"),
        ("MAGIATTENTION_ASSET", "RG-3"),
        ("SEALED_VAULT", "RG-4"),
        ("TARGET_HARDWARE", "RG-5"),
    )


@pytest.mark.parametrize(
    ("gate", "resource", "closed_reason", "closed_ceiling", "open_ceiling"),
    [
        (
            ResourceGateId.LOCAL_EXECUTION,
            "local_execution",
            ResourceGateClosedReason.LOCAL_EXECUTION_UNAVAILABLE,
            ResourceClaimCeiling.CONTRACT,
            ResourceClaimCeiling.LOCAL_EXPLORATORY,
        ),
        (
            ResourceGateId.KERNELBENCH_CHECKOUT,
            "kernelbench_checkout",
            ResourceGateClosedReason.KERNELBENCH_UNAVAILABLE,
            ResourceClaimCeiling.NONE,
            ResourceClaimCeiling.CONTRACT,
        ),
        (
            ResourceGateId.AUDITED_LACES,
            "laces_audit",
            ResourceGateClosedReason.LACES_AUDIT_UNAVAILABLE,
            ResourceClaimCeiling.NONE,
            ResourceClaimCeiling.CONTRACT,
        ),
        (
            ResourceGateId.MAGIATTENTION_ASSET,
            "magiattention_asset",
            ResourceGateClosedReason.MAGIATTENTION_ASSET_UNAVAILABLE,
            ResourceClaimCeiling.NONE,
            ResourceClaimCeiling.CONTRACT,
        ),
        (
            ResourceGateId.SEALED_VAULT,
            "sealed_vault",
            ResourceGateClosedReason.SEALED_VAULT_UNAVAILABLE,
            ResourceClaimCeiling.LOCAL_EXPLORATORY,
            ResourceClaimCeiling.PRODUCTION,
        ),
        (
            ResourceGateId.TARGET_HARDWARE,
            "target_hardware",
            ResourceGateClosedReason.TARGET_HARDWARE_UNAVAILABLE,
            ResourceClaimCeiling.LOCAL_EXPLORATORY,
            ResourceClaimCeiling.PRODUCTION,
        ),
    ],
)
def test_gate_spec_policy_is_exact_for_every_gate(
    gate: ResourceGateId,
    resource: str,
    closed_reason: ResourceGateClosedReason,
    closed_ceiling: ResourceClaimCeiling,
    open_ceiling: ResourceClaimCeiling,
) -> None:
    # Given a resource gate identifier.
    # When its policy spec is resolved.
    spec = gate_spec(gate)

    # Then the closed reason and both claim ceilings match the plan's fail-closed policy.
    assert spec.gate is gate
    assert spec.resource == resource
    assert spec.closed_reason is closed_reason
    assert spec.closed_ceiling is closed_ceiling
    assert spec.open_ceiling is open_ceiling


@pytest.mark.parametrize(
    ("gate", "field", "fact"),
    [
        (
            ResourceGateId.LOCAL_EXECUTION,
            "local_execution",
            LocalExecutionFact(CapabilityMode.EXECUTE),
        ),
        (
            ResourceGateId.KERNELBENCH_CHECKOUT,
            "kernelbench_checkout",
            CheckoutFact("third_party/kernelbench", "9f4b2c1", "9f4b2c1"),
        ),
        (
            ResourceGateId.AUDITED_LACES,
            "laces_audit",
            LacesAuditFact("audit.laces.q3", "laces-1.4.2", "laces-1.4.2", True),
        ),
        (
            ResourceGateId.MAGIATTENTION_ASSET,
            "magiattention_asset",
            AssetFact("assets/magiattention/kernel.bin", _digest("a"), _digest("a")),
        ),
        (
            ResourceGateId.SEALED_VAULT,
            "sealed_vault",
            VaultCeremonyFact("vault.sdpa.final", True, True),
        ),
        (
            ResourceGateId.TARGET_HARDWARE,
            "target_hardware",
            TargetAccessFact(TargetHardware.H100, True),
        ),
    ],
)
def test_satisfied_probe_opens_gate_with_open_ceiling(
    gate: ResourceGateId, field: str, fact: Fact
) -> None:
    # Given a fully satisfied probe fact for one resource gate.
    # When the gate is evaluated.
    result = evaluate_gate(gate, _with_fact(field, fact))

    # Then the gate opens with no reason, no detail, and the gate's open claim ceiling.
    assert result.gate is gate
    assert result.status is ResourceGateStatus.OPEN
    assert result.reason is None
    assert result.detail == ""
    assert result.claim_ceiling is gate_spec(gate).open_ceiling


@pytest.mark.parametrize(
    ("gate", "field", "fact", "reason"),
    [
        (
            ResourceGateId.LOCAL_EXECUTION,
            "local_execution",
            LocalExecutionFact(CapabilityMode.UNAVAILABLE),
            ResourceGateClosedReason.LOCAL_EXECUTION_UNAVAILABLE,
        ),
        (
            ResourceGateId.KERNELBENCH_CHECKOUT,
            "kernelbench_checkout",
            CheckoutFact("third_party/kernelbench", "9f4b2c1", None),
            ResourceGateClosedReason.KERNELBENCH_UNAVAILABLE,
        ),
        (
            ResourceGateId.AUDITED_LACES,
            "laces_audit",
            LacesAuditFact("audit.laces.q3", "laces-1.4.2", "laces-1.4.2", False),
            ResourceGateClosedReason.LACES_AUDIT_UNAVAILABLE,
        ),
        (
            ResourceGateId.MAGIATTENTION_ASSET,
            "magiattention_asset",
            AssetFact("assets/magiattention/kernel.bin", _digest("a"), _digest("b")),
            ResourceGateClosedReason.MAGIATTENTION_ASSET_UNAVAILABLE,
        ),
        (
            ResourceGateId.SEALED_VAULT,
            "sealed_vault",
            VaultCeremonyFact("vault.sdpa.final", False, True),
            ResourceGateClosedReason.SEALED_VAULT_UNAVAILABLE,
        ),
        (
            ResourceGateId.TARGET_HARDWARE,
            "target_hardware",
            TargetAccessFact(TargetHardware.H200, False),
            ResourceGateClosedReason.TARGET_HARDWARE_UNAVAILABLE,
        ),
    ],
)
def test_unsatisfied_probe_closes_gate_with_exact_reason_and_ceiling(
    gate: ResourceGateId,
    field: str,
    fact: Fact,
    reason: ResourceGateClosedReason,
) -> None:
    # Given a probe fact that fails the gate's requirement.
    # When the gate is evaluated.
    result = evaluate_gate(gate, _with_fact(field, fact))

    # Then the gate fails closed as data: exact typed reason, explicit detail, closed ceiling.
    assert result.gate is gate
    assert result.status is ResourceGateStatus.CLOSED
    assert result.reason is reason
    assert result.detail != ""
    assert result.claim_ceiling is gate_spec(gate).closed_ceiling


@pytest.mark.parametrize("mode", [CapabilityMode.EMIT_ONLY, CapabilityMode.UNAVAILABLE])
def test_local_execution_requires_execute_mode(mode: CapabilityMode) -> None:
    # Given a local capability fact below full execution.
    # When RG-0 is probed.
    result = probe_local_execution(LocalExecutionFact(mode))

    # Then the gate closes because emit-only or unavailable capability cannot execute kernels.
    assert result.status is ResourceGateStatus.CLOSED
    assert result.reason is ResourceGateClosedReason.LOCAL_EXECUTION_UNAVAILABLE
    assert result.claim_ceiling is ResourceClaimCeiling.CONTRACT


def test_missing_checkout_path_closes_kernelbench_with_explicit_detail() -> None:
    # Given a KernelBench checkout fact whose observed revision is absent.
    # When RG-1 is probed.
    result = probe_kernelbench_checkout(CheckoutFact("third_party/kernelbench", "9f4b2c1", None))

    # Then the closed outcome names the missing checkout path instead of skipping silently.
    assert result.status is ResourceGateStatus.CLOSED
    assert result.reason is ResourceGateClosedReason.KERNELBENCH_UNAVAILABLE
    assert result.claim_ceiling is ResourceClaimCeiling.NONE
    assert "missing" in result.detail
    assert "third_party/kernelbench" in result.detail


def test_missing_asset_closes_magiattention_with_explicit_detail() -> None:
    # Given a MagiAttention asset fact with no observed digest.
    # When RG-3 is probed.
    result = probe_magiattention_asset(
        AssetFact("assets/magiattention/kernel.bin", _digest("a"), None)
    )

    # Then the closed outcome reports the asset as missing at its declared path.
    assert result.status is ResourceGateStatus.CLOSED
    assert result.reason is ResourceGateClosedReason.MAGIATTENTION_ASSET_UNAVAILABLE
    assert "missing" in result.detail


def test_stale_checkout_revision_produces_new_closed_result_never_cached_open() -> None:
    # Given an open RG-1 result for a pinned checkout.
    pinned = CheckoutFact("third_party/kernelbench", "9f4b2c1", "9f4b2c1")
    opened = probe_kernelbench_checkout(pinned)

    # When the checkout fact changes under the same gate.
    stale = probe_kernelbench_checkout(
        CheckoutFact("third_party/kernelbench", "9f4b2c1", "deadbee")
    )

    # Then a fresh closed result is produced and re-probing the pinned fact still opens.
    assert opened.status is ResourceGateStatus.OPEN
    assert stale.status is ResourceGateStatus.CLOSED
    assert "deadbeef"[:7] in stale.detail
    assert gate_result_id(stale) != gate_result_id(opened)
    assert probe_kernelbench_checkout(pinned) == opened


def test_stale_asset_digest_produces_new_closed_result() -> None:
    # Given an open RG-3 result for a digest-pinned asset.
    pinned = AssetFact("assets/magiattention/kernel.bin", _digest("a"), _digest("a"))
    opened = probe_magiattention_asset(pinned)

    # When the observed digest no longer matches the pin.
    stale = probe_magiattention_asset(
        AssetFact("assets/magiattention/kernel.bin", _digest("a"), _digest("b"))
    )

    # Then the gate closes with a mismatch detail and a distinct result identity.
    assert stale.status is ResourceGateStatus.CLOSED
    assert "mismatch" in stale.detail
    assert gate_result_id(stale) != gate_result_id(opened)


def test_laces_audit_closes_on_revision_mismatch_or_failed_gates() -> None:
    # Given an audited LACES fact that drifted from the pinned revision or failed gates.
    mismatched = probe_laces_audit(
        LacesAuditFact("audit.laces.q3", "laces-1.4.2", "laces-1.5.0", True)
    )
    failed = probe_laces_audit(
        LacesAuditFact("audit.laces.q3", "laces-1.4.2", "laces-1.4.2", False)
    )

    # When RG-2 is probed, then both states fail closed with distinguishing details.
    assert mismatched.status is ResourceGateStatus.CLOSED
    assert "laces-1.5.0" in mismatched.detail
    assert failed.status is ResourceGateStatus.CLOSED
    assert "gates" in failed.detail
    assert mismatched.detail != failed.detail


def test_vault_closes_when_unsealed_or_ceremony_incomplete() -> None:
    # Given a vault that is unsealed or whose key ceremony never completed.
    unsealed = probe_vault_ceremony(VaultCeremonyFact("vault.sdpa.final", False, True))
    incomplete = probe_vault_ceremony(VaultCeremonyFact("vault.sdpa.final", True, False))

    # When RG-4 is probed, then both fail closed and production claims stay unreachable.
    assert unsealed.reason is ResourceGateClosedReason.SEALED_VAULT_UNAVAILABLE
    assert incomplete.reason is ResourceGateClosedReason.SEALED_VAULT_UNAVAILABLE
    assert unsealed.claim_ceiling is ResourceClaimCeiling.LOCAL_EXPLORATORY
    assert unsealed.detail != incomplete.detail


def test_target_hardware_requires_authorized_h100_or_h200() -> None:
    # Given target access facts without authorization or without any target.
    unauthorized = probe_target_hardware(TargetAccessFact(TargetHardware.H100, False))
    missing = probe_target_hardware(TargetAccessFact(None, True))

    # When RG-5 is probed, then both fail closed below the production claim ceiling.
    assert unauthorized.reason is ResourceGateClosedReason.TARGET_HARDWARE_UNAVAILABLE
    assert missing.reason is ResourceGateClosedReason.TARGET_HARDWARE_UNAVAILABLE
    assert unauthorized.claim_ceiling is ResourceClaimCeiling.LOCAL_EXPLORATORY
    assert unauthorized.detail != missing.detail


@pytest.mark.parametrize(
    "build",
    [
        lambda: CheckoutFact("/absolute/checkout", "9f4b2c1", "9f4b2c1"),
        lambda: CheckoutFact("..\\up", "9f4b2c1", "9f4b2c1"),
        lambda: CheckoutFact("up/../sideways", "9f4b2c1", "9f4b2c1"),
        lambda: CheckoutFact("back\\slash", "9f4b2c1", "9f4b2c1"),
        lambda: CheckoutFact("", "9f4b2c1", "9f4b2c1"),
        lambda: CheckoutFact("third_party/kernelbench", "", "9f4b2c1"),
        lambda: CheckoutFact("third_party/kernelbench", "9f4b2c1", ""),
        lambda: AssetFact("assets/x.bin", ContentId("sha256:not-hex"), None),
        lambda: AssetFact("/absolute/asset.bin", _digest("a"), _digest("a")),
        lambda: LacesAuditFact("Audit.Uppercase", "laces-1.4.2", "laces-1.4.2", True),
        lambda: LacesAuditFact("audit.laces.q3", "", "laces-1.4.2", True),
        lambda: VaultCeremonyFact("", True, True),
    ],
)
def test_malformed_fact_config_is_rejected_at_the_typed_boundary(build: Callable[[], Fact]) -> None:
    # Given a malformed probe configuration value.
    # When it crosses the typed fact constructor.
    # Then the boundary raises ContractValidationError instead of probing garbage.
    with pytest.raises(ContractValidationError):
        build()


@pytest.mark.parametrize(
    ("gate", "field", "fact"),
    [
        (
            ResourceGateId.LOCAL_EXECUTION,
            "local_execution",
            LocalExecutionFact(CapabilityMode.UNAVAILABLE),
        ),
        (
            ResourceGateId.KERNELBENCH_CHECKOUT,
            "kernelbench_checkout",
            CheckoutFact("does/not/exist/on/disk", "9f4b2c1", None),
        ),
    ],
)
def test_closed_results_are_deterministic_in_bytes_and_identity(
    gate: ResourceGateId,
    field: str,
    fact: Fact,
) -> None:
    # Given the same closed probe fact evaluated twice.
    first = evaluate_gate(gate, _with_fact(field, fact))
    second = evaluate_gate(gate, _with_fact(field, fact))

    # When results are serialized and content-addressed.
    # Then bytes, identity, and structural equality are fully deterministic.
    assert first == second
    assert gate_result_json_bytes(first) == gate_result_json_bytes(second)
    assert gate_result_id(first) == gate_result_id(second)


def test_closed_kernelbench_result_has_pinned_canonical_serialization() -> None:
    # Given the canonical supplied-closed RG-1 outcome used by manual QA.
    result = probe_kernelbench_checkout(CheckoutFact("third_party/kernelbench", "9f4b2c1", None))

    # When it is serialized.
    # Then the bytes match the pinned canonical form exactly.
    assert gate_result_json_bytes(result) == (
        b'{"claim_ceiling":"none",'
        b'"detail":"KernelBench checkout missing at third_party/kernelbench",'
        b'"gate":"RG-1","reason":"KERNELBENCH_UNAVAILABLE","status":"closed"}'
    )


@pytest.mark.parametrize("gate", list(ResourceGateId))
def test_gate_result_round_trips_through_decode_for_open_and_closed(gate: ResourceGateId) -> None:
    # Given an open and a closed result for one gate.
    inputs = _open_inputs()
    opened = evaluate_gate(gate, inputs)
    closed_facts: dict[ResourceGateId, Fact] = {
        ResourceGateId.LOCAL_EXECUTION: LocalExecutionFact(CapabilityMode.UNAVAILABLE),
        ResourceGateId.KERNELBENCH_CHECKOUT: CheckoutFact(
            "third_party/kernelbench", "9f4b2c1", None
        ),
        ResourceGateId.AUDITED_LACES: LacesAuditFact(
            "audit.laces.q3", "laces-1.4.2", "laces-1.4.2", False
        ),
        ResourceGateId.MAGIATTENTION_ASSET: AssetFact(
            "assets/magiattention/kernel.bin", _digest("a"), None
        ),
        ResourceGateId.SEALED_VAULT: VaultCeremonyFact("vault.sdpa.final", False, True),
        ResourceGateId.TARGET_HARDWARE: TargetAccessFact(TargetHardware.H100, False),
    }
    closed = evaluate_gate(gate, _with_fact(dict(_GATE_FACT_FIELDS)[gate], closed_facts[gate]))

    # When both results are serialized and decoded.
    # Then the round-trip preserves the exact typed outcome.
    assert decode_gate_result(gate_result_json_bytes(opened)) == opened
    assert decode_gate_result(gate_result_json_bytes(closed)) == closed


@pytest.mark.parametrize(
    "document",
    [
        b'{"claim_ceiling":"none","detail":"x","gate":"RG-9","reason":"KERNELBENCH_UNAVAILABLE","status":"closed"}',
        b'{"claim_ceiling":"none","detail":"x","gate":"RG-1","reason":"KERNELBENCH_UNAVAILABLE","status":"maybe"}',
        b'{"claim_ceiling":"infinite","detail":"x","gate":"RG-1","reason":"KERNELBENCH_UNAVAILABLE","status":"closed"}',
        b'{"claim_ceiling":"none","detail":"x","gate":"RG-1","reason":"SOMETHING_ELSE","status":"closed"}',
        b'{"claim_ceiling":"none","gate":"RG-1","reason":"KERNELBENCH_UNAVAILABLE","status":"closed"}',
        b"[]",
    ],
)
def test_decode_rejects_malformed_result_documents(document: bytes) -> None:
    # Given a serialized result with an unknown gate, status, ceiling, reason, or shape.
    # When it crosses the decode boundary.
    # Then the boundary fails closed with MalformedContractError.
    with pytest.raises(MalformedContractError):
        decode_gate_result(document)


def test_decode_rejects_unknown_fields() -> None:
    # Given a serialized result carrying an unregistered field.
    document = (
        b'{"claim_ceiling":"none","detail":"x","extra":1,"gate":"RG-1",'
        b'"reason":"KERNELBENCH_UNAVAILABLE","status":"closed"}'
    )

    # When it crosses the decode boundary.
    # Then unknown fields are rejected rather than ignored.
    with pytest.raises(UnknownFieldError):
        decode_gate_result(document)


@pytest.mark.parametrize(
    "document",
    [
        b'{"claim_ceiling":"contract","detail":"","gate":"RG-1","reason":"KERNELBENCH_UNAVAILABLE","status":"open"}',
        b'{"claim_ceiling":"none","detail":"x","gate":"RG-1","reason":null,"status":"closed"}',
        b'{"claim_ceiling":"none","detail":"x","gate":"RG-1","reason":"LOCAL_EXECUTION_UNAVAILABLE","status":"closed"}',
        b'{"claim_ceiling":"production","detail":"x","gate":"RG-1","reason":"KERNELBENCH_UNAVAILABLE","status":"closed"}',
        b'{"claim_ceiling":"none","detail":"","gate":"RG-1","reason":"KERNELBENCH_UNAVAILABLE","status":"closed"}',
    ],
)
def test_decode_rejects_inconsistent_status_reason_and_ceiling(document: bytes) -> None:
    # Given a well-formed document whose status, reason, detail, and ceiling disagree.
    # When it crosses the decode boundary.
    # Then result invariants fail closed instead of admitting a misleading outcome.
    with pytest.raises(ContractValidationError):
        decode_gate_result(document)


def test_probes_have_no_io_side_effects(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given every ambient I/O channel rigged to explode, scoped to the probe window only.
    closed_inputs = replace(
        _open_inputs(),
        kernelbench_checkout=CheckoutFact("does/not/exist/on/disk", "9f4b2c1", None),
    )
    with monkeypatch.context() as patcher:
        patcher.setattr(builtins, "open", _explode)
        patcher.setattr(os, "stat", _explode)
        patcher.setattr(Path, "exists", _explode)
        patcher.setattr(socket, "create_connection", _explode)

        # When all six gates are probed against supplied facts only.
        results = evaluate_all_gates(_open_inputs())
        closed_results = evaluate_all_gates(closed_inputs)
        repeated = evaluate_all_gates(closed_inputs)

    # Then every outcome is a pure function of the supplied facts.
    assert all(result.status is ResourceGateStatus.OPEN for result in results)
    assert closed_results[1].reason is ResourceGateClosedReason.KERNELBENCH_UNAVAILABLE
    assert repeated == closed_results


def test_facts_inputs_and_results_are_frozen() -> None:
    # Given a probe fact, an inputs bundle, and a gate result.
    fact = CheckoutFact("third_party/kernelbench", "9f4b2c1", "9f4b2c1")
    inputs = _open_inputs()
    result = evaluate_gate(ResourceGateId.KERNELBENCH_CHECKOUT, inputs)

    # When any of them is mutated.
    # Then the frozen contracts refuse mutation.
    with pytest.raises(FrozenInstanceError):
        setattr(fact, "path", "elsewhere")
    with pytest.raises(FrozenInstanceError):
        setattr(inputs, "kernelbench_checkout", fact)
    with pytest.raises(FrozenInstanceError):
        setattr(result, "status", ResourceGateStatus.OPEN)


def test_evaluate_all_gates_returns_rg0_through_rg5_in_order() -> None:
    # Given a satisfied inputs bundle.
    # When every gate is evaluated.
    results = evaluate_all_gates(_open_inputs())

    # Then results arrive exactly in RG-0..RG-5 order, one per gate.
    assert tuple(result.gate for result in results) == tuple(ResourceGateId)
    assert all(result.status is ResourceGateStatus.OPEN for result in results)


def test_evaluate_gate_dispatches_to_each_gate_probe() -> None:
    # Given a satisfied inputs bundle.
    inputs = _open_inputs()

    # When each gate is evaluated through the dispatcher and its direct probe.
    # Then the dispatcher agrees with every direct probe.
    assert evaluate_gate(ResourceGateId.LOCAL_EXECUTION, inputs) == probe_local_execution(
        inputs.local_execution
    )
    assert evaluate_gate(ResourceGateId.KERNELBENCH_CHECKOUT, inputs) == probe_kernelbench_checkout(
        inputs.kernelbench_checkout
    )
    assert evaluate_gate(ResourceGateId.AUDITED_LACES, inputs) == probe_laces_audit(
        inputs.laces_audit
    )
    assert evaluate_gate(ResourceGateId.MAGIATTENTION_ASSET, inputs) == probe_magiattention_asset(
        inputs.magiattention_asset
    )
    assert evaluate_gate(ResourceGateId.SEALED_VAULT, inputs) == probe_vault_ceremony(
        inputs.sealed_vault
    )
    assert evaluate_gate(ResourceGateId.TARGET_HARDWARE, inputs) == probe_target_hardware(
        inputs.target_hardware
    )
