from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys
from typing import Final

import torch

from .laces_gate_provenance import (
    FixtureProvenanceError,
    validate_fixture_provenance,
    verified_fixture_provenance,
)
from .laces_generated_fixture import ScriptedRwkv7FixtureBackend
from .laces_gate_types import GATES, GateName
from .laces_host_gates import LacesHostGateConfig, LacesHostGateError, run_laces_host_gates
from .laces_runtime_core import LacesGateConfig, LacesGateReport, _core_gate, _tolerances

_LACES_ROOT = Path(__file__).resolve().parents[5]
for _path in (_LACES_ROOT, _LACES_ROOT / "LACES"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
rwkv7_backend = importlib.import_module("LACES.rwkv7_backend")

BackendUnavailableError = rwkv7_backend.BackendUnavailableError
VENDOR_BYTES_BLOCKER: Final = "awaiting_audited_vendor_bytes_and_sandbox"


@dataclass(frozen=True, slots=True)
class LacesGateError(Exception):
    detail: str

    def __str__(self) -> str:
        return f"LACES Task19 gate rejected: {self.detail}"


def _report(
    config: LacesGateConfig,
    gates: dict[GateName, bool],
    errors: dict[GateName, str | None],
    observed_backend_id: str | None,
    observed_source_hash: str | None,
) -> LacesGateReport:
    blocker = next(
        (f"{name}:{errors[name]}" for name in GATES if errors[name] is not None), None
    )
    if blocker == f"provenance:{VENDOR_BYTES_BLOCKER}":
        blocker = VENDOR_BYTES_BLOCKER
    if config.perturbation is not None and blocker is not None:
        blocker = f"{config.perturbation}_mismatch"
    payload = {
        "errors": errors,
        "fixture": config.fixture_only,
        "gates": gates,
        "observed_backend": observed_backend_id,
        "observed_source": observed_source_hash,
        "requested_backend": config.requested_backend,
        "variant": config.expected_variant,
    }
    canonical_hash = sha256(
        json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    return LacesGateReport(
        gates,
        errors,
        config.requested_backend,
        observed_backend_id,
        observed_source_hash,
        _tolerances(config.dtype),
        False,
        blocker,
        canonical_hash,
    )


def _host_result(config: LacesGateConfig, gates: dict[GateName, bool], errors: dict[GateName, str | None]) -> None:
    match config.requested_backend:
        case "reference" | "generated":
            requested_backend = config.requested_backend
        case "fla" | "fla_chunk" | "fla_recurrent":
            raise LacesGateError("FLA backends must reject before host gates")
    try:
        run_laces_host_gates(
            LacesHostGateConfig(
                effective_variant=config.expected_variant,
                blend=config.release_blend,
                appendix_label="appendix_blend_1" if config.appendix_blend_one else None,
                fault=config.perturbation,
                requested_backend=requested_backend,
            )
        )
    except LacesHostGateError as error:
        gate: GateName = "core_recurrence_state"
        match error.gate:
            case "host" | "finite":
                gate = "host_composition"
            case "recurrence":
                if config.perturbation == "output":
                    gate = "host_composition"
            case "autograd":
                gate = "autograd"
            case "optimizer":
                gate = "sgd_update"
            case "blend" | "appendix":
                gate = "inference_blend"
            case "effective_variant":
                gate = "effective_variant"
            case _:
                gate = "core_recurrence_state"
        gates[gate] = False
        errors[gate] = f"{type(error).__name__}:{error.gate}"


def run_laces_gates(config: LacesGateConfig = LacesGateConfig()) -> LacesGateReport:
    gates: dict[GateName, bool] = {name: False for name in GATES}
    errors: dict[GateName, str | None] = {name: None for name in GATES}
    if not config.fixture_only:
        errors["provenance"] = VENDOR_BYTES_BLOCKER
        return _report(config, gates, errors, None, None)
    if config.requested_backend in ("fla", "fla_chunk", "fla_recurrent"):
        sample = torch.zeros(1, 1, 2, 2)
        rwkv7_backend.execute(
            "fla_recurrent" if config.requested_backend == "fla" else config.requested_backend,
            *(sample for _ in range(6)),
            training=False,
            is_cuda=False,
            chunk_op=None,
            recurrent_op=None,
            generated=None,
        )
    if config.requested_backend not in ("reference", "generated"):
        raise LacesGateError("requested backend is not reference or generated")
    backend = (
        ScriptedRwkv7FixtureBackend.build(config.perturbation)
        if config.requested_backend == "generated"
        else None
    )
    observed_backend_id = "laces-reference" if backend is None else backend.backend_id
    observed_source_hash = None if backend is None else backend.source_hash
    if config.expected_backend_id is not None and config.expected_backend_id != observed_backend_id:
        errors["host_composition"] = "BackendIdentityError:backend_id"
    if config.expected_source_hash is not None and config.expected_source_hash != observed_source_hash:
        errors["host_composition"] = "BackendIdentityError:source_hash"
    gates["core_recurrence_state"] = _core_gate(config, backend)
    if not gates["core_recurrence_state"]:
        errors["core_recurrence_state"] = "CoreRecurrenceError:output_or_state"
    _host_result(config, gates, errors)
    for name in GATES[1:6]:
        if errors[name] is None:
            gates[name] = True
    with verified_fixture_provenance() as provenance:
        try:
            validate_fixture_provenance(provenance)
        except FixtureProvenanceError as error:
            errors["checkpoint"] = f"{type(error).__name__}:{error}"
            errors["dispatch"] = f"{type(error).__name__}:{error}"
            errors["provenance"] = f"{type(error).__name__}:{error}"
        else:
            dispatch_identity = sha256(provenance.portfolio_document).hexdigest()
            checkpoint_matches = all(
                expected is None or expected == provenance.receipt.manifest_sha256
                for expected in (config.trusted_checkpoint_seal, config.manifest_digest)
            )
            dispatch_matches = (
                config.verified_dispatch_identity is None
                or config.verified_dispatch_identity == dispatch_identity
            )
            gates["checkpoint"] = checkpoint_matches
            gates["dispatch"] = dispatch_matches
            gates["provenance"] = checkpoint_matches and dispatch_matches
            if not checkpoint_matches:
                errors["checkpoint"] = "FixtureProvenanceError:checkpoint_receipt"
            if not dispatch_matches:
                errors["dispatch"] = "FixtureProvenanceError:dispatch_receipt"
            if not gates["provenance"]:
                errors["provenance"] = "FixtureProvenanceError:identity_binding"
    return _report(config, gates, errors, observed_backend_id, observed_source_hash)
