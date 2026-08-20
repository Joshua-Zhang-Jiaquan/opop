from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from .laces_gate_types import GateName
from .laces_generated_fixture import Fault, ScriptedRwkv7FixtureBackend


@dataclass(frozen=True, slots=True)
class LacesGateConfig:
    seed: int = 17
    dtype: torch.dtype = torch.float16
    release_blend: float = 0.5
    expected_variant: str = "fused_rwkv7"
    requested_backend: Literal["reference", "generated", "fla", "fla_chunk", "fla_recurrent"] = "generated"
    expected_backend_id: str | None = None
    expected_source_hash: str | None = None
    fixture_only: bool = True
    trusted_checkpoint_seal: str | None = None
    verified_dispatch_identity: str | None = None
    manifest_digest: str | None = None
    appendix_blend_one: bool = False
    perturbation: Fault | None = None


@dataclass(frozen=True, slots=True)
class LacesGateReport:
    gates: dict[GateName, bool]
    errors: dict[GateName, str | None]
    requested_backend: str
    observed_backend_id: str | None
    observed_source_hash: str | None
    tolerances: tuple[float, float]
    performance_eligible: bool
    blocker: str | None
    canonical_hash: str

    @property
    def all_gates_pass(self) -> bool:
        return all(self.gates.values()) and self.blocker is None

    def canonical_json(self) -> str:
        import json

        return json.dumps(
            {
                "blocker": self.blocker,
                "canonical_hash": self.canonical_hash,
                "errors": self.errors,
                "gates": self.gates,
                "observed_backend_id": self.observed_backend_id,
                "observed_source_hash": self.observed_source_hash,
                "performance_eligible": self.performance_eligible,
                "requested_backend": self.requested_backend,
                "tolerances": self.tolerances,
            },
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )


def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
    match dtype:
        case torch.float16:
            return 1e-2, 2e-2
        case torch.bfloat16:
            return 3e-2, 5e-2
        case unreachable:
            from .laces_runtime import LacesGateError

            raise LacesGateError(f"unsupported Task19 dtype {unreachable}")


def _same(left: torch.Tensor | None, right: torch.Tensor | None, tolerance: tuple[float, float]) -> bool:
    return (
        left is not None
        and right is not None
        and bool(torch.isfinite(left).all() and torch.isfinite(right).all())
        and torch.allclose(left, right, rtol=tolerance[0], atol=tolerance[1])
    )


def _run_core_backend(
    config: LacesGateConfig,
    backend: ScriptedRwkv7FixtureBackend | None,
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    from .laces_runtime import rwkv7_backend

    output, state, _ = rwkv7_backend.execute(
        config.requested_backend,
        *tensors,
        training=False,
        is_cuda=False,
        chunk_op=None,
        recurrent_op=None,
        generated=backend,
        initial_state=initial_state,
    )
    return output, state


def _core_gate(config: LacesGateConfig, backend: ScriptedRwkv7FixtureBackend | None) -> bool:
    from .laces_runtime import rwkv7_backend

    generator = torch.Generator().manual_seed(config.seed)
    key_shape = (1, 3, 2, 2)
    r = torch.randn(key_shape, generator=generator, dtype=torch.float32).to(config.dtype)
    w = (-torch.rand(key_shape, generator=generator) - 0.1).to(config.dtype)
    k = torch.randn(key_shape, generator=generator, dtype=torch.float32).to(config.dtype)
    v = torch.randn(key_shape, generator=generator, dtype=torch.float32).to(config.dtype)
    kk = torch.nn.functional.normalize(
        torch.randn(key_shape, generator=generator, dtype=torch.float32), dim=-1
    ).to(config.dtype)
    a = torch.sigmoid(torch.randn(key_shape, generator=generator, dtype=torch.float32)).to(config.dtype)
    expected_output, expected_state = rwkv7_backend.run_reference(r, w, k, v, kk, a)
    streams = (r, w, k, v, kk, a)
    output, state = _run_core_backend(config, backend, streams)
    first, first_state = _run_core_backend(config, backend, tuple(tensor[:, :1] for tensor in streams))
    second, second_state = _run_core_backend(
        config, backend, tuple(tensor[:, 1:] for tensor in streams), first_state
    )
    tolerance = _tolerances(config.dtype)
    return (
        _same(output, expected_output, tolerance)
        and _same(state, expected_state, tolerance)
        and _same(torch.cat((first, second), dim=1), output, tolerance)
        and _same(second_state, state, tolerance)
        and state is not None
        and state.dtype is torch.float32
    )
