from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import importlib
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Final, Literal

import torch
import torch.nn.functional as functional

from .laces_provenance import DoneClaim
from .laces_generated_fixture import Fault, ScriptedRwkv7FixtureBackend

_LACES_ROOT = Path(__file__).resolve().parents[5]
for _path in (_LACES_ROOT, _LACES_ROOT / "LACES"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

laces_model = importlib.import_module("LACES.model")
rwkv7_backend = importlib.import_module("LACES.rwkv7_backend")
_SOURCE_MANIFEST_DIGEST: Final = sha256(b"opop.laces.host-gates.v1").hexdigest()


@dataclass(frozen=True, slots=True)
class LacesHostGateConfig:
    effective_variant: str = "fused_rwkv7"
    blend: float = 0.5
    appendix_label: str | None = None
    fault: Fault | None = None
    requested_backend: Literal["reference", "generated"] = "generated"


@dataclass(frozen=True, slots=True)
class LacesHostGateError(Exception):
    gate: str

    def __str__(self) -> str:
        return f"LACES host gate failed: {self.gate}"


def _module() -> torch.nn.Module:
    module = laces_model.LatentRWKV7Direction(
        hidden_size=4,
        head_dim=2,
        low_rank_dim=2,
        backend_mode="reference",
    ).float()
    with torch.no_grad():
        for index, parameter in enumerate(module.parameters(), start=1):
            parameter.copy_(torch.linspace(0.01 * index, 0.01 * (index + parameter.numel()), parameter.numel()).reshape_as(parameter))
    return module


def _core(module: torch.nn.Module, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
    h = module.norm(value)
    delta = module._token_shift(h)
    r = module.r_proj(h + delta * module.x_r)
    w = -0.6065306597126334 * module.w_lora(h + delta * module.x_w).sigmoid()
    k = module.k_proj(h + delta * module.x_k)
    v = module.v_proj(h + delta * module.x_v)
    a = module.a_lora(h + delta * module.x_a).sigmoid()
    heads, width = module.num_heads, module.head_dim
    kk = functional.normalize((k * module.k_k).view(1, value.shape[1], heads, width), dim=-1, p=2.0)
    k = k * (1 + (a - 1) * module.k_a)
    return tuple(tensor.view(1, value.shape[1], heads, width).contiguous() for tensor in (r, w, k, v, kk, a))


def _same(left: torch.Tensor | None, right: torch.Tensor | None) -> bool:
    return left is not None and right is not None and bool(torch.isfinite(left).all() and torch.isfinite(right).all()) and torch.allclose(left, right, rtol=1e-5, atol=1e-6)


def _host(module: torch.nn.Module, value: torch.Tensor, backend: ScriptedRwkv7FixtureBackend | None) -> tuple[torch.Tensor, bool]:
    calls: set[str] = set()
    original_group_norm = functional.group_norm
    handle = module.o_proj.register_forward_hook(lambda _module, _args, _result: calls.add("o_proj"))

    def observed_group_norm(
        input: torch.Tensor,
        num_groups: int,
        weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        eps: float = 1e-5,
    ) -> torch.Tensor:
        calls.add("group_norm")
        return original_group_norm(input, num_groups, weight, bias, eps)

    functional.group_norm = observed_group_norm
    try:
        module.set_backend_mode("generated" if backend is not None else "reference", backend)
        output = module(value)
    finally:
        functional.group_norm = original_group_norm
        handle.remove()
    source = inspect.getsource(laces_model.LatentRWKV7Direction.forward)
    contract = all(fragment in source for fragment in ("y.reshape(B, T, C)", "F.group_norm(", "correction =", "(y + correction) * g", "return self.o_proj(y)"))
    return output, calls == {"group_norm", "o_proj"} and contract


def _execute_core(
    core: tuple[torch.Tensor, ...],
    backend: ScriptedRwkv7FixtureBackend | None,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    output, state, _ = rwkv7_backend.execute(
        "generated" if backend is not None else "reference",
        *core,
        training=False,
        is_cuda=False,
        chunk_op=None,
        recurrent_op=None,
        generated=backend,
        initial_state=initial_state,
    )
    return output, state


def _requested_run(
    backend: ScriptedRwkv7FixtureBackend | None,
    core: tuple[torch.Tensor, ...],
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    return _execute_core(core, backend, state)


def _require(condition: bool, gate: str) -> None:
    if not condition:
        raise LacesHostGateError(gate)


def _blend(config: LacesHostGateConfig) -> None:
    renderer = torch.nn.Module()
    renderer.config = SimpleNamespace(num_hidden_layers=1, hidden_size=4, head_dim=2)
    relay = laces_model.StateHijackingRELAY(
        SimpleNamespace(trajectory_mode=False, latent_rwkv_variant=config.effective_variant),
        renderer,
        vocab_size=3,
        latent_dim=2,
        n_basis=2,
        denoiser_hidden=4,
        denoiser_depth=1,
        denoiser_num_heads=2,
        denoiser_num_tokens=2,
    )
    current = torch.full((1, 2, 2, 2), 2.0)
    planned = torch.full((1, 2, 2, 2), 6.0)
    layer = SimpleNamespace(state={"recurrent_state": current, "conv_state": None, "ffn_state": None}, _seen_tokens=3)
    cache = SimpleNamespace(layers=[layer], _seen_tokens=3)
    relay.blend_into_cache(cache, [planned], config.blend)
    expected = current * 0.5 + planned * 0.5 if config.blend == 0.5 else planned
    _require(torch.equal(layer.state["recurrent_state"], expected), "blend")


def run_laces_host_gates(config: LacesHostGateConfig = LacesHostGateConfig()) -> DoneClaim:
    _require(config.effective_variant == "fused_rwkv7", "effective_variant")
    _require(config.blend == 0.5 or (config.blend == 1.0 and config.appendix_label == "appendix_blend_1"), "appendix")
    torch.manual_seed(19)
    reference_host = _module()
    generated_host = deepcopy(reference_host)
    reference_host.eval()
    generated_host.eval()
    reference_input = torch.linspace(-0.4, 0.6, 12).reshape(1, 3, 4).requires_grad_()
    generated_input = reference_input.detach().clone().requires_grad_()
    backend = (
        ScriptedRwkv7FixtureBackend.build(config.fault)
        if config.requested_backend == "generated"
        else None
    )
    reference_output, reference_contract = _host(reference_host, reference_input, None)
    generated_output, generated_contract = _host(generated_host, generated_input, backend)
    _require(reference_contract and generated_contract and _same(reference_output, generated_output) and bool(reference_output.abs().max() > 0), "finite" if config.fault == "nonfinite" else "host")
    reference_core = _core(_module(), reference_input.detach().clone().requires_grad_())
    generated_core = _core(_module(), generated_input.detach().clone().requires_grad_())
    for tensor in (*reference_core, *generated_core):
        tensor.retain_grad()
    reference_recurrence, reference_state = _execute_core(reference_core, None)
    generated_recurrence, generated_state = _execute_core(generated_core, backend)
    with torch.no_grad():
        split, split_state = _requested_run(backend, tuple(tensor[:, :1] for tensor in generated_core))
        continuation, continuation_state = _requested_run(
            backend,
            tuple(tensor[:, 1:] for tensor in generated_core),
            split_state,
        )
    recurrence = _same(reference_recurrence, generated_recurrence) and _same(reference_state, generated_state) and _same(torch.cat((split, continuation), dim=1), generated_recurrence) and _same(continuation_state, generated_state)
    _require(recurrence, "recurrence")
    reference_output.sum().backward()
    generated_output.sum().backward()
    reference_recurrence.sum().backward()
    generated_recurrence.sum().backward()
    reference_host_gradients = (reference_input.grad, *(parameter.grad for parameter in reference_host.parameters()))
    generated_host_gradients = (generated_input.grad, *(parameter.grad for parameter in generated_host.parameters()))
    reference_core_gradients = tuple(tensor.grad for tensor in reference_core)
    generated_core_gradients = tuple(tensor.grad for tensor in generated_core)
    gradients = all(_same(left, right) for left, right in zip(reference_host_gradients, generated_host_gradients, strict=True)) and all(_same(left, right) for left, right in zip(reference_core_gradients, generated_core_gradients, strict=True))
    _require(gradients, "autograd")
    reference_before = tuple(parameter.detach().clone() for parameter in reference_host.parameters())
    generated_before = tuple(parameter.detach().clone() for parameter in generated_host.parameters())
    torch.optim.SGD(reference_host.parameters(), lr=0.1).step()
    torch.optim.SGD(generated_host.parameters(), lr=0.2 if config.fault == "update" else 0.1).step()
    reference_parameters = tuple(reference_host.parameters())
    generated_parameters = tuple(generated_host.parameters())
    expected = tuple(
        index
        for index, parameter in enumerate(reference_parameters)
        if not torch.equal(reference_before[index], parameter)
        and not torch.equal(generated_before[index], generated_parameters[index])
    )
    updated = bool(expected) and all(
        _same(left, right)
        for left, right in zip(reference_parameters, generated_parameters, strict=True)
    )
    _require(updated, "optimizer")
    _blend(config)
    label = "blend_0.5" if config.blend == 0.5 else config.appendix_label
    assert label is not None
    return DoneClaim("synthetic_fixture", _SOURCE_MANIFEST_DIGEST, f"{config.effective_variant}:{label}")
