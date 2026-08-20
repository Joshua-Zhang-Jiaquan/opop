from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Literal, Protocol

import torch

Fault = Literal["output", "state", "gradient", "update", "nonfinite"]


class _Rwkv7Recurrence(Protocol):
    def forward(
        self,
        r: torch.Tensor,
        w: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kk: torch.Tensor,
        a: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        return_final_state: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]: ...


if TYPE_CHECKING:
    class _ScriptedRwkv7Recurrence:
        def forward(
            self,
            r: torch.Tensor,
            w: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            kk: torch.Tensor,
            a: torch.Tensor,
            initial_state: torch.Tensor | None = None,
            return_final_state: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor | None]: ...
else:
    class _ScriptedRwkv7Recurrence(torch.nn.Module):
        def forward(
            self,
            r: torch.Tensor,
            w: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            kk: torch.Tensor,
            a: torch.Tensor,
            initial_state: torch.Tensor | None = None,
            return_final_state: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            batch, sequence, heads, key_dim = r.shape
            state = torch.zeros(batch, heads, key_dim, v.shape[-1], device=r.device, dtype=torch.float32)
            if initial_state is not None:
                state = initial_state.to(device=r.device, dtype=torch.float32)
            outputs: list[torch.Tensor] = []
            for index in range(sequence):
                r_step, w_step, k_step, v_step, kk_step, a_step = (
                    tensor[:, index].float() for tensor in (r, w, k, v, kk, a)
                )
                state = torch.exp(w_step).unsqueeze(-1) * state
                suppress = ((-kk_step).unsqueeze(-1) * state).sum(dim=-2).unsqueeze(-2)
                state = state + (kk_step * a_step).unsqueeze(-1) * suppress
                state = state + k_step.unsqueeze(-1) * v_step.unsqueeze(-2)
                outputs.append((state * r_step.unsqueeze(-1)).sum(dim=-2).to(dtype=v.dtype))
            return torch.stack(outputs, dim=1), state if return_final_state else None


def _recurrence() -> _Rwkv7Recurrence:
    return _ScriptedRwkv7Recurrence()


@dataclass(frozen=True, slots=True)
class ScriptedRwkv7FixtureBackend:
    """Independent TorchScript RWKV7 recurrence used only by Task19 fixtures."""

    program: torch.jit.ScriptModule
    backend_id: str
    effective_variant: str
    source_hash: str
    graph: str
    code: str
    fault: Fault | None = None

    @classmethod
    def build(cls, fault: Fault | None = None) -> ScriptedRwkv7FixtureBackend:
        program = torch.jit.script(_recurrence())
        graph = str(program.inlined_graph)
        code = program.code
        source_hash = sha256(f"{graph}\n{code}".encode("utf-8")).hexdigest()
        fingerprint = source_hash[:12]
        return cls(
            program,
            f"opop.task19.laces-generated-fixture:{fingerprint}",
            f"torchscript-rwkv7-recurrence-v1:{fingerprint}",
            source_hash,
            graph,
            code,
            fault,
        )

    def run(
        self,
        r: torch.Tensor,
        w: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kk: torch.Tensor,
        a: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        return_final_state: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        output, state = self.program(r, w, k, v, kk, a, initial_state, return_final_state)
        match self.fault:
            case "output":
                output = output + 0.1
            case "gradient":
                output = output + 0.1 * (r - r.detach())
            case "nonfinite":
                output = output * torch.tensor(float("nan"), device=output.device)
            case "state":
                if state is not None:
                    state = state + 0.1
            case "update" | None:
                pass
            case unreachable:
                raise AssertionError(unreachable)
        return output, state


__all__ = ("Fault", "ScriptedRwkv7FixtureBackend")
