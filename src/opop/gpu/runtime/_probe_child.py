"""Child-process wire protocol for the environment probe.

The script runs under an arbitrary local or WSL guest interpreter and prints a
single marker-prefixed JSON facts line as the last stdout line. With the
``smoke`` argument it additionally attempts one trivial Triton kernel launch;
without it, it only reports import/device facts (used for the WSL2 pivot, where
executable smoke is deferred to the T1.1 worker). It installs nothing, writes
nothing, and reads no host paths. This module owns that wire format end to end:
the script payload, the facts type, and the fail-closed parser.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Final

FACTS_MARKER: Final = "__OPOP_PROBE_FACTS__"

CHILD_SCRIPT: Final = r"""
import json, platform, sys

smoke_requested = len(sys.argv) > 1 and sys.argv[1] == "smoke"
facts = {
    "python_version": platform.python_version(),
    "torch_version": None,
    "cuda_available": False,
    "cuda_version": None,
    "device_capability": None,
    "triton_version": None,
    "triton_smoke_ok": False,
}
try:
    import torch
except Exception:
    torch = None
if torch is not None:
    facts["torch_version"] = torch.__version__
    try:
        facts["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:
        facts["cuda_available"] = False
    if facts["cuda_available"]:
        try:
            facts["cuda_version"] = torch.version.cuda
            facts["device_capability"] = list(torch.cuda.get_device_capability(0))
        except Exception:
            facts["device_capability"] = None
try:
    import triton
    facts["triton_version"] = triton.__version__
except Exception:
    triton = None
if smoke_requested and triton is not None and facts["cuda_available"]:
    try:
        import triton.language as tl

        @triton.jit
        def _opop_smoke_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offsets = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < n
            values = tl.load(x_ptr + offsets, mask=mask)
            tl.store(y_ptr + offsets, values + 1.0, mask=mask)

        source = torch.ones(8, device="cuda", dtype=torch.float32)
        target = torch.empty_like(source)
        _opop_smoke_kernel[(1,)](source, target, 8, BLOCK=8)
        torch.cuda.synchronize()
        facts["triton_smoke_ok"] = bool(torch.allclose(target, source + 1.0))
    except Exception:
        facts["triton_smoke_ok"] = False
print("__OPOP_PROBE_FACTS__" + json.dumps(facts))
"""


@dataclass(frozen=True, slots=True)
class ToolchainFacts:
    python_version: str | None
    torch_version: str | None
    cuda_available: bool
    cuda_version: str | None
    device_capability: tuple[int, int] | None
    triton_version: str | None
    triton_smoke_ok: bool


def parse_toolchain_facts(stdout: str) -> ToolchainFacts | None:
    """Parse the last marker-prefixed facts line; fail closed on any violation."""
    marked = [
        line[len(FACTS_MARKER) :] for line in stdout.splitlines() if line.startswith(FACTS_MARKER)
    ]
    if not marked:
        return None
    try:
        raw = json.loads(marked[-1])
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, dict):
        return None
    capability = raw.get("device_capability")
    if capability is not None and (
        not isinstance(capability, list)
        or len(capability) != 2
        or not all(isinstance(item, int) and not isinstance(item, bool) for item in capability)
    ):
        return None
    strings = ("python_version", "torch_version", "cuda_version", "triton_version")
    if any(not (raw.get(key) is None or isinstance(raw.get(key), str)) for key in strings):
        return None
    booleans = ("cuda_available", "triton_smoke_ok")
    if any(not isinstance(raw.get(key), bool) for key in booleans):
        return None
    return ToolchainFacts(
        raw.get("python_version"),
        raw.get("torch_version"),
        raw["cuda_available"],
        raw.get("cuda_version"),
        (capability[0], capability[1]) if capability is not None else None,
        raw.get("triton_version"),
        raw["triton_smoke_ok"],
    )
