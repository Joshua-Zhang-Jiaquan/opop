from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import product
from typing import Final

from opop.gpu.contracts import PairOrder, TimingPair

from .sdpa_freeze import FinalProtocolError, FreezeProof

FINAL_CASE_COUNT: Final = 128
BASELINE_BUILD_ID: Final = "flash_attn:2.8.3.post1"


@dataclass(frozen=True, slots=True)
class VaultCase:
    case_id: str
    generated_fp32: bool
    baseline_fp32: bool
    failure: str | None
    warmups: int
    pairs: tuple[TimingPair, ...]


@dataclass(frozen=True, slots=True)
class VaultReport:
    cases: tuple[VaultCase, ...]
    raw_sha256: str


@dataclass(slots=True)
class ExternalVault:
    raw: bytes
    _read: bool = False

    def consume(self, proof: FreezeProof) -> VaultReport:
        if self._read:
            raise FinalProtocolError("vault may be read only once")
        self._read = True
        return parse_vault(self.raw, proof)


def canonical_bytes(value: dict[str, object]) -> bytes:
    return (json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n").encode("ascii")


def public_final_cases() -> tuple[str, ...]:
    return tuple(f"sdpa-final-v1-{index:03d}" for index in range(FINAL_CASE_COUNT))


def _public_axes() -> tuple[dict[str, bool | int | str], ...]:
    return tuple(
        {
            "batch": batch,
            "causal": causal,
            "dtype": dtype,
            "head_dim": head_dim,
            "key_value_heads": key_value_heads,
            "phase": phase,
            "query_heads": query_heads,
            "sequence": sequence,
        }
        for dtype, causal, (query_heads, key_value_heads), (batch, sequence), head_dim, phase in product(
            ("fp16", "bf16"),
            (False, True),
            ((16, 16), (16, 4)),
            ((1, 128), (4, 512), (2, 2048), (1, 4096)),
            (64, 128),
            ("forward", "forward_backward"),
        )
    )


def _reject() -> FinalProtocolError:
    return FinalProtocolError("final vault schema rejected")


def _hex(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _descriptor(value: object) -> bool:
    return isinstance(value, dict) and set(value) == {"bytes", "sha256"} and isinstance(value["bytes"], int) and value["bytes"] >= 0 and _hex(value["sha256"])


def _pairs(value: object) -> tuple[TimingPair, ...]:
    if not isinstance(value, list) or len(value) != 50:
        raise _reject()
    pairs: list[TimingPair] = []
    for item in value:
        if not isinstance(item, dict) or set(item) != {"baseline_ns", "candidate_ns", "order"}:
            raise _reject()
        order = item["order"]
        baseline = item["baseline_ns"]
        candidate = item["candidate_ns"]
        if order not in ("ab", "ba") or type(baseline) is not int or type(candidate) is not int:
            raise _reject()
        pairs.append(TimingPair(PairOrder(order), baseline, candidate))
    if sum(pair.order is PairOrder.AB for pair in pairs) != 25 or sum(pair.order is PairOrder.BA for pair in pairs) != 25:
        raise _reject()
    return tuple(pairs)


def _case(value: object, expected_id: str, expected_axes: dict[str, bool | int | str]) -> VaultCase:
    if not isinstance(value, dict):
        raise _reject()
    required = {"axes", "case_id", "executables", "failure", "inputs", "results", "timing"}
    if set(value) != required or value.get("case_id") != expected_id or value.get("axes") != expected_axes:
        raise _reject()
    inputs = value["inputs"]
    executables = value["executables"]
    results = value["results"]
    timing = value["timing"]
    if (
        not isinstance(inputs, dict)
        or set(inputs) != {"seed", "tensors"}
        or not _descriptor(inputs["seed"])
        or not isinstance(inputs["tensors"], dict)
        or set(inputs["tensors"]) != {"dout", "k", "q", "v"}
        or not all(_descriptor(item) for item in inputs["tensors"].values())
        or not isinstance(executables, dict)
        or set(executables) != {"baseline", "generated"}
        or not all(_descriptor(item) for item in executables.values())
        or not isinstance(results, dict)
        or set(results) != {"baseline_fp32", "generated_fp32"}
        or type(results["baseline_fp32"]) is not bool
        or type(results["generated_fp32"]) is not bool
        or not isinstance(timing, dict)
        or set(timing) != {"pairs", "warmups"}
        or type(timing["warmups"]) is not int
        or timing["warmups"] != 10
        or value["failure"] not in (None, "fallback", "oom", "timeout", "missing", "incorrect")
    ):
        raise _reject()
    return VaultCase(expected_id, results["generated_fp32"], results["baseline_fp32"], value["failure"], timing["warmups"], _pairs(timing["pairs"]))


def parse_vault(raw: bytes, proof: FreezeProof) -> VaultReport:
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise _reject() from error
    if not isinstance(value, dict) or canonical_bytes(value) != raw:
        raise _reject()
    required = {"baseline", "cases", "freeze_proof_sha256", "schema_version", "suite_id"}
    cases = value.get("cases")
    baseline = value.get("baseline")
    if (
        set(value) != required
        or value.get("schema_version") != 2
        or value.get("suite_id") != "sdpa-final-v1"
        or value.get("freeze_proof_sha256") != proof.digest
        or not isinstance(cases, list)
        or len(cases) != FINAL_CASE_COUNT
        or not isinstance(baseline, dict)
        or set(baseline) != {"build", "environment_sha256", "source_sha256"}
        or baseline.get("build") != BASELINE_BUILD_ID
        or baseline.get("environment_sha256") != proof.hashes.environment
        or baseline.get("source_sha256") != proof.hashes.source
    ):
        raise _reject()
    parsed = tuple(
        _case(case, case_id, axes)
        for case, case_id, axes in zip(cases, public_final_cases(), _public_axes(), strict=True)
    )
    return VaultReport(parsed, hashlib.sha256(raw).hexdigest())
