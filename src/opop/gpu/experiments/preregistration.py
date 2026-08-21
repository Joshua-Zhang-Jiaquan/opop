"""Pre-registered theses, budgets, seeds, splits, and claim-tier map for the
kernel-fusion + flash-attention research (plan todo 2).

This manifest is the SINGLE source of truth for the two research directions'
falsifiable theses (FT1-FT4) and their pre-registered thresholds, budgets, seeds,
splits, and claim-to-evidence-tier mapping. It is sealed by a SHA-256 hash over its
canonical bytes; any drift (a changed threshold, seed, budget, or split) changes the
hash and is rejected by :func:`validate`. Thresholds are frozen once sealed and may
only change via a new plan version — never after a campaign has run.

Integrity rules mirrored from the CO/IP domain: analytical / emit-only / static-only
results are capped at the fixture/local evidence tiers and can NEVER back a
performance claim; only real GPU timing (T5-T7 exploratory) or the sealed vault
(T8 production) may back a performance claim.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Final

__all__ = [
    "ARCHITECTURE",
    "CLAIM_TIER_CAP",
    "FINAL_CASE_COUNT",
    "FINAL_SUITE",
    "FT1",
    "FT2",
    "FT3",
    "FT4",
    "FUSION_FA_BUDGETS",
    "FUSION_FA_SEEDS",
    "PreregistrationError",
    "Thesis",
    "canonical_bytes",
    "manifest",
    "sealed_hash",
    "validate",
]


class PreregistrationError(ValueError):
    """Raised when the preregistration manifest drifts from its sealed hash."""


@dataclass(frozen=True, slots=True)
class Thesis:
    """One pre-registered falsifiable thesis.

    Attributes:
        thesis_id: Stable identifier (FT1..FT4).
        direction: ``fusion_optimization`` or ``flash_attention_generation``.
        claim: The claim under test.
        metric: The primary metric name.
        threshold: The pre-registered decision threshold for ``metric``.
        falsification: The condition that falsifies the thesis.
        evidence_tier: The MINIMUM evidence tier required to back a PASS verdict.
    """

    thesis_id: str
    direction: str
    claim: str
    metric: str
    threshold: float
    falsification: str
    evidence_tier: str


DIRECTION_FUSION: Final = "fusion_optimization"
DIRECTION_FA: Final = "flash_attention_generation"

#: FT1 (fusion benefit): fused kernel beats the eager baseline.
FT1: Final = Thesis(
    thesis_id="FT1",
    direction=DIRECTION_FUSION,
    claim="OPOP-best fused kernel beats the eager (unfused) baseline on the held-out fusion suite.",
    metric="geomean_speedup_lcb_vs_eager",
    threshold=1.20,
    falsification="geomean speedup LCB (index-499, 10k bootstrap) < 1.20",
    evidence_tier="T6",
)

#: FT2 (search benefit): guided search beats random / autotune at matched budget.
FT2: Final = Thesis(
    thesis_id="FT2",
    direction=DIRECTION_FUSION,
    claim="OPOP-guided schedule search reaches an incumbent at least as good as random search at <=70% of budget and >= a Triton-autotune baseline at matched budget.",
    metric="anytime_efficiency_and_final_incumbent",
    threshold=0.70,
    falsification="fails to match random-search incumbent at <=70% budget, or final incumbent < triton-autotune at matched budget, on <2 of 3 seeds",
    evidence_tier="T6",
)

#: FT3 (generation correctness): generated FA kernels verify against the reference.
FT3: Final = Thesis(
    thesis_id="FT3",
    direction=DIRECTION_FA,
    claim="Every timing-admitted generated flash-attention candidate passes differential verification against the torch-SDPA reference, and >=90% of statically-passing emitted candidates compile on the provisioned stack.",
    metric="differential_pass_rate",
    threshold=1.0,
    falsification="any timing-admitted candidate fails differential verification, or compile rate of statically-passing candidates < 0.90",
    evidence_tier="T5",
)

#: FT4 (flash-attn parity): OPOP-best kernel vs flash_attn baseline.
FT4: Final = Thesis(
    thesis_id="FT4",
    direction=DIRECTION_FA,
    claim="OPOP-best generated kernel achieves a geomean timing ratio LCB >= 1.0 vs flash_attn:2.8.3.post1 on the 128-case vault.",
    metric="geomean_ratio_lcb_vs_flash_attn",
    threshold=1.0,
    falsification="geomean ratio LCB (index-499, 10k bootstrap) < 1.0",
    evidence_tier="T8",
)

#: Fixed search budgets (gpu-seconds) — identical to the integration-plan entitlements.
FUSION_FA_BUDGETS: Final[tuple[int, int, int, int, int, int]] = (192, 96, 48, 24, 8, 3600)

#: Fixed seeds — identical to the integration-plan seeds.
FUSION_FA_SEEDS: Final[tuple[int, int, int]] = (17, 29, 43)

#: Held-out final suite (one-shot; the 128-case SDPA vault).
FINAL_SUITE: Final = "sdpa-final-v1"
FINAL_CASE_COUNT: Final = 128

#: Sole target architecture (SM89). No cross-architecture aggregation.
ARCHITECTURE: Final = "sm89"

#: Evidence-tier CAP for each claim class. Analytical / emit-only / static-only
#: evidence is capped at T2/T3 and can never back a performance claim; only real
#: GPU timing (T5-T7) or the sealed vault (T8) may back a performance claim.
CLAIM_TIER_CAP: Final[dict[str, str]] = {
    "analytical": "T3",
    "emit_only": "T2",
    "static_only": "T3",
    "cpu_differential_fixture": "T2",
    "gpu_timing_exploratory": "T7",
    "sealed_vault_production": "T8",
}


def manifest() -> dict[str, object]:
    """Return the canonical preregistration manifest (deterministic key order)."""
    return {
        "schema": "opop-gpu-fa.preregistration.v1",
        "directions": [DIRECTION_FUSION, DIRECTION_FA],
        "theses": {t.thesis_id: asdict(t) for t in (FT1, FT2, FT3, FT4)},
        "budgets": list(FUSION_FA_BUDGETS),
        "seeds": list(FUSION_FA_SEEDS),
        "splits": {
            "tuning": "tuning",
            "final": FINAL_SUITE,
            "final_case_count": FINAL_CASE_COUNT,
        },
        "architecture": ARCHITECTURE,
        "claim_tier_cap": dict(CLAIM_TIER_CAP),
    }


def canonical_bytes(manifest_mapping: dict[str, object] | None = None) -> bytes:
    """Return canonical (sorted, compact, newline-terminated) JSON bytes."""
    value = manifest() if manifest_mapping is None else manifest_mapping
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def sealed_hash(manifest_mapping: dict[str, object] | None = None) -> str:
    """Return the SHA-256 hex digest of the canonical manifest bytes."""
    return hashlib.sha256(canonical_bytes(manifest_mapping)).hexdigest()


def validate(manifest_mapping: dict[str, object], expected_hash: str) -> None:
    """Assert ``manifest_mapping`` matches the sealed ``expected_hash``.

    Raises:
        PreregistrationError: If the recomputed hash differs (any drift).
    """
    actual = sealed_hash(manifest_mapping)
    if actual != expected_hash:
        raise PreregistrationError(
            f"preregistration drift: recomputed {actual} != sealed {expected_hash}"
        )
