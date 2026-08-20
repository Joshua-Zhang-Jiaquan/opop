from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import ModuleType


def canonical_bytes(value: dict[str, object]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode()


def synthetic_vault(protocol: ModuleType) -> dict[str, object]:
    cases = []
    for case in protocol.enumerate_cases("final", "evaluator_environment"):
        cases.append(
            {
                "case_id": case.case_id,
                "axes": {"fixture": "opaque"},
                "seeds": [{"fixture": index} for index in range(3)],
                "tensors": [{"fixture": name} for name in ("q", "k", "v", "dout")],
                "executables": [{"fixture": "generated"}, {"fixture": "baseline"}],
                "timings": {"fixture": "unmeasured"},
                "results": {"fixture": "unmeasured"},
            }
        )
    return {
        "schema_version": 1,
        "suite_id": "sdpa-final-v1",
        "protocol_sha256": protocol.public_protocol_hash(),
        "protocol": {"fixture": "opaque"},
        "cases": cases,
    }


def write_external_lock(path: Path, protocol: ModuleType, vault_bytes: bytes) -> None:
    path.write_bytes(
        canonical_bytes(
            {
                "acceptance": "external_evaluator",
                "final_vault_sha256": hashlib.sha256(vault_bytes).hexdigest(),
                "public_protocol_sha256": protocol.public_protocol_hash(),
                "schema_version": 2,
                "suite_id": "sdpa-final-v1",
            }
        )
    )
