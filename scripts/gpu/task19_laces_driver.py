from __future__ import annotations

import json
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))


def main() -> int:
    from opop.gpu.integrations.laces_runtime import LacesGateConfig, run_laces_gates

    reports = {
        "happy_first": json.loads(run_laces_gates(LacesGateConfig()).canonical_json()),
        "happy_second": json.loads(run_laces_gates(LacesGateConfig()).canonical_json()),
        "hostile": json.loads(run_laces_gates(LacesGateConfig(perturbation="output")).canonical_json()),
    }
    print(json.dumps(reports, allow_nan=False, separators=(",", ":"), sort_keys=True))
    return 0 if reports["happy_first"] == reports["happy_second"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
