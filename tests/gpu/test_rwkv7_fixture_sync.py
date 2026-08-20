from __future__ import annotations

import json
from pathlib import Path

from opop.gpu.contracts import DType
from opop.gpu.frontends import LacesRwkv7Problem, lower_laces_rwkv7


FIXTURE = Path(__file__).resolve().parents[3] / "LACES" / "tests" / "fixtures" / "rwkv7-contract-v1.json"


def test_laces_todo3_fixture_matches_frontend_boundary() -> None:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    region = lower_laces_rwkv7(LacesRwkv7Problem(2, 5, 2, 4, 3, DType.BF16, True))

    assert fixture["boundary"]["scope"] == "recurrence_core_only"
    assert fixture["boundary"]["layout"] == "batch_sequence_head_feature"
    assert fixture["boundary"]["output_dtype"] == "v.dtype"
    assert fixture["boundary"]["state"]["final_state_dtype"] == "float32"
    assert list(fixture["equations"]) == ["decay", "suppress", "update", "output"]
    assert fixture["postprocessing"]["backend_excludes"] == [
        "reshape", "group_norm_fp32", "correction", "gating", "o_proj",
    ]
    assert tuple(region.outputs) == ("pre_norm_y", "final_state")
