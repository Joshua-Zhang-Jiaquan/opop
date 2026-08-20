from __future__ import annotations

import pytest

from opop.gpu.backends.triton import (
    TEMPLATE_IDS,
    TemplateBindingError,
    TemplateId,
    render_template,
)


def _bindings(template_id: TemplateId) -> dict[str, bool | int]:
    common = {"BLOCK_K": 32, "BLOCK_V": 32, "NUM_WARPS": 4, "NUM_STAGES": 2}
    if template_id in {TemplateId.SDPA_FORWARD, TemplateId.SDPA_BACKWARD}:
        return {
            "BLOCK_M": 32,
            "BLOCK_N": 32,
            "HEAD_DIM_TILE": 64,
            "NUM_WARPS": 4,
            "NUM_STAGES": 2,
            "CAUSAL": True,
        }
    return {**common, "CHUNK_SIZE": 1 if template_id is TemplateId.RWKV7_RECURRENT else 32}


def test_exactly_four_allowlisted_templates_render_deterministically() -> None:
    assert TEMPLATE_IDS == tuple(TemplateId)
    assert len(TEMPLATE_IDS) == 4

    for template_id in TEMPLATE_IDS:
        first = render_template(template_id, _bindings(template_id))
        second = render_template(template_id, dict(reversed(tuple(_bindings(template_id).items()))))
        assert first == second
        assert "@@" not in first.source
        if template_id in {TemplateId.RWKV7_RECURRENT, TemplateId.RWKV7_CHUNK}:
            lowered = first.source.casefold()
            assert "group_norm" not in lowered
            assert "projection" not in lowered
            assert "correction" not in lowered


@pytest.mark.parametrize(
    "payload",
    ["x\ny", "'quoted'", '"quoted"', "{escape}", "$(shell)", "__import__", "tl.load"],
)
def test_template_renderer_rejects_escape_bindings(payload: str) -> None:
    bindings: dict[str, bool | int | str] = {
        name: value for name, value in _bindings(TemplateId.SDPA_FORWARD).items()
    }
    bindings["BLOCK_M"] = payload

    with pytest.raises(TemplateBindingError):
        render_template(TemplateId.SDPA_FORWARD, bindings)


def test_template_renderer_rejects_unknown_and_missing_placeholders() -> None:
    bindings = _bindings(TemplateId.SDPA_FORWARD)

    with pytest.raises(TemplateBindingError, match="unknown"):
        render_template(TemplateId.SDPA_FORWARD, {**bindings, "ESCAPE": 1})
    with pytest.raises(TemplateBindingError, match="missing"):
        render_template(
            TemplateId.SDPA_FORWARD,
            {name: value for name, value in bindings.items() if name != "BLOCK_M"},
        )
