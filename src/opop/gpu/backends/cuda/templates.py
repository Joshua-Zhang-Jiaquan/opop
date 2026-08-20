from __future__ import annotations

from enum import StrEnum, unique
from types import MappingProxyType
from typing import Final, Mapping

from opop.gpu.backends._emit_only.errors import TemplateBindingError
from opop.gpu.backends._emit_only.model import BackendMetadata, BindingInput, RenderedSource
from opop.gpu.backends._emit_only.templates import TemplateSpec, render_sealed, template_set_id
from opop.gpu.contracts import Backend


@unique
class TemplateId(StrEnum):
    SDPA_BACKWARD_BOUNDARY = "sdpa_backward_boundary"
    RWKV7_STATE_BOUNDARY = "rwkv7_state_boundary"


_SDPA_BACKWARD: Final = """#include <cuda_fp16.h>

namespace opop::cuda_emit_only {
struct SdpaBackwardBoundaryPlan {
  static constexpr int block_m = @@BLOCK_M@@;
  static constexpr int block_n = @@BLOCK_N@@;
  static constexpr int head_dim = @@HEAD_DIM@@;
  static constexpr int threads = @@NUM_WARPS@@ * 32;
  using accumulation_type = float;
};
}  // namespace opop::cuda_emit_only
"""

_RWKV7_STATE: Final = """#include <cuda_fp16.h>

namespace opop::cuda_emit_only {
struct Rwkv7StateBoundaryPlan {
  static constexpr int block_k = @@BLOCK_K@@;
  static constexpr int block_v = @@BLOCK_V@@;
  static constexpr int threads = @@NUM_WARPS@@ * 32;
  using state_type = float;
};
}  // namespace opop::cuda_emit_only
"""

_TEMPLATES: Final = MappingProxyType(
    {
        TemplateId.SDPA_BACKWARD_BOUNDARY.value: TemplateSpec(
            _SDPA_BACKWARD, frozenset({"BLOCK_M", "BLOCK_N", "HEAD_DIM", "NUM_WARPS"}),
        ),
        TemplateId.RWKV7_STATE_BOUNDARY.value: TemplateSpec(
            _RWKV7_STATE, frozenset({"BLOCK_K", "BLOCK_V", "NUM_WARPS"}),
        ),
    },
)
_ALLOWED: Final = MappingProxyType(
    {
        "BLOCK_M": frozenset({16, 32, 64}),
        "BLOCK_N": frozenset({16, 32, 64}),
        "HEAD_DIM": frozenset({16, 32, 64, 128}),
        "BLOCK_K": frozenset({16, 32, 64, 128}),
        "BLOCK_V": frozenset({16, 32, 64, 128}),
        "NUM_WARPS": frozenset({2, 4, 8}),
    },
)
TEMPLATE_SET_ID: Final = template_set_id(Backend.CUDA, _TEMPLATES)
CUDA_TEMPLATE_VERSION: Final = "opop.cuda.templates.v1"
CUDA_METADATA: Final = BackendMetadata(
    Backend.CUDA,
    "cuda-cpp-template",
    CUDA_TEMPLATE_VERSION,
    None,
    TEMPLATE_SET_ID,
)


def render_template(template_id: TemplateId, bindings: Mapping[str, BindingInput]) -> RenderedSource:
    if type(template_id) is not TemplateId:
        raise TemplateBindingError("template is not allowlisted")
    return render_sealed(CUDA_METADATA, template_id.value, _TEMPLATES, _ALLOWED, bindings)


def validate_rendered_source(rendered: RenderedSource) -> None:
    if type(rendered) is not RenderedSource or rendered.metadata.backend is not Backend.CUDA:
        raise TemplateBindingError("source was not produced by the CUDA renderer")
    try:
        template_id = TemplateId(rendered.template_key)
    except ValueError:
        raise TemplateBindingError("template is not allowlisted") from None
    expected = render_template(template_id, dict(rendered.bindings))
    if rendered != expected:
        raise TemplateBindingError("rendered source seal is invalid")
