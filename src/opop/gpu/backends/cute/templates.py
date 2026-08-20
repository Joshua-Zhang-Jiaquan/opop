from __future__ import annotations

from enum import StrEnum, unique
from types import MappingProxyType
from typing import Final, Mapping

from opop.gpu.backends._emit_only.model import BackendMetadata, BindingInput, RenderedSource
from opop.gpu.backends._emit_only.templates import TemplateSpec, render_sealed, template_set_id
from opop.gpu.backends._emit_only.errors import TemplateBindingError
from opop.gpu.contracts import Backend, ContentId


@unique
class TemplateId(StrEnum):
    SDPA_TENSOR_CORE = "sdpa_tensor_core"
    RWKV7_TENSOR_CORE = "rwkv7_tensor_core"


_SDPA: Final = """#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>

namespace opop::cute_emit_only {
struct SdpaTensorCorePlan {
  static constexpr int block_m = @@BLOCK_M@@;
  static constexpr int block_n = @@BLOCK_N@@;
  static constexpr int head_dim = @@HEAD_DIM@@;
  static constexpr int threads = @@NUM_WARPS@@ * 32;
  using accumulator_type = float;
};
}  // namespace opop::cute_emit_only
"""

_RWKV7: Final = """#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>

namespace opop::cute_emit_only {
struct Rwkv7TensorCorePlan {
  static constexpr int block_k = @@BLOCK_K@@;
  static constexpr int block_v = @@BLOCK_V@@;
  static constexpr int threads = @@NUM_WARPS@@ * 32;
  using state_accumulator_type = float;
};
}  // namespace opop::cute_emit_only
"""

_TEMPLATES: Final = MappingProxyType(
    {
        TemplateId.SDPA_TENSOR_CORE.value: TemplateSpec(
            _SDPA, frozenset({"BLOCK_M", "BLOCK_N", "HEAD_DIM", "NUM_WARPS"}),
        ),
        TemplateId.RWKV7_TENSOR_CORE.value: TemplateSpec(
            _RWKV7, frozenset({"BLOCK_K", "BLOCK_V", "NUM_WARPS"}),
        ),
    },
)
_ALLOWED: Final = MappingProxyType(
    {
        "BLOCK_M": frozenset({32, 64, 128}),
        "BLOCK_N": frozenset({32, 64, 128}),
        "HEAD_DIM": frozenset({16, 32, 64, 128, 256}),
        "BLOCK_K": frozenset({16, 32, 64, 128}),
        "BLOCK_V": frozenset({16, 32, 64, 128}),
        "NUM_WARPS": frozenset({2, 4, 8}),
    },
)
TEMPLATE_SET_ID: Final = template_set_id(Backend.CUTE, _TEMPLATES)
CUTLASS_CUTE_VERSION: Final = "4.6.1"
CUTLASS_CUTE_ARTIFACT_ID: Final = ContentId(
    "sha256:94b356f853ea409fb0aa857a962b18c0c756aee24947e430101bf4f2657c5247",
)
CUTE_METADATA: Final = BackendMetadata(
    Backend.CUTE,
    "cutlass-cute",
    CUTLASS_CUTE_VERSION,
    CUTLASS_CUTE_ARTIFACT_ID,
    TEMPLATE_SET_ID,
)


def render_template(template_id: TemplateId, bindings: Mapping[str, BindingInput]) -> RenderedSource:
    if type(template_id) is not TemplateId:
        raise TemplateBindingError("template is not allowlisted")
    return render_sealed(CUTE_METADATA, template_id.value, _TEMPLATES, _ALLOWED, bindings)


def validate_rendered_source(rendered: RenderedSource) -> None:
    if type(rendered) is not RenderedSource or rendered.metadata.backend is not Backend.CUTE:
        raise TemplateBindingError("source was not produced by the CuTe renderer")
    try:
        template_id = TemplateId(rendered.template_key)
    except ValueError:
        raise TemplateBindingError("template is not allowlisted") from None
    expected = render_template(template_id, dict(rendered.bindings))
    if rendered != expected:
        raise TemplateBindingError("rendered source seal is invalid")
