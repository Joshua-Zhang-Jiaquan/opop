from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import StrEnum, unique
from types import MappingProxyType
from typing import Final, Mapping, TypeAlias

from .errors import TemplateBindingError


@unique
class TemplateId(StrEnum):
    SDPA_FORWARD = "sdpa_forward"
    SDPA_BACKWARD = "sdpa_backward"
    RWKV7_RECURRENT = "rwkv7_recurrent"
    RWKV7_CHUNK = "rwkv7_chunk"


@dataclass(frozen=True, slots=True)
class _Template:
    source: str
    placeholders: frozenset[str]


BindingValue: TypeAlias = bool | int
BindingInput: TypeAlias = BindingValue | str


@dataclass(frozen=True, slots=True)
class RenderedSource:
    source: str
    template_ids: tuple[TemplateId, ...]
    bindings: tuple[tuple[str, BindingValue], ...]
    render_digest: str


_SDPA_BINDINGS: Final = frozenset(
    {"BLOCK_M", "BLOCK_N", "HEAD_DIM_TILE", "NUM_WARPS", "NUM_STAGES", "CAUSAL"},
)
_RWKV_BINDINGS: Final = frozenset(
    {"BLOCK_K", "BLOCK_V", "CHUNK_SIZE", "NUM_WARPS", "NUM_STAGES"},
)

_SDPA_FORWARD: Final = """import triton
import triton.language as tl

@triton.jit
def opop_sdpa_forward(q, k, v, output, query_length: tl.constexpr, key_length: tl.constexpr):
    block_m: tl.constexpr = @@BLOCK_M@@
    block_n: tl.constexpr = @@BLOCK_N@@
    head_dim: tl.constexpr = @@HEAD_DIM_TILE@@
    causal: tl.constexpr = @@CAUSAL@@
    row = tl.program_id(0) * block_m + tl.arange(0, block_m)
    dim = tl.arange(0, head_dim)
    q_block = tl.load(q + row[:, None] * head_dim + dim[None, :], mask=row[:, None] < query_length)
    maximum = tl.full((block_m,), -float("inf"), tl.float32)
    normalizer = tl.zeros((block_m,), tl.float32)
    accumulator = tl.zeros((block_m, head_dim), tl.float32)
    for start_n in range(0, key_length, block_n):
        column = start_n + tl.arange(0, block_n)
        k_block = tl.load(k + column[:, None] * head_dim + dim[None, :], mask=column[:, None] < key_length)
        scores = tl.dot(q_block, tl.trans(k_block))
        scores = tl.where((causal == 0) | (column[None, :] <= row[:, None]), scores, -float("inf"))
        next_maximum = tl.maximum(maximum, tl.max(scores, axis=1))
        correction = tl.exp(maximum - next_maximum)
        probabilities = tl.exp(scores - next_maximum[:, None])
        v_block = tl.load(v + column[:, None] * head_dim + dim[None, :], mask=column[:, None] < key_length)
        accumulator = accumulator * correction[:, None] + tl.dot(probabilities.to(v_block.dtype), v_block)
        normalizer = normalizer * correction + tl.sum(probabilities, axis=1)
        maximum = next_maximum
    tl.store(output + row[:, None] * head_dim + dim[None, :], accumulator / normalizer[:, None], mask=row[:, None] < query_length)
"""

_SDPA_BACKWARD: Final = """import triton
import triton.language as tl

@triton.jit
def opop_sdpa_backward(q, k, v, output, dout, dq, dk, dv, query_length: tl.constexpr, key_length: tl.constexpr):
    block_m: tl.constexpr = @@BLOCK_M@@
    block_n: tl.constexpr = @@BLOCK_N@@
    head_dim: tl.constexpr = @@HEAD_DIM_TILE@@
    causal: tl.constexpr = @@CAUSAL@@
    row = tl.program_id(0) * block_m + tl.arange(0, block_m)
    column = tl.program_id(1) * block_n + tl.arange(0, block_n)
    dim = tl.arange(0, head_dim)
    q_block = tl.load(q + row[:, None] * head_dim + dim[None, :], mask=row[:, None] < query_length)
    k_block = tl.load(k + column[:, None] * head_dim + dim[None, :], mask=column[:, None] < key_length)
    v_block = tl.load(v + column[:, None] * head_dim + dim[None, :], mask=column[:, None] < key_length)
    out_block = tl.load(output + row[:, None] * head_dim + dim[None, :], mask=row[:, None] < query_length)
    do_block = tl.load(dout + row[:, None] * head_dim + dim[None, :], mask=row[:, None] < query_length)
    scores = tl.dot(q_block, tl.trans(k_block))
    scores = tl.where((causal == 0) | (column[None, :] <= row[:, None]), scores, -float("inf"))
    probabilities = tl.softmax(scores, axis=1)
    dp = tl.dot(do_block, tl.trans(v_block))
    ds = probabilities * (dp - tl.sum(out_block * do_block, axis=1)[:, None])
    tl.atomic_add(dq + row[:, None] * head_dim + dim[None, :], tl.dot(ds.to(k_block.dtype), k_block), mask=row[:, None] < query_length)
    tl.atomic_add(dk + column[:, None] * head_dim + dim[None, :], tl.dot(tl.trans(ds).to(q_block.dtype), q_block), mask=column[:, None] < key_length)
    tl.atomic_add(dv + column[:, None] * head_dim + dim[None, :], tl.dot(tl.trans(probabilities).to(do_block.dtype), do_block), mask=column[:, None] < key_length)
"""

_RWKV7_RECURRENT: Final = """import triton
import triton.language as tl

@triton.jit
def opop_rwkv7_recurrent(r, w, k, v, kk, a, initial_state, pre_norm_y, final_state, sequence: tl.constexpr):
    block_k: tl.constexpr = @@BLOCK_K@@
    block_v: tl.constexpr = @@BLOCK_V@@
    k_offset = tl.arange(0, block_k)
    v_offset = tl.arange(0, block_v)
    state = tl.load(initial_state + k_offset[:, None] * block_v + v_offset[None, :]).to(tl.float32)
    for step in range(0, sequence):
        decay = tl.load(w + step * block_k + k_offset).to(tl.float32)
        key = tl.load(k + step * block_k + k_offset).to(tl.float32)
        value = tl.load(v + step * block_v + v_offset).to(tl.float32)
        key_key = tl.load(kk + step * block_k + k_offset).to(tl.float32)
        adjust = tl.load(a + step * block_k + k_offset).to(tl.float32)
        receptance = tl.load(r + step * block_k + k_offset).to(tl.float32)
        state = state * tl.exp(decay)[:, None] + key[:, None] * value[None, :]
        state = state + adjust[:, None] * tl.sum(state * key_key[:, None], axis=0)[None, :]
        output = tl.sum(state * receptance[:, None], axis=0)
        tl.store(pre_norm_y + step * block_v + v_offset, output)
    tl.store(final_state + k_offset[:, None] * block_v + v_offset[None, :], state)
"""

_RWKV7_CHUNK: Final = """import triton
import triton.language as tl

@triton.jit
def opop_rwkv7_chunk(r, w, k, v, kk, a, initial_state, pre_norm_y, final_state, sequence: tl.constexpr):
    block_k: tl.constexpr = @@BLOCK_K@@
    block_v: tl.constexpr = @@BLOCK_V@@
    chunk_size: tl.constexpr = @@CHUNK_SIZE@@
    k_offset = tl.arange(0, block_k)
    v_offset = tl.arange(0, block_v)
    state = tl.load(initial_state + k_offset[:, None] * block_v + v_offset[None, :]).to(tl.float32)
    for chunk_start in range(0, sequence, chunk_size):
        for local_step in range(0, chunk_size):
            step = chunk_start + local_step
            active = step < sequence
            decay = tl.load(w + step * block_k + k_offset, mask=active).to(tl.float32)
            key = tl.load(k + step * block_k + k_offset, mask=active).to(tl.float32)
            value = tl.load(v + step * block_v + v_offset, mask=active).to(tl.float32)
            key_key = tl.load(kk + step * block_k + k_offset, mask=active).to(tl.float32)
            adjust = tl.load(a + step * block_k + k_offset, mask=active).to(tl.float32)
            receptance = tl.load(r + step * block_k + k_offset, mask=active).to(tl.float32)
            update = state * tl.exp(decay)[:, None] + key[:, None] * value[None, :]
            update = update + adjust[:, None] * tl.sum(update * key_key[:, None], axis=0)[None, :]
            state = tl.where(active, update, state)
            tl.store(pre_norm_y + step * block_v + v_offset, tl.sum(state * receptance[:, None], axis=0), mask=active)
    tl.store(final_state + k_offset[:, None] * block_v + v_offset[None, :], state)
"""

_TEMPLATES: Final = MappingProxyType(
    {
        TemplateId.SDPA_FORWARD: _Template(_SDPA_FORWARD, _SDPA_BINDINGS),
        TemplateId.SDPA_BACKWARD: _Template(_SDPA_BACKWARD, _SDPA_BINDINGS),
        TemplateId.RWKV7_RECURRENT: _Template(_RWKV7_RECURRENT, _RWKV_BINDINGS),
        TemplateId.RWKV7_CHUNK: _Template(_RWKV7_CHUNK, _RWKV_BINDINGS),
    },
)
TEMPLATE_IDS: Final[tuple[TemplateId, ...]] = (
    TemplateId.SDPA_FORWARD,
    TemplateId.SDPA_BACKWARD,
    TemplateId.RWKV7_RECURRENT,
    TemplateId.RWKV7_CHUNK,
)
_INTEGER_BINDINGS: Final = MappingProxyType(
    {
        "BLOCK_M": frozenset({16, 32, 64, 128}),
        "BLOCK_N": frozenset({16, 32, 64, 128}),
        "HEAD_DIM_TILE": frozenset({16, 32, 64, 128, 256}),
        "BLOCK_K": frozenset({16, 32, 64, 128}),
        "BLOCK_V": frozenset({16, 32, 64, 128}),
        "NUM_WARPS": frozenset({2, 4, 8}),
    },
)


def _binding_value(template_id: TemplateId, name: str, value: BindingInput) -> BindingValue:
    if name == "CAUSAL":
        if type(value) is not bool:
            raise TemplateBindingError("CAUSAL must be boolean")
        return value
    if type(value) is not int:
        raise TemplateBindingError(f"{name} must be an integer")
    allowed = _INTEGER_BINDINGS.get(name)
    if name == "NUM_STAGES":
        allowed = (
            frozenset({2, 3, 4})
            if template_id in {TemplateId.SDPA_FORWARD, TemplateId.SDPA_BACKWARD}
            else frozenset({1, 2, 3})
        )
    if name == "CHUNK_SIZE":
        allowed = (
            frozenset({1})
            if template_id is TemplateId.RWKV7_RECURRENT
            else frozenset({16, 32, 64})
        )
    if allowed is None or value not in allowed:
        raise TemplateBindingError(f"invalid value for {name}")
    return value


def _render(template_id: TemplateId, bindings: Mapping[str, BindingInput]) -> str:
    if type(template_id) is not TemplateId:
        raise TemplateBindingError("template is not allowlisted")
    template = _TEMPLATES[template_id]
    names = frozenset(bindings)
    unknown = names - template.placeholders
    missing = template.placeholders - names
    if unknown:
        raise TemplateBindingError(f"unknown placeholders: {', '.join(sorted(unknown))}")
    if missing:
        raise TemplateBindingError(f"missing placeholders: {', '.join(sorted(missing))}")
    rendered = template.source
    for name in sorted(template.placeholders):
        value = _binding_value(template_id, name, bindings[name])
        replacement = str(int(value)) if type(value) is bool else str(value)
        rendered = rendered.replace(f"@@{name}@@", replacement)
    if "@@" in rendered:
        raise TemplateBindingError("unresolved placeholder")
    return rendered.rstrip() + "\n"


def render_templates(
    template_ids: tuple[TemplateId, ...],
    bindings: Mapping[str, BindingInput],
) -> RenderedSource:
    if not template_ids:
        raise TemplateBindingError("at least one template is required")
    source = "\n".join(_render(template_id, bindings) for template_id in template_ids)
    canonical = tuple(
        (name, _binding_value(template_ids[0], name, value))
        for name, value in sorted(bindings.items())
    )
    payload = repr((template_ids, canonical, source)).encode("utf-8")
    return RenderedSource(source, template_ids, canonical, hashlib.sha256(payload).hexdigest())


def render_template(
    template_id: TemplateId,
    bindings: Mapping[str, BindingInput],
) -> RenderedSource:
    return render_templates((template_id,), bindings)


def validate_rendered_source(rendered: RenderedSource) -> None:
    if type(rendered) is not RenderedSource:
        raise TemplateBindingError("source was not produced by the allowlisted renderer")
    expected = render_templates(rendered.template_ids, dict(rendered.bindings))
    if rendered != expected:
        raise TemplateBindingError("rendered source seal is invalid")
