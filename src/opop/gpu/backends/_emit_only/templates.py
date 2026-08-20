from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Mapping

from opop.gpu.contracts import Backend, ContentId

from .errors import TemplateBindingError
from .model import BackendMetadata, BindingInput, BindingValue, RenderedSource


@dataclass(frozen=True, slots=True)
class TemplateSpec:
    source: str
    placeholders: frozenset[str]


def _content_id(payload: bytes) -> ContentId:
    return ContentId(f"sha256:{hashlib.sha256(payload).hexdigest()}")


def template_set_id(backend: Backend, templates: Mapping[str, TemplateSpec]) -> ContentId:
    canonical = tuple((key, templates[key].source, tuple(sorted(templates[key].placeholders))) for key in sorted(templates))
    return _content_id(repr((backend, canonical)).encode("utf-8"))


def render_sealed(
    metadata: BackendMetadata,
    template_key: str,
    templates: Mapping[str, TemplateSpec],
    allowed: Mapping[str, frozenset[int]],
    bindings: Mapping[str, BindingInput],
) -> RenderedSource:
    if template_key not in templates:
        raise TemplateBindingError("template is not allowlisted")
    template = templates[template_key]
    names = frozenset(bindings)
    unknown = names - template.placeholders
    missing = template.placeholders - names
    if unknown:
        raise TemplateBindingError(f"unknown placeholders: {', '.join(sorted(unknown))}")
    if missing:
        raise TemplateBindingError(f"missing placeholders: {', '.join(sorted(missing))}")
    canonical: list[tuple[str, BindingValue]] = []
    rendered = template.source
    for name in sorted(template.placeholders):
        value = bindings[name]
        if type(value) is not int or value not in allowed[name]:
            raise TemplateBindingError(f"invalid value for {name}")
        canonical.append((name, value))
        rendered = rendered.replace(f"@@{name}@@", str(value))
    if "@@" in rendered:
        raise TemplateBindingError("unresolved placeholder")
    source = rendered.rstrip() + "\n"
    canonical_bindings = tuple(canonical)
    seal_id = _content_id(
        repr((metadata.backend, metadata.template_set_id, template_key, canonical_bindings, source)).encode("utf-8"),
    )
    return RenderedSource(metadata, template_key, canonical_bindings, source, seal_id)
