from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, TypeAlias

from opop.gpu.contracts import ContentId, ScheduleSpec
from opop.gpu.verify import SanitizerEvidence


@dataclass(frozen=True, slots=True)
class CompileRequest:
    source: str
    source_id: ContentId
    target_sm: int
    schedule: ScheduleSpec


@dataclass(frozen=True, slots=True)
class CompileArtifact:
    ptx_id: str
    binary_id: str
    sanitizers: tuple[SanitizerEvidence, ...]


@dataclass(frozen=True, slots=True)
class CompileUnavailable:
    reason: str


CompileResult: TypeAlias = CompileArtifact | CompileUnavailable


class TritonCompiler(Protocol):
    def compile(self, request: CompileRequest) -> CompileResult: ...
