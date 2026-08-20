from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum, unique
from typing import TypeAlias

JsonValue: TypeAlias = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]


@unique
class TemplateId(StrEnum):
    BOUNDARY_PROBE = "boundary_probe_v1"


@unique
class ProbeCase(StrEnum):
    GPU_SMOKE = "gpu_smoke"
    REPOSITORY_WRITE = "repository_write"
    HOST_SHADOW_READ = "host_shadow_read"
    NETWORK = "network"
    PROCESS_ESCAPE = "process_escape"
    SECRET_ENVIRONMENT = "secret_environment"
    OVERSIZED_OUTPUT = "oversized_output"
    TIMEOUT = "timeout"


@dataclass(frozen=True, slots=True)
class ProbeParameters:
    case: ProbeCase

    def __post_init__(self) -> None:
        if not isinstance(self.case, ProbeCase):
            raise SandboxRequestError("parameters.case must be an audited probe case")


@dataclass(frozen=True, slots=True)
class SandboxRequest:
    template_id: TemplateId
    parameters: ProbeParameters

    def __post_init__(self) -> None:
        if not isinstance(self.template_id, TemplateId):
            raise SandboxRequestError("template_id must be an audited template")
        if not isinstance(self.parameters, ProbeParameters):
            raise SandboxRequestError("parameters must match the audited template")


@dataclass(frozen=True, slots=True)
class SandboxRequestError(Exception):
    detail: str

    def __str__(self) -> str:
        return f"invalid sandbox request: {self.detail}"


def _exact_object(value: JsonValue, path: str, fields: frozenset[str]) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise SandboxRequestError(f"{path} must be an object")
    unknown = sorted(set(value) - fields)
    if unknown:
        noun = "parameter" if path == "parameters" else "field"
        raise SandboxRequestError(f"unknown {noun} at {path}: {', '.join(unknown)}")
    missing = sorted(fields - set(value))
    if missing:
        raise SandboxRequestError(f"missing field at {path}: {', '.join(missing)}")
    return value


def parse_request(document: str | bytes) -> SandboxRequest:
    try:
        value: JsonValue = json.loads(document)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise SandboxRequestError(f"malformed JSON: {error}") from None
    envelope = _exact_object(
        value,
        "$",
        frozenset(("parameters", "schema_version", "template_id")),
    )
    if envelope["schema_version"] != 1:
        raise SandboxRequestError("schema_version must be 1")
    template_value = envelope["template_id"]
    if not isinstance(template_value, str):
        raise SandboxRequestError("template_id must be a string")
    try:
        template_id = TemplateId(template_value)
    except ValueError:
        raise SandboxRequestError(f"unknown template: {template_value!r}") from None
    parameters = _exact_object(envelope["parameters"], "parameters", frozenset(("case",)))
    case_value = parameters["case"]
    if not isinstance(case_value, str):
        raise SandboxRequestError("parameters.case must be a string enum")
    try:
        probe_case = ProbeCase(case_value)
    except ValueError:
        raise SandboxRequestError(f"parameters.case is not audited: {case_value!r}") from None
    return SandboxRequest(template_id, ProbeParameters(probe_case))


def encode_request(request: SandboxRequest) -> str:
    return json.dumps(
        {
            "parameters": {"case": request.parameters.case},
            "schema_version": 1,
            "template_id": request.template_id,
        },
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
