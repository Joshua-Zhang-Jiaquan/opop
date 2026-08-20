from __future__ import annotations

import json

import pytest

from opop.gpu.runtime.sandbox import (
    ProbeCase,
    ProbeParameters,
    SandboxRequest,
    SandboxRequestError,
    TemplateId,
    parse_request,
)


def test_request_parser_accepts_only_the_audited_template_and_typed_parameters() -> None:
    # Given the exact public worker-protocol envelope for an audited probe.
    document = json.dumps(
        {
            "schema_version": 1,
            "template_id": "boundary_probe_v1",
            "parameters": {"case": "gpu_smoke"},
        }
    )

    # When the untrusted document crosses the parser boundary.
    request = parse_request(document)

    # Then the interior receives closed enums and a frozen parameter value.
    assert request == SandboxRequest(
        template_id=TemplateId.BOUNDARY_PROBE,
        parameters=ProbeParameters(case=ProbeCase.GPU_SMOKE),
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source", "int main() {}"),
        ("command", "cat /etc/shadow"),
        ("path", "../../repository"),
        ("argv", ["sh", "-c", "id"]),
        ("unknown", True),
    ],
)
def test_request_parser_rejects_source_commands_paths_and_unknown_parameters(
    field: str,
    value: bool | str | list[str],
) -> None:
    # Given an audited template envelope carrying one forbidden parameter.
    document = json.dumps(
        {
            "schema_version": 1,
            "template_id": "boundary_probe_v1",
            "parameters": {"case": "gpu_smoke", field: value},
        }
    )

    # When it crosses the worker-protocol parser.
    # Then parsing fails before any command can be constructed.
    with pytest.raises(SandboxRequestError, match="unknown parameter"):
        parse_request(document)


def test_request_parser_rejects_an_unlisted_template() -> None:
    # Given a request that tries to turn source text into a new executable template.
    document = json.dumps(
        {
            "schema_version": 1,
            "template_id": "compile_arbitrary_source",
            "parameters": {"case": "gpu_smoke"},
        }
    )

    # When it crosses the worker-protocol parser.
    # Then the closed template allowlist rejects it.
    with pytest.raises(SandboxRequestError, match="unknown template"):
        parse_request(document)


@pytest.mark.parametrize("case", [None, 1, True, [], {}, "unknown_probe"])
def test_request_parser_rejects_non_enum_probe_parameters(
    case: None | bool | int | str | list[None] | dict[str, None],
) -> None:
    # Given a parameter value outside the declared scalar enum.
    document = json.dumps(
        {
            "schema_version": 1,
            "template_id": "boundary_probe_v1",
            "parameters": {"case": case},
        }
    )

    # When it crosses the worker-protocol parser.
    # Then it is rejected rather than coerced.
    with pytest.raises(SandboxRequestError, match="parameters.case"):
        parse_request(document)
