from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256

import pytest

from opop.gpu.qz import (
    ClientSignal,
    DryRunEvidence,
    LaunchInputs,
    Mount,
    PreparedSubmission,
    Profile,
    QzPreparationError,
    ResourceEvidence,
    SchemaEvidence,
    State,
    canonical_payload_bytes,
    parse_launch_inputs,
    prepare_submission,
    prepare_profiles,
    submit,
)


def _digest(value: bytes) -> str:
    return sha256(value).hexdigest()


def _inputs() -> LaunchInputs:
    return LaunchInputs(
        workspace="workspace", project="project", group="group", spec="spec", image_type="container", image="image",
        instance_count=1, shm=1.0, job="job", command="python train.py", model="/models/model", data="/data/train",
        output="/output/run", mounts=(Mount("/data", "/mnt/data"),), runtime="3600", notification="disabled",
        fault_tolerance="disabled", network_config="isolated",
    )


@dataclass
class FakeClient:
    signal: ClientSignal = ClientSignal.SUCCESS
    calls: list[str] = field(default_factory=list)

    def fetch_spec(self, profile: Profile) -> tuple[ClientSignal, bytes]:
        self.calls.append("fetch_spec")
        return self.signal, b'{"spec":"fresh"}'

    def schema(self, profile: Profile, spec_bytes: bytes) -> tuple[ClientSignal, SchemaEvidence]:
        self.calls.append("schema")
        schema = b'{"train.CreateJob":"fresh"}'
        return self.signal, SchemaEvidence(spec_bytes, schema, ("instance_count", "shm"), ("int", "float"))

    def discover(self, profile: Profile, inputs: LaunchInputs) -> tuple[ClientSignal, ResourceEvidence]:
        self.calls.append("discover")
        response = b'{"groups":["group"]}'
        return self.signal, ResourceEvidence("workspace", "project", "group", "spec", profile.value, "gpu-info", True, "resource", response)

    def verify(self, profile: Profile, schema: SchemaEvidence, resource: ResourceEvidence, inputs: LaunchInputs) -> ClientSignal:
        self.calls.append("verify")
        return self.signal

    def dry_run(self, profile: Profile, payload: bytes) -> tuple[ClientSignal, DryRunEvidence]:
        self.calls.append("dry_run")
        return self.signal, DryRunEvidence(b"offline dry run", "train.CreateJob")

    def submit(self, profile: Profile, payload: bytes) -> ClientSignal:
        self.calls.append("submit")
        return self.signal


def test_empty_input_never_calls_client() -> None:
    client = FakeClient()
    reports = prepare_profiles(LaunchInputs(), client)
    assert [report.state for report in reports] == [State.NOT_CONFIGURED, State.NOT_CONFIGURED]
    assert client.calls == []


@pytest.mark.parametrize("field,value", [("instance_count", True), ("instance_count", 0), ("shm", float("nan")), ("shm", float("inf")), ("mounts", "[]"), ("job", "  ")])
def test_parser_rejects_wrong_scalar_and_mount_types(field: str, value: object) -> None:
    values = _inputs().values()
    values[field] = value
    with pytest.raises(QzPreparationError):
        parse_launch_inputs(values)


@pytest.mark.parametrize("field,value", [("command", "echo bearer abc"), ("command", "Authorization: x"), ("command", "-----BEGIN PRIVATE KEY-----"), ("job", "token-job")])
def test_secret_scanner_rejects_names_and_values_before_payload(field: str, value: str) -> None:
    values = _inputs().values()
    values[field] = value
    with pytest.raises(QzPreparationError):
        canonical_payload_bytes(parse_launch_inputs(values))


def test_prepared_submission_is_one_use_identity_bound_and_forgery_safe() -> None:
    client = FakeClient()
    prepared = prepare_submission(_inputs(), client, Profile.H100)
    assert isinstance(prepared, PreparedSubmission)
    assert submit(prepared, client, "SUBMIT H100") is State.PASS
    assert submit(prepared, client, "SUBMIT H100") is State.NOT_AUTHORIZED
    forged = replace(prepared, payload=prepared.payload + b" ")
    assert submit(forged, client, "SUBMIT H100") is State.NOT_AUTHORIZED
    copied = PreparedSubmission(**{name: getattr(prepared, name) for name in prepared.__dataclass_fields__})
    assert submit(copied, client, "SUBMIT H100") is State.NOT_AUTHORIZED
    assert client.calls == ["fetch_spec", "schema", "discover", "verify", "dry_run", "submit"]


@pytest.mark.parametrize("field,value", [("profile", Profile.H200), ("payload", b'{"redirect":true}\n')])
def test_prepared_submission_rejects_object_setattr_mutation(field: str, value: Profile | bytes) -> None:
    # Given an issuer-owned prepared submission.
    client = FakeClient()
    prepared = prepare_submission(_inputs(), client, Profile.H100)
    assert isinstance(prepared, PreparedSubmission)

    # When hostile code bypasses frozen dataclass assignment.
    object.__setattr__(prepared, field, value)

    # Then the altered capability cannot reach the QZ client.
    assert submit(prepared, client, "SUBMIT H200" if field == "profile" else "SUBMIT H100") is State.NOT_AUTHORIZED
    assert "submit" not in client.calls


def test_prepared_submission_rejects_object_setattr_resource_mutation() -> None:
    # Given an issuer-owned prepared submission.
    client = FakeClient()
    prepared = prepare_submission(_inputs(), client, Profile.H100)
    assert isinstance(prepared, PreparedSubmission)

    # When hostile code rewrites a discovered resource field without changing its cached hash.
    object.__setattr__(prepared.resource, "selected_resource", "redirected-resource")

    # Then the altered capability cannot reach the QZ client.
    assert submit(prepared, client, "SUBMIT H100") is State.NOT_AUTHORIZED
    assert "submit" not in client.calls


def test_wrong_resource_and_extra_fields_are_refused_before_dry_run() -> None:
    values = _inputs().values()
    values["unexpected"] = "value"
    with pytest.raises(QzPreparationError):
        parse_launch_inputs(values)

    @dataclass
    class WrongResource(FakeClient):
        def discover(self, profile: Profile, inputs: LaunchInputs) -> tuple[ClientSignal, ResourceEvidence]:
            signal, resource = super().discover(profile, inputs)
            return signal, replace(resource, group="other")

    client = WrongResource()
    assert prepare_submission(_inputs(), client, Profile.H100) is State.NOT_AUTHORIZED
    assert client.calls == ["fetch_spec", "schema", "discover"]


def test_prepare_binds_exact_resource_and_dry_run_receipt() -> None:
    prepared = prepare_submission(_inputs(), FakeClient(), Profile.H200)
    assert prepared.resource.gpu_type == "H200"
    assert prepared.receipt.payload_sha256 == _digest(prepared.payload)
    assert prepared.receipt.schema_sha256 == prepared.schema.schema_sha256
    assert prepared.receipt.resource_sha256 == prepared.resource.sha256


def test_failed_protocol_step_maps_exact_final_states() -> None:
    denied = prepare_submission(_inputs(), FakeClient(ClientSignal.ACCESS_DENIED), Profile.H100)
    failed = prepare_submission(_inputs(), FakeClient(ClientSignal.DRY_RUN_ERROR), Profile.H100)
    assert denied is State.NOT_AUTHORIZED
    assert failed is State.FAIL
