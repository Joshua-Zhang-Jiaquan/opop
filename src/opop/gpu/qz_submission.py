from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass, replace
from typing import assert_never

from .qz_models import (
    ClientSignal,
    DryRunReceipt,
    LaunchInputs,
    Profile,
    ProfileReport,
    QzClient,
    ResourceEvidence,
    SchemaEvidence,
    State,
)
from .qz_payload import canonical_payload_bytes


@dataclass(frozen=True, slots=True)
class PreparedSubmission:
    profile: Profile
    payload: bytes
    schema: SchemaEvidence
    resource: ResourceEvidence
    receipt: DryRunReceipt
    _nonce: str


@dataclass(frozen=True, slots=True)
class _IssuedSubmission:
    submission: PreparedSubmission
    profile: Profile
    payload: bytes
    schema: SchemaEvidence
    resource: ResourceEvidence
    receipt: DryRunReceipt
    nonce: str

    @classmethod
    def capture(cls, submission: PreparedSubmission) -> _IssuedSubmission:
        return cls(submission, submission.profile, submission.payload, replace(submission.schema), replace(submission.resource), replace(submission.receipt), submission._nonce)

    def matches(self, submission: PreparedSubmission) -> bool:
        return (
            self.submission is submission and self.profile is submission.profile and self.payload == submission.payload
            and self.schema == submission.schema and self.resource == submission.resource
            and self.receipt == submission.receipt and self.nonce == submission._nonce
        )


_ISSUED: dict[int, _IssuedSubmission] = {}


def _state_for_signal(signal: ClientSignal) -> State | None:
    match signal:
        case ClientSignal.SUCCESS:
            return None
        case ClientSignal.ACCESS_DENIED:
            return State.NOT_AUTHORIZED
        case ClientSignal.DRY_RUN_ERROR:
            return State.FAIL
        case ClientSignal.SCHEMA_ERROR | ClientSignal.DISCOVERY_ERROR | ClientSignal.SERVICE_ERROR:
            return State.INCONCLUSIVE
        case unreachable:
            assert_never(unreachable)


def prepare_submission(inputs: LaunchInputs, client: QzClient, profile: Profile) -> PreparedSubmission | State:
    missing = inputs.missing_fields()
    if missing:
        return State.NOT_CONFIGURED
    payload = canonical_payload_bytes(inputs)
    signal, spec_bytes = client.fetch_spec(profile)
    if (state := _state_for_signal(signal)) is not None:
        return state
    signal, schema = client.schema(profile, spec_bytes)
    if (state := _state_for_signal(signal)) is not None or schema.spec_bytes != spec_bytes:
        return state or State.INCONCLUSIVE
    signal, resource = client.discover(profile, inputs)
    if (state := _state_for_signal(signal)) is not None:
        return state
    expected = (inputs.workspace, inputs.project, inputs.group, inputs.spec, profile.value, True)
    actual = (resource.workspace, resource.project, resource.group, resource.spec, resource.gpu_type, resource.distributed_training)
    if actual != expected:
        return State.NOT_AUTHORIZED
    if (state := _state_for_signal(client.verify(profile, schema, resource, inputs))) is not None:
        return state
    signal, dry_run = client.dry_run(profile, payload)
    if (state := _state_for_signal(signal)) is not None:
        return state
    digest = hashlib.sha256(payload).hexdigest()
    receipt = DryRunReceipt(digest, digest, hashlib.sha256(dry_run.output_bytes).hexdigest(), schema.schema_sha256, resource.sha256, dry_run.action_identity)
    prepared = PreparedSubmission(profile, payload, schema, resource, receipt, secrets.token_urlsafe(32))
    _ISSUED[id(prepared)] = _IssuedSubmission.capture(prepared)
    return prepared


def prepare_profile(inputs: LaunchInputs, client: QzClient, profile: Profile) -> ProfileReport:
    result = prepare_submission(inputs, client, profile)
    if isinstance(result, PreparedSubmission):
        return ProfileReport(profile, State.PREPARED, ())
    return ProfileReport(profile, result, inputs.missing_fields() if result is State.NOT_CONFIGURED else ())


def normalize_final(report: ProfileReport) -> ProfileReport:
    return replace(report, state=State.NOT_AUTHORIZED) if report.state is State.PREPARED else report


def prepare_profiles(inputs: LaunchInputs, client: QzClient, profiles: tuple[Profile, ...] = (Profile.H100, Profile.H200)) -> tuple[ProfileReport, ...]:
    return tuple(normalize_final(prepare_profile(inputs, client, profile)) for profile in profiles)


def submit(prepared: PreparedSubmission, client: QzClient, confirmation: str) -> State:
    issued = _ISSUED.pop(id(prepared), None)
    if issued is None or not issued.matches(prepared):
        return State.NOT_AUTHORIZED
    if confirmation != f"SUBMIT {prepared.profile.value}" or hashlib.sha256(prepared.payload).hexdigest() != prepared.receipt.payload_sha256:
        return State.NOT_AUTHORIZED
    if prepared.receipt.schema_sha256 != prepared.schema.schema_sha256 or prepared.receipt.resource_sha256 != prepared.resource.sha256:
        return State.NOT_AUTHORIZED
    return State.PASS if client.submit(prepared.profile, prepared.payload) is ClientSignal.SUCCESS else State.FAIL
