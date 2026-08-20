from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Final, Literal, Protocol


TASK24_FIELDS: Final[tuple[str, ...]] = (
    "workspace", "project", "group", "spec", "image_type", "image", "instance_count", "shm", "job",
    "command", "model", "data", "output", "mounts", "runtime", "notification", "fault_tolerance",
    "network_config",
)
TaskNumber = Literal["24", "25", "26"]
TASK_NUMBERS: Final[tuple[TaskNumber, ...]] = ("24", "25", "26")


class QzPreparationError(ValueError):
    def __init__(self, field: str, detail: str) -> None:
        self.field, self.detail = field, detail
        super().__init__(f"invalid QZ preparation {field}: {detail}")


class Profile(StrEnum):
    H100 = "H100"
    H200 = "H200"


class State(StrEnum):
    NOT_CONFIGURED = "not_configured"
    NOT_AUTHORIZED = "not_authorized"
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"
    PREPARED = "prepared"


class ClientSignal(StrEnum):
    SUCCESS = "success"
    ACCESS_DENIED = "access_denied"
    SCHEMA_ERROR = "schema_error"
    DISCOVERY_ERROR = "discovery_error"
    DRY_RUN_ERROR = "dry_run_error"
    SERVICE_ERROR = "service_error"


@dataclass(frozen=True, slots=True)
class Mount:
    source: str
    target: str

    def __post_init__(self) -> None:
        for name, value in (("source", self.source), ("target", self.target)):
            path = PurePosixPath(value)
            if not value or not path.is_absolute() or ".." in path.parts:
                raise QzPreparationError(f"mounts.{name}", "must be a safe absolute POSIX path")


@dataclass(frozen=True, slots=True)
class LaunchInputs:
    workspace: str | None = None
    project: str | None = None
    group: str | None = None
    spec: str | None = None
    image_type: str | None = None
    image: str | None = None
    instance_count: int | None = None
    shm: float | None = None
    job: str | None = None
    command: str | None = None
    model: str | None = None
    data: str | None = None
    output: str | None = None
    mounts: tuple[Mount, ...] | None = None
    runtime: str | None = None
    notification: str | None = None
    fault_tolerance: str | None = None
    network_config: str | None = None

    @classmethod
    def field_names(cls) -> tuple[str, ...]:
        return TASK24_FIELDS

    def values(self) -> dict[str, object]:
        return {
            "workspace": self.workspace, "project": self.project, "group": self.group, "spec": self.spec,
            "image_type": self.image_type, "image": self.image, "instance_count": self.instance_count,
            "shm": self.shm, "job": self.job, "command": self.command, "model": self.model,
            "data": self.data, "output": self.output,
            "mounts": tuple({"source": mount.source, "target": mount.target} for mount in self.mounts) if self.mounts is not None else None,
            "runtime": self.runtime,
            "notification": self.notification, "fault_tolerance": self.fault_tolerance,
            "network_config": self.network_config,
        }

    def missing_fields(self) -> tuple[str, ...]:
        return tuple(name for name, value in self.values().items() if value is None or value == "")


@dataclass(frozen=True, slots=True)
class SchemaEvidence:
    spec_bytes: bytes
    create_job_schema_bytes: bytes
    required_fields: tuple[str, ...]
    required_types: tuple[str, ...]
    spec_sha256: str = field(init=False)
    schema_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        if not self.spec_bytes or not self.create_job_schema_bytes or not self.required_fields or not self.required_types:
            raise QzPreparationError("schema", "fresh spec and CreateJob schema evidence are required")
        object.__setattr__(self, "spec_sha256", hashlib.sha256(self.spec_bytes).hexdigest())
        object.__setattr__(self, "schema_sha256", hashlib.sha256(self.create_job_schema_bytes).hexdigest())


@dataclass(frozen=True, slots=True)
class ResourceEvidence:
    workspace: str
    project: str
    group: str
    spec: str
    gpu_type: str
    gpu_info: str
    distributed_training: bool
    selected_resource: str
    discovery_bytes: bytes
    sha256: str = field(init=False)

    def __post_init__(self) -> None:
        if not all((self.workspace, self.project, self.group, self.spec, self.gpu_info, self.selected_resource, self.discovery_bytes)):
            raise QzPreparationError("resource", "complete discovery evidence is required")
        object.__setattr__(self, "sha256", hashlib.sha256(self.discovery_bytes).hexdigest())


@dataclass(frozen=True, slots=True)
class DryRunEvidence:
    output_bytes: bytes
    action_identity: str


@dataclass(frozen=True, slots=True)
class DryRunReceipt:
    payload_sha256: str
    payload_bytes_sha256: str
    output_sha256: str
    schema_sha256: str
    resource_sha256: str
    client_action: str


class QzClient(Protocol):
    def fetch_spec(self, profile: Profile) -> tuple[ClientSignal, bytes]: ...
    def schema(self, profile: Profile, spec_bytes: bytes) -> tuple[ClientSignal, SchemaEvidence]: ...
    def discover(self, profile: Profile, inputs: LaunchInputs) -> tuple[ClientSignal, ResourceEvidence]: ...
    def verify(self, profile: Profile, schema: SchemaEvidence, resource: ResourceEvidence, inputs: LaunchInputs) -> ClientSignal: ...
    def dry_run(self, profile: Profile, payload: bytes) -> tuple[ClientSignal, DryRunEvidence]: ...
    def submit(self, profile: Profile, payload: bytes) -> ClientSignal: ...


@dataclass(frozen=True, slots=True)
class ProfileReport:
    profile: Profile
    state: State
    missing_fields: tuple[str, ...]
