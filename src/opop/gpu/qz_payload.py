from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from typing import Final

from .qz_models import LaunchInputs, Mount, QzPreparationError, TASK24_FIELDS


_STRING_FIELDS: Final = tuple(field for field in TASK24_FIELDS if field not in {"instance_count", "shm", "mounts"})
_SECRET: Final = re.compile(
    r"(?:token|password|api[-_]?key|authorization|bearer|secret|private[-_ ]?key|"
    r"-----begin.*key-----|(?:sk|pk|rk)_[a-z0-9]{12,}|gh[pousr]_[a-z0-9]{12,}|akia[0-9a-z]{12,})",
    re.IGNORECASE,
)


def _string(raw: Mapping[str, object], name: str) -> str:
    value = raw[name]
    if not isinstance(value, str) or not value.strip():
        raise QzPreparationError(name, "must be a nonblank string")
    return value


def _mounts(raw: Mapping[str, object]) -> tuple[Mount, ...]:
    values = raw["mounts"]
    if not isinstance(values, (tuple, list)):
        raise QzPreparationError("mounts", "must be a sequence of typed safe paths")
    parsed: list[Mount] = []
    for value in values:
        if isinstance(value, Mount):
            parsed.append(value)
        elif isinstance(value, Mapping) and set(value) == {"source", "target"}:
            source, target = value["source"], value["target"]
            if isinstance(source, str) and isinstance(target, str):
                parsed.append(Mount(source, target))
            else:
                raise QzPreparationError("mounts", "entries must contain string source and target paths")
        else:
            raise QzPreparationError("mounts", "entries must be Mount values or source/target mappings")
    return tuple(parsed)


def parse_launch_inputs(raw: Mapping[str, object]) -> LaunchInputs:
    if set(raw) != set(TASK24_FIELDS):
        raise QzPreparationError("fields", "must contain exactly the required Task24 fields")
    count, shm = raw["instance_count"], raw["shm"]
    if type(count) is not int or count <= 0:
        raise QzPreparationError("instance_count", "must be a positive integer, never bool")
    if type(shm) is not float or not math.isfinite(shm) or shm < 0:
        raise QzPreparationError("shm", "must be a finite nonnegative float")
    return LaunchInputs(
        workspace=_string(raw, "workspace"), project=_string(raw, "project"), group=_string(raw, "group"),
        spec=_string(raw, "spec"), image_type=_string(raw, "image_type"), image=_string(raw, "image"),
        instance_count=count, shm=shm, job=_string(raw, "job"), command=_string(raw, "command"),
        model=_string(raw, "model"), data=_string(raw, "data"), output=_string(raw, "output"), mounts=_mounts(raw),
        runtime=_string(raw, "runtime"), notification=_string(raw, "notification"),
        fault_tolerance=_string(raw, "fault_tolerance"), network_config=_string(raw, "network_config"),
    )


def canonical_payload_bytes(inputs: LaunchInputs) -> bytes:
    missing = inputs.missing_fields()
    if missing:
        raise QzPreparationError(missing[0], "required before payload construction")
    values = parse_launch_inputs(inputs.values()).values()
    for name, value in values.items():
        rendered = json.dumps(value, sort_keys=True, default=str)
        if _SECRET.search(name) or _SECRET.search(rendered):
            raise QzPreparationError(name, "secret-like names and values are forbidden")
    return (json.dumps(values, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")
