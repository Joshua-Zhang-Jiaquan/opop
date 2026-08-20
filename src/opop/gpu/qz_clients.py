from __future__ import annotations

from typing import TYPE_CHECKING, NoReturn

if TYPE_CHECKING:
    from .qz_models import ClientSignal, DryRunEvidence, LaunchInputs, Profile, ResourceEvidence, SchemaEvidence


class _NoClient:
    def _unexpected(self, action: str) -> NoReturn:
        raise AssertionError(f"unexpected QZ {action} call")

    def fetch_spec(self, profile: "Profile") -> tuple["ClientSignal", bytes]:
        self._unexpected("fetch_spec")

    def schema(self, profile: "Profile", spec_bytes: bytes) -> tuple["ClientSignal", "SchemaEvidence"]:
        self._unexpected("schema")

    def discover(self, profile: "Profile", inputs: "LaunchInputs") -> tuple["ClientSignal", "ResourceEvidence"]:
        self._unexpected("discover")

    def verify(self, profile: "Profile", schema: "SchemaEvidence", resource: "ResourceEvidence", inputs: "LaunchInputs") -> "ClientSignal":
        self._unexpected("verify")

    def dry_run(self, profile: "Profile", payload: bytes) -> tuple["ClientSignal", "DryRunEvidence"]:
        self._unexpected("dry_run")

    def submit(self, profile: "Profile", payload: bytes) -> "ClientSignal":
        self._unexpected("submit")
