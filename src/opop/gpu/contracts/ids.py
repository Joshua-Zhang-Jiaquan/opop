from __future__ import annotations

import re
from typing import Final, NewType

from .errors import ContractValidationError

CandidateId = NewType("CandidateId", str)
CheckpointId = NewType("CheckpointId", str)
ContentId = NewType("ContentId", str)
EnvironmentId = NewType("EnvironmentId", str)
MeasurementId = NewType("MeasurementId", str)
OperationId = NewType("OperationId", str)
PortfolioId = NewType("PortfolioId", str)
RegionId = NewType("RegionId", str)
RequestId = NewType("RequestId", str)
RuleId = NewType("RuleId", str)
SuiteCaseId = NewType("SuiteCaseId", str)
SuiteId = NewType("SuiteId", str)
TensorId = NewType("TensorId", str)
VerificationReportId = NewType("VerificationReportId", str)

_IDENTIFIER: Final = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")
_CONTENT_ID: Final = re.compile(r"^sha256:[0-9a-f]{64}$")


def validate_identifier(value: str, path: str) -> None:
    if _IDENTIFIER.fullmatch(value) is None:
        raise ContractValidationError(path, "must be a lowercase stable identifier")


def validate_content_id(value: ContentId, path: str) -> None:
    if _CONTENT_ID.fullmatch(value) is None:
        raise ContractValidationError(path, "must be sha256 followed by 64 lowercase hex digits")
