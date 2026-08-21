from __future__ import annotations

from enum import StrEnum, unique


@unique
class Backend(StrEnum):
    TRITON = "triton"
    CUTE = "cute"
    CUDA = "cuda"
    REFERENCE = "reference"


@unique
class CandidateMode(StrEnum):
    EXECUTE = "execute"
    EMIT_ONLY = "emit_only"
    UNAVAILABLE = "unavailable"


@unique
class CapabilityMode(StrEnum):
    EXECUTE = "execute"
    EMIT_ONLY = "emit_only"
    UNAVAILABLE = "unavailable"


@unique
class CheckStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    UNAVAILABLE = "unavailable"


@unique
class ContractKind(StrEnum):
    SEMANTIC_REGION = "semantic_region"
    KERNEL_CANDIDATE = "kernel_candidate"
    ENVIRONMENT_MANIFEST = "environment_manifest"
    CHECKPOINT_MANIFEST = "checkpoint_manifest"
    SUITE_MANIFEST = "suite_manifest"
    VERIFICATION_REPORT = "verification_report"
    MEASUREMENT = "measurement"
    LINEAGE_MANIFEST = "lineage_manifest"
    DISPATCH_PORTFOLIO = "dispatch_portfolio"
    SOURCE_MANIFEST = "source_manifest"
    BUILD_MANIFEST = "build_manifest"
    PACKAGE_MANIFEST = "package_manifest"
    EXECUTION_REQUEST = "execution_request"
    EXECUTION_RESULT = "execution_result"
    EAGER_PLAN = "eager_plan"
    FUSION_METRICS = "fusion_metrics"


@unique
class DType(StrEnum):
    FP16 = "fp16"
    BF16 = "bf16"
    FP32 = "fp32"


@unique
class MeasurementStatus(StrEnum):
    COMPLETE = "complete"
    CANDIDATE_FAILURE = "candidate_failure"
    ENVIRONMENT_INVALID = "environment_invalid"


@unique
class MemorySpace(StrEnum):
    GLOBAL = "global"
    SHARED = "shared"
    REGISTER = "register"


@unique
class OperationKind(StrEnum):
    MATMUL = "matmul"
    SCALE = "scale"
    CAUSAL_MASK = "causal_mask"
    SOFTMAX = "softmax"
    RECURRENCE = "recurrence"


@unique
class PairOrder(StrEnum):
    AB = "ab"
    BA = "ba"


@unique
class RegionKind(StrEnum):
    SDPA = "sdpa"
    RWKV7_RECURRENCE = "rwkv7_recurrence"
    EPILOGUE_CHAIN = "epilogue_chain"


@unique
class SuitePhase(StrEnum):
    TUNING = "tuning"
    FINAL = "final"


@unique
class TensorRole(StrEnum):
    INPUT = "input"
    OUTPUT = "output"
    INTERMEDIATE = "intermediate"
    STATE = "state"


@unique
class VerificationStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    INELIGIBLE = "ineligible"
