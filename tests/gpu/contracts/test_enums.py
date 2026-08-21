from __future__ import annotations

from opop.gpu.contracts import (
    Backend,
    CandidateMode,
    CapabilityMode,
    CheckStatus,
    ClaimScope,
    ContractKind,
    DType,
    EvidenceTier,
    IsolationTier,
    MeasurementStatus,
    MemorySpace,
    OperationKind,
    PairOrder,
    PerformanceClaimClass,
    RegionKind,
    SuitePhase,
    TensorRole,
    VerificationStatus,
)


def test_closed_enums_have_exhaustive_stable_values() -> None:
    # Given every contract enum consumed by codecs and future exhaustive matches.
    expected = {
        Backend: {"triton", "cute", "cuda", "reference"},
        CandidateMode: {"execute", "emit_only", "unavailable"},
        CapabilityMode: {"execute", "emit_only", "unavailable"},
        CheckStatus: {"pass", "fail", "unavailable"},
        ClaimScope: {"schema", "fixture", "local", "target", "production"},
        ContractKind: {
            "semantic_region",
            "kernel_candidate",
            "environment_manifest",
            "checkpoint_manifest",
            "suite_manifest",
            "verification_report",
            "measurement",
            "lineage_manifest",
            "dispatch_portfolio",
            "source_manifest",
            "build_manifest",
            "package_manifest",
            "execution_request",
            "execution_result",
            "eager_plan",
            "fusion_metrics",
        },
        DType: {"fp16", "bf16", "fp32"},
        EvidenceTier: {"t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8"},
        IsolationTier: {"process", "subprocess", "sandbox", "sealed"},
        MeasurementStatus: {"complete", "candidate_failure", "environment_invalid"},
        MemorySpace: {"global", "shared", "register"},
        OperationKind: {"matmul", "scale", "causal_mask", "softmax", "recurrence"},
        PairOrder: {"ab", "ba"},
        PerformanceClaimClass: {"none", "exploratory", "production"},
        RegionKind: {"sdpa", "rwkv7_recurrence", "epilogue_chain"},
        SuitePhase: {"tuning", "final"},
        TensorRole: {"input", "output", "intermediate", "state"},
        VerificationStatus: {"pass", "fail", "ineligible"},
    }

    # When each closed enum is enumerated.
    observed = {enum_type: {member.value for member in enum_type} for enum_type in expected}

    # Then additions/removals require an explicit schema and test update.
    assert observed == expected


def test_resource_gate_enums_have_exhaustive_stable_values() -> None:
    # Given the resource-gate enums (RG-0..RG-5) that gate every GPU resource.
    from opop.gpu.contracts.resource_gates import (
        ResourceClaimCeiling,
        ResourceGateClosedReason,
        ResourceGateId,
        ResourceGateStatus,
    )

    expected = {
        ResourceGateId: {"RG-0", "RG-1", "RG-2", "RG-3", "RG-4", "RG-5"},
        ResourceGateStatus: {"open", "closed"},
        ResourceGateClosedReason: {
            "LOCAL_EXECUTION_UNAVAILABLE",
            "KERNELBENCH_UNAVAILABLE",
            "LACES_AUDIT_UNAVAILABLE",
            "MAGIATTENTION_ASSET_UNAVAILABLE",
            "SEALED_VAULT_UNAVAILABLE",
            "TARGET_HARDWARE_UNAVAILABLE",
        },
        ResourceClaimCeiling: {"none", "contract", "local_exploratory", "production"},
    }

    # When each resource-gate enum is enumerated.
    observed = {enum_type: {member.value for member in enum_type} for enum_type in expected}

    # Then a new unmapped gate/reason/ceiling fails until the schema is updated.
    assert observed == expected
