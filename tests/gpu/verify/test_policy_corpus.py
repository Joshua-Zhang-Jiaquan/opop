from __future__ import annotations

from dataclasses import replace

import torch

from opop.gpu.contracts import DType
from opop.gpu.verify import (
    DEFAULT_TOLERANCES,
    ToleranceSpec,
    case_inputs,
    corpus_digest,
    limits_for_sm,
    tensor_digest,
    tolerance_digest,
)

from .conftest import rwkv_region, sdpa_region, suite


def test_policy_and_corpus_digests_are_deterministic_and_sensitive() -> None:
    # Given a fixed policy and deterministic suite corpus.
    region = sdpa_region()
    manifest = suite(region)

    # When their digests are recomputed and one field changes.
    changed = replace(
        DEFAULT_TOLERANCES,
        output={**DEFAULT_TOLERANCES.output, DType.FP32: ToleranceSpec(1e-4, 1e-5)},
    )

    # Then stable values repeat and changed inputs produce new identities.
    assert tolerance_digest(DEFAULT_TOLERANCES) == tolerance_digest(DEFAULT_TOLERANCES)
    assert tolerance_digest(changed) != tolerance_digest(DEFAULT_TOLERANCES)
    assert corpus_digest(region, manifest) == corpus_digest(region, manifest)
    assert corpus_digest(region, replace(manifest, protocol_id=tensor_digest(torch.ones(1)))) != corpus_digest(region, manifest)


def test_corpus_handles_backward_rwkv_initial_state_and_bfloat16_hashing() -> None:
    # Given exact SDPA and RWKV verification regions.
    sdpa = sdpa_region()
    rwkv = rwkv_region()

    # When their seeded case inputs are generated.
    sdpa_inputs = case_inputs(sdpa, suite(sdpa).cases[0])
    rwkv_inputs = case_inputs(rwkv, suite(rwkv).cases[0])

    # Then backward/state inputs exist and bf16 raw bytes are hashable.
    assert sdpa_inputs.dout is not None
    assert rwkv_inputs.initial_state is not None
    assert tensor_digest(torch.ones(4, dtype=torch.bfloat16)).startswith("sha256:")
    assert limits_for_sm(89) is not None
    assert limits_for_sm(999) is None
