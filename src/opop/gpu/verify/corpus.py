from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import TypeAlias, assert_never

import torch

from opop.gpu.contracts import (
    ContentId,
    DType,
    RegionKind,
    SemanticRegion,
    SuiteCase,
    SuiteManifest,
    content_id,
)
from opop.gpu.frontends import SdpaPhase, parse_epilogue, parse_laces_rwkv7, parse_sdpa
from opop.gpu.reference import EpilogueInputs, Rwkv7Inputs, SdpaInputs

from ._hashing import JsonValue, digest_json

CaseInputs: TypeAlias = SdpaInputs | Rwkv7Inputs | EpilogueInputs


def _torch_dtype(dtype: DType) -> torch.dtype:
    match dtype:
        case DType.FP16:
            return torch.float16
        case DType.BF16:
            return torch.bfloat16
        case DType.FP32:
            return torch.float32
        case unreachable:
            assert_never(unreachable)


def case_inputs(region: SemanticRegion, case: SuiteCase) -> CaseInputs:
    generator = torch.Generator(device="cpu").manual_seed(case.seed)
    match region.kind:
        case RegionKind.SDPA:
            sdpa_problem = parse_sdpa(region)
            dtype = _torch_dtype(sdpa_problem.dtype)
            q_shape = (
                sdpa_problem.batch,
                sdpa_problem.query_length,
                sdpa_problem.query_heads,
                sdpa_problem.head_dim,
            )
            kv_shape = (
                sdpa_problem.batch,
                sdpa_problem.key_length,
                sdpa_problem.key_value_heads,
                sdpa_problem.head_dim,
            )
            dout = torch.randn(q_shape, generator=generator, dtype=dtype) if sdpa_problem.phase is SdpaPhase.FORWARD_BACKWARD else None
            return SdpaInputs(
                torch.randn(q_shape, generator=generator, dtype=dtype),
                torch.randn(kv_shape, generator=generator, dtype=dtype),
                torch.randn(kv_shape, generator=generator, dtype=dtype),
                dout,
            )
        case RegionKind.RWKV7_RECURRENCE:
            rwkv7_problem = parse_laces_rwkv7(region)
            dtype = _torch_dtype(rwkv7_problem.dtype)
            key_shape = (
                rwkv7_problem.batch,
                rwkv7_problem.sequence,
                rwkv7_problem.heads,
                rwkv7_problem.key_dim,
            )
            value_shape = (
                rwkv7_problem.batch,
                rwkv7_problem.sequence,
                rwkv7_problem.heads,
                rwkv7_problem.value_dim,
            )
            streams = [torch.randn(key_shape, generator=generator, dtype=dtype) for _ in range(5)]
            streams[1] = -torch.nn.functional.softplus(streams[1])
            state_shape = (
                rwkv7_problem.batch,
                rwkv7_problem.heads,
                rwkv7_problem.key_dim,
                rwkv7_problem.value_dim,
            )
            state = torch.randn(state_shape, generator=generator) if rwkv7_problem.has_initial_state else None
            return Rwkv7Inputs(streams[0], streams[1], streams[2], torch.randn(value_shape, generator=generator, dtype=dtype), streams[3], streams[4], state)
        case RegionKind.EPILOGUE_CHAIN:
            epilogue_problem = parse_epilogue(region)
            dtype = _torch_dtype(epilogue_problem.dtype)
            q_shape = (
                epilogue_problem.batch,
                epilogue_problem.query_length,
                epilogue_problem.query_heads,
                epilogue_problem.head_dim,
            )
            kv_shape = (
                epilogue_problem.batch,
                epilogue_problem.key_length,
                epilogue_problem.key_value_heads,
                epilogue_problem.head_dim,
            )
            return EpilogueInputs(
                torch.randn(q_shape, generator=generator, dtype=dtype),
                torch.randn(kv_shape, generator=generator, dtype=dtype),
            )
        case unreachable:
            assert_never(unreachable)


def tensor_digest(tensor: torch.Tensor) -> ContentId:
    contiguous = tensor.detach().cpu().contiguous()
    raw = contiguous.view(torch.int16).numpy().tobytes() if contiguous.dtype in {torch.float16, torch.bfloat16} else contiguous.numpy().tobytes()
    header = digest_json(
        "opop.gpu.verify.tensor.header",
        {"dtype": str(contiguous.dtype), "shape": list(contiguous.shape)},
    )
    digest = hashlib.sha256(str(header).encode("ascii") + raw).hexdigest()
    return ContentId(f"sha256:{digest}")


def artifact_digest(named: Mapping[str, torch.Tensor]) -> ContentId:
    return digest_json(
        "opop.gpu.verify.artifacts",
        {name: str(tensor_digest(tensor)) for name, tensor in sorted(named.items())},
    )


def _input_tensors(inputs: CaseInputs) -> dict[str, torch.Tensor]:
    if isinstance(inputs, SdpaInputs):
        values = {"q": inputs.q, "k": inputs.k, "v": inputs.v}
        if inputs.dout is not None:
            values["dout"] = inputs.dout
        return values
    if isinstance(inputs, EpilogueInputs):
        return {"q": inputs.q, "k": inputs.k}
    values = dict(zip(("r", "w", "k", "v", "kk", "a"), inputs.streams, strict=True))
    if inputs.initial_state is not None:
        values["initial_state"] = inputs.initial_state
    return values


def corpus_digest(region: SemanticRegion, suite: SuiteManifest) -> ContentId:
    cases: list[JsonValue] = [
        {"case_id": str(case.id), "inputs": str(artifact_digest(_input_tensors(case_inputs(region, case))))}
        for case in suite.cases
        if case.region_id == region.id
    ]
    return digest_json(
        "opop.gpu.verify.corpus",
        {"cases": cases, "region": str(content_id(region)), "suite": str(content_id(suite))},
    )
