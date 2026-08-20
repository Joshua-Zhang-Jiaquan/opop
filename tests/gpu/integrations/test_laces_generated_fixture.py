from __future__ import annotations

import pytest
import torch
import torch.nn.functional as functional

from opop.gpu.integrations.laces_generated_fixture import ScriptedRwkv7FixtureBackend
from opop.gpu.integrations.laces_runtime import rwkv7_backend

Streams = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


def _inputs(seed: int, dtype: torch.dtype) -> Streams:
    generator = torch.Generator().manual_seed(seed)
    key_shape = (2, 5, 2, 4)
    value_shape = (2, 5, 2, 3)

    def sample(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=generator, dtype=torch.float32).to(dtype)

    r, k, kk, a = (sample(key_shape) for _ in range(4))
    return r, (-torch.rand(key_shape, generator=generator) - 0.1).to(dtype), k, sample(value_shape), functional.normalize(kk, dim=-1), torch.sigmoid(a)


@pytest.mark.parametrize("seed", [17, 29, 43])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_scripted_fixture_matches_laces_reference_with_optional_state(seed: int, dtype: torch.dtype) -> None:
    # Given deterministic low-precision streams and the imported LACES reference.
    streams = _inputs(seed, dtype)
    r, w, k, v, kk, a = streams
    expected_output, expected_state = rwkv7_backend.run_reference(r, w, k, v, kk, a)
    backend = ScriptedRwkv7FixtureBackend.build()

    # When the independently scripted recurrence is run in one pass and resumed.
    output, final_state = backend.run(r, w, k, v, kk, a)
    first_output, first_state = backend.run(r[:, :2], w[:, :2], k[:, :2], v[:, :2], kk[:, :2], a[:, :2])
    second_output, second_state = backend.run(
        r[:, 2:], w[:, 2:], k[:, 2:], v[:, 2:], kk[:, 2:], a[:, 2:], initial_state=first_state
    )

    # Then FP16/BF16 semantics and its FP32 final state match the reference.
    torch.testing.assert_close(output, expected_output, rtol=3e-2, atol=5e-2)
    torch.testing.assert_close(final_state, expected_state, rtol=3e-2, atol=5e-2)
    torch.testing.assert_close(torch.cat((first_output, second_output), dim=1), output, rtol=3e-2, atol=5e-2)
    torch.testing.assert_close(second_state, final_state, rtol=3e-2, atol=5e-2)
    assert final_state is not None and final_state.dtype is torch.float32
    assert backend.run(r, w, k, v, kk, a, return_final_state=False)[1] is None


def test_fixture_metadata_is_derived_from_the_compiled_graph_and_code() -> None:
    # Given two compilations of the unchanged generated recurrence.
    first = ScriptedRwkv7FixtureBackend.build()
    second = ScriptedRwkv7FixtureBackend.build()

    # When their dispatch metadata is inspected.
    # Then it is stable and binds a non-empty graph and compiled code representation.
    assert first.backend_id == f"opop.task19.laces-generated-fixture:{first.source_hash[:12]}"
    assert first.effective_variant == f"torchscript-rwkv7-recurrence-v1:{first.source_hash[:12]}"
    assert first.source_hash == second.source_hash
    assert len(first.source_hash) == 64
    assert first.source_hash != "0" * 64
    assert "aten::exp" in first.graph
    assert "def forward" in first.code


def test_fixture_math_perturbation_fails_reference_comparison() -> None:
    # Given a deliberately perturbed generated recurrence and the canonical fixture.
    streams = _inputs(17, torch.float16)
    r, w, k, v, kk, a = streams
    expected_output, expected_state = rwkv7_backend.run_reference(r, w, k, v, kk, a)
    perturbed = ScriptedRwkv7FixtureBackend.build("output")

    # When its altered recurrence runs against the LACES reference contract.
    output, final_state = perturbed.run(r, w, k, v, kk, a)

    # Then the mathematical comparison rejects it.
    assert not torch.allclose(output, expected_output, rtol=3e-2, atol=5e-2)
    assert final_state is not None and expected_state is not None
    assert torch.allclose(final_state, expected_state, rtol=3e-2, atol=5e-2)
