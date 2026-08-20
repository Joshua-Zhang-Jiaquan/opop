from __future__ import annotations

import pytest

from opop.gpu.contracts import (
    Capability,
    CapabilityMode,
    ContentId,
    EnvironmentId,
    EnvironmentManifest,
    MalformedContractError,
    PackageVersion,
    content_id,
    decode_contract,
    encode_contract,
)


def _environment() -> EnvironmentManifest:
    return EnvironmentManifest(
        id=EnvironmentId("environment.sm89"),
        python_version="3.12.3",
        platform="linux-x86_64",
        target_sm=89,
        driver_version="591.74",
        cuda_version="13.0",
        packages=(PackageVersion("triton", "3.7.1", ContentId(f"sha256:{'4' * 64}")),),
        capabilities=(Capability("triton", CapabilityMode.EXECUTE),),
    )


def test_existing_codec_canonical_bytes_and_content_id_stay_stable() -> None:
    # Given the pre-T0.1 codec envelope for an existing manifest root.
    environment = _environment()

    # When it is encoded before any execution/tier contract exists.
    encoded = encode_contract(environment)

    # Then the canonical bytes and content identity match the pinned baseline vector.
    assert encoded == (
        b'{"kind":"environment_manifest","payload":{"capabilities":[{"mode":"execute","name":"triton"}],'
        b'"cuda_version":"13.0","driver_version":"591.74","id":"environment.sm89",'
        b'"packages":[{"content_id":"sha256:4444444444444444444444444444444444444444444444444444444444444444",'
        b'"name":"triton","version":"3.7.1"}],"platform":"linux-x86_64","python_version":"3.12.3",'
        b'"target_sm":89},"schema":"opop.gpu.contract","version":1}'
    )
    assert content_id(environment) == content_id(decode_contract(encoded))


def test_existing_codec_rejects_unknown_kind() -> None:
    # Given an envelope whose kind is not a registered contract kind.
    document = b'{"kind":"not_a_contract","payload":{},"schema":"opop.gpu.contract","version":1}'

    # When the document crosses the decode boundary.
    # Then the boundary fails closed instead of guessing a decoder.
    with pytest.raises(MalformedContractError, match="kind"):
        decode_contract(document)
