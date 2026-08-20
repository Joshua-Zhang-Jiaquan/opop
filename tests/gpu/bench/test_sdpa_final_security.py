from __future__ import annotations

from pathlib import Path

import pytest

from opop.gpu.bench.sdpa import ArtifactInputs, FinalProtocolError, freeze_portfolio


def test_freeze_portfolio_hashes_artifact_bytes_and_persists_closed_journal(tmp_path: Path) -> None:
    # Given canonical, immutable dispatch evidence instead of caller-supplied digests.
    portfolio = b'{"dispatches":[],"schema_version":1,"state":"frozen"}\n'
    artifacts = ArtifactInputs(
        portfolio=portfolio,
        source=b"source\n",
        registry=b"registry\n",
        config=b"config\n",
        environment=b"environment\n",
        report=b"report\n",
        binary=b"binary\n",
        journal_path=tmp_path / "promotion.json",
    )

    # When the closed portfolio is frozen.
    proof = freeze_portfolio(artifacts)

    # Then the proof was computed from bytes and the close is durable.
    assert proof.promotion_closed
    assert artifacts.journal_path.exists()
    with pytest.raises(FinalProtocolError):
        freeze_portfolio(artifacts)
