from __future__ import annotations

from opop.gpu.artifacts import ArtifactId, canonical_json_bytes, sha256_id

from .domain import Counters, Incumbent, JournalRow, StopReason


def campaign_state_id(
    rows: tuple[JournalRow, ...], provenance: tuple[tuple[str, ArtifactId], ...], counters: Counters, stop: StopReason, incumbent: Incumbent | None, stagnation: int
) -> ArtifactId:
    """Bind the replay-visible terminal campaign state into one content ID."""
    return sha256_id(canonical_json_bytes({
        "counters": [counters.proposals, counters.compiles, counters.micro, counters.representative, counters.full_evaluations, counters.gpu_seconds],
        "incumbent": None if incumbent is None else [incumbent.candidate.id, incumbent.score, incumbent.lineage.id],
        "rows": [[row.proposal_id, row.candidate.id, [stage.value for stage in row.fidelities], None if row.failure is None else row.failure.value, row.score] for row in rows],
        "stage_provenance": [[source, manifest] for source, manifest in provenance],
        "stagnation": stagnation,
        "stop": stop.value,
    }))
