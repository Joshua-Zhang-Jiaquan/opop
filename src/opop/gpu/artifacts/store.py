from __future__ import annotations

from pathlib import Path

from .codec import decode_artifact, encode_artifact, make_artifact
from .errors import ArtifactDecodeError, ArtifactIntegrityError, ArtifactNotFoundError
from .records import ArtifactId, ArtifactKind, ArtifactRecord


class ArtifactStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def object_path(self, artifact_id: ArtifactId) -> Path:
        prefix, separator, digest = str(artifact_id).partition(":")
        if prefix != "sha256" or separator != ":" or len(digest) != 64:
            raise ArtifactIntegrityError(artifact_id, "invalid content ID")
        return self.root / digest[:2] / digest[2:]

    def put(self, record: ArtifactRecord) -> ArtifactId:
        encoded = encode_artifact(record)
        path = self.object_path(record.content_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("xb") as stream:
                stream.write(encoded)
                stream.flush()
        except FileExistsError:
            if path.read_bytes() != encoded:
                raise ArtifactIntegrityError(record.content_id, "existing object has different bytes") from None
        return record.content_id

    def add(self, kind: ArtifactKind, payload: bytes) -> ArtifactId:
        return self.put(make_artifact(kind, payload))

    def get(self, artifact_id: ArtifactId) -> ArtifactRecord:
        path = self.object_path(artifact_id)
        if not path.is_file():
            raise ArtifactNotFoundError(artifact_id)
        try:
            record = decode_artifact(path.read_bytes())
        except ArtifactDecodeError as error:
            raise ArtifactIntegrityError(artifact_id, "stored object is malformed") from error
        if record.content_id != artifact_id:
            raise ArtifactIntegrityError(artifact_id, "stored object hashes to another content ID")
        return record
