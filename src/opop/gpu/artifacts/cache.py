from __future__ import annotations

import base64
import json
from collections.abc import Callable
from pathlib import Path

from .codec import canonical_json_bytes, sha256_id
from .errors import CacheCollisionError
from .records import ArtifactId, CacheIdentity, CacheKey

Digest = Callable[[bytes], str]


def cache_identity_bytes(identity: CacheIdentity) -> bytes:
    return canonical_json_bytes(
        {
            "backend_id": identity.backend_id,
            "compiler_id": identity.compiler_id,
            "environment_id": identity.environment_id,
            "input_id": identity.input_id,
            "schedule_id": identity.schedule_id,
            "schema": "opop.gpu.evaluator-cache-key",
            "semantic_id": identity.semantic_id,
            "version": 1,
        },
    )


class EvaluatorCache:
    def __init__(self, root: str | Path, digest: Digest = sha256_id) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._digest = digest

    def key(self, identity: CacheIdentity) -> CacheKey:
        return CacheKey(self._digest(cache_identity_bytes(identity)))

    def _path(self, key: CacheKey) -> Path:
        return self.root / f"{str(key).removeprefix('sha256:')}.json"

    def put(self, identity: CacheIdentity, result_id: ArtifactId) -> CacheKey:
        key_bytes = cache_identity_bytes(identity)
        key = self.key(identity)
        encoded = canonical_json_bytes(
            {
                "identity_base64": base64.b64encode(key_bytes).decode("ascii"),
                "result_id": result_id,
                "schema": "opop.gpu.evaluator-cache-entry",
                "version": 1,
            },
        )
        path = self._path(key)
        try:
            with path.open("xb") as stream:
                stream.write(encoded)
        except FileExistsError:
            if path.read_bytes() != encoded:
                raise CacheCollisionError(key) from None
        return key

    def get(self, identity: CacheIdentity) -> ArtifactId | None:
        key = self.key(identity)
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            value = json.loads(path.read_bytes())
            identity_bytes = base64.b64decode(value["identity_base64"], validate=True)
            result_id = ArtifactId(value["result_id"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise CacheCollisionError(key) from error
        if identity_bytes != cache_identity_bytes(identity):
            raise CacheCollisionError(key)
        return result_id
