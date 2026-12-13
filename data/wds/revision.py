"""Storage-aware deterministic Project WDS revision computation."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping

from data.wds.artifact import Artifact
from data.wds.manifest import WDSStorage, parse_storage
from data.wds.spec import WDSBuildSpec
from data.utils.json import canonical_json_bytes


def compute_revision(
    spec: WDSBuildSpec,
    content: Mapping[str, Artifact],
    *,
    storage: WDSStorage,
) -> str:
    """Compute a revision from storage identity, build inputs, and content."""

    parse_storage(storage)
    if not content:
        raise ValueError("WDS revision requires content artifacts")
    for name, artifact in content.items():
        if not name:
            raise ValueError("WDS revision artifact names must not be empty")
        if artifact.count is None:
            raise ValueError(f"{name} artifact requires a count")
    payload = canonical_json_bytes(
        {
            "format": "wds/v1",
            "storage": storage,
            "dataset_id": spec.dataset_id,
            "inputs": spec.inputs_dict(),
            "build": spec.build_dict(),
            "content": {name: artifact.to_dict() for name, artifact in content.items()},
        }
    )
    return hashlib.sha256(payload).hexdigest()
