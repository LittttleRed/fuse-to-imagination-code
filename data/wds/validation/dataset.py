"""Storage-dispatched Project WDS dataset and receipt validation."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from data.wds.artifact import Artifact
from data.wds.error import WDSValidationError
from data.wds.manifest import DatasetManifest
from data.wds.revision import compute_revision
from data.wds.success_marker import SuccessMarker
from data.wds.validation.self_contained import (
    validate_self_contained_content,
)


def _validate_dataset_content(
    root: Path,
    *,
    strict: bool,
    allow_recovery_artifacts: bool = False,
) -> tuple[DatasetManifest, Mapping[str, Artifact]]:
    """Dispatch storage-specific validation and return receipt artifacts."""

    if not root.is_dir():
        raise ValueError(f"dataset root does not exist: {root}")
    manifest = DatasetManifest.read(root / "dataset.json")
    if manifest.storage == "self_contained":
        content = validate_self_contained_content(
            root,
            strict=strict,
            allow_recovery_artifacts=allow_recovery_artifacts,
        )
        revision_content = content
        receipt_artifacts = {
            "dataset.json": Artifact.from_path(root / "dataset.json"),
            "records.parquet": content["records"],
            "shard-manifest.jsonl": content["shards"],
        }
    elif manifest.storage == "virtual":
        raise ValueError("virtual WDS validation is reserved but not implemented")
    else:
        raise ValueError(f"unsupported WDS storage: {manifest.storage}")

    expected_revision = compute_revision(
        manifest.to_build_spec(),
        revision_content,
        storage=manifest.storage,
    )
    if manifest.revision != expected_revision:
        raise ValueError("dataset revision does not match its build and content")
    return manifest, receipt_artifacts


def validate_staged_dataset(
    root: Path,
    *,
    allow_recovery_artifacts: bool = False,
) -> Mapping[str, Artifact]:
    """Validate staged content once and return its receipt artifacts."""

    try:
        if (root / "_SUCCESS").exists():
            raise ValueError("staged dataset must not contain _SUCCESS")
        _, artifacts = _validate_dataset_content(
            root,
            strict=True,
            allow_recovery_artifacts=allow_recovery_artifacts,
        )
        return artifacts
    except Exception as error:
        raise WDSValidationError(str(error)) from error


def validate_success_marker(
    root: Path,
    manifest: DatasetManifest,
    artifacts: Mapping[str, Artifact],
) -> SuccessMarker:
    """Validate _SUCCESS against independently recomputed dataset content."""

    try:
        marker = SuccessMarker.read(root / "_SUCCESS")
        if marker.revision != manifest.revision:
            raise ValueError("_SUCCESS revision does not match dataset.json")
        if marker.artifacts != artifacts:
            raise ValueError(
                "_SUCCESS artifacts do not match validated dataset artifacts"
            )
        return marker
    except Exception as error:
        raise WDSValidationError(str(error)) from error


def validate_published_dataset(
    root: Path,
    *,
    strict: bool = False,
) -> DatasetManifest:
    """Audit a published dataset and return its validated manifest."""

    try:
        if not (root / "_SUCCESS").is_file():
            raise ValueError("missing dataset artifact: _SUCCESS")
        manifest, artifacts = _validate_dataset_content(root, strict=strict)
        validate_success_marker(root, manifest, artifacts)
        return manifest
    except WDSValidationError:
        raise
    except Exception as error:
        raise WDSValidationError(str(error)) from error
