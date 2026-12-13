"""Local artifact persistence helpers shared by data transforms."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import uuid
from _thread import LockType
from collections.abc import Callable, Mapping, Set
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, BinaryIO, Iterator

from data.utils.artifacts import ArtifactRef
from data.utils.digest import file_sha256
from data.utils.fs import durable_mkdir_parents, fsync_directory
from data.utils.json import canonical_json_bytes, normalize_json
from data.utils.path import validate_path_segment

if TYPE_CHECKING:
    from PIL import Image


_STORE_LOCK_NAME = ".artifact-store.lock"
ARTIFACT_RETENTION_CLASS_KEY = "retention_class"
TRANSIENT_RECOMPUTABLE_RETENTION_CLASS = "transient_recomputable"


class ArtifactConflictError(RuntimeError):
    """Reject reuse of one artifact path for different immutable content."""


@dataclass(frozen=True)
class ArtifactPruneResult:
    """Summarize one manifest-owned artifact cleanup operation."""

    manifest_files: int = 0
    manifest_bytes: int = 0
    transient_files: int = 0
    transient_bytes: int = 0
    removed_files: int = 0
    removed_bytes: int = 0
    already_missing_files: int = 0
    already_missing_bytes: int = 0
    retained_files: int = 0
    retained_bytes: int = 0
    root_bytes_before: int = 0
    root_bytes_after: int = 0
    freed_bytes: int = 0

    def to_dict(self) -> dict[str, int]:
        """Return one portable cleanup summary."""

        return {
            "manifest_files": self.manifest_files,
            "manifest_bytes": self.manifest_bytes,
            "transient_files": self.transient_files,
            "transient_bytes": self.transient_bytes,
            "removed_files": self.removed_files,
            "removed_bytes": self.removed_bytes,
            "already_missing_files": self.already_missing_files,
            "already_missing_bytes": self.already_missing_bytes,
            "retained_files": self.retained_files,
            "retained_bytes": self.retained_bytes,
            "root_bytes_before": self.root_bytes_before,
            "root_bytes_after": self.root_bytes_after,
            "freed_bytes": self.freed_bytes,
        }


class LocalArtifactStore:
    """Write deterministic sidecar artifacts and return portable references."""

    def __init__(
        self,
        root: Path | str,
        *,
        uri_prefix: str = "artifacts",
        manifest_name: str = "artifact-manifest.jsonl",
        metadata: Mapping[str, object] | None = None,
        manifest_lock: LockType | None = None,
    ) -> None:
        """Create a store rooted at one local directory."""

        self.root = Path(root)
        self.uri_prefix = uri_prefix.rstrip("/")
        if not self.uri_prefix:
            raise ValueError("uri_prefix must not be empty")
        validate_path_segment(manifest_name, "manifest_name")
        self.manifest_name = manifest_name
        self._manifest_lock = manifest_lock or Lock()
        normalized_metadata = normalize_json(metadata or {})
        if not isinstance(normalized_metadata, dict):
            raise TypeError("store metadata must be a JSON object")
        self.metadata = normalized_metadata
        self._manifest_entries: dict[str, dict[str, object]] = {}
        self._manifest_offset = 0
        self._manifest_identity: tuple[int, int] | None = None
        self._scope_persistence_policy: str | None = None
        self._persistent_scope_predicate: Callable[[str], bool] | None = None

    def to_dict(self) -> dict[str, object]:
        """Return portable artifact-store policy for build identity."""

        return {
            "uri_prefix": self.uri_prefix,
            "manifest_name": self.manifest_name,
            "persistence": "local_write_once_atomic_files",
            "metadata": normalize_json(self.metadata),
        }

    def put_bytes(
        self,
        artifact_id: str,
        payload: bytes,
        *,
        artifact_type: str,
        suffix: str,
        metadata: Mapping[str, object] | None = None,
        retention_class: str | None = None,
    ) -> ArtifactRef:
        """Persist bytes as one artifact file."""

        if not isinstance(payload, bytes):
            raise TypeError("payload must be bytes")
        path = self._artifact_path(artifact_id, suffix)
        return self._put_bytes_at_path(
            artifact_id,
            payload,
            path=path,
            artifact_type=artifact_type,
            metadata=metadata,
            retention_class=retention_class,
        )

    def scoped(self, scope_id: str) -> ScopedArtifactStore:
        """Return a writer that groups artifacts under one safe directory."""

        return ScopedArtifactStore(self, scope_id)

    def configure_scope_persistence(
        self,
        *,
        policy: str,
        predicate: Callable[[str], bool],
    ) -> None:
        """Persist only scopes selected by one immutable runtime policy."""

        if not isinstance(policy, str) or not policy:
            raise ValueError("scope persistence policy must be a non-empty string")
        if not callable(predicate):
            raise TypeError("scope persistence predicate must be callable")
        if self._scope_persistence_policy is not None:
            if self._scope_persistence_policy != policy:
                raise RuntimeError(
                    "artifact store already has a different scope persistence policy"
                )
            return
        self._scope_persistence_policy = policy
        self._persistent_scope_predicate = predicate

    def _put_bytes_at_path(
        self,
        artifact_id: str,
        payload: bytes,
        *,
        path: Path,
        artifact_type: str,
        metadata: Mapping[str, object] | None,
        retention_class: str | None,
    ) -> ArtifactRef:
        """Persist bytes at a validated store-owned path."""

        _validate_retention_class(retention_class)
        with self._manifest_lock, _store_file_lock(self.root):
            persist_manifest_entry = self._should_persist_manifest_entry(path)
            payload_sha256 = _write_bytes_once(path, payload)
            artifact = self._reference(
                artifact_id=artifact_id,
                artifact_type=artifact_type,
                path=path,
                relative_path=path.relative_to(self.root),
                metadata=metadata,
                sha256=payload_sha256,
            )
            if persist_manifest_entry:
                self._record_manifest_entry_locked(
                    artifact,
                    path,
                    retention_class=retention_class,
                )
            return artifact

    def _should_persist_manifest_entry(self, path: Path) -> bool:
        """Return whether one scoped file belongs to long-lived audit storage."""

        predicate = self._persistent_scope_predicate
        if predicate is None:
            return True
        relative_path = path.relative_to(self.root).as_posix()
        scope_id = _entry_scope(relative_path)
        return scope_id is None or predicate(scope_id)

    def put_json(
        self,
        artifact_id: str,
        payload: object,
        *,
        artifact_type: str = "application/json",
        metadata: Mapping[str, object] | None = None,
        retention_class: str | None = None,
    ) -> ArtifactRef:
        """Persist a deterministic JSON artifact."""

        return self.put_bytes(
            artifact_id,
            canonical_json_bytes(payload),
            artifact_type=artifact_type,
            suffix=".json",
            metadata=metadata,
            retention_class=retention_class,
        )

    def put_bundle_file(
        self,
        bundle_id: str,
        file_name: str,
        payload: bytes,
        *,
        artifact_type: str,
        metadata: Mapping[str, object] | None = None,
        retention_class: str | None = None,
    ) -> ArtifactRef:
        """Persist one file inside a named artifact bundle."""

        if not isinstance(payload, bytes):
            raise TypeError("payload must be bytes")
        validate_path_segment(bundle_id, "bundle_id")
        validate_path_segment(file_name, "file_name")
        path = self.root / bundle_id / file_name
        return self._put_bytes_at_path(
            bundle_id,
            payload,
            path=path,
            artifact_type=artifact_type,
            metadata=metadata,
            retention_class=retention_class,
        )

    def put_pil_image(
        self,
        artifact_id: str,
        image: Image.Image,
        *,
        image_format: str = "PNG",
        artifact_type: str = "image/png",
        suffix: str = ".png",
        metadata: Mapping[str, object] | None = None,
        retention_class: str | None = None,
    ) -> ArtifactRef:
        """Persist a PIL image artifact through an in-memory encoded payload."""

        buffer = BytesIO()
        image.save(buffer, format=image_format)
        return self.put_bytes(
            artifact_id,
            buffer.getvalue(),
            artifact_type=artifact_type,
            suffix=suffix,
            metadata=metadata,
            retention_class=retention_class,
        )

    def path_for(self, artifact: ArtifactRef) -> Path:
        """Resolve an artifact previously written by this store."""

        prefix = f"{self.uri_prefix}/"
        if not artifact.uri.startswith(prefix):
            raise ValueError("artifact URI does not belong to this store")
        return self.root / _safe_relative_artifact_path(artifact.uri[len(prefix) :])

    def bundle_path(self, bundle_id: str) -> Path:
        """Return the safe local directory path for a named artifact bundle."""

        validate_path_segment(bundle_id, "bundle_id")
        return self.root / bundle_id

    def remove_transient_scope(self, scope_id: str) -> ArtifactPruneResult:
        """Delete one scope's recomputable artifacts after its durable checkpoint."""

        validate_path_segment(scope_id, "scope_id")
        if self.root.is_symlink():
            raise ArtifactConflictError("artifact root must not be a symlink")
        if not self.root.exists():
            return ArtifactPruneResult()
        with self._manifest_lock, _store_file_lock(self.root):
            manifest_path = self.root / self.manifest_name
            self._refresh_manifest_entries(manifest_path)
            selected = tuple(
                (relative_path, entry)
                for relative_path, entry in self._manifest_entries.items()
                if _entry_scope(relative_path) == scope_id
                and _entry_retention_class(entry)
                == TRANSIENT_RECOMPUTABLE_RETENTION_CLASS
            )
            return self._remove_manifest_entries(selected)

    def reset_scope(self, scope_id: str) -> ArtifactPruneResult:
        """Remove artifacts left by an uncheckpointed record before recomputation."""

        validate_path_segment(scope_id, "scope_id")
        if self.root.is_symlink():
            raise ArtifactConflictError("artifact root must not be a symlink")
        if not self.root.exists():
            return ArtifactPruneResult()

        with self._manifest_lock, _store_file_lock(self.root):
            manifest_path = self.root / self.manifest_name
            self._refresh_manifest_entries(manifest_path)
            selected = tuple(
                (relative_path, entry)
                for relative_path, entry in self._manifest_entries.items()
                if _entry_scope(relative_path) == scope_id
            )
            retained = tuple(
                (relative_path, entry)
                for relative_path, entry in self._manifest_entries.items()
                if _entry_scope(relative_path) != scope_id
            )
            if not selected:
                removed_files, removed_bytes = _remove_scope_tree(
                    self.root / scope_id,
                    artifact_root=self.root,
                )
                return ArtifactPruneResult(
                    removed_files=removed_files,
                    removed_bytes=removed_bytes,
                    freed_bytes=removed_bytes,
                )

            root_bytes_before = _tree_file_bytes(self.root)
            removed_files, removed_bytes = _remove_scope_tree(
                self.root / scope_id,
                artifact_root=self.root,
            )

            _rewrite_manifest(
                manifest_path,
                tuple(entry for _, entry in retained),
            )
            self._manifest_entries = dict(retained)
            self._track_manifest(manifest_path)
            root_bytes_after = _tree_file_bytes(self.root)
            return ArtifactPruneResult(
                manifest_files=len(selected),
                manifest_bytes=sum(_entry_byte_size(entry) for _, entry in selected),
                removed_files=removed_files,
                removed_bytes=removed_bytes,
                root_bytes_before=root_bytes_before,
                root_bytes_after=root_bytes_after,
                freed_bytes=root_bytes_before - root_bytes_after,
            )

    def finalize_retention(
        self,
        *,
        retained_scope_ids: Set[str] | None,
    ) -> ArtifactPruneResult:
        """Apply final retention and atomically compact the historical manifest.

        ``None`` retains every non-transient artifact. An explicit set retains
        only artifacts scoped by those record IDs; an empty set removes every
        manifest-owned artifact.
        """

        if retained_scope_ids is not None:
            for scope_id in retained_scope_ids:
                validate_path_segment(scope_id, "retained_scope_ids entry")
        if self.root.is_symlink():
            raise ArtifactConflictError("artifact root must not be a symlink")
        if not self.root.exists():
            return ArtifactPruneResult()

        with self._manifest_lock, _store_file_lock(self.root):
            manifest_path = self.root / self.manifest_name
            self._refresh_manifest_entries(manifest_path)
            entries = tuple(self._manifest_entries.items())
            _validate_manifest_owned_tree(
                self.root,
                manifest_name=self.manifest_name,
                entries=entries,
            )
            root_bytes_before = _tree_file_bytes(self.root)

            retained: list[tuple[str, dict[str, object]]] = []
            removed: list[tuple[str, dict[str, object]]] = []
            transient_files = 0
            transient_bytes = 0
            for relative_path, entry in entries:
                retention_class = _entry_retention_class(entry)
                if retention_class == TRANSIENT_RECOMPUTABLE_RETENTION_CLASS:
                    transient_files += 1
                    transient_bytes += _entry_byte_size(entry)
                    removed.append((relative_path, entry))
                    continue

                scope_id = _entry_scope(relative_path)
                should_retain = retained_scope_ids is None or (
                    scope_id is not None and scope_id in retained_scope_ids
                )
                if should_retain:
                    _require_retained_artifact(self.root, relative_path, entry)
                    retained.append((relative_path, entry))
                else:
                    removed.append((relative_path, entry))

            removed_result = self._remove_manifest_entries(removed)
            _rewrite_manifest(manifest_path, tuple(entry for _, entry in retained))
            self._manifest_entries = dict(retained)
            self._track_manifest(manifest_path)
            _remove_empty_artifact_directories(self.root)
            root_bytes_after = _tree_file_bytes(self.root)

            return ArtifactPruneResult(
                manifest_files=len(entries),
                manifest_bytes=sum(_entry_byte_size(entry) for _, entry in entries),
                transient_files=transient_files,
                transient_bytes=transient_bytes,
                removed_files=removed_result.removed_files,
                removed_bytes=removed_result.removed_bytes,
                already_missing_files=removed_result.already_missing_files,
                already_missing_bytes=removed_result.already_missing_bytes,
                retained_files=len(retained),
                retained_bytes=sum(_entry_byte_size(entry) for _, entry in retained),
                root_bytes_before=root_bytes_before,
                root_bytes_after=root_bytes_after,
                freed_bytes=root_bytes_before - root_bytes_after,
            )

    def _remove_manifest_entries(
        self,
        entries: tuple[tuple[str, dict[str, object]], ...],
    ) -> ArtifactPruneResult:
        """Remove validated manifest-owned files without rewriting history."""

        _validate_removable_manifest_entries(self.root, entries)
        removed_files = 0
        removed_bytes = 0
        already_missing_files = 0
        already_missing_bytes = 0
        changed_directories: set[Path] = set()
        for relative_path, entry in entries:
            byte_size = _entry_byte_size(entry)
            path = self.root / _safe_relative_artifact_path(relative_path)
            if not path.exists():
                already_missing_files += 1
                already_missing_bytes += byte_size
                continue
            path.unlink()
            removed_files += 1
            removed_bytes += byte_size
            changed_directories.add(path.parent)
        for directory in sorted(changed_directories, key=lambda path: len(path.parts)):
            fsync_directory(directory)
        return ArtifactPruneResult(
            removed_files=removed_files,
            removed_bytes=removed_bytes,
            already_missing_files=already_missing_files,
            already_missing_bytes=already_missing_bytes,
        )

    def _artifact_path(self, artifact_id: str, suffix: str) -> Path:
        """Return the safe filesystem path for an artifact id and suffix."""

        validate_path_segment(artifact_id, "artifact_id")
        if not suffix.startswith(".") or "/" in suffix or "\\" in suffix:
            raise ValueError("suffix must be one file extension path segment")
        return self.root / f"{artifact_id}{suffix}"

    def _reference(
        self,
        *,
        artifact_id: str,
        artifact_type: str,
        path: Path,
        relative_path: Path | None = None,
        metadata: Mapping[str, object] | None,
        sha256: str | None = None,
    ) -> ArtifactRef:
        """Build an artifact reference from a written file."""

        merged_metadata = dict(self.metadata)
        merged_metadata.update(normalize_json(metadata or {}))
        uri_path = relative_path or Path(path.name)
        return ArtifactRef(
            artifact_id=artifact_id,
            artifact_type=artifact_type,
            uri=f"{self.uri_prefix}/{uri_path.as_posix()}",
            sha256=sha256 or file_sha256(path),
            metadata=merged_metadata,
        )

    def _record_manifest_entry_locked(
        self,
        artifact: ArtifactRef,
        path: Path,
        *,
        retention_class: str | None,
    ) -> None:
        """Append one new manifest entry while both store locks are held."""

        manifest_path = self.root / self.manifest_name
        relative_path = path.resolve().relative_to(self.root.resolve())
        entry = {
            "artifact": artifact.to_dict(),
            "relative_path": relative_path.as_posix(),
            "byte_size": path.stat().st_size,
        }
        if retention_class is not None:
            entry[ARTIFACT_RETENTION_CLASS_KEY] = retention_class
        self._refresh_manifest_entries(manifest_path)
        existing = self._manifest_entries.get(relative_path.as_posix())
        if existing is not None:
            if existing != entry:
                raise ArtifactConflictError(
                    "artifact manifest path already has different identity: "
                    f"{relative_path.as_posix()}"
                )
            return
        payload = canonical_json_bytes(entry)
        _append_bytes_durable(manifest_path, payload)
        self._manifest_entries[relative_path.as_posix()] = entry
        self._track_manifest(manifest_path)

    def _refresh_manifest_entries(self, manifest_path: Path) -> None:
        """Read only manifest bytes appended since this store last observed it."""

        if not manifest_path.exists():
            if self._manifest_offset != 0:
                raise ArtifactConflictError(
                    "artifact manifest disappeared after it was observed"
                )
            return
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ArtifactConflictError(
                f"artifact manifest must be a regular file: {manifest_path}"
            )
        manifest_stat = manifest_path.stat()
        manifest_identity = (manifest_stat.st_dev, manifest_stat.st_ino)
        if (
            self._manifest_identity is not None
            and manifest_identity != self._manifest_identity
        ):
            self._manifest_entries = {}
            self._manifest_offset = 0
        manifest_size = manifest_stat.st_size
        if manifest_size < self._manifest_offset:
            raise ArtifactConflictError("artifact manifest was truncated")
        with manifest_path.open("rb") as file:
            file.seek(self._manifest_offset)
            while raw_line := file.readline():
                if not raw_line.endswith(b"\n"):
                    raise ArtifactConflictError(
                        "artifact manifest contains an incomplete JSONL entry"
                    )
                try:
                    value = json.loads(raw_line)
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    raise ArtifactConflictError(
                        "artifact manifest contains invalid JSON"
                    ) from error
                if not isinstance(value, dict):
                    raise ArtifactConflictError(
                        "artifact manifest entry must be a JSON object"
                    )
                relative_path = value.get("relative_path")
                if not isinstance(relative_path, str) or not relative_path:
                    raise ArtifactConflictError(
                        "artifact manifest entry requires relative_path"
                    )
                previous = self._manifest_entries.get(relative_path)
                if previous is not None and previous != value:
                    raise ArtifactConflictError(
                        "artifact manifest contains conflicting entries for "
                        f"{relative_path}"
                    )
                self._manifest_entries[relative_path] = value
            self._manifest_offset = file.tell()
        self._manifest_identity = manifest_identity

    def _track_manifest(self, manifest_path: Path) -> None:
        """Track one manifest after this store atomically appends or rewrites it."""

        manifest_stat = manifest_path.stat()
        self._manifest_offset = manifest_stat.st_size
        self._manifest_identity = (manifest_stat.st_dev, manifest_stat.st_ino)


class ScopedArtifactStore:
    """Write globally identified artifacts inside one local scope directory."""

    def __init__(self, store: LocalArtifactStore, scope_id: str) -> None:
        """Bind one validated path segment as the artifact scope."""

        validate_path_segment(scope_id, "scope_id")
        self._store = store
        self.scope_id = scope_id

    def put_bytes(
        self,
        artifact_name: str,
        payload: bytes,
        *,
        artifact_type: str,
        suffix: str,
        metadata: Mapping[str, object] | None = None,
        retention_class: str | None = None,
    ) -> ArtifactRef:
        """Persist bytes under this scope with a globally unique artifact id."""

        if not isinstance(payload, bytes):
            raise TypeError("payload must be bytes")
        path = self._artifact_path(artifact_name, suffix)
        return self._store._put_bytes_at_path(
            self._artifact_id(artifact_name),
            payload,
            path=path,
            artifact_type=artifact_type,
            metadata=metadata,
            retention_class=retention_class,
        )

    def put_json(
        self,
        artifact_name: str,
        payload: object,
        *,
        artifact_type: str = "application/json",
        metadata: Mapping[str, object] | None = None,
        retention_class: str | None = None,
    ) -> ArtifactRef:
        """Persist deterministic JSON bytes under this scope."""

        return self.put_bytes(
            artifact_name,
            canonical_json_bytes(payload),
            artifact_type=artifact_type,
            suffix=".json",
            metadata=metadata,
            retention_class=retention_class,
        )

    def put_bundle_file(
        self,
        bundle_name: str,
        file_name: str,
        payload: bytes,
        *,
        artifact_type: str,
        metadata: Mapping[str, object] | None = None,
        retention_class: str | None = None,
    ) -> ArtifactRef:
        """Persist one file in a bundle nested under this scope."""

        if not isinstance(payload, bytes):
            raise TypeError("payload must be bytes")
        validate_path_segment(bundle_name, "bundle_name")
        validate_path_segment(file_name, "file_name")
        path = self._store.root / self.scope_id / bundle_name / file_name
        return self._store._put_bytes_at_path(
            self._artifact_id(bundle_name),
            payload,
            path=path,
            artifact_type=artifact_type,
            metadata=metadata,
            retention_class=retention_class,
        )

    def put_pil_image(
        self,
        artifact_name: str,
        image: Image.Image,
        *,
        image_format: str = "PNG",
        artifact_type: str = "image/png",
        suffix: str = ".png",
        metadata: Mapping[str, object] | None = None,
        retention_class: str | None = None,
    ) -> ArtifactRef:
        """Persist a PIL image under this scope."""

        buffer = BytesIO()
        image.save(buffer, format=image_format)
        return self.put_bytes(
            artifact_name,
            buffer.getvalue(),
            artifact_type=artifact_type,
            suffix=suffix,
            metadata=metadata,
            retention_class=retention_class,
        )

    def path_for(self, artifact: ArtifactRef) -> Path:
        """Resolve an artifact through the owning local store."""

        return self._store.path_for(artifact)

    def _artifact_id(self, artifact_name: str) -> str:
        """Return the globally unique id for one scoped artifact name."""

        validate_path_segment(artifact_name, "artifact_name")
        return f"{self.scope_id}-{artifact_name}"

    def _artifact_path(self, artifact_name: str, suffix: str) -> Path:
        """Return the safe local path for one scoped artifact."""

        validate_path_segment(artifact_name, "artifact_name")
        if not suffix.startswith(".") or "/" in suffix or "\\" in suffix:
            raise ValueError("suffix must be one file extension path segment")
        return self._store.root / self.scope_id / f"{artifact_name}{suffix}"


def _safe_relative_artifact_path(value: str) -> Path:
    """Return a safe store-relative path from one artifact URI suffix."""

    path = Path(value)
    if path.is_absolute():
        raise ValueError("artifact URI path must be relative")
    if not path.parts:
        raise ValueError("artifact URI path must not be empty")
    for part in path.parts:
        validate_path_segment(part, "artifact URI path segment")
    return path


def _entry_byte_size(entry: Mapping[str, object]) -> int:
    """Return one non-negative manifest byte size."""

    value = entry.get("byte_size")
    if type(value) is not int or value < 0:
        raise ArtifactConflictError("artifact manifest entry has invalid byte_size")
    return value


def _validate_retention_class(value: str | None) -> None:
    """Validate an optional storage-only lifecycle classification."""

    if value is not None and (not isinstance(value, str) or not value):
        raise ValueError("retention_class must be a non-empty string")


def _entry_retention_class(entry: Mapping[str, object]) -> str | None:
    """Return one optional artifact retention class from manifest metadata."""

    direct = entry.get(ARTIFACT_RETENTION_CLASS_KEY)
    if direct is not None:
        if not isinstance(direct, str) or not direct:
            raise ArtifactConflictError("artifact retention class must be a string")
        return direct
    artifact = entry.get("artifact")
    if not isinstance(artifact, Mapping):
        raise ArtifactConflictError("artifact manifest entry requires artifact")
    metadata = artifact.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ArtifactConflictError("artifact manifest metadata must be an object")
    value = metadata.get(ARTIFACT_RETENTION_CLASS_KEY)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ArtifactConflictError("artifact retention class must be a string")
    return value


def _entry_scope(relative_path: str) -> str | None:
    """Return the record scope of one nested artifact manifest path."""

    path = _safe_relative_artifact_path(relative_path)
    if len(path.parts) < 2:
        return None
    return path.parts[0]


def _validate_manifest_file(path: Path, *, byte_size: int) -> None:
    """Require one manifest-owned artifact to remain a matching regular file."""

    if path.is_symlink() or not path.is_file():
        raise ArtifactConflictError(f"artifact path must be a regular file: {path}")
    if path.stat().st_size != byte_size:
        raise ArtifactConflictError(f"artifact byte size changed: {path}")


def _validate_removable_manifest_entries(
    root: Path,
    entries: tuple[tuple[str, dict[str, object]], ...],
) -> None:
    """Validate every removal target before deleting the first file."""

    for relative_path, entry in entries:
        path = root / _safe_relative_artifact_path(relative_path)
        if not path.exists():
            if path.is_symlink():
                raise ArtifactConflictError(
                    f"artifact path must not be a broken symlink: {path}"
                )
            continue
        _validate_manifest_file(path, byte_size=_entry_byte_size(entry))


def _require_retained_artifact(
    root: Path,
    relative_path: str,
    entry: Mapping[str, object],
) -> None:
    """Require one artifact selected for retention to exist unchanged."""

    path = root / _safe_relative_artifact_path(relative_path)
    if not path.exists():
        raise ArtifactConflictError(f"retained artifact is missing: {path}")
    _validate_manifest_file(path, byte_size=_entry_byte_size(entry))


def _validate_manifest_owned_tree(
    root: Path,
    *,
    manifest_name: str,
    entries: tuple[tuple[str, dict[str, object]], ...],
) -> None:
    """Reject unmanaged files before a destructive final retention pass."""

    managed = {relative_path for relative_path, _ in entries}
    allowed_root_files = {manifest_name, _STORE_LOCK_NAME}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ArtifactConflictError(f"artifact root contains a symlink: {path}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ArtifactConflictError(
                f"artifact root contains a non-regular file: {path}"
            )
        relative_path = path.relative_to(root).as_posix()
        if relative_path in allowed_root_files or relative_path in managed:
            continue
        raise ArtifactConflictError(
            f"artifact root contains an unmanaged file: {relative_path}"
        )


def _rewrite_manifest(path: Path, entries: tuple[Mapping[str, object], ...]) -> None:
    """Atomically replace one manifest with retained canonical entries."""

    payload = b"".join(canonical_json_bytes(entry) for entry in entries)
    _write_bytes_atomic(path, payload)


def _remove_empty_artifact_directories(root: Path) -> None:
    """Remove empty record and bundle directories after final retention."""

    directories = sorted(
        (path for path in root.rglob("*") if path.is_dir() and not path.is_symlink()),
        key=lambda path: len(path.parts),
        reverse=True,
    )
    changed_parents: set[Path] = set()
    for directory in directories:
        try:
            directory.rmdir()
        except OSError:
            continue
        changed_parents.add(directory.parent)
    for parent in sorted(changed_parents, key=lambda path: len(path.parts)):
        fsync_directory(parent)


def _remove_scope_tree(scope: Path, *, artifact_root: Path) -> tuple[int, int]:
    """Remove one validated record-owned tree, including crash-orphaned files."""

    if scope.is_symlink():
        raise ArtifactConflictError(f"artifact scope must not be a symlink: {scope}")
    if not scope.exists():
        return 0, 0
    if not scope.is_dir():
        raise ArtifactConflictError(f"artifact scope must be a directory: {scope}")

    files: list[Path] = []
    directories: list[Path] = []
    for path in scope.rglob("*"):
        if path.is_symlink():
            raise ArtifactConflictError(f"artifact scope contains a symlink: {path}")
        if path.is_dir():
            directories.append(path)
            continue
        if not path.is_file():
            raise ArtifactConflictError(
                f"artifact scope contains a non-regular file: {path}"
            )
        files.append(path)

    removed_bytes = sum(path.stat().st_size for path in files)
    for path in files:
        path.unlink()
    for directory in sorted(
        directories,
        key=lambda path: len(path.parts),
        reverse=True,
    ):
        directory.rmdir()
    scope.rmdir()
    fsync_directory(artifact_root)
    return len(files), removed_bytes


def _tree_file_bytes(root: Path) -> int:
    """Return bytes occupied by regular files in one validated artifact tree."""

    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


@contextmanager
def _store_file_lock(root: Path) -> Iterator[None]:
    """Serialize cooperating processes that share one artifact root."""

    directory = durable_mkdir_parents(root)
    lock_path = directory / _STORE_LOCK_NAME
    with lock_path.open("a+b") as lock_file:
        _lock_file(lock_file)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _lock_file(file: BinaryIO) -> None:
    """Acquire one blocking advisory filesystem lock."""

    fcntl.flock(file.fileno(), fcntl.LOCK_EX)


def _write_bytes_once(path: Path, payload: bytes) -> str:
    """Write immutable bytes and return their already-computed SHA-256 digest."""

    expected = hashlib.sha256(payload).hexdigest()
    if path.is_symlink():
        raise ArtifactConflictError(f"artifact path must not be a symlink: {path}")
    if path.exists():
        if not path.is_file():
            raise ArtifactConflictError(f"artifact path must be a regular file: {path}")
        actual = file_sha256(path)
        if actual != expected or path.stat().st_size != len(payload):
            raise ArtifactConflictError(
                f"artifact path already contains different bytes: {path}"
            )
        return expected
    _write_bytes_atomic(path, payload)
    return expected


def _append_bytes_durable(path: Path, payload: bytes) -> None:
    """Append one complete JSONL entry and fsync it without rewriting history."""

    if not isinstance(payload, bytes):
        raise TypeError("payload must be bytes")
    if not payload.endswith(b"\n"):
        raise ValueError("append payload must end with a newline")
    root = durable_mkdir_parents(path.parent)
    target = root / path.name
    created = not target.exists()
    if target.is_symlink() or (target.exists() and not target.is_file()):
        raise ArtifactConflictError(f"append target must be a regular file: {target}")
    with target.open("ab") as file:
        file.write(payload)
        file.flush()
        os.fsync(file.fileno())
    if created:
        fsync_directory(root)


def _write_bytes_atomic(path: Path, payload: bytes) -> None:
    """Write payload bytes through fsync + same-directory atomic rename."""

    if not isinstance(payload, bytes):
        raise TypeError("payload must be bytes")
    root = durable_mkdir_parents(path.parent)
    target = root / path.name
    temporary = root / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("wb") as file:
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(target)
        fsync_directory(root)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise
