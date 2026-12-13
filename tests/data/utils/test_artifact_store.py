from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image

import data.utils.artifact_store as artifact_store_module
from data.utils.artifact_store import (
    ARTIFACT_RETENTION_CLASS_KEY,
    TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
    ArtifactConflictError,
    LocalArtifactStore,
)


def test_put_bytes_writes_file_and_returns_digest(tmp_path) -> None:
    store = LocalArtifactStore(
        tmp_path,
        uri_prefix="sidecars",
        metadata={"provider": "unit-test"},
    )

    artifact = store.put_bytes(
        "payload",
        b"payload",
        artifact_type="application/octet-stream",
        suffix=".bin",
        metadata={"attempt": 1},
    )

    assert (tmp_path / "payload.bin").read_bytes() == b"payload"
    assert artifact.artifact_id == "payload"
    assert artifact.artifact_type == "application/octet-stream"
    assert artifact.uri == "sidecars/payload.bin"
    assert (
        artifact.sha256
        == "239f59ed55e737c77147cf55ad0c1b030b6d7ee748a7426952f9b852d5a935e5"
    )
    assert artifact.metadata["provider"] == "unit-test"
    assert artifact.metadata["attempt"] == 1


def test_new_artifact_reuses_in_memory_payload_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not read a just-written artifact back only to calculate its digest."""

    def unexpected_file_hash(path: Path) -> str:
        raise AssertionError(f"unexpected file hash: {path}")

    monkeypatch.setattr(artifact_store_module, "file_sha256", unexpected_file_hash)
    artifact = LocalArtifactStore(tmp_path).put_bytes(
        "payload",
        b"payload",
        artifact_type="application/octet-stream",
        suffix=".bin",
    )

    assert artifact.sha256 == hashlib.sha256(b"payload").hexdigest()


def test_put_json_uses_canonical_json_bytes(tmp_path) -> None:
    store = LocalArtifactStore(tmp_path)

    artifact = store.put_json("metadata", {"b": 2, "a": 1})

    assert artifact.uri == "artifacts/metadata.json"
    assert (tmp_path / "metadata.json").read_text() == '{"a":1,"b":2}\n'
    assert json.loads((tmp_path / "metadata.json").read_text()) == {"a": 1, "b": 2}


def test_store_records_manifest_entries_for_written_artifacts(tmp_path) -> None:
    """Keep durable artifact references auditable outside WDS media."""

    store = LocalArtifactStore(tmp_path, metadata={"build_id": "unit"})

    first = store.put_bytes(
        "payload",
        b"payload",
        artifact_type="application/octet-stream",
        suffix=".bin",
    )
    second = store.put_json("metadata", {"ok": True})

    entries = [
        json.loads(line)
        for line in (tmp_path / "artifact-manifest.jsonl").read_text().splitlines()
    ]
    assert [entry["artifact"]["artifact_id"] for entry in entries] == [
        first.artifact_id,
        second.artifact_id,
    ]
    assert entries[0]["artifact"]["sha256"] == first.sha256
    assert entries[0]["artifact"]["metadata"]["build_id"] == "unit"
    assert entries[0]["relative_path"] == "payload.bin"
    assert entries[0]["byte_size"] == len(b"payload")


def test_store_accepts_identical_write_without_duplicate_manifest(tmp_path) -> None:
    """Treat an identical path, payload, and identity as idempotent success."""

    store = LocalArtifactStore(tmp_path)

    first = store.put_bytes(
        "payload",
        b"same",
        artifact_type="application/octet-stream",
        suffix=".bin",
        metadata={"attempt": 1},
    )
    second = store.put_bytes(
        "payload",
        b"same",
        artifact_type="application/octet-stream",
        suffix=".bin",
        metadata={"attempt": 1},
    )

    assert second == first
    assert len((tmp_path / "artifact-manifest.jsonl").read_text().splitlines()) == 1


def test_store_rejects_different_bytes_at_existing_path(tmp_path) -> None:
    """Never replace immutable artifact bytes during resume or rerun."""

    store = LocalArtifactStore(tmp_path)
    store.put_bytes(
        "payload",
        b"first",
        artifact_type="application/octet-stream",
        suffix=".bin",
    )

    with pytest.raises(ArtifactConflictError, match="different bytes"):
        store.put_bytes(
            "payload",
            b"second",
            artifact_type="application/octet-stream",
            suffix=".bin",
        )

    assert (tmp_path / "payload.bin").read_bytes() == b"first"


def test_store_rejects_different_identity_for_identical_bytes(tmp_path) -> None:
    """Reject ambiguous metadata reuse even when physical bytes match."""

    store = LocalArtifactStore(tmp_path)
    store.put_bytes(
        "payload",
        b"same",
        artifact_type="application/octet-stream",
        suffix=".bin",
        metadata={"attempt": 1},
    )

    with pytest.raises(ArtifactConflictError, match="different identity"):
        store.put_bytes(
            "payload",
            b"same",
            artifact_type="application/octet-stream",
            suffix=".bin",
            metadata={"attempt": 2},
        )


def test_independent_store_instances_refresh_shared_manifest(tmp_path) -> None:
    """Coordinate idempotent writes across store instances sharing one root."""

    first_store = LocalArtifactStore(tmp_path)
    second_store = LocalArtifactStore(tmp_path)

    first = first_store.put_json("result", {"ok": True})
    second = second_store.put_json("result", {"ok": True})

    assert second == first
    assert len((tmp_path / "artifact-manifest.jsonl").read_text().splitlines()) == 1


def test_store_preserves_manifest_entries_under_concurrent_writes(tmp_path) -> None:
    """Serialize shared manifest updates across concurrent record workers."""

    store = LocalArtifactStore(tmp_path)

    def write(index: int) -> str:
        """Persist one uniquely named artifact through the shared store."""

        artifact = store.scoped(f"record-{index:02d}").put_json(
            "result",
            {"index": index},
        )
        return artifact.artifact_id

    with ThreadPoolExecutor(max_workers=8) as executor:
        artifact_ids = tuple(executor.map(write, range(32)))

    entries = [
        json.loads(line)
        for line in (tmp_path / "artifact-manifest.jsonl").read_text().splitlines()
    ]
    assert len(entries) == len(artifact_ids)
    assert {entry["artifact"]["artifact_id"] for entry in entries} == set(artifact_ids)


def test_store_identity_omits_runtime_root(tmp_path) -> None:
    """Keep build identity independent from local output directories."""

    first = LocalArtifactStore(tmp_path / "a", metadata={"purpose": "debug"})
    second = LocalArtifactStore(tmp_path / "b", metadata={"purpose": "debug"})

    assert first.to_dict() == second.to_dict()
    assert "root" not in first.to_dict()


def test_put_bundle_file_writes_nested_manifest(tmp_path) -> None:
    store = LocalArtifactStore(tmp_path)

    artifact = store.put_bundle_file(
        "bundle",
        "manifest.json",
        b"{}",
        artifact_type="application/vnd.test.bundle+json",
    )

    assert artifact.artifact_id == "bundle"
    assert artifact.uri == "artifacts/bundle/manifest.json"
    assert store.path_for(artifact) == tmp_path / "bundle" / "manifest.json"
    assert store.path_for(artifact).read_bytes() == b"{}"


def test_put_pil_image_writes_image_payload(tmp_path) -> None:
    store = LocalArtifactStore(tmp_path)
    image = Image.new("RGB", (2, 1), (255, 0, 0))

    artifact = store.put_pil_image("render", image)

    assert artifact.artifact_type == "image/png"
    assert artifact.uri == "artifacts/render.png"
    with Image.open(tmp_path / "render.png") as loaded:
        assert loaded.size == (2, 1)
        assert loaded.getpixel((0, 0)) == (255, 0, 0)


def test_scoped_store_groups_files_and_keeps_global_artifact_ids(tmp_path) -> None:
    """Group one record's files without weakening artifact identity."""

    store = LocalArtifactStore(tmp_path)
    scoped = store.scoped("sample")

    image = scoped.put_pil_image(
        "fusion-0001",
        Image.new("RGB", (2, 1), (255, 0, 0)),
    )
    bundle = scoped.put_bundle_file(
        "vggt-reconstruction",
        "manifest.json",
        b"{}",
        artifact_type="application/json",
    )

    assert image.artifact_id == "sample-fusion-0001"
    assert image.uri == "artifacts/sample/fusion-0001.png"
    assert store.path_for(image) == tmp_path / "sample" / "fusion-0001.png"
    assert bundle.artifact_id == "sample-vggt-reconstruction"
    assert bundle.uri == "artifacts/sample/vggt-reconstruction/manifest.json"
    assert store.path_for(bundle).read_bytes() == b"{}"
    entries = [
        json.loads(line)
        for line in (tmp_path / "artifact-manifest.jsonl").read_text().splitlines()
    ]
    assert [entry["relative_path"] for entry in entries] == [
        "sample/fusion-0001.png",
        "sample/vggt-reconstruction/manifest.json",
    ]


def test_reset_scope_replaces_uncheckpointed_artifacts_and_manifest(tmp_path) -> None:
    """Clear one failed record scope while preserving unrelated artifacts."""

    first_store = LocalArtifactStore(tmp_path)
    first_store.scoped("failed").put_bytes(
        "result",
        b"stale",
        artifact_type="application/octet-stream",
        suffix=".bin",
    )
    first_store.scoped("kept").put_json("result", {"ok": True})
    orphan = tmp_path / "failed" / "crash-orphan.tmp"
    orphan.write_bytes(b"partial")
    second_store = LocalArtifactStore(tmp_path)
    second_store.scoped("observed").put_json("result", {"ok": True})

    result = first_store.reset_scope("failed")
    replacement = second_store.scoped("failed").put_bytes(
        "result",
        b"fresh",
        artifact_type="application/octet-stream",
        suffix=".bin",
    )

    assert result.manifest_files == 1
    assert result.removed_files == 2
    assert replacement.sha256 != hashlib.sha256(b"stale").hexdigest()
    assert (tmp_path / "failed" / "result.bin").read_bytes() == b"fresh"
    assert (tmp_path / "kept" / "result.json").is_file()
    assert (tmp_path / "observed" / "result.json").is_file()
    entries = [
        json.loads(line)
        for line in (tmp_path / "artifact-manifest.jsonl").read_text().splitlines()
    ]
    assert [entry["relative_path"] for entry in entries] == [
        "kept/result.json",
        "observed/result.json",
        "failed/result.bin",
    ]


def test_retention_class_is_manifest_only_metadata(tmp_path) -> None:
    """Keep storage lifecycle policy out of portable artifact references."""

    store = LocalArtifactStore(tmp_path)
    artifact = store.scoped("sample").put_json(
        "reconstruction",
        {"ok": True},
        metadata={"provider": "vggt"},
        retention_class=TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
    )

    entry = json.loads(
        (tmp_path / "artifact-manifest.jsonl").read_text().splitlines()[0]
    )
    assert artifact.metadata == {"provider": "vggt"}
    assert ARTIFACT_RETENTION_CLASS_KEY not in artifact.metadata
    assert entry[ARTIFACT_RETENTION_CLASS_KEY] == TRANSIENT_RECOMPUTABLE_RETENTION_CLASS


def test_remove_transient_scope_preserves_regular_artifacts(tmp_path) -> None:
    """Release only recomputable files owned by one completed record."""

    store = LocalArtifactStore(tmp_path)
    sample = store.scoped("sample")
    sample.put_json("result", {"accepted": True})
    sample.put_bytes(
        "dense-reconstruction",
        b"dense",
        artifact_type="application/octet-stream",
        suffix=".bin",
        retention_class=TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
    )
    store.scoped("other").put_bytes(
        "dense-reconstruction",
        b"other-dense",
        artifact_type="application/octet-stream",
        suffix=".bin",
        retention_class=TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
    )

    result = store.remove_transient_scope("sample")

    assert result.removed_files == 1
    assert result.removed_bytes == len(b"dense")
    assert (tmp_path / "sample" / "result.json").is_file()
    assert not (tmp_path / "sample" / "dense-reconstruction.bin").exists()
    assert (tmp_path / "other" / "dense-reconstruction.bin").is_file()
    assert len((tmp_path / "artifact-manifest.jsonl").read_text().splitlines()) == 3


def test_ephemeral_scope_is_readable_until_reset_without_entering_manifest(
    tmp_path: Path,
) -> None:
    """Keep a non-sampled runtime scope usable without publishing its inventory."""

    store = LocalArtifactStore(tmp_path)
    store.configure_scope_persistence(
        policy="test-sampled-v1",
        predicate=lambda scope_id: scope_id == "kept",
    )
    kept = store.scoped("kept").put_json("result", {"kept": True})
    ephemeral = store.scoped("ephemeral").put_json(
        "result",
        {"kept": False},
    )

    assert store.path_for(kept).is_file()
    assert store.path_for(ephemeral).is_file()
    entries = [
        json.loads(line)
        for line in (tmp_path / "artifact-manifest.jsonl").read_text().splitlines()
    ]
    assert [entry["relative_path"] for entry in entries] == ["kept/result.json"]

    result = store.reset_scope("ephemeral")

    assert result.removed_files == 1
    assert not (tmp_path / "ephemeral").exists()
    assert store.path_for(kept).is_file()
    assert len((tmp_path / "artifact-manifest.jsonl").read_text().splitlines()) == 1


def test_finalize_retention_compacts_manifest_to_selected_scopes(tmp_path) -> None:
    """Retain sampled ordinary artifacts and remove every transient artifact."""

    store = LocalArtifactStore(tmp_path)
    store.scoped("kept").put_json("result", {"kept": True})
    store.scoped("removed").put_json("result", {"kept": False})
    store.scoped("kept").put_bytes(
        "dense-reconstruction",
        b"dense",
        artifact_type="application/octet-stream",
        suffix=".bin",
        retention_class=TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
    )

    result = store.finalize_retention(retained_scope_ids={"kept"})

    assert result.manifest_files == 3
    assert result.transient_files == 1
    assert result.retained_files == 1
    assert result.removed_files == 2
    assert result.root_bytes_before > result.root_bytes_after
    assert result.freed_bytes == result.root_bytes_before - result.root_bytes_after
    assert (tmp_path / "kept" / "result.json").is_file()
    assert not (tmp_path / "kept" / "dense-reconstruction.bin").exists()
    assert not (tmp_path / "removed").exists()
    entries = [
        json.loads(line)
        for line in (tmp_path / "artifact-manifest.jsonl").read_text().splitlines()
    ]
    assert [entry["relative_path"] for entry in entries] == ["kept/result.json"]


def test_finalize_retention_rejects_unmanaged_files_before_deletion(tmp_path) -> None:
    """Fail closed when destructive cleanup cannot prove file ownership."""

    store = LocalArtifactStore(tmp_path)
    store.scoped("sample").put_json("result", {"ok": True})
    unmanaged = tmp_path / "sample" / "manual-note.txt"
    unmanaged.write_text("do not delete", encoding="utf-8")

    with pytest.raises(ArtifactConflictError, match="unmanaged file"):
        store.finalize_retention(retained_scope_ids=frozenset())

    assert (tmp_path / "sample" / "result.json").is_file()
    assert unmanaged.is_file()


@pytest.mark.parametrize(
    "artifact_id",
    ["", ".", "..", "nested/path", "nested\\path"],
)
def test_store_rejects_unsafe_artifact_ids(tmp_path, artifact_id: str) -> None:
    store = LocalArtifactStore(tmp_path)

    with pytest.raises(ValueError):
        store.put_bytes(
            artifact_id,
            b"payload",
            artifact_type="application/octet-stream",
            suffix=".bin",
        )


@pytest.mark.parametrize("suffix", ["", "png", "../png", ".bad/path"])
def test_store_rejects_unsafe_suffixes(tmp_path, suffix: str) -> None:
    store = LocalArtifactStore(tmp_path)

    with pytest.raises(ValueError):
        store.put_bytes(
            "payload",
            b"payload",
            artifact_type="application/octet-stream",
            suffix=suffix,
        )
