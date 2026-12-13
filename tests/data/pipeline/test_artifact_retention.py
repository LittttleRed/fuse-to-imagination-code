"""Artifact retention policy, safety boundary, and receipt contracts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import pytest

import data.pipeline.artifact_retention as retention_module
from data.pipeline.artifact_retention import (
    ArtifactRetentionConfig,
    ArtifactRetentionController,
    _retained_scope_ids,
    _sample_record_ids,
    _scope_is_sampled,
    create_artifact_retention_controller,
)
from data.pipeline.builder import PublishedDataset
from data.pipeline.record import ProcessedRecord, RecordItem
from data.utils.artifact_store import (
    TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
    ArtifactConflictError,
    LocalArtifactStore,
)


_CODE_REVISION = "0123456789abcdef0123456789abcdef01234567"
_DATASET_REVISION = "a" * 64


def _record(record_id: str) -> ProcessedRecord:
    """Build one minimal record whose ID is also its artifact scope."""

    return ProcessedRecord(
        subset="default",
        split="train",
        id=record_id,
        media=(),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )


class _TerminalTransform:
    """Minimal terminal transform exposing one runtime artifact store."""

    name = "terminal"
    artifact_retention_terminal = True

    def __init__(self, store: LocalArtifactStore) -> None:
        """Retain the store used by controller discovery."""

        self.store = store

    async def apply(
        self,
        records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Return records unchanged."""

        return records

    def build_config(self) -> Mapping[str, object]:
        """Return one deterministic transform identity."""

        return {"name": self.name}

    def artifact_stores(self) -> tuple[LocalArtifactStore, ...]:
        """Expose the transform's runtime artifact store."""

        return (self.store,)


class _NonTerminalTransform:
    """Minimal transform without a terminal artifact contract."""

    name = "non_terminal"

    async def apply(
        self,
        records: tuple[ProcessedRecord, ...],
    ) -> tuple[ProcessedRecord, ...]:
        """Return records unchanged."""

        return records

    def build_config(self) -> Mapping[str, object]:
        """Return one deterministic transform identity."""

        return {"name": self.name}


def test_sampled_retention_uses_stable_scope_hash_bucket() -> None:
    """Select the same predecidable scope sample independent of traversal order."""

    record_ids = tuple(f"default/train/{index:06d}" for index in range(250))
    config = ArtifactRetentionConfig(mode="sampled")

    first = _sample_record_ids(record_ids, config)
    second = _sample_record_ids(tuple(reversed(record_ids)), config)

    assert first == second
    assert first == tuple(sorted(first))
    assert first == tuple(
        sorted(
            record_id
            for record_id in record_ids
            if _scope_is_sampled(record_id.rsplit("/", 1)[-1], config)
        )
    )


def test_sampled_checkpoint_deletes_non_sample_scope_immediately(
    tmp_path: Path,
) -> None:
    """Bound sampled-mode storage to active records and retained audit scopes."""

    config = ArtifactRetentionConfig(mode="sampled")
    sampled_id = next(
        f"sample-{index:06d}"
        for index in range(10_000)
        if _scope_is_sampled(f"sample-{index:06d}", config)
    )
    discarded_id = next(
        f"discard-{index:06d}"
        for index in range(10_000)
        if not _scope_is_sampled(f"discard-{index:06d}", config)
    )
    store = LocalArtifactStore(tmp_path / "artifacts")
    controller = ArtifactRetentionController(
        config=config,
        store=store,
        output=tmp_path / "output",
        code_revision=_CODE_REVISION,
    )
    kept = store.scoped(sampled_id).put_json("ordinary", {"kept": True})
    ephemeral = store.scoped(discarded_id).put_json(
        "ordinary",
        {"kept": False},
    )

    assert store.path_for(kept).is_file()
    assert store.path_for(ephemeral).is_file()
    controller.record_checkpointed(_record(sampled_id))
    controller.record_checkpointed(_record(discarded_id))

    assert store.path_for(kept).is_file()
    assert not (store.root / discarded_id).exists()
    entries = [
        json.loads(line)
        for line in (store.root / "artifact-manifest.jsonl").read_text().splitlines()
    ]
    assert [entry["relative_path"] for entry in entries] == [
        f"{sampled_id}/ordinary.json"
    ]


def test_sampled_scope_mapping_rejects_record_id_collisions() -> None:
    """Do not silently merge artifact scopes from distinct canonical records."""

    record_ids = ("first/train/000001", "second/train/000001")

    with pytest.raises(ValueError, match="colliding artifact scope"):
        _retained_scope_ids(
            record_ids,
            sampled_record_ids=record_ids,
            mode="sampled",
        )


def test_non_terminal_chain_rejects_destructive_retention(tmp_path: Path) -> None:
    """Require an explicit terminal transform before artifact deletion."""

    with pytest.raises(ValueError, match="require a terminal transform chain"):
        create_artifact_retention_controller(
            config=ArtifactRetentionConfig(mode="wds_only"),
            transforms=(_NonTerminalTransform(),),
            output=tmp_path / "output",
            code_revision=_CODE_REVISION,
        )

    assert (
        create_artifact_retention_controller(
            config=ArtifactRetentionConfig(mode="full"),
            transforms=(_NonTerminalTransform(),),
            output=tmp_path / "output",
            code_revision=_CODE_REVISION,
        )
        is None
    )


@pytest.mark.parametrize(
    "output",
    (
        Path("artifacts/output"),
        Path("."),
    ),
)
def test_controller_rejects_overlapping_artifact_and_wds_roots(
    tmp_path: Path,
    output: Path,
) -> None:
    """Keep cleanup ownership disjoint from immutable WDS publication files."""

    store = LocalArtifactStore(tmp_path / "artifacts")

    with pytest.raises(ValueError, match="must be disjoint"):
        create_artifact_retention_controller(
            config=ArtifactRetentionConfig(),
            transforms=(_TerminalTransform(store),),
            output=tmp_path / output,
            code_revision=_CODE_REVISION,
        )


def test_controller_rejects_artifact_root_inside_explicit_source(
    tmp_path: Path,
) -> None:
    """Protect an explicit input dataset from transform side effects and GC."""

    source = tmp_path / "source"
    store = LocalArtifactStore(source / "artifacts")

    with pytest.raises(ValueError, match="explicit source must be disjoint"):
        create_artifact_retention_controller(
            config=ArtifactRetentionConfig(),
            transforms=(_TerminalTransform(store),),
            output=tmp_path / "output",
            code_revision=_CODE_REVISION,
            source=source,
        )


def test_terminal_full_retention_removes_checkpointed_raw_vggt_and_writes_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compact transient history only after strict final publication validation."""

    artifacts = tmp_path / "artifacts"
    output = tmp_path / "output"
    store = LocalArtifactStore(artifacts)
    scope = store.scoped("000001")
    scope.put_json("ordinary", {"accepted": True})
    scope.put_bytes(
        "dense-vggt",
        b"dense",
        artifact_type="application/octet-stream",
        suffix=".bin",
        retention_class=TRANSIENT_RECOMPUTABLE_RETENTION_CLASS,
    )
    controller = ArtifactRetentionController(
        config=ArtifactRetentionConfig(mode="full"),
        store=store,
        output=output,
        code_revision=_CODE_REVISION,
    )
    record = ProcessedRecord(
        subset="default",
        split="train",
        id="000001",
        media=(),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )
    controller.record_checkpointed(record)
    validation_calls: list[tuple[Path, bool]] = []

    def validate(root: Path, *, strict: bool = False) -> SimpleNamespace:
        """Return a matching publication identity after recording strictness."""

        validation_calls.append((root, strict))
        return SimpleNamespace(dataset_id="dataset", revision=_DATASET_REVISION)

    monkeypatch.setattr(retention_module, "validate_published_dataset", validate)
    monkeypatch.setattr(
        retention_module,
        "_published_record_ids",
        lambda root: ("default/train/000001",),
    )

    receipt_path = controller.finalize(
        PublishedDataset("dataset", _DATASET_REVISION, output)
    )

    assert validation_calls == [(output, True)]
    assert (artifacts / "000001" / "ordinary.json").is_file()
    assert not (artifacts / "000001" / "dense-vggt.bin").exists()
    manifest_entries = (artifacts / "artifact-manifest.jsonl").read_text().splitlines()
    assert len(manifest_entries) == 1
    receipt = json.loads(receipt_path.read_text())
    assert receipt["status"] == "completed"
    assert receipt["configuration"]["mode"] == "full"
    assert receipt["strict_validation"] == "passed"
    assert receipt["cleanup"]["transient_files"] == 1
    assert receipt["cleanup"]["already_missing_files"] == 1
    assert (
        receipt["cleanup"]["root_bytes_before"]
        >= (receipt["cleanup"]["root_bytes_after"])
    )


def test_validation_failure_never_deletes_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep every artifact untouched when strict WDS validation fails."""

    artifacts = tmp_path / "artifacts"
    output = tmp_path / "output"
    store = LocalArtifactStore(artifacts)
    store.scoped("000001").put_json("ordinary", {"accepted": True})
    controller = ArtifactRetentionController(
        config=ArtifactRetentionConfig(mode="wds_only"),
        store=store,
        output=output,
        code_revision=_CODE_REVISION,
    )

    def fail_validation(root: Path, *, strict: bool = False) -> None:
        """Simulate one invalid terminal WDS publication."""

        del root, strict
        raise ValueError("invalid WDS")

    monkeypatch.setattr(
        retention_module,
        "validate_published_dataset",
        fail_validation,
    )

    with pytest.raises(ValueError, match="invalid WDS"):
        controller.finalize(PublishedDataset("dataset", _DATASET_REVISION, output))

    assert (artifacts / "000001" / "ordinary.json").is_file()
    assert not (tmp_path / "artifact-retention.json").exists()


def test_cleanup_failure_writes_failed_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Record post-validation GC failure without claiming successful cleanup."""

    artifacts = tmp_path / "artifacts"
    output = tmp_path / "output"
    store = LocalArtifactStore(artifacts)
    store.scoped("000001").put_json("ordinary", {"accepted": True})
    (artifacts / "unmanaged.txt").write_text("manual", encoding="utf-8")
    controller = ArtifactRetentionController(
        config=ArtifactRetentionConfig(mode="wds_only"),
        store=store,
        output=output,
        code_revision=_CODE_REVISION,
    )
    monkeypatch.setattr(
        retention_module,
        "validate_published_dataset",
        lambda root, strict=False: SimpleNamespace(
            dataset_id="dataset",
            revision=_DATASET_REVISION,
        ),
    )
    monkeypatch.setattr(
        retention_module,
        "_published_record_ids",
        lambda root: ("default/train/000001",),
    )

    with pytest.raises(ArtifactConflictError, match="unmanaged file"):
        controller.finalize(PublishedDataset("dataset", _DATASET_REVISION, output))

    receipt = json.loads((tmp_path / "artifact-retention.json").read_text())
    assert receipt["status"] == "failed"
    assert receipt["strict_validation"] == "passed"
    assert receipt["errors"][0]["message"].endswith("unmanaged.txt")
    assert (artifacts / "000001" / "ordinary.json").is_file()
