"""Published WDS source resolution and strict validation contracts."""

from pathlib import Path

import pytest

from data.pipeline.builder import PublishedDataset
from data.pipeline.error import SourceValidationError
from data.pipeline.source.input import WDSInput
from data.pipeline.source.wds import WDSSource


def test_wds_source_reads_identity_from_dataset_root(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Make callers independent of revision-bearing source paths."""

    source = WDSSource.from_root(self_contained_dataset.root)

    assert source.dataset_id == self_contained_dataset.dataset_id
    assert source.revision == self_contained_dataset.revision


def test_wds_source_rejects_malformed_root_identity(tmp_path: Path) -> None:
    """Fail closed when dataset.json exists but cannot declare a WDS identity."""

    root = tmp_path / "invalid-wds"
    root.mkdir()
    (root / "dataset.json").write_text("{", encoding="utf-8")

    with pytest.raises(SourceValidationError, match="cannot read WDS source identity"):
        WDSSource.from_root(root)


def test_wds_source_resolves_receipted_identity(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Audit the receipt chain and return the canonical local revision root."""

    source = WDSSource(
        self_contained_dataset.dataset_id,
        self_contained_dataset.revision,
    )

    assert (
        source.resolve(self_contained_dataset.root)
        == self_contained_dataset.root.resolve()
    )


def test_wds_source_accepts_matching_declarative_input(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Bind the live published dataset to matching source provenance."""

    source = WDSSource(
        self_contained_dataset.dataset_id,
        self_contained_dataset.revision,
    )

    source.validate_input(
        WDSInput(
            dataset_id=self_contained_dataset.dataset_id,
            revision=self_contained_dataset.revision,
        )
    )


def test_wds_source_rejects_unexpected_identity(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Require requested identity to match the persisted dataset manifest."""

    source = WDSSource("different", self_contained_dataset.revision)

    with pytest.raises(SourceValidationError, match="dataset_id does not match"):
        source.resolve(self_contained_dataset.root)


def test_wds_source_strict_mode_detects_same_size_shard_change(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Keep default receipt audit cheap while strict mode hashes TAR content."""

    shard = self_contained_dataset.root / "shards/shard-000000.tar"
    content = bytearray(shard.read_bytes())
    content[1024] ^= 0xFF
    shard.write_bytes(content)
    source = WDSSource(
        self_contained_dataset.dataset_id,
        self_contained_dataset.revision,
    )

    source.validate(self_contained_dataset.root, strict=False)
    with pytest.raises(SourceValidationError):
        source.validate(self_contained_dataset.root, strict=True)
