"""Strict self-contained WDS content validation contracts."""

from __future__ import annotations

import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.pipeline.builder import PublishedDataset
from data.wds.error import WDSValidationError
from data.wds.records import RECORDS_SCHEMA
from data.wds.validation.dataset import validate_published_dataset


type RowMutator = Callable[[list[dict[str, Any]]], None]


def _rewrite_records(root: Path, mutate: RowMutator) -> None:
    """Mutate parsed rows and rewrite records.parquet with its frozen schema."""

    path = root / "records.parquet"
    rows = pq.read_table(path).to_pylist()
    mutate(rows)
    pq.write_table(pa.Table.from_pylist(rows, schema=RECORDS_SCHEMA), path)


def _rewrite_first_record(root: Path, **updates: object) -> None:
    """Rewrite one records.parquet row while preserving the canonical schema."""

    _rewrite_records(root, lambda rows: rows[0].update(updates))


def _set_invalid_subset(rows: list[dict[str, Any]]) -> None:
    """Make one persisted subset an invalid path segment."""

    rows[0]["subset"] = "invalid/subset"


def _duplicate_media_id(rows: list[dict[str, Any]]) -> None:
    """Duplicate one persisted media identity and its locator."""

    rows[1]["media"] = [rows[1]["media"][0], dict(rows[1]["media"][0])]
    rows[1]["locations"] = [
        rows[1]["locations"][0],
        dict(rows[1]["locations"][0]),
    ]


def _set_unknown_media_reference(rows: list[dict[str, Any]]) -> None:
    """Point one media item at an absent media identity."""

    rows[1]["items"][0]["media_id"] = "missing"


def _set_invalid_media_role(rows: list[dict[str, Any]]) -> None:
    """Set one media item role outside the canonical vocabulary."""

    rows[1]["items"][0]["media_role"] = "invalid"


def _set_noncanonical_media_member(rows: list[dict[str, Any]]) -> None:
    """Replace one logical media.NNN.ext member with an arbitrary name."""

    rows[1]["media"][0]["member"] = "image.jpg"


def _set_wrong_self_contained_location_member(
    rows: list[dict[str, Any]],
) -> None:
    """Point one self-contained locator at another canonical sample key."""

    rows[1]["locations"][0]["member"] = f"{'f' * 64}.media.000.jpg"


def _remove_items(rows: list[dict[str, Any]]) -> None:
    """Remove every logical item from one persisted record."""

    rows[0]["items"] = []


def _set_invalid_dimension(rows: list[dict[str, Any]]) -> None:
    """Set one persisted media dimension to a non-positive value."""

    rows[1]["media"][0]["width"] = 0


def _set_invalid_text_item_fields(rows: list[dict[str, Any]]) -> None:
    """Attach media-only fields to one persisted text item."""

    rows[0]["items"][0]["media_id"] = "missing"
    rows[0]["items"][0]["media_role"] = "understanding"


@pytest.mark.parametrize(
    ("relative_path", "strict"),
    [
        ("shards/shard-000000.tar", False),
        ("shards/shard-000000.tar", True),
        ("records.parquet", True),
        ("shards", True),
    ],
)
def test_published_validation_rejects_symlinked_artifact(
    self_contained_dataset: PublishedDataset,
    relative_path: str,
    strict: bool,
) -> None:
    """Require every self-contained artifact to live under the dataset root."""

    artifact = self_contained_dataset.root / relative_path
    is_directory = artifact.is_dir()
    external = self_contained_dataset.root.parent / f"external-{artifact.name}"
    artifact.rename(external)
    artifact.symlink_to(external, target_is_directory=is_directory)

    with pytest.raises(WDSValidationError, match="symlink artifacts"):
        validate_published_dataset(self_contained_dataset.root, strict=strict)


def test_strict_validation_detects_changed_media_bytes(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Detect same-size TAR corruption only when strict hashing is requested."""

    shard = self_contained_dataset.root / "shards/shard-000000.tar"
    content = bytearray(shard.read_bytes())
    content[1024] ^= 0xFF
    shard.write_bytes(content)

    with pytest.raises(WDSValidationError):
        validate_published_dataset(self_contained_dataset.root, strict=True)


def test_strict_validation_requires_canonical_sample_key(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Bind every physical sample key to its logical record identity."""

    _rewrite_first_record(self_contained_dataset.root, sample_key="0" * 64)

    with pytest.raises(WDSValidationError, match="non-canonical sample_key"):
        validate_published_dataset(self_contained_dataset.root, strict=True)


def test_strict_validation_requires_canonical_key_json(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Reject semantically equal key JSON with non-canonical bytes."""

    shard = self_contained_dataset.root / "shards/shard-000000.tar"
    with tarfile.open(shard, mode="r:") as archive:
        json_info = next(
            member for member in archive.getmembers() if member.name.endswith(".json")
        )

    with shard.open("r+b") as file:
        file.seek(json_info.offset_data)
        content = file.read(json_info.size)
        colon = content.index(b":")
        non_canonical = content[: colon + 1] + b" " + content[colon + 1 : -1]
        assert len(non_canonical) == len(content)
        file.seek(json_info.offset_data)
        file.write(non_canonical)

    with pytest.raises(WDSValidationError, match="key JSON is not canonical"):
        validate_published_dataset(self_contained_dataset.root, strict=True)


def test_strict_validation_requires_canonical_metadata_json(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Reject non-canonical metadata JSON in records.parquet."""

    _rewrite_first_record(
        self_contained_dataset.root,
        metadata_json='{ "source_row": 0 }',
    )

    with pytest.raises(WDSValidationError, match="metadata_json is not canonical"):
        validate_published_dataset(self_contained_dataset.root, strict=True)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (_set_invalid_subset, "record subset must be"),
        (_duplicate_media_id, "duplicate media_id"),
        (_set_unknown_media_reference, "item references unknown media_id"),
        (_set_invalid_media_role, "unsupported media_role"),
        (_set_noncanonical_media_member, "media member does not follow"),
        (
            _set_wrong_self_contained_location_member,
            "non-canonical media member locator",
        ),
        (_remove_items, "record items must not be empty"),
        (_set_invalid_dimension, "media width must be a positive integer"),
        (_set_invalid_text_item_fields, "text items must not reference media"),
    ],
)
def test_strict_validation_enforces_persisted_logical_contract(
    self_contained_dataset: PublishedDataset,
    mutate: RowMutator,
    message: str,
) -> None:
    """Reject logical row violations that Arrow schema and hashes cannot express."""

    _rewrite_records(self_contained_dataset.root, mutate)

    with pytest.raises(WDSValidationError, match=message):
        validate_published_dataset(self_contained_dataset.root, strict=True)
