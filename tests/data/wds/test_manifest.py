"""Published manifest, success marker, and shard manifest wire contracts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from data.pipeline.builder import PublishedDataset
from data.wds.manifest import DatasetManifest
from data.wds.records import RECORDS_SCHEMA
from data.wds.shard_manifest import read_shard_manifest, write_shard_manifest
from data.wds.spec import WDSBuildSpec
from data.wds.success_marker import SuccessMarker


def _read_json_object(path: Path) -> dict[str, Any]:
    """Read one test-owned JSON object for a focused wire mutation."""

    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def test_manifest_records_and_success_marker_are_consistent(
    self_contained_dataset: PublishedDataset,
    wds_spec: WDSBuildSpec,
) -> None:
    """Cross-check published provenance, counts, schema, and receipt identity."""

    manifest = DatasetManifest.read(self_contained_dataset.root / "dataset.json")
    marker = SuccessMarker.read(self_contained_dataset.root / "_SUCCESS")
    parquet = pq.ParquetFile(self_contained_dataset.root / "records.parquet")

    assert manifest.to_build_spec() == wds_spec
    assert manifest.storage == "self_contained"
    assert manifest.dataset_id == wds_spec.dataset_id
    assert manifest.inputs == wds_spec.inputs
    assert manifest.code_revision == wds_spec.code_revision
    assert manifest.target_bytes == wds_spec.target_bytes
    assert manifest.to_dict()["build"] == {
        "code_revision": wds_spec.code_revision,
        "target_bytes": 5000,
    }
    assert manifest.revision == self_contained_dataset.revision
    assert marker.revision == self_contained_dataset.revision
    assert marker.artifacts["dataset.json"].count is None
    assert marker.artifacts["records.parquet"].count == 4
    assert marker.artifacts["shard-manifest.jsonl"].count == 3
    assert set(marker.to_dict()) == {"revision", "artifacts"}
    assert marker.to_dict()["artifacts"]["dataset.json"]["count"] is None
    assert parquet.schema_arrow == RECORDS_SCHEMA
    assert parquet.metadata.num_rows == 4


def test_published_manifest_round_trip_preserves_canonical_bytes(
    tmp_path: Path,
    self_contained_dataset: PublishedDataset,
) -> None:
    """Keep dataset.json bytes unchanged across the source contract move."""

    published_path = self_contained_dataset.root / "dataset.json"
    manifest = DatasetManifest.read(published_path)
    round_trip_path = tmp_path / "dataset.json"
    manifest.write(round_trip_path)

    assert round_trip_path.read_bytes() == published_path.read_bytes()


@pytest.mark.parametrize("target_bytes", ["5000", True])
def test_manifest_rejects_invalid_integer_wire_value(
    self_contained_dataset: PublishedDataset,
    target_bytes: object,
) -> None:
    """Do not coerce strings or booleans into manifest integers."""

    path = self_contained_dataset.root / "dataset.json"
    value = _read_json_object(path)
    value["build"]["target_bytes"] = target_bytes
    path.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(ValueError, match="build target_bytes must be an integer"):
        DatasetManifest.read(path)


def test_manifest_rejects_non_string_input_identity(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Do not stringify invalid nested input identities."""

    path = self_contained_dataset.root / "dataset.json"
    value = _read_json_object(path)
    value["inputs"][0]["repo_id"] = 123
    path.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(ValueError, match="HF input repo_id must be a string"):
        DatasetManifest.read(path)


def test_success_marker_rejects_string_integer_wire_value(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Do not silently coerce receipt artifact sizes."""

    path = self_contained_dataset.root / "_SUCCESS"
    value = _read_json_object(path)
    value["artifacts"]["dataset.json"]["byte_size"] = "123"
    path.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(ValueError, match="artifact byte_size must be an integer"):
        SuccessMarker.read(path)


def test_shard_manifest_rejects_string_integer_wire_value(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Do not silently coerce shard manifest counts."""

    path = self_contained_dataset.root / "shard-manifest.jsonl"
    values = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]
    values[0]["record_count"] = "1"
    path.write_text(
        "".join(f"{json.dumps(value)}\n" for value in values),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="record_count must be an integer"):
        read_shard_manifest(path)


def test_shard_manifest_round_trips_zero_shards(tmp_path: Path) -> None:
    """Represent a valid empty dataset with an empty shard manifest."""

    path = tmp_path / "shard-manifest.jsonl"
    _, byte_size = write_shard_manifest(path, ())

    assert byte_size == 0
    assert path.read_bytes() == b""
    assert read_shard_manifest(path) == ()
