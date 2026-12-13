"""Staged and published Project WDS validation lifecycle."""

import json

import pytest

from data.pipeline.builder import PublishedDataset
from data.wds.error import WDSValidationError
from data.wds.validation.dataset import (
    validate_published_dataset,
    validate_staged_dataset,
)


def test_staged_and_published_validation_enforce_receipt_lifecycle(
    self_contained_dataset: PublishedDataset,
) -> None:
    """Distinguish unpublished staged content from a receipted revision."""

    marker_path = self_contained_dataset.root / "_SUCCESS"
    marker_bytes = marker_path.read_bytes()

    with pytest.raises(WDSValidationError, match="must not contain _SUCCESS"):
        validate_staged_dataset(self_contained_dataset.root)

    marker_path.unlink()
    artifacts = validate_staged_dataset(self_contained_dataset.root)
    assert set(artifacts) == {
        "dataset.json",
        "records.parquet",
        "shard-manifest.jsonl",
    }
    with pytest.raises(WDSValidationError, match="missing dataset artifact: _SUCCESS"):
        validate_published_dataset(self_contained_dataset.root)

    marker_path.write_bytes(marker_bytes)
    assert (
        validate_published_dataset(self_contained_dataset.root).revision
        == self_contained_dataset.revision
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("revision", "_SUCCESS revision does not match dataset.json"),
        ("artifact_digest", "_SUCCESS artifacts do not match"),
        ("artifact_count", "_SUCCESS artifacts do not match"),
    ],
)
def test_published_validation_rejects_mismatched_success_marker(
    self_contained_dataset: PublishedDataset,
    mutation: str,
    message: str,
) -> None:
    """Bind the publication receipt to independently validated content."""

    marker_path = self_contained_dataset.root / "_SUCCESS"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if mutation == "revision":
        marker["revision"] = "0" * 64
    elif mutation == "artifact_digest":
        marker["artifacts"]["records.parquet"]["sha256"] = "0" * 64
    else:
        marker["artifacts"]["records.parquet"]["count"] += 1
    marker_path.write_text(json.dumps(marker), encoding="utf-8")

    with pytest.raises(WDSValidationError, match=message):
        validate_published_dataset(self_contained_dataset.root)
