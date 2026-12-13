"""Format-independent source input provenance and wire contracts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import pytest

from data.pipeline.source.input import (
    HfSnapshotInput,
    LocalJsonlInput,
    LocalParquetInput,
    SourceInput,
    WDSInput,
    source_input_from_dict,
)


_HF_REVISION = "89abcdef0123456789abcdef0123456789abcdef"
_WDS_REVISION = "a" * 64
_LOCAL_REVISION = "b" * 64


@pytest.mark.parametrize(
    ("source_input", "wire"),
    [
        (
            HfSnapshotInput(
                repo_id="owner/synthetic",
                revision=_HF_REVISION,
                mappings=(
                    {
                        "selector": {"config": "default", "split": "train"},
                        "subset": "default",
                        "split": "train",
                    },
                ),
            ),
            {
                "type": "hf_snapshot",
                "repo_id": "owner/synthetic",
                "revision": _HF_REVISION,
                "mappings": [
                    {
                        "selector": {"config": "default", "split": "train"},
                        "subset": "default",
                        "split": "train",
                    }
                ],
            },
        ),
        (
            WDSInput(dataset_id="synthetic", revision=_WDS_REVISION),
            {
                "type": "wds",
                "dataset_id": "synthetic",
                "revision": _WDS_REVISION,
            },
        ),
        (
            LocalJsonlInput(
                source_id="synthetic_local",
                revision=_LOCAL_REVISION,
                mappings=({"records": "records.jsonl"},),
            ),
            {
                "type": "local_jsonl",
                "source_id": "synthetic_local",
                "revision": _LOCAL_REVISION,
                "mappings": [{"records": "records.jsonl"}],
            },
        ),
        (
            LocalParquetInput(
                source_id="synthetic_parquet",
                revision=_LOCAL_REVISION,
                mappings=({"file": "preview.parquet"},),
            ),
            {
                "type": "local_parquet",
                "source_id": "synthetic_parquet",
                "revision": _LOCAL_REVISION,
                "mappings": [{"file": "preview.parquet"}],
            },
        ),
    ],
)
def test_source_input_wire_round_trip(
    source_input: SourceInput,
    wire: Mapping[str, object],
) -> None:
    """Preserve the existing typed input wire representations exactly."""

    assert source_input.to_dict() == wire
    assert source_input_from_dict(wire) == source_input


@pytest.mark.parametrize(
    "wire",
    [
        {
            "type": "hf_snapshot",
            "repo_id": "owner/synthetic",
            "revision": _HF_REVISION,
            "unexpected": True,
        },
        {
            "type": "wds",
            "dataset_id": "synthetic",
            "revision": _WDS_REVISION,
            "unexpected": True,
        },
        {
            "type": "local_jsonl",
            "source_id": "synthetic_local",
            "revision": _LOCAL_REVISION,
            "unexpected": True,
        },
        {
            "type": "local_parquet",
            "source_id": "synthetic_parquet",
            "revision": _LOCAL_REVISION,
            "unexpected": True,
        },
    ],
)
def test_source_input_parser_rejects_unexpected_fields(
    wire: Mapping[str, object],
) -> None:
    """Reject source input fields outside the frozen wire contract."""

    with pytest.raises(ValueError, match="unexpected or missing fields"):
        source_input_from_dict(wire)


@pytest.mark.parametrize("mappings", [{}, [1]])
def test_source_input_parser_rejects_invalid_hf_mappings(mappings: object) -> None:
    """Require mappings to remain a list of JSON objects on the wire."""

    wire = {
        "type": "hf_snapshot",
        "repo_id": "owner/synthetic",
        "revision": _HF_REVISION,
        "mappings": mappings,
    }

    with pytest.raises(ValueError, match="HF input mappings|each HF input mapping"):
        source_input_from_dict(wire)


def test_hf_snapshot_input_deeply_freezes_mappings() -> None:
    """Keep source provenance unchanged after caller-owned metadata mutates."""

    mapping = {
        "selector": {"config": "default", "splits": ["train"]},
        "subset": "default",
        "split": "train",
    }
    source_input = HfSnapshotInput(
        repo_id="owner/synthetic",
        revision=_HF_REVISION,
        mappings=(mapping,),
    )
    expected = source_input.to_dict()

    mapping["selector"]["splits"].append("test")
    mapping["split"] = "test"

    assert source_input.to_dict() == expected
    frozen_mapping = cast(Any, source_input.mappings[0])
    with pytest.raises(TypeError):
        frozen_mapping["selector"]["config"] = "changed"
