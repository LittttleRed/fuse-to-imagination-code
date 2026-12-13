"""Local Hugging Face Parquet topology discovery contracts."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.pipeline.error import SourceValidationError
from data.pipeline.source.huggingface.layout.parquet import (
    discover_native_parquet_layout,
    verify_parquet_schema,
)


def _write_card(root: Path, metadata: str) -> None:
    """Write one minimal Dataset Card metadata block."""

    (root / "README.md").write_text(
        f"---\n{metadata}---\n",
        encoding="utf-8",
    )


def _write_shards(root: Path, relative_paths: list[str]) -> None:
    """Create small Parquet-named files for topology-only tests."""

    for relative_path in relative_paths:
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"parquet fixture")


def test_requires_at_least_one_parquet_file(tmp_path: Path) -> None:
    """Reject a snapshot without a discoverable Parquet data plane."""

    _write_card(tmp_path, "dataset_info:\n  splits:\n  - name: train\n")

    with pytest.raises(SourceValidationError, match="contains no Parquet files"):
        discover_native_parquet_layout(tmp_path)


def test_requires_dataset_card(tmp_path: Path) -> None:
    """Reject physical shards without declarative Dataset Card topology."""

    _write_shards(tmp_path, ["data/train.parquet"])

    with pytest.raises(SourceValidationError, match="has no Dataset Card"):
        discover_native_parquet_layout(tmp_path)


@pytest.mark.parametrize("pattern", ["../outside-*", "/absolute-*"])
def test_rejects_unsafe_data_file_pattern(
    tmp_path: Path,
    pattern: str,
) -> None:
    """Reject traversal and absolute patterns before matching local paths."""

    _write_card(
        tmp_path,
        "configs:\n"
        "- config_name: default\n"
        "  data_files:\n"
        "  - split: train\n"
        f"    path: {pattern}\n",
    )
    _write_shards(tmp_path, ["data/train.parquet"])

    with pytest.raises(SourceValidationError, match="unsafe HF data_files pattern"):
        discover_native_parquet_layout(tmp_path)


def test_rejects_shard_matching_multiple_partitions(tmp_path: Path) -> None:
    """Require each physical Parquet shard to have one declared owner."""

    _write_card(
        tmp_path,
        "configs:\n"
        "- config_name: first\n"
        "  data_files:\n"
        "  - split: train\n"
        "    path: data/*.parquet\n"
        "- config_name: second\n"
        "  data_files:\n"
        "  - split: train\n"
        "    path: data/*.parquet\n",
    )
    _write_shards(tmp_path, ["data/train.parquet"])

    with pytest.raises(SourceValidationError, match="matches multiple partitions"):
        discover_native_parquet_layout(tmp_path)


def test_discovers_default_config_split_and_flattened_shards(tmp_path: Path) -> None:
    """Infer a default config from Dataset Card split metadata."""

    _write_card(
        tmp_path,
        "dataset_info:\n  splits:\n  - name: train\n    num_examples: 12\n",
    )
    _write_shards(
        tmp_path,
        [
            "data/train-00000-of-00002-aaaaaaaaaaaaaaaa.parquet",
            "data/train-00001-of-00002-bbbbbbbbbbbbbbbb.parquet",
        ],
    )

    partition = discover_native_parquet_layout(tmp_path).partition("default", "train")

    assert partition.num_examples == 12
    assert [path.name for path in partition.shards] == [
        "train-00000-of-00002-aaaaaaaaaaaaaaaa.parquet",
        "train-00001-of-00002-bbbbbbbbbbbbbbbb.parquet",
    ]


def test_discovers_multiple_default_config_splits(tmp_path: Path) -> None:
    """Separate train and dev shard series under one default config."""

    _write_card(
        tmp_path,
        "dataset_info:\n"
        "  splits:\n"
        "  - name: train\n"
        "    num_examples: 2\n"
        "  - name: dev\n"
        "    num_examples: 1\n",
    )
    _write_shards(
        tmp_path,
        [
            "data/train-00000-of-00001.parquet",
            "data/dev-00000-of-00001.parquet",
        ],
    )

    layout = discover_native_parquet_layout(tmp_path)

    assert [(item.config, item.split) for item in layout.partitions] == [
        ("default", "dev"),
        ("default", "train"),
    ]


def test_discovers_explicit_config_data_file_patterns(tmp_path: Path) -> None:
    """Resolve config-prefixed shards from declared data_files globs."""

    _write_card(
        tmp_path,
        "configs:\n"
        "- config_name: Algebra\n"
        "  data_files:\n"
        "  - split: train\n"
        "    path: data/train/Algebra-*\n"
        "- config_name: Plane_Geometry\n"
        "  data_files:\n"
        "  - split: train\n"
        "    path: data/train/Plane_Geometry-*\n",
    )
    _write_shards(
        tmp_path,
        [
            "data/train/Algebra-00000-of-00001.parquet",
            "data/train/Plane_Geometry-00000-of-00001.parquet",
        ],
    )

    layout = discover_native_parquet_layout(tmp_path)

    assert [(item.config, item.split) for item in layout.partitions] == [
        ("Algebra", "train"),
        ("Plane_Geometry", "train"),
    ]


def test_discovers_mapping_data_file_patterns(tmp_path: Path) -> None:
    """Accept the split-to-pattern mapping form used by Dataset Cards."""

    _write_card(
        tmp_path,
        "configs:\n"
        "- config_name: default\n"
        "  data_files:\n"
        "    train: data/train-*\n"
        "    validation: data/validation-*\n",
    )
    _write_shards(
        tmp_path,
        [
            "data/train-00000-of-00001.parquet",
            "data/validation-00000-of-00001.parquet",
        ],
    )

    layout = discover_native_parquet_layout(tmp_path)

    assert [(item.config, item.split) for item in layout.partitions] == [
        ("default", "train"),
        ("default", "validation"),
    ]


def test_rejects_duplicate_dataset_info_partition(tmp_path: Path) -> None:
    """Reject ambiguous example counts for one config and split."""

    _write_card(
        tmp_path,
        "dataset_info:\n"
        "- config_name: default\n"
        "  splits:\n"
        "  - name: train\n"
        "    num_examples: 1\n"
        "- config_name: default\n"
        "  splits:\n"
        "  - name: train\n"
        "    num_examples: 2\n",
    )
    _write_shards(tmp_path, ["data/train.parquet"])

    with pytest.raises(SourceValidationError, match="duplicate config/split"):
        discover_native_parquet_layout(tmp_path)


def test_explicit_config_requires_data_files(tmp_path: Path) -> None:
    """Reject explicit configs that do not declare their physical topology."""

    _write_card(tmp_path, "configs:\n- config_name: subset_a\n")
    _write_shards(tmp_path, ["data/train.parquet"])

    with pytest.raises(
        SourceValidationError,
        match="configs must declare Parquet topology through data_files",
    ):
        discover_native_parquet_layout(tmp_path)


def test_named_config_requires_explicit_data_files(tmp_path: Path) -> None:
    """Reject named configs whose physical topology is not declared."""

    config = "2D Visual Reasoning - Visual Search"
    _write_card(
        tmp_path,
        "dataset_info:\n"
        f"- config_name: {config}\n"
        "  features: []\n"
        "  splits:\n"
        "  - name: train\n"
        "    num_examples: 3\n",
    )
    _write_shards(tmp_path, [f"{config}/train-00000-of-00001.parquet"])

    with pytest.raises(SourceValidationError, match="require explicit data_files"):
        discover_native_parquet_layout(tmp_path)


def test_rejects_incomplete_shard_series(tmp_path: Path) -> None:
    """Reject a declared shard count with a missing physical index."""

    _write_card(tmp_path, "dataset_info:\n  splits:\n  - name: train\n")
    _write_shards(tmp_path, ["data/train-00000-of-00002.parquet"])

    with pytest.raises(SourceValidationError, match="sequence is incomplete"):
        discover_native_parquet_layout(tmp_path)


def test_rejects_unmatched_parquet_files(tmp_path: Path) -> None:
    """Require every local Parquet file to belong to one declared partition."""

    _write_card(
        tmp_path,
        "configs:\n"
        "- config_name: default\n"
        "  data_files:\n"
        "  - split: train\n"
        "    path: data/train-*\n",
    )
    _write_shards(
        tmp_path,
        [
            "data/train-00000-of-00001.parquet",
            "data/dev-00000-of-00001.parquet",
        ],
    )

    with pytest.raises(SourceValidationError, match="unmatched Parquet files"):
        discover_native_parquet_layout(tmp_path)


def test_verifies_uniform_parquet_schema(tmp_path: Path) -> None:
    """Verify all shards against the first shard's structural Arrow schema."""

    first = tmp_path / "first.parquet"
    second = tmp_path / "second.parquet"
    pq.write_table(pa.table({"value": pa.array([1], type=pa.int64())}), first)
    pq.write_table(pa.table({"value": pa.array([2], type=pa.int64())}), second)

    verify_parquet_schema((first, second))


def test_rejects_mismatched_parquet_schema(tmp_path: Path) -> None:
    """Reject a later shard whose structural Arrow schema differs."""

    first = tmp_path / "first.parquet"
    second = tmp_path / "second.parquet"
    pq.write_table(pa.table({"value": pa.array([1], type=pa.int64())}), first)
    pq.write_table(pa.table({"value": pa.array(["1"], type=pa.string())}), second)

    with pytest.raises(SourceValidationError, match="Parquet schema mismatch"):
        verify_parquet_schema((first, second))
