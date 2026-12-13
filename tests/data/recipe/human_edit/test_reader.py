"""HumanEdit canonical source reader contracts."""

from collections.abc import Callable
from pathlib import Path

import pytest

from data.pipeline.error import DatasetProcessingError, SourceValidationError
from data.pipeline.source.huggingface.snapshot import HfSnapshotSource
from data.recipe.human_edit.reader import HumanEditHFSnapshotReader


def test_human_edit_reader_maps_canonical_records_with_stable_provenance(
    tmp_path: Path,
    human_edit_source: HfSnapshotSource,
    human_edit_row: Callable[[str, str], dict[str, object]],
    write_human_edit_parquet: Callable[[Path, list[dict[str, object]]], None],
    write_human_edit_card: Callable[[Path, int], None],
) -> None:
    """Map physical rows directly to canonical records in stable order."""

    write_human_edit_parquet(
        tmp_path / "data/train-00000-of-00002-0000000000000000.parquet",
        [human_edit_row("source-a", "raise both hands")],
    )
    write_human_edit_parquet(
        tmp_path / "data/train-00001-of-00002-1111111111111111.parquet",
        [human_edit_row("source-b", "remove the chair")],
    )
    write_human_edit_card(tmp_path, 2)

    batches = list(
        HumanEditHFSnapshotReader(human_edit_source, batch_size=1).read(tmp_path)
    )

    assert [len(batch) for batch in batches] == [1, 1]
    records = [record for batch in batches for record in batch]
    assert [record.record_id for record in records] == [
        "default/train/00000000",
        "default/train/00000001",
    ]
    assert [record.metadata["source_row"] for record in records] == [0, 0]
    assert [record.metadata["source_file"] for record in records] == [
        "data/train-00000-of-00002-0000000000000000.parquet",
        "data/train-00001-of-00002-1111111111111111.parquet",
    ]
    assert [record.metadata["source_image_id"] for record in records] == [
        "source-a",
        "source-b",
    ]
    first = records[0]
    assert [media.media_id for media in first.media] == ["input", "mask", "output"]
    assert [media.extension for media in first.media] == ["jpg", "png", "png"]
    assert [media.payload for media in first.media] == [b"input", b"mask", b"output"]
    assert [item.to_dict() for item in first.items] == [
        {
            "type": "image",
            "role": "user",
            "media_id": "input",
            "media_role": "understanding",
        },
        {"type": "text", "role": "user", "text": "raise both hands"},
        {
            "type": "image",
            "role": "assistant",
            "media_id": "output",
            "media_role": "edit",
        },
    ]
    assert first.metadata == {
        "source_file": "data/train-00000-of-00002-0000000000000000.parquet",
        "source_row": 0,
        "source_image_id": "source-a",
        "editing_type": "Action",
        "core": 1,
        "mask": 1,
        "instruction": "raise both hands",
        "output_description": "edited output",
        "input_caption_by_llama": "input caption",
        "output_caption_by_llama": "output caption",
        "input_path": "source-a.jpg",
        "mask_path": "source-a.png",
        "output_path": "source-a.png",
    }


def test_human_edit_reader_rejects_dataset_card_count_mismatch(
    tmp_path: Path,
    human_edit_source: HfSnapshotSource,
    human_edit_row: Callable[[str, str], dict[str, object]],
    write_human_edit_parquet: Callable[[Path, list[dict[str, object]]], None],
    write_human_edit_card: Callable[[Path, int], None],
) -> None:
    """Reject a physical row count that disagrees with Dataset Card metadata."""

    write_human_edit_parquet(
        tmp_path / "data/train-00000-of-00001.parquet",
        [human_edit_row("source-a", "raise both hands")],
    )
    write_human_edit_card(tmp_path, 2)

    reader = HumanEditHFSnapshotReader(human_edit_source, batch_size=1)
    with pytest.raises(DatasetProcessingError, match="record count mismatch"):
        list(reader.read(tmp_path))


def test_human_edit_reader_keeps_repeated_image_ids_as_distinct_rows(
    tmp_path: Path,
    human_edit_source: HfSnapshotSource,
    human_edit_row: Callable[[str, str], dict[str, object]],
    write_human_edit_parquet: Callable[[Path, list[dict[str, object]]], None],
    write_human_edit_card: Callable[[Path, int], None],
) -> None:
    """Keep repeated upstream image IDs as distinct ordinal source records."""

    write_human_edit_parquet(
        tmp_path / "data/train-00000-of-00001.parquet",
        [
            human_edit_row("shared-image", "raise both hands"),
            human_edit_row("shared-image", "remove the chair"),
        ],
    )
    write_human_edit_card(tmp_path, 2)

    reader = HumanEditHFSnapshotReader(human_edit_source, batch_size=1)
    rows = [record for batch in reader.read(tmp_path) for record in batch]

    assert [record.record_id for record in rows] == [
        "default/train/00000000",
        "default/train/00000001",
    ]
    assert [record.metadata["source_image_id"] for record in rows] == [
        "shared-image",
        "shared-image",
    ]


def test_human_edit_reader_preflights_every_parquet_schema(
    tmp_path: Path,
    human_edit_source: HfSnapshotSource,
    human_edit_row: Callable[[str, str], dict[str, object]],
    write_human_edit_parquet: Callable[[Path, list[dict[str, object]]], None],
    write_human_edit_card: Callable[[Path, int], None],
) -> None:
    """Reject a later mismatched shard before converting source rows."""

    write_human_edit_parquet(
        tmp_path / "data/train-00000-of-00002-0000000000000000.parquet",
        [human_edit_row("source-a", "raise both hands")],
    )
    mismatched_row = human_edit_row("source-b", "remove the chair")
    mismatched_row["CORE"] = "1"
    write_human_edit_parquet(
        tmp_path / "data/train-00001-of-00002-1111111111111111.parquet",
        [mismatched_row],
    )
    write_human_edit_card(tmp_path, 2)

    reader = HumanEditHFSnapshotReader(human_edit_source, batch_size=1)
    with pytest.raises(SourceValidationError, match="Parquet schema mismatch"):
        next(reader.read(tmp_path))


@pytest.mark.parametrize(
    ("case", "value"),
    [
        ("instruction", ""),
        ("core", True),
        ("empty_bytes", b""),
        ("unsafe_path", "../unsafe.jpg"),
        ("unsupported_extension", "source.gif"),
    ],
)
def test_human_edit_reader_rejects_invalid_source_values(
    tmp_path: Path,
    human_edit_source: HfSnapshotSource,
    human_edit_row: Callable[[str, str], dict[str, object]],
    write_human_edit_parquet: Callable[[Path, list[dict[str, object]]], None],
    write_human_edit_card: Callable[[Path, int], None],
    case: str,
    value: object,
) -> None:
    """Reject malformed source values while constructing canonical records."""

    row = human_edit_row("source", "edit the image")
    if case == "instruction":
        row["EDITING_INSTRUCTION"] = value
    elif case == "core":
        row["CORE"] = value
    else:
        image = row["INPUT_IMG"]
        assert isinstance(image, dict)
        image["bytes" if case == "empty_bytes" else "path"] = value

    write_human_edit_parquet(
        tmp_path / "data/train-00000-of-00001.parquet",
        [row],
    )
    write_human_edit_card(tmp_path, 1)

    reader = HumanEditHFSnapshotReader(human_edit_source, batch_size=1)
    with pytest.raises(DatasetProcessingError):
        list(reader.read(tmp_path))
