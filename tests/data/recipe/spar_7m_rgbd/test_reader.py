"""Tests for SPAR canonical mapping and bbox rendering."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import pytest

from data.recipe.spar_7m_rgbd.reader import SPARReader
from data.recipe.spar_7m_rgbd import reader as spar_reader
from data.recipe.spar_7m_rgbd.source import SPARSource


def test_reader_parses_options_and_renders_colored_boxes_in_memory(
    spar_source_root: Path,
) -> None:
    """Keep raw files untouched while canonical media contains visible boxes."""

    source = SPARSource.from_path(spar_source_root)
    batch = next(SPARReader(source, batch_size=1).read(source.resolve()))
    record = batch[0]

    manifest = record.metadata["spatial_interleave"]
    assert (
        manifest["question"] == "Where is the red object relative to the blue object?"
    )
    assert manifest["options"] == {
        "A": "left",
        "B": "right",
        "C": "above",
        "D": "below",
    }
    assert manifest["answer"] == "A"
    assert all(isinstance(media.payload, bytes) for media in record.media)

    with Image.open(BytesIO(record.media[0].payload)) as first:
        red = first.convert("RGB").getpixel((2, 2))
    with Image.open(BytesIO(record.media[1].payload)) as second:
        blue = second.convert("RGB").getpixel((15, 15))
    assert red[0] > red[1] + 80 and red[0] > red[2] + 80
    assert blue[2] > blue[0] + 80 and blue[2] > blue[1] + 20


@pytest.mark.parametrize(
    ("category", "fields", "indices", "expected"),
    [
        (
            "obj_spatial_relation_oc_mv",
            {"green_bbox": [[100, 100, 200, 200]], "red_bbox": [[100, 100, 200, 200]]},
            [1],
            {"red": 1, "green": 1},
        ),
        (
            "obj_spatial_relation_oo_mv",
            {"blue_bbox": [[100, 100, 200, 200]], "red_bbox": [[100, 100, 200, 200]]},
            [0, 2],
            {"red": 0, "blue": 2},
        ),
        (
            "spatial_imagination_oc_mv",
            {
                "blue_bbox": [[100, 100, 200, 200]],
                "green_bbox": [[100, 100, 200, 200]],
                "red_bbox": [[100, 100, 200, 200]],
            },
            [3, 2, 0],
            {"green": 3, "blue": 2, "red": 0},
        ),
        (
            "spatial_imagination_oo_mv",
            {
                "yellow_bbox": [[100, 100, 200, 200]],
                "red_bbox": [[100, 100, 200, 200]],
                "green_bbox": [[100, 100, 200, 200]],
                "blue_bbox": [[100, 100, 200, 200]],
            },
            [3, 2, 1, 0],
            {"green": 3, "blue": 2, "red": 1, "yellow": 0},
        ),
        (
            "spatial_imagination_oo_mv",
            {
                "black_bbox": [[100, 100, 200, 200]],
                "red_bbox": [[100, 100, 200, 200]],
                "green_bbox": [[100, 100, 200, 200]],
                "blue_bbox": [[100, 100, 200, 200]],
            },
            [3, 2, 1, 0],
            {"green": 3, "blue": 2, "red": 1, "black": 0},
        ),
    ],
)
def test_bbox_routing_follows_task_slots_not_json_field_order(
    category: str,
    fields: dict[str, list[list[int]]],
    indices: list[int],
    expected: dict[str, int],
) -> None:
    """Use the official slot assignment even when JSON keys are reordered."""

    row: dict[str, object] = {"bbox_img_idx": [indices], **fields}
    overlays = spar_reader._bbox_overlays(row, 4, "fixture.jsonl", 0, category=category)

    assert {
        str(overlay["name"]): image_index
        for image_index, image_overlays in enumerate(overlays)
        for overlay in image_overlays
    } == expected


def test_selection_rows_are_sorted_by_canonical_record_id(tmp_path: Path) -> None:
    """Do not confuse stable source-index order with canonical WDS key order."""

    rows = [
        {
            "source": "scannetpp",
            "source_file": "scannetpp/qa/train/example.jsonl",
            "source_row": source_row,
        }
        for source_row in range(8)
    ]
    rows.reverse()
    selection = tmp_path / "selection.jsonl"
    selection.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    selected = spar_reader._selection_rows(selection)
    record_ids = tuple(spar_reader._record_id_for_index(row) for row in selected)

    assert record_ids == tuple(sorted(record_ids))
