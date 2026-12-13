"""MathCanvas-Instruct canonical source-row mapping contracts."""

from collections.abc import Callable

import pytest

from data.pipeline.error import DatasetProcessingError
from data.pipeline.record import ProcessedRecord
from data.recipe.math_canvas_instruct.reader import _processed_record


def _record(row: dict[str, object]) -> ProcessedRecord:
    """Map one synthetic row with deterministic physical provenance."""

    return _processed_record(
        row,
        config="Algebra",
        subset="algebra",
        source_file="data/train/Algebra-00000-of-00001.parquet",
        source_row=3,
        partition_row=7,
        record_index=7,
    )


def test_math_canvas_reader_maps_interleaved_trajectory(
    math_canvas_row: Callable[[str], dict[str, object]],
) -> None:
    """Preserve question, generated image, readback, answer, and provenance."""

    record = _record(math_canvas_row("mathcanvas-7"))

    assert record.record_id == "algebra/train/00000007"
    assert [media.media_id for media in record.media] == [
        "question_000",
        "solution_000",
    ]
    assert [media.extension for media in record.media] == ["png", "png"]
    assert [media.payload for media in record.media] == [
        b"question-image",
        b"solution-image",
    ]
    assert [item.to_dict() for item in record.items] == [
        {"type": "text", "role": "user", "text": "Solve the problem."},
        {
            "type": "image",
            "role": "user",
            "media_id": "question_000",
            "media_role": "understanding",
        },
        {
            "type": "text",
            "role": "assistant",
            "text": "Construct a diagram.",
        },
        {
            "type": "image",
            "role": "assistant",
            "media_id": "solution_000",
            "media_role": "generation",
        },
        {
            "type": "text",
            "role": "assistant",
            "text": "Therefore, x = 2.",
        },
    ]
    assert record.metadata == {
        "source_file": "data/train/Algebra-00000-of-00001.parquet",
        "source_row": 3,
        "record_index": 7,
        "source_record_id": "mathcanvas-7",
        "source_config": "Algebra",
        "answer": "2",
        "options": [
            {"letter": "A", "value": "1"},
            {"letter": "B", "value": "2"},
        ],
        "knowledge": "Algebra",
        "subknowledge": "Equations",
        "question_image_paths": ["images/mathcanvas-7-question.png"],
        "solution_image_paths": ["images/mathcanvas-7-solution.png"],
    }


def test_math_canvas_reader_accepts_text_only_question(
    math_canvas_row: Callable[[str], dict[str, object]],
) -> None:
    """Allow a text question while retaining generated visual reasoning."""

    row = math_canvas_row("text-question")
    row["question_interleave"] = [
        {"type": "text", "content": "Solve the problem.", "index": 0}
    ]
    row["question_images"] = []

    record = _record(row)

    assert [media.media_id for media in record.media] == ["solution_000"]
    assert record.metadata["question_image_paths"] == []


def test_math_canvas_reader_preserves_empty_upstream_option_value(
    math_canvas_row: Callable[[str], dict[str, object]],
) -> None:
    """Preserve the two known blank option values in the pinned snapshot."""

    row = math_canvas_row("blank-option")
    row["options"] = [{"letter": "A", "value": ""}]

    record = _record(row)

    assert record.metadata["options"] == [{"letter": "A", "value": ""}]


@pytest.mark.parametrize(
    "case",
    [
        "unknown_type",
        "noncanonical_index",
        "image_count",
        "unsafe_path",
        "empty_bytes",
        "invalid_option",
    ],
)
def test_math_canvas_reader_rejects_malformed_trajectory(
    math_canvas_row: Callable[[str], dict[str, object]],
    case: str,
) -> None:
    """Reject broken interleave, media, path, and option contracts."""

    row = math_canvas_row("invalid")
    solution = row["solution_interleave"]
    assert isinstance(solution, list)
    image_segment = solution[1]
    assert isinstance(image_segment, dict)

    if case == "unknown_type":
        image_segment["type"] = "video"
    elif case == "noncanonical_index":
        image_segment["index"] = 1
    elif case == "image_count":
        row["solution_images"] = []
    elif case == "unsafe_path":
        image_segment["content"] = "../unsafe.png"
    elif case == "empty_bytes":
        images = row["solution_images"]
        assert isinstance(images, list)
        image = images[0]
        assert isinstance(image, dict)
        image["bytes"] = b""
    else:
        row["options"] = [{"letter": "A"}]

    with pytest.raises(DatasetProcessingError):
        _record(row)
