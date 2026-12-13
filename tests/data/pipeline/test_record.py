"""Build-time logical record contracts."""

from typing import Any, cast

import pytest

from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem


@pytest.mark.parametrize(
    ("updates", "exception", "message"),
    [
        ({"payload": "media.jpg"}, TypeError, "media payload"),
        ({"width": 0}, ValueError, "width must be positive"),
        ({"height": -1}, ValueError, "height must be positive"),
        ({"extension": "JPG"}, ValueError, "extension must contain"),
    ],
)
def test_media_input_rejects_invalid_payload_metadata(
    updates: dict[str, object],
    exception: type[Exception],
    message: str,
) -> None:
    """Reject payload and metadata that cannot enter deterministic writing."""

    values: dict[str, object] = {
        "media_id": "m0",
        "extension": "jpg",
        "mime_type": "image/jpeg",
        "payload": b"media",
    }
    values.update(updates)

    with pytest.raises(exception, match=message):
        MediaInput(**cast(Any, values))


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"type": "text", "role": "user"}, "text items require text"),
        (
            {
                "type": "text",
                "role": "user",
                "text": "question",
                "media_id": "m0",
            },
            "text items must not reference media",
        ),
        (
            {
                "type": "image",
                "role": "user",
                "text": "unexpected",
                "media_id": "m0",
                "media_role": "understanding",
            },
            "media items must not contain text",
        ),
        (
            {"type": "image", "role": "user"},
            "media items require media_id and media_role",
        ),
        (
            {
                "type": "image",
                "role": "user",
                "media_id": "m0",
                "media_role": "invalid",
            },
            "unsupported media_role",
        ),
    ],
)
def test_record_item_rejects_invalid_shape(
    values: dict[str, object],
    message: str,
) -> None:
    """Keep text and media item representations disjoint and complete."""

    with pytest.raises(ValueError, match=message):
        RecordItem(**cast(Any, values))


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("empty_items", "at least one item"),
        ("duplicate_media", "media_id values must be unique"),
        ("unknown_reference", "unknown media_id"),
    ],
)
def test_processed_record_rejects_invalid_logical_structure(
    case: str,
    message: str,
) -> None:
    """Reject incomplete records and inconsistent internal media references."""

    media = (
        MediaInput("m0", "jpg", "image/jpeg", b"media"),
    )
    items = (RecordItem("text", "user", text="question"),)
    if case == "empty_items":
        items = ()
    elif case == "duplicate_media":
        media = (media[0], media[0])
    else:
        items = (
            RecordItem(
                "image",
                "user",
                media_id="missing",
                media_role="understanding",
            ),
        )

    with pytest.raises(ValueError, match=message):
        ProcessedRecord(
            subset="default",
            split="train",
            id="000000",
            media=media,
            items=items,
            metadata={},
        )
