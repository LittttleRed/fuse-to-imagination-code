"""Tests for compact key-object annotation overlays."""

from __future__ import annotations

from data.combine_bev.engine.key_object_guidance import (
    _annotation_marker_radius,
    _draw_key_object_annotation,
)


class _RecordingDraw:
    """Record the PIL drawing calls relevant to annotation styling."""

    def __init__(self) -> None:
        self.ellipses: list[tuple[tuple[float, ...], dict[str, object]]] = []
        self.texts: list[tuple[tuple[float, float], str, dict[str, object]]] = []

    def ellipse(self, box: tuple[float, ...], **kwargs: object) -> None:
        """Record one marker circle."""

        self.ellipses.append((box, kwargs))

    def textbbox(self, *_args: object, **_kwargs: object) -> tuple[int, ...]:
        """Return a deterministic glyph bounding box."""

        return 0, 2, 30, 14

    def text(
        self,
        position: tuple[float, float],
        label: str,
        **kwargs: object,
    ) -> None:
        """Record one text overlay."""

        self.texts.append((position, label, kwargs))


def test_key_object_annotation_uses_plain_colored_text_and_compact_dot() -> None:
    """Avoid opaque label boxes, borders, and text strokes over geometry."""

    draw = _RecordingDraw()
    font = object()

    _draw_key_object_annotation(
        draw=draw,  # type: ignore[arg-type]
        image_size=(768, 576),
        point_xy=(100.0, 120.0),
        label="chair",
        color=(230, 25, 75),
        font=font,  # type: ignore[arg-type]
    )

    assert _annotation_marker_radius((768, 576)) == 5
    assert draw.ellipses == [((95.0, 115.0, 105.0, 125.0), {"fill": (230, 25, 75)})]
    assert len(draw.texts) == 1
    _, label, text_style = draw.texts[0]
    assert label == "chair"
    assert text_style == {"fill": (230, 25, 75), "font": font}


def test_key_object_marker_radius_scales_for_large_images() -> None:
    """Retain proportional markers without restoring the former minimum size."""

    assert _annotation_marker_radius((1000, 1000)) == 8


def test_key_object_labels_avoid_previously_occupied_text() -> None:
    """Move a nearby label to another side instead of overlapping text."""

    draw = _RecordingDraw()
    font = object()
    occupied: list[tuple[int, int, int, int]] = []

    for label in ("chair", "table"):
        _draw_key_object_annotation(
            draw=draw,  # type: ignore[arg-type]
            image_size=(200, 160),
            point_xy=(100.0, 120.0),
            label=label,
            color=(230, 25, 75),
            font=font,  # type: ignore[arg-type]
            occupied_text_boxes=occupied,
        )

    assert len(occupied) == 2
    first, second = occupied
    assert first[2] < second[0] or second[2] < first[0]
