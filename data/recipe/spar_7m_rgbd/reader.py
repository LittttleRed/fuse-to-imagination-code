"""Canonical SPAR reader with in-memory bounding-box rendering."""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from contextlib import ExitStack
from io import BytesIO
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from typing import BinaryIO

from PIL import Image, ImageDraw

from data.combine_bev.contracts.manifest import (
    COMBINE_BEV_METADATA_KEY,
    SOURCE_MANIFEST_SCHEMA as COMBINE_BEV_SOURCE_MANIFEST_SCHEMA,
)
from data.pipeline.error import DatasetProcessingError
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.pipeline.source import SourceReader
from data.recipe.spar_7m_rgbd.constants import (
    SPAR_METADATA_KEY,
    SPAR_QUALITY_CATEGORIES,
    SPAR_SOURCE_SCHEMA,
)
from data.recipe.spar_7m_rgbd.source import SPARSource
from data.spatial_interleave.contracts import (
    SPATIAL_INTERLEAVE_METADATA_KEY,
    SpatialInterleaveImage,
    SpatialInterleaveManifest,
)
from data.utils.media import mime_type_from_extension


_OPTION_PATTERN = re.compile(r"(?m)^\s*([A-D])\.\s*(.*?)\s*$")
_BBOX_COLORS: Mapping[str, tuple[int, int, int]] = {
    "red": (255, 0, 0),
    "yellow": (255, 255, 0),
    "black": (0, 0, 0),
    "green": (0, 128, 0),
    "blue": (0, 0, 255),
}


class SPARReader(SourceReader[ProcessedRecord]):
    """Stream selected SPAR rows while keeping decoded records batch-bounded."""

    def read(
        self,
        root: Path,
    ) -> Generator[tuple[ProcessedRecord, ...], None, None]:
        """Yield canonical records in selection-index order."""

        source = self.source
        if not isinstance(source, SPARSource):
            raise TypeError("SPARReader requires SPARSource")
        source_root = root.expanduser().resolve()
        selection_path = source_root / source.selection_file
        selection = _selection_rows(selection_path)
        offsets = _selected_row_offsets(source_root, selection)
        batch: list[ProcessedRecord] = []
        with ExitStack() as stack:
            files: dict[str, BinaryIO] = {}
            for index in selection:
                source_file = _required_string(index, "source_file", "selection")
                source_row = _required_int(index, "source_row", "selection")
                file = files.get(source_file)
                if file is None:
                    file = stack.enter_context((source_root / source_file).open("rb"))
                    files[source_file] = file
                file.seek(offsets[(source_file, source_row)])
                raw_line = file.readline()
                try:
                    raw = json.loads(raw_line)
                except json.JSONDecodeError as error:
                    raise DatasetProcessingError(
                        f"invalid SPAR raw row {source_file}:{source_row + 1}"
                    ) from error
                if not isinstance(raw, Mapping):
                    raise DatasetProcessingError(
                        f"SPAR raw row {source_file}:{source_row + 1} must be an object"
                    )
                batch.append(
                    _processed_record(
                        raw,
                        index,
                        source_root=source_root,
                        source_row=source_row,
                        selection_file=source.selection_file,
                    )
                )
                if len(batch) == self.batch_size:
                    yield tuple(batch)
                    batch.clear()
        if batch:
            yield tuple(batch)


def _selection_rows(path: Path) -> tuple[dict[str, object], ...]:
    """Read and sort the lightweight selection by canonical record identity."""

    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise DatasetProcessingError(
                    f"invalid SPAR selection JSON at line {line_number}"
                ) from error
            if not isinstance(value, dict):
                raise DatasetProcessingError(
                    f"SPAR selection line {line_number} must be an object"
                )
            rows.append(value)
    if not rows:
        raise DatasetProcessingError("SPAR selection must not be empty")

    identified = sorted(
        ((_record_id_for_index(row), row) for row in rows),
        key=lambda item: item[0],
    )
    for previous, current in zip(identified, identified[1:]):
        if previous[0] == current[0]:
            raise DatasetProcessingError(
                f"SPAR selection has duplicate canonical record id: {current[0]}"
            )
    return tuple(row for _, row in identified)


def _selected_row_offsets(
    root: Path,
    selection: Sequence[Mapping[str, object]],
) -> dict[tuple[str, int], int]:
    """Scan each referenced QA file once and retain only selected line offsets."""

    targets: dict[str, set[int]] = {}
    for index in selection:
        source_file = _required_string(index, "source_file", "selection")
        source_row = _required_int(index, "source_row", "selection")
        targets.setdefault(source_file, set()).add(source_row)

    offsets: dict[tuple[str, int], int] = {}
    for source_file, rows in sorted(targets.items()):
        path = root.joinpath(*_portable_path(source_file).parts)
        remaining = set(rows)
        with path.open("rb") as file:
            source_row = 0
            while remaining:
                offset = file.tell()
                line = file.readline()
                if not line:
                    break
                if source_row in remaining:
                    offsets[(source_file, source_row)] = offset
                    remaining.remove(source_row)
                source_row += 1
        if remaining:
            raise DatasetProcessingError(
                f"SPAR selection references missing rows in {source_file}: "
                f"{sorted(remaining)[:3]}"
            )
    return offsets


def _processed_record(
    row: Mapping[str, object],
    index: Mapping[str, object],
    *,
    source_root: Path,
    source_row: int,
    selection_file: str,
) -> ProcessedRecord:
    """Map one selected SPAR QA row into the shared canonical contract."""

    source_name = _required_string(index, "source", "selection")
    source_file = _required_string(index, "source_file", "selection")
    category = _required_string(index, "category", "selection")
    raw_id = _required_string(row, "id", f"{source_file}:{source_row + 1}")
    if raw_id != index.get("id") or row.get("type") != category:
        raise DatasetProcessingError(
            f"SPAR selection/raw metadata mismatch at {source_file}:{source_row + 1}"
        )
    if category not in SPAR_QUALITY_CATEGORIES or index.get("split") != "train":
        raise DatasetProcessingError(
            "SPAR reader accepts only approved train categories"
        )
    raw_question = _conversation_text(row, "human", source_file, source_row)
    answer = _conversation_text(row, "gpt", source_file, source_row).strip().upper()
    question, options = _question_and_options(raw_question)
    if answer not in options:
        raise DatasetProcessingError(
            f"SPAR answer is not an option at {source_file}:{source_row + 1}"
        )

    image_values = _string_sequence(
        row.get("image"),
        "image",
        f"{source_file}:{source_row + 1}",
    )
    if len(image_values) != index.get("image_count"):
        raise DatasetProcessingError(
            f"SPAR image count mismatch at {source_file}:{source_row + 1}"
        )
    overlays = _bbox_overlays(
        row, len(image_values), source_file, source_row, category=category
    )
    media: list[MediaInput] = []
    images: list[SpatialInterleaveImage] = []
    for image_index, relative in enumerate(image_values, start=1):
        media_input, image = _image_entry(
            source_root,
            source_name,
            relative,
            overlays=overlays[image_index - 1],
            index=image_index,
        )
        media.append(media_input)
        images.append(image)

    record_id = _record_id_for_index(index)
    task_metadata: dict[str, object] = {
        "benchmark": "spar_7m_rgbd",
        "source": source_name,
        "source_id": raw_id,
        "question_type": category,
        "task_type": category,
        "answer_format": "multiple_choice",
        "source_file": source_file,
        "source_row": source_row,
        "selection_file": selection_file,
        "bbox_rendering": "in_memory_normalized_xyxy_official_route/v2",
    }
    manifest = SpatialInterleaveManifest(
        question=question,
        answer=answer,
        options=options,
        images=tuple(images),
        metadata=task_metadata,
    )
    return ProcessedRecord(
        subset="spar_7m_rgbd",
        split="train",
        id=record_id,
        media=tuple(media),
        items=(
            RecordItem(type="text", role="user", text=question),
            *(
                RecordItem(
                    type="image",
                    role="user",
                    media_id=image.media_id,
                    media_role="understanding",
                )
                for image in images
            ),
        ),
        metadata={
            SPAR_METADATA_KEY: {
                "schema_version": SPAR_SOURCE_SCHEMA,
                **task_metadata,
            },
            SPATIAL_INTERLEAVE_METADATA_KEY: manifest.to_metadata(),
            COMBINE_BEV_METADATA_KEY: _combine_bev_metadata(manifest),
        },
    )


def _record_id_for_index(index: Mapping[str, object]) -> str:
    """Return the canonical record id derivable from one selection row."""

    source_name = _required_string(index, "source", "selection")
    source_file = _required_string(index, "source_file", "selection")
    source_row = _required_int(index, "source_row", "selection")
    physical_identity = f"{source_file}\0{source_row}".encode()
    digest = hashlib.sha256(physical_identity).hexdigest()[:20]
    return f"{source_name}-{digest}"


def _combine_bev_metadata(manifest: SpatialInterleaveManifest) -> dict[str, object]:
    """Expose selected SPAR records to the Combine-BEV contract."""

    return {
        "schema_version": COMBINE_BEV_SOURCE_MANIFEST_SCHEMA,
        "question": manifest.question,
        "answer": manifest.answer,
        "options": dict(manifest.options),
        "images": [image.to_dict() for image in manifest.images],
        "metadata": {
            "source": "spar_7m_rgbd",
            "spar_source": manifest.metadata["source"],
            "question_type": manifest.metadata["question_type"],
            "answer_format": "multiple_choice",
        },
    }


def _question_and_options(text: str) -> tuple[str, dict[str, str]]:
    """Split one SPAR A-D option block from its question and instructions."""

    matches = list(_OPTION_PATTERN.finditer(text))
    if [match.group(1) for match in matches] != ["A", "B", "C", "D"]:
        raise DatasetProcessingError("SPAR question must contain one A-D option block")
    question = text[: matches[0].start()].strip()
    options = {match.group(1): match.group(2).strip() for match in matches}
    if not question or any(not value for value in options.values()):
        raise DatasetProcessingError("SPAR question/options must not be empty")
    return question, options


def _conversation_text(
    row: Mapping[str, object],
    role: str,
    source_file: str,
    source_row: int,
) -> str:
    """Return one non-empty SPAR conversation message."""

    conversations = row.get("conversations")
    if isinstance(conversations, Sequence) and not isinstance(
        conversations, str | bytes | bytearray
    ):
        for message in conversations:
            if not isinstance(message, Mapping) or message.get("from") != role:
                continue
            value = message.get("value")
            if isinstance(value, str) and value.strip():
                return value.strip()
    raise DatasetProcessingError(
        f"SPAR {source_file}:{source_row + 1} requires {role} conversation text"
    )


def _bbox_overlays(
    row: Mapping[str, object],
    image_count: int,
    source_file: str,
    source_row: int,
    *,
    category: str,
) -> tuple[tuple[dict[str, object], ...], ...]:
    """Map normalized SPAR boxes using the category's fixed color slots."""

    location = f"{source_file}:{source_row + 1}"
    present: dict[str, Sequence[object]] = {}
    for field, boxes in row.items():
        if not field.endswith("_bbox") or boxes is None:
            continue
        name = field.removesuffix("_bbox")
        if name not in _BBOX_COLORS:
            raise DatasetProcessingError(f"unsupported SPAR bbox color: {name}")
        if not isinstance(boxes, Sequence) or isinstance(
            boxes, str | bytes | bytearray
        ):
            raise DatasetProcessingError(f"SPAR {name}_bbox must be an array")
        present[name] = boxes
    result: list[list[dict[str, object]]] = [[] for _ in range(image_count)]
    if not present:
        if row.get("bbox_img_idx") is not None:
            raise DatasetProcessingError("SPAR bbox_img_idx exists without bbox fields")
        return tuple(tuple(items) for items in result)
    assignments = _bbox_color_slots(category, frozenset(present), location)
    index_groups = row.get("bbox_img_idx")
    if not isinstance(index_groups, Sequence) or isinstance(
        index_groups, str | bytes | bytearray
    ):
        raise DatasetProcessingError("SPAR bbox fields require bbox_img_idx")
    if any(len(boxes) != len(index_groups) for boxes in present.values()):
        raise DatasetProcessingError("SPAR bbox arrays and bbox_img_idx disagree")

    for object_index, indices in enumerate(index_groups):
        if (
            not isinstance(indices, Sequence)
            or isinstance(indices, str | bytes | bytearray)
            or len(indices) <= max(slot for _, slot in assignments)
        ):
            raise DatasetProcessingError(f"SPAR bbox_img_idx is invalid at {location}")
        for name, slot in assignments:
            image_index = indices[slot]
            if type(image_index) is not int or not 0 <= image_index < image_count:
                raise DatasetProcessingError(
                    f"SPAR bbox image index is invalid at {location}"
                )
            box = _bbox_xyxy(present[name][object_index], location)
            result[image_index].append(
                {
                    "name": name,
                    "color_rgb": list(_BBOX_COLORS[name]),
                    "bbox_xyxy": list(box),
                }
            )
    return tuple(tuple(items) for items in result)


def _bbox_color_slots(
    category: str,
    colors: frozenset[str],
    location: str,
) -> tuple[tuple[str, int], ...]:
    """Follow SPAR's task-specific bbox_img_idx slot order."""

    primary = {"red", "green", "blue"}
    if category == "obj_spatial_relation_oc_mv" and colors <= primary:
        return tuple((name, 0) for name in ("red", "blue", "green") if name in colors)
    if category == "obj_spatial_relation_oo_mv" and colors <= primary:
        names = tuple(name for name in ("red", "blue", "green") if name in colors)
        if len(names) == 2:
            return tuple((name, slot) for slot, name in enumerate(names))
    if category == "spatial_imagination_oc_mv" and colors == primary:
        return (("green", 0), ("blue", 1), ("red", 2))
    if category == "spatial_imagination_oo_mv" and primary <= colors:
        extra = colors - primary
        if extra in ({"yellow"}, {"black"}):
            return (
                ("green", 0),
                ("blue", 1),
                ("red", 2),
                (next(iter(extra)), 3),
            )
    raise DatasetProcessingError(
        f"SPAR bbox colors do not match category {category} at {location}"
    )


def _bbox_xyxy(value: object, location: str) -> tuple[int, int, int, int]:
    """Validate one integer SPAR XYXY box in 0..1000 coordinates."""

    if (
        not isinstance(value, Sequence)
        or isinstance(value, str | bytes | bytearray)
        or len(value) != 4
        or any(type(item) is not int for item in value)
    ):
        raise DatasetProcessingError(f"SPAR bbox is invalid at {location}")
    x1, y1, x2, y2 = value
    return int(x1), int(y1), int(x2), int(y2)


def _image_entry(
    source_root: Path,
    source_name: str,
    value: str,
    *,
    overlays: Sequence[Mapping[str, object]],
    index: int,
) -> tuple[MediaInput, SpatialInterleaveImage]:
    """Resolve one image and render source-owned bbox annotations in memory."""

    logical = _portable_path(value)
    source_relative = PurePosixPath(source_name) / "images" / logical
    path = source_root.joinpath(*source_relative.parts)
    if not path.is_file():
        raise DatasetProcessingError(f"SPAR image does not exist: {path}")
    extension = path.suffix.lower().removeprefix(".")
    mime_type = mime_type_from_extension(extension)
    if mime_type is None:
        raise DatasetProcessingError(f"unsupported SPAR image extension: {path.suffix}")
    payload: Path | bytes = path
    width: int | None = None
    height: int | None = None
    if overlays:
        payload, width, height = _render_bbox_bytes(path, overlays, extension)
    media_id = f"view_{index:03d}"
    return (
        MediaInput(
            media_id=media_id,
            extension=extension,
            mime_type=mime_type,
            payload=payload,
            width=width,
            height=height,
        ),
        SpatialInterleaveImage(
            image_id=str(index),
            media_id=media_id,
            metadata={
                "path": source_relative.as_posix(),
                "bbox_overlays": [dict(item) for item in overlays],
            },
        ),
    )


def _render_bbox_bytes(
    path: Path,
    overlays: Sequence[Mapping[str, object]],
    extension: str,
) -> tuple[bytes, int, int]:
    """Render deterministic colored rectangles without creating side files."""

    with Image.open(path) as opened:
        image = opened.convert("RGB")
    draw = ImageDraw.Draw(image)
    line_width = max(3, min(image.size) // 180)
    for overlay in overlays:
        box = overlay["bbox_xyxy"]
        color = overlay["color_rgb"]
        assert isinstance(box, list) and isinstance(color, list)
        x1, y1, x2, y2 = (int(item) for item in box)
        x1 = int(x1 * image.width / 1000)
        y1 = int(y1 * image.height / 1000)
        x2 = int(x2 * image.width / 1000)
        y2 = int(y2 * image.height / 1000)
        x1 = min(max(x1, 0), image.width - 1)
        y1 = min(max(y1, 0), image.height - 1)
        x2 = min(max(x2, 0), image.width - 1)
        y2 = min(max(y2, 0), image.height - 1)
        draw.rectangle((x1, y1, x2, y2), outline=tuple(color), width=line_width)
    buffer = BytesIO()
    if extension in {"jpg", "jpeg"}:
        image.save(buffer, format="JPEG", quality=95, subsampling=0)
    elif extension == "png":
        image.save(buffer, format="PNG")
    else:
        image.save(buffer, format=extension.upper())
    return buffer.getvalue(), image.width, image.height


def _required_string(row: Mapping[str, object], field: str, location: str) -> str:
    """Read one required non-empty string."""

    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise DatasetProcessingError(f"SPAR {location} requires string {field}")
    return value


def _required_int(row: Mapping[str, object], field: str, location: str) -> int:
    """Read one required non-negative integer."""

    value = row.get(field)
    if type(value) is not int or value < 0:
        raise DatasetProcessingError(f"SPAR {location} requires integer {field}")
    return value


def _string_sequence(value: object, field: str, location: str) -> tuple[str, ...]:
    """Read one non-empty array of non-empty strings."""

    if (
        not isinstance(value, Sequence)
        or isinstance(value, str | bytes | bytearray)
        or not value
        or any(not isinstance(item, str) or not item for item in value)
    ):
        raise DatasetProcessingError(f"SPAR {location} requires string array {field}")
    return tuple(value)  # type: ignore[arg-type]


def _portable_path(value: str) -> PurePosixPath:
    """Validate one source-relative path."""

    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.name:
        raise DatasetProcessingError(f"unsafe SPAR path: {value}")
    return path
