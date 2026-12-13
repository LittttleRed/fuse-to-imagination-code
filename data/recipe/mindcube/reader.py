"""Canonical reader driven by the audited MindCube full-corpus selection."""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
import json
from pathlib import Path, PurePosixPath

from data.combine_bev.contracts.manifest import (
    COMBINE_BEV_METADATA_KEY,
    SOURCE_MANIFEST_SCHEMA as COMBINE_BEV_SOURCE_MANIFEST_SCHEMA,
)
from data.pipeline.error import DatasetProcessingError
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.pipeline.source import SourceReader
from data.recipe.mindcube.constants import (
    MINDCUBE_INCLUDED_SCENE_TYPES,
    MINDCUBE_METADATA_KEY,
    MINDCUBE_RAW_FILE,
    MINDCUBE_SOURCE_SCHEMA,
)
from data.recipe.mindcube.source import MindCubeSource, mindcube_scene_type
from data.spatial_interleave.contracts import (
    SPATIAL_INTERLEAVE_METADATA_KEY,
    SpatialInterleaveImage,
    SpatialInterleaveManifest,
)
from data.utils.json import normalize_json
from data.utils.media import mime_type_from_extension


_CATEGORY_NORMALIZATION = {"OO": "O-O", "PO": "P-O"}


class MindCubeReader(SourceReader[ProcessedRecord]):
    """Stream selected full-corpus MindCube rows in canonical record order."""

    def read(
        self,
        root: Path,
    ) -> Generator[tuple[ProcessedRecord, ...], None, None]:
        """Yield bounded canonical batches without loading either JSONL in full."""

        if not isinstance(self.source, MindCubeSource):
            raise TypeError("MindCubeReader requires MindCubeSource")
        data_root = root.expanduser().resolve()
        raw_path = data_root / MINDCUBE_RAW_FILE
        selection_path = data_root / self.source.selection_file
        batch: list[ProcessedRecord] = []
        selection = _selection_rows(selection_path)
        offsets = _selected_row_offsets(raw_path, selection)

        with raw_path.open("r", encoding="utf-8") as raw_file:
            for selected in selection:
                source_row = selected["source_row"]
                if type(source_row) is not int:
                    raise DatasetProcessingError(
                        "selection source_row must be an integer"
                    )
                raw_file.seek(offsets[source_row])
                raw = _json_object(raw_file.readline(), raw_path, source_row + 1)
                batch.append(
                    _processed_record(
                        raw,
                        selected,
                        source_root=data_root,
                        source_row=source_row,
                        selection_file=self.source.selection_file,
                    )
                )
                if len(batch) == self.batch_size:
                    yield tuple(batch)
                    batch.clear()
        if batch:
            yield tuple(batch)


def _selection_rows(path: Path) -> tuple[dict[str, object], ...]:
    """Read the lightweight index in strict canonical record-id order."""

    identified: list[tuple[str, dict[str, object]]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            value = _json_object(line, path, line_number)
            if set(value) != {"id", "source_row", "scene_type", "image_count"}:
                raise DatasetProcessingError(
                    f"{path.name} line {line_number} has invalid fields"
                )
            sample_id = value.get("id")
            source_row = value.get("source_row")
            if not isinstance(sample_id, str) or not sample_id:
                raise DatasetProcessingError(
                    f"{path.name} line {line_number} has invalid id"
                )
            if type(source_row) is not int or source_row < 0:
                raise DatasetProcessingError(
                    f"{path.name} line {line_number} has invalid source_row"
                )
            identified.append((sample_id, value))
    if not identified:
        raise DatasetProcessingError("MindCube selection index must not be empty")
    identified.sort(key=lambda item: item[0])
    _reject_duplicate_ids(identified, "MindCube")
    return tuple(row for _, row in identified)


def _selected_row_offsets(
    path: Path,
    selection: Sequence[Mapping[str, object]],
) -> dict[int, int]:
    """Scan raw JSONL once and retain offsets for selected source rows."""

    remaining = {int(row["source_row"]) for row in selection}
    offsets: dict[int, int] = {}
    with path.open("r", encoding="utf-8") as file:
        source_row = 0
        while remaining:
            offset = file.tell()
            line = file.readline()
            if not line:
                break
            if source_row in remaining:
                offsets[source_row] = offset
                remaining.remove(source_row)
            source_row += 1
    if remaining:
        raise DatasetProcessingError(
            f"MindCube selection references missing source rows: "
            f"{sorted(remaining)[:3]}"
        )
    return offsets


def _reject_duplicate_ids(
    identified: Sequence[tuple[str, Mapping[str, object]]],
    dataset: str,
) -> None:
    """Reject adjacent duplicate ids after canonical sorting."""

    for previous, current in zip(identified, identified[1:]):
        if previous[0] == current[0]:
            raise DatasetProcessingError(
                f"{dataset} selection has duplicate canonical record id: {current[0]}"
            )


def _processed_record(
    row: Mapping[str, object],
    index: Mapping[str, object],
    *,
    source_root: Path,
    source_row: int,
    selection_file: str,
) -> ProcessedRecord:
    """Map one indexed raw row into the shared spatial-interleave contract."""

    sample_id = _required_string(row, "id", source_row)
    if sample_id != index.get("id"):
        raise DatasetProcessingError(
            f"MindCube selection id mismatch at source row {source_row}"
        )
    scene_type = mindcube_scene_type(sample_id)
    if (
        scene_type != index.get("scene_type")
        or scene_type not in MINDCUBE_INCLUDED_SCENE_TYPES
    ):
        raise DatasetProcessingError(
            f"MindCube selection contains excluded scene type at row {source_row}"
        )
    question = _required_string(row, "question", source_row)
    answer = _required_string(row, "gt_answer", source_row)
    sample_type = _sample_type(row.get("type"), source_row)
    raw_categories = _string_sequence(row.get("category"), "category", source_row)
    categories = tuple(
        _CATEGORY_NORMALIZATION.get(category, category) for category in raw_categories
    )
    meta_info = normalize_json(row.get("meta_info"))
    images_payload = _string_sequence(row.get("images"), "images", source_row)
    if len(images_payload) < 2 or len(images_payload) != index.get("image_count"):
        raise DatasetProcessingError(
            f"MindCube image count mismatch at source row {source_row}"
        )

    media: list[MediaInput] = []
    images: list[SpatialInterleaveImage] = []
    for image_index, relative in enumerate(images_payload, start=1):
        media_input, image = _image_entry(
            source_root,
            relative,
            index=image_index,
        )
        media.append(media_input)
        images.append(image)

    task_metadata: dict[str, object] = {
        "benchmark": "mindcube",
        "question_type": scene_type,
        "raw_question_type": sample_id.split("_", 1)[0],
        "task_type": scene_type,
        "sample_type": sample_type,
        "categories": list(categories),
        "raw_categories": list(raw_categories),
        "meta_info": meta_info,
        "source_file": MINDCUBE_RAW_FILE,
        "source_row": source_row,
        "selection_file": selection_file,
    }
    if "img_time" in row:
        task_metadata["img_time"] = normalize_json(row["img_time"])
    manifest = SpatialInterleaveManifest(
        question=question,
        answer=answer,
        images=tuple(images),
        metadata=task_metadata,
    )
    mindcube_metadata = {
        "schema_version": MINDCUBE_SOURCE_SCHEMA,
        **task_metadata,
    }
    return ProcessedRecord(
        subset="mindcube",
        split="train",
        id=sample_id,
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
            MINDCUBE_METADATA_KEY: mindcube_metadata,
            SPATIAL_INTERLEAVE_METADATA_KEY: manifest.to_metadata(),
            COMBINE_BEV_METADATA_KEY: _combine_bev_metadata(manifest),
        },
    )


def _combine_bev_metadata(manifest: SpatialInterleaveManifest) -> dict[str, object]:
    """Expose selected MindCube records to the existing Combine-BEV contract."""

    return {
        "schema_version": COMBINE_BEV_SOURCE_MANIFEST_SCHEMA,
        "question": manifest.question,
        "answer": manifest.answer,
        "options": {},
        "images": [image.to_dict() for image in manifest.images],
        "metadata": {
            "source": "mindcube",
            "question_type": manifest.metadata["question_type"],
            "sample_type": manifest.metadata["sample_type"],
            "categories": list(manifest.metadata["categories"]),
        },
    }


def _image_entry(
    source_root: Path,
    value: str,
    *,
    index: int,
) -> tuple[MediaInput, SpatialInterleaveImage]:
    """Resolve one source-relative MindCube image."""

    logical_path = _portable_media_path(value)
    path = source_root.joinpath(*logical_path.parts)
    if not path.is_file():
        raise DatasetProcessingError(f"MindCube image does not exist: {path}")
    extension = logical_path.suffix.lower().removeprefix(".")
    mime_type = mime_type_from_extension(extension)
    if mime_type is None:
        raise DatasetProcessingError(
            f"unsupported MindCube image extension: {logical_path.suffix}"
        )
    media_id = f"view_{index:03d}"
    return (
        MediaInput(
            media_id=media_id,
            extension=extension,
            mime_type=mime_type,
            payload=path,
        ),
        SpatialInterleaveImage(
            image_id=str(index),
            media_id=media_id,
            metadata={"path": logical_path.as_posix()},
        ),
    )


def _json_object(line: str, path: Path, line_number: int) -> dict[str, object]:
    """Parse one JSONL object with physical provenance."""

    try:
        value = json.loads(line)
    except json.JSONDecodeError as error:
        raise DatasetProcessingError(
            f"invalid JSON in {path.name} line {line_number}: {error}"
        ) from error
    if not isinstance(value, dict):
        raise DatasetProcessingError(
            f"{path.name} line {line_number} must be a JSON object"
        )
    return value


def _required_string(
    row: Mapping[str, object],
    field: str,
    source_row: int,
) -> str:
    """Read one required raw string field."""

    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise DatasetProcessingError(
            f"MindCube source row {source_row} requires non-empty {field}"
        )
    return value


def _sample_type(value: object, source_row: int) -> str:
    """Normalize MindCube's mixed string/integer sample type."""

    if isinstance(value, bool) or not isinstance(value, str | int):
        raise DatasetProcessingError(
            f"MindCube source row {source_row} has invalid type"
        )
    normalized = str(value)
    if not normalized:
        raise DatasetProcessingError(f"MindCube source row {source_row} has empty type")
    return normalized


def _string_sequence(
    value: object,
    name: str,
    source_row: int,
) -> tuple[str, ...]:
    """Read one non-empty JSON array of non-empty strings."""

    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise DatasetProcessingError(
            f"MindCube source row {source_row} {name} must be an array"
        )
    if not value or not all(isinstance(item, str) and item for item in value):
        raise DatasetProcessingError(
            f"MindCube source row {source_row} {name} contains invalid values"
        )
    return tuple(value)


def _portable_media_path(value: str) -> PurePosixPath:
    """Validate one source-relative image path."""

    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.name:
        raise DatasetProcessingError(f"unsafe MindCube image path: {value}")
    return path
