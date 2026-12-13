"""Canonical reader for manifest-bound local CA-VQA selections."""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from contextlib import ExitStack
import json
from pathlib import Path, PurePosixPath
import re

from data.combine_bev.contracts.manifest import (
    COMBINE_BEV_METADATA_KEY,
    SOURCE_MANIFEST_SCHEMA as COMBINE_BEV_SOURCE_MANIFEST_SCHEMA,
)
from data.pipeline.error import DatasetProcessingError
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.pipeline.source import SourceReader
from data.recipe.published_index import published_manifest_file
from data.recipe.ca_vqa.constants import (
    CA_VQA_METADATA_KEY,
    CA_VQA_RECORDS_FILE,
    CA_VQA_SOURCE_SCHEMA,
)
from data.recipe.ca_vqa.source import CAVQASource
from data.spatial_interleave.contracts import (
    SPATIAL_INTERLEAVE_METADATA_KEY,
    SpatialInterleaveImage,
    SpatialInterleaveManifest,
)
from data.utils.json import normalize_json
from data.utils.media import mime_type_from_extension


_OPTION_LINE = re.compile(r"^\s*([A-F])\s*[.)]\s*(.+?)\s*$")
_ANSWER_INSTRUCTION = re.compile(
    r"\n?\s*Answer with the option(?:'s)? letter.*$",
    re.IGNORECASE | re.DOTALL,
)


class CAVQAReader(SourceReader[ProcessedRecord]):
    """Stream selected CA-VQA rows in canonical record order."""

    def read(
        self,
        root: Path,
    ) -> Generator[tuple[ProcessedRecord, ...], None, None]:
        """Yield bounded canonical batches in selected-index order."""

        if not isinstance(self.source, CAVQASource):
            raise TypeError("CAVQAReader requires CAVQASource")
        source_root = root.expanduser().resolve()
        selection_path = source_root / self.source.selection_file
        published = self.source.manifest_file == published_manifest_file("CA-VQA")
        batch: list[ProcessedRecord] = []
        selected = _selection_offsets(selection_path)
        source_path = source_root / CA_VQA_RECORDS_FILE
        source_offsets = (
            _source_offsets(source_path, {item[0] for item in selected})
            if published
            else {}
        )
        with ExitStack() as stack:
            file = stack.enter_context(selection_path.open("r", encoding="utf-8"))
            source_file = (
                stack.enter_context(source_path.open("r", encoding="utf-8"))
                if published
                else None
            )
            for _, offset, selection_row in selected:
                file.seek(offset)
                row = _json_object(
                    file.readline(),
                    selection_path,
                    selection_row + 1,
                )
                if published:
                    assert source_file is not None
                    source_file.seek(source_offsets[row["id"]])
                    source_row = _json_object(
                        source_file.readline(), source_path, selection_row + 1
                    )
                    for key in ("id", "task", "images", "image_count", "source"):
                        if row[key] != source_row.get(key):
                            raise DatasetProcessingError(
                                f"CA-VQA published locator differs from source: {row['id']}"
                            )
                    row = source_row
                batch.append(
                    _processed_record(
                        row,
                        source_root=source_root,
                        selection_file=self.source.selection_file,
                        selection_row=selection_row,
                    )
                )
                if len(batch) == self.batch_size:
                    yield tuple(batch)
                    batch.clear()
        if batch:
            yield tuple(batch)


def _source_offsets(path: Path, selected_ids: set[str]) -> dict[str, int]:
    """Locate selected questions in user-downloaded CA-VQA records."""

    if not path.is_file():
        raise DatasetProcessingError(
            f"CA-VQA published selection needs downloaded {CA_VQA_RECORDS_FILE}: {path}"
        )
    offsets: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as file:
        line_number = 0
        while True:
            offset = file.tell()
            line = file.readline()
            if not line:
                break
            line_number += 1
            row = _json_object(line, path, line_number)
            sample_id = row.get("id")
            if sample_id in selected_ids:
                if sample_id in offsets:
                    raise DatasetProcessingError(
                        f"duplicate CA-VQA source id: {sample_id}"
                    )
                offsets[sample_id] = offset
    missing = selected_ids - offsets.keys()
    if missing:
        raise DatasetProcessingError(
            f"CA-VQA source is missing {len(missing)} published selection ids"
        )
    return offsets


def _selection_offsets(path: Path) -> tuple[tuple[str, int, int], ...]:
    """Index prepared rows by canonical id without retaining row payloads."""

    selected: list[tuple[str, int, int]] = []
    with path.open("r", encoding="utf-8") as file:
        selection_row = 0
        while True:
            offset = file.tell()
            line = file.readline()
            if not line:
                break
            row = _json_object(line, path, selection_row + 1)
            sample_id = _required_string(row, "id", selection_row)
            selected.append((sample_id, offset, selection_row))
            selection_row += 1
    if not selected:
        raise DatasetProcessingError("CA-VQA selection must not be empty")
    selected.sort(key=lambda item: item[0])
    for previous, current in zip(selected, selected[1:]):
        if previous[0] == current[0]:
            raise DatasetProcessingError(
                f"CA-VQA selection has duplicate canonical record id: {current[0]}"
            )
    return tuple(selected)


def _processed_record(
    row: Mapping[str, object],
    *,
    source_root: Path,
    selection_file: str,
    selection_row: int,
) -> ProcessedRecord:
    """Map one prepared CA-VQA row into the shared spatial contract."""

    sample_id = _required_string(row, "id", selection_row)
    raw_question = _required_string(row, "question", selection_row)
    raw_answer = _required_string(row, "answer", selection_row)
    task = _required_string(row, "task", selection_row)
    stratum = _required_string(row, "stratum", selection_row)
    question, options = _question_and_options(raw_question, task, selection_row)
    answer = raw_answer.strip()
    if options:
        answer = answer.upper()
        if answer not in options:
            raise DatasetProcessingError(
                f"CA-VQA answer is not an option at selection row {selection_row}"
            )
    image_paths = _string_sequence(row.get("images"), "images", selection_row)
    if len(image_paths) != row.get("image_count"):
        raise DatasetProcessingError(
            f"CA-VQA image count mismatch at selection row {selection_row}"
        )
    media: list[MediaInput] = []
    images: list[SpatialInterleaveImage] = []
    for image_index, relative in enumerate(image_paths, start=1):
        media_input, image = _image_entry(
            source_root,
            relative,
            index=image_index,
        )
        media.append(media_input)
        images.append(image)
    source = row.get("source")
    if not isinstance(source, Mapping):
        raise DatasetProcessingError(
            f"CA-VQA source must be an object at selection row {selection_row}"
        )
    metadata: dict[str, object] = {
        "benchmark": "ca_vqa",
        "task_type": task,
        "task": task,
        "stratum": stratum,
        "visual_group_id": _required_string(row, "visual_group_id", selection_row),
        "source": normalize_json(source),
        "source_ordinal": row.get("ordinal"),
        "selection_file": selection_file,
        "selection_row": selection_row,
    }
    camera_metadata = row.get("camera_metadata")
    if isinstance(camera_metadata, str) and camera_metadata:
        metadata["camera_metadata"] = _portable_path(
            camera_metadata, "camera_metadata"
        ).as_posix()
    manifest = SpatialInterleaveManifest(
        question=question,
        answer=answer,
        options=options,
        images=tuple(images),
        metadata=metadata,
    )
    return ProcessedRecord(
        subset="ca_vqa",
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
            CA_VQA_METADATA_KEY: {
                "schema_version": CA_VQA_SOURCE_SCHEMA,
                **metadata,
            },
            SPATIAL_INTERLEAVE_METADATA_KEY: manifest.to_metadata(),
            COMBINE_BEV_METADATA_KEY: _combine_bev_metadata(manifest),
        },
    )


def _question_and_options(
    question: str,
    task: str,
    selection_row: int,
) -> tuple[str, dict[str, str]]:
    """Separate inline multichoice options from the natural-language question."""

    if task != "multichoice":
        return question.strip(), {}
    without_instruction = _ANSWER_INSTRUCTION.sub("", question).strip()
    lines = without_instruction.splitlines()
    options: dict[str, str] = {}
    question_lines: list[str] = []
    for line in lines:
        match = _OPTION_LINE.fullmatch(line)
        if match is None:
            if options:
                raise DatasetProcessingError(
                    f"text follows CA-VQA options at selection row {selection_row}"
                )
            question_lines.append(line)
            continue
        key = match.group(1)
        if key in options:
            raise DatasetProcessingError(
                f"duplicate CA-VQA option at selection row {selection_row}"
            )
        options[key] = match.group(2)
    normalized_question = "\n".join(question_lines).strip()
    if not normalized_question or len(options) < 2:
        raise DatasetProcessingError(
            f"invalid CA-VQA multichoice prompt at selection row {selection_row}"
        )
    return normalized_question, options


def _combine_bev_metadata(manifest: SpatialInterleaveManifest) -> dict[str, object]:
    """Expose CA-VQA records to the shared Combine-BEV transform."""

    return {
        "schema_version": COMBINE_BEV_SOURCE_MANIFEST_SCHEMA,
        "question": manifest.question,
        "answer": manifest.answer,
        "options": dict(manifest.options),
        "images": [image.to_dict() for image in manifest.images],
        "metadata": {
            "source": "ca_vqa",
            "task": manifest.metadata["task"],
            "stratum": manifest.metadata["stratum"],
        },
    }


def _image_entry(
    source_root: Path,
    value: str,
    *,
    index: int,
) -> tuple[MediaInput, SpatialInterleaveImage]:
    """Resolve one CA-VQA RGB frame."""

    relative = _portable_path(value, "image path")
    path = source_root.joinpath(*relative.parts)
    if not path.is_file():
        raise DatasetProcessingError(f"CA-VQA image does not exist: {path}")
    extension = relative.suffix.lower().removeprefix(".")
    mime_type = mime_type_from_extension(extension)
    if mime_type is None:
        raise DatasetProcessingError(f"unsupported CA-VQA image: {relative}")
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
            metadata={"path": relative.as_posix()},
        ),
    )


def _string_sequence(value: object, name: str, row: int) -> tuple[str, ...]:
    """Read one non-empty sequence of non-empty strings."""

    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise DatasetProcessingError(f"CA-VQA {name} must be an array at row {row}")
    result = tuple(value)
    if not result or any(not isinstance(item, str) or not item for item in result):
        raise DatasetProcessingError(f"CA-VQA {name} is invalid at row {row}")
    return result


def _required_string(row: Mapping[str, object], name: str, index: int) -> str:
    """Read one required non-empty string."""

    value = row.get(name)
    if not isinstance(value, str) or not value:
        raise DatasetProcessingError(f"CA-VQA {name} is invalid at row {index}")
    return value


def _portable_path(value: object, name: str) -> PurePosixPath:
    """Require one portable non-traversing relative path."""

    if not isinstance(value, str) or not value:
        raise DatasetProcessingError(f"{name} must be a non-empty string")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.name:
        raise DatasetProcessingError(f"unsafe CA-VQA {name}: {value}")
    return path


def _json_object(line: str, path: Path, line_number: int) -> dict[str, object]:
    """Parse one JSONL object with physical provenance."""

    try:
        value = json.loads(line)
    except json.JSONDecodeError as error:
        raise DatasetProcessingError(
            f"invalid JSON in {path.name} line {line_number}"
        ) from error
    if not isinstance(value, dict):
        raise DatasetProcessingError(
            f"{path.name} line {line_number} must be a JSON object"
        )
    return value
