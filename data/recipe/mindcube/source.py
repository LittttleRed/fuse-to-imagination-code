"""Validated local source for the preprocessed MindCube full selection."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any

from data.pipeline.error import SourceValidationError
from data.pipeline.source.base import Source
from data.pipeline.source.input import LocalJsonlInput, SourceInput
from data.recipe.mindcube.constants import (
    MINDCUBE_EXCLUDED_FILE,
    MINDCUBE_EXCLUDED_SCENE_TYPES,
    MINDCUBE_FORMAT,
    MINDCUBE_INCLUDED_SCENE_TYPES,
    MINDCUBE_MANIFEST_FILE,
    MINDCUBE_RAW_FILE,
    MINDCUBE_ROTATION_EXCLUSION_REASON,
    MINDCUBE_SELECTION_FILE,
    MINDCUBE_SOURCE_ID,
    MINDCUBE_TINYBENCH_EXCLUSION_REASON,
    MINDCUBE_TINYBENCH_FILE,
)
from data.recipe.published_index import (
    PUBLISHED_INDEX_FORMAT,
    published_manifest_file,
    validate_published_source,
)
from data.utils.digest import file_sha256, framed_sha256, validate_sha256_digest
from data.utils.json import canonical_json_bytes
from data.utils.path import validate_path_segment


_MANIFEST_FIELDS = frozenset(
    {"format", "sources", "filter", "indexes", "counts", "media", "revision"}
)
_INDEX_FIELDS = frozenset({"id", "source_row", "scene_type", "image_count"})
_EXCLUDED_INDEX_FIELDS = _INDEX_FIELDS | {"reason"}
_RAW_ID_PATTERN = re.compile(r'^\s*\{\s*"id"\s*:\s*"([^"]+)"')
_FIRST_ROUND_FORMAT = "first_round/uniform_hash_sample/v1"


@dataclass(frozen=True)
class MindCubeSource(Source):
    """Full MindCube JSONL plus audited benchmark and rotation exclusions."""

    root: Path | None = None
    source_id: str = MINDCUBE_SOURCE_ID
    revision: str | None = None
    manifest_file: str = MINDCUBE_MANIFEST_FILE
    selection_file: str = MINDCUBE_SELECTION_FILE

    def __post_init__(self) -> None:
        """Validate optional bound source identity."""

        validate_path_segment(self.source_id, "source_id")
        if self.revision is not None:
            validate_sha256_digest(self.revision, "revision")
        if self.root is not None:
            object.__setattr__(self, "root", Path(self.root).expanduser().resolve())
        _portable_path(self.manifest_file, "manifest_file")
        _portable_path(self.selection_file, "selection_file")

    @classmethod
    def from_path(cls, source: Path) -> MindCubeSource:
        """Bind one prepared MindCube root and validate its fast contract."""

        root, manifest_file = _normalize_data_source(source)
        revision, selection_file = _validate_prepared_source(
            root,
            manifest_file=manifest_file,
            strict=False,
        )
        return cls(
            root=root,
            revision=revision,
            manifest_file=manifest_file,
            selection_file=selection_file,
        )

    def validate_input(self, source_input: SourceInput) -> None:
        """Match this live source to one declarative local JSONL input."""

        if not isinstance(source_input, LocalJsonlInput):
            raise ValueError(
                "MindCubeSource requires LocalJsonlInput, got "
                f"{type(source_input).__name__}"
            )
        if self.revision is None:
            raise ValueError("MindCube source revision has not been resolved")
        actual = {"source_id": self.source_id, "revision": self.revision}
        expected = {
            "source_id": source_input.source_id,
            "revision": source_input.revision,
        }
        if actual != expected:
            raise ValueError(
                "MindCube source does not match the declared source input: "
                f"actual={actual}, expected={expected}"
            )

    def resolve(
        self,
        source: Path | None = None,
        strict: bool = False,
    ) -> Path:
        """Validate and return the prepared MindCube data root."""

        candidate = source or self.root
        if candidate is None:
            raise SourceValidationError(
                "MindCube source is unbound; pass --source or prepare the default cache"
            )
        if source is None:
            if self.root is None:
                raise AssertionError("bound MindCube root is missing")
            root = self.root
            manifest_file = self.manifest_file
        else:
            root, manifest_file = _normalize_data_source(candidate)
        revision, selection_file = _validate_prepared_source(
            root,
            manifest_file=manifest_file,
            strict=strict,
        )
        if self.root is not None and root != self.root:
            raise SourceValidationError("MindCube source path changed after binding")
        if manifest_file != self.manifest_file:
            raise SourceValidationError(
                "MindCube selection manifest changed after binding"
            )
        if selection_file != self.selection_file:
            raise SourceValidationError(
                "MindCube selection index changed after binding"
            )
        if self.revision is not None and revision != self.revision:
            raise SourceValidationError(
                "MindCube source revision changed after binding"
            )
        return root

    def validate(self, source: Path, strict: bool = False) -> None:
        """Validate one prepared MindCube data root."""

        self.resolve(source, strict=strict)


def _normalize_data_source(source: Path) -> tuple[Path, str]:
    """Resolve a repository root, data root, JSONL, or selection manifest."""

    candidate = source.expanduser().resolve()
    if candidate.is_file():
        if candidate.suffix == ".jsonl":
            manifest_path = candidate.with_suffix(".manifest.json")
            if not manifest_path.is_file():
                raise SourceValidationError(
                    f"missing manifest for MindCube selection: {manifest_path}"
                )
        elif candidate.name.endswith(".manifest.json"):
            manifest_path = candidate
        else:
            raise SourceValidationError(
                "explicit MindCube source must be a selection JSONL or manifest"
            )
        if manifest_path.parent.name != "processed":
            raise SourceValidationError(
                "explicit MindCube selection must be inside processed/"
            )
        root = manifest_path.parent.parent.resolve()
        if not (
            (root / MINDCUBE_MANIFEST_FILE).is_file()
            or (root / published_manifest_file("MindCube")).is_file()
        ):
            raise SourceValidationError(f"cannot locate MindCube root for {candidate}")
        return root, manifest_path.relative_to(root).as_posix()
    published = published_manifest_file("MindCube")
    if (candidate / published).is_file():
        return candidate, published
    if (candidate / MINDCUBE_MANIFEST_FILE).is_file():
        return candidate, MINDCUBE_MANIFEST_FILE
    nested = candidate / "data"
    if (nested / MINDCUBE_MANIFEST_FILE).is_file():
        return nested.resolve(), MINDCUBE_MANIFEST_FILE
    raise SourceValidationError(
        f"missing prepared MindCube manifest: {candidate / MINDCUBE_MANIFEST_FILE}"
    )


def _validate_prepared_source(
    root: Path,
    *,
    manifest_file: str,
    strict: bool,
) -> tuple[str, str]:
    """Validate filtering semantics, selected media, and manifest identity."""

    manifest_path = root.joinpath(*_portable_path(manifest_file, "manifest_file").parts)
    manifest = _read_json_object(manifest_path, "MindCube selection manifest")
    if manifest.get("format") == PUBLISHED_INDEX_FORMAT:
        return validate_published_source(
            root, manifest_file, "MindCube", strict=strict
        )
    if manifest.get("format") == _FIRST_ROUND_FORMAT:
        return _validate_derived_selection(
            root,
            manifest_path=manifest_path,
            manifest=manifest,
            strict=strict,
        )
    if set(manifest) != _MANIFEST_FIELDS:
        raise SourceValidationError(
            "MindCube selection manifest has unexpected or missing fields"
        )
    if manifest.get("format") != MINDCUBE_FORMAT:
        raise SourceValidationError("unsupported MindCube selection format")
    revision = manifest.get("revision")
    try:
        validate_sha256_digest(revision, "MindCube selection revision")
    except ValueError as error:
        raise SourceValidationError(str(error)) from error
    unsigned_manifest = dict(manifest)
    unsigned_manifest.pop("revision")
    expected_revision = _sha256_bytes(canonical_json_bytes(unsigned_manifest))
    if revision != expected_revision:
        raise SourceValidationError("MindCube selection revision is invalid")

    _validate_filter(manifest.get("filter"))
    sources = manifest.get("sources")
    if not isinstance(sources, Mapping) or set(sources) != {"full", "tinybench"}:
        raise SourceValidationError(
            "MindCube manifest sources must contain full and tinybench"
        )
    source_contract = _file_contract(sources["full"], "full source")
    tinybench_contract = _file_contract(
        sources["tinybench"], "TinyBench exclusion source"
    )
    if source_contract[0] != MINDCUBE_RAW_FILE:
        raise SourceValidationError("MindCube manifest binds an unexpected raw file")
    if tinybench_contract[0] != MINDCUBE_TINYBENCH_FILE:
        raise SourceValidationError(
            "MindCube manifest binds an unexpected TinyBench file"
        )
    raw_path = _validate_file(root, source_contract, "raw annotation")
    tinybench_path = _validate_file(
        root, tinybench_contract, "TinyBench exclusion annotation"
    )

    indexes = manifest.get("indexes")
    if not isinstance(indexes, Mapping) or set(indexes) != {"selection", "excluded"}:
        raise SourceValidationError(
            "MindCube manifest indexes must contain selection and excluded"
        )
    selection_contract = _file_contract(indexes["selection"], "selection index")
    excluded_contract = _file_contract(indexes["excluded"], "excluded index")
    if selection_contract[0] != MINDCUBE_SELECTION_FILE:
        raise SourceValidationError("unexpected MindCube selection index path")
    if excluded_contract[0] != MINDCUBE_EXCLUDED_FILE:
        raise SourceValidationError("unexpected MindCube excluded index path")
    selection_path = _validate_file(root, selection_contract, "selection index")
    excluded_path = _validate_file(root, excluded_contract, "excluded index")

    selected = _read_index(selection_path, excluded=False)
    excluded = _read_index(excluded_path, excluded=True)
    selected_images, tinybench_count = _validate_partition(
        raw_path,
        tinybench_path,
        selected,
        excluded,
    )
    _validate_counts(
        manifest.get("counts"),
        selected,
        excluded,
        selected_images,
        tinybench_count=tinybench_count,
    )
    _validate_media_inventory(
        root,
        manifest.get("media"),
        selected_images,
        strict=strict,
    )
    return str(revision), MINDCUBE_SELECTION_FILE


def _validate_derived_selection(
    root: Path,
    *,
    manifest_path: Path,
    manifest: Mapping[str, object],
    strict: bool,
) -> tuple[str, str]:
    """Validate a derived subset against the complete approved selection."""

    if manifest.get("dataset") != "MindCube":
        raise SourceValidationError("derived manifest is not for MindCube")
    base_revision, base_selection_file = _validate_prepared_source(
        root,
        manifest_file=MINDCUBE_MANIFEST_FILE,
        strict=strict,
    )
    source_contract = _file_contract(manifest.get("source_index"), "source index")
    source_path = root / base_selection_file
    if (
        PurePosixPath(source_contract[0]).name != source_path.name
        or source_contract[1] != source_path.stat().st_size
        or source_contract[2] != file_sha256(source_path)
    ):
        raise SourceValidationError("derived MindCube source index changed")
    selection_contract = _file_contract(
        manifest.get("selected_index"), "selection index"
    )
    selection_path = manifest_path.with_suffix("").with_suffix(".jsonl")
    if selection_path.name != PurePosixPath(selection_contract[0]).name:
        raise SourceValidationError("derived MindCube selection filename changed")
    _validate_file(
        selection_path.parent,
        (selection_path.name, selection_contract[1], selection_contract[2]),
        "selection index",
    )
    selected = _read_index(selection_path, excluded=False)
    selected_contract = manifest.get("selected_index")
    assert isinstance(selected_contract, Mapping)
    if selected_contract.get("records") != len(selected):
        raise SourceValidationError(
            "derived MindCube selection record count is inconsistent"
        )
    revision = framed_sha256(
        (
            b"mindcube/derived_selection/v1",
            base_revision.encode("ascii"),
            file_sha256(manifest_path).encode("ascii"),
            selection_contract[2].encode("ascii"),
        )
    )
    return revision, selection_path.relative_to(root).as_posix()


def _validate_filter(value: object) -> None:
    """Require the exact human-approved filtering policy."""

    expected = {
        "scene_type_rule": "sample_id_prefix/v2",
        "included_scene_types": list(MINDCUBE_INCLUDED_SCENE_TYPES),
        "excluded_scene_types": list(MINDCUBE_EXCLUDED_SCENE_TYPES),
        "benchmark_exclusion_rule": "tinybench_id_membership/v1",
        "exclusion_precedence": ["tinybench", "rotation"],
        "tinybench_exclusion_reason": MINDCUBE_TINYBENCH_EXCLUSION_REASON,
        "rotation_exclusion_reason": MINDCUBE_ROTATION_EXCLUSION_REASON,
    }
    if value != expected:
        raise SourceValidationError(
            "MindCube selection filter does not match the approved policy"
        )


def _file_contract(value: object, name: str) -> tuple[str, int, str]:
    """Parse one exact file size/hash contract from the manifest."""

    if (
        not isinstance(value, Mapping)
        or not {"file", "byte_size", "sha256"} <= set(value)
        or set(value) - {"file", "byte_size", "sha256", "records", "image_counts"}
    ):
        raise SourceValidationError(f"MindCube {name} contract is invalid")
    path = _portable_path(value.get("file"), f"{name} file").as_posix()
    byte_size = value.get("byte_size")
    digest = value.get("sha256")
    if type(byte_size) is not int or byte_size < 0:
        raise SourceValidationError(f"MindCube {name} byte_size is invalid")
    try:
        validate_sha256_digest(digest, f"MindCube {name} sha256")
    except ValueError as error:
        raise SourceValidationError(str(error)) from error
    return path, byte_size, str(digest)


def _validate_file(
    root: Path,
    contract: tuple[str, int, str],
    name: str,
) -> Path:
    """Validate one small source/control file against size and SHA-256."""

    relative, byte_size, digest = contract
    path = root.joinpath(*PurePosixPath(relative).parts)
    if not path.is_file():
        raise SourceValidationError(f"missing MindCube {name}: {path}")
    if path.stat().st_size != byte_size:
        raise SourceValidationError(f"MindCube {name} size has changed")
    if file_sha256(path) != digest:
        raise SourceValidationError(f"MindCube {name} SHA-256 has changed")
    return path


def _read_index(path: Path, *, excluded: bool) -> tuple[dict[str, object], ...]:
    """Read and validate one generated JSONL index."""

    expected_fields = _EXCLUDED_INDEX_FIELDS if excluded else _INDEX_FIELDS
    entries: list[dict[str, object]] = []
    previous_row = -1
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            value = _parse_json_object(line, path, line_number)
            if set(value) != expected_fields:
                raise SourceValidationError(
                    f"{path.name} line {line_number} has invalid fields"
                )
            sample_id = _required_index_string(value, "id", path, line_number)
            scene_type = _required_index_string(value, "scene_type", path, line_number)
            source_row = value.get("source_row")
            image_count = value.get("image_count")
            if type(source_row) is not int or source_row <= previous_row:
                raise SourceValidationError(
                    f"{path.name} source_row values must be strictly increasing"
                )
            if type(image_count) is not int or image_count < 2:
                raise SourceValidationError(
                    f"{path.name} line {line_number} has invalid image_count"
                )
            if sample_id in seen_ids:
                raise SourceValidationError(f"duplicate MindCube index id: {sample_id}")
            if excluded:
                reason = value.get("reason")
                valid_tinybench = (
                    reason == MINDCUBE_TINYBENCH_EXCLUSION_REASON
                    and scene_type
                    in {*MINDCUBE_INCLUDED_SCENE_TYPES, *MINDCUBE_EXCLUDED_SCENE_TYPES}
                )
                valid_rotation = (
                    reason == MINDCUBE_ROTATION_EXCLUSION_REASON
                    and scene_type == "rotation"
                )
                if not valid_tinybench and not valid_rotation:
                    raise SourceValidationError(
                        "MindCube excluded index contains an invalid decision"
                    )
            elif scene_type not in MINDCUBE_INCLUDED_SCENE_TYPES:
                raise SourceValidationError(
                    "MindCube selection index contains an excluded scene type"
                )
            entries.append(value)
            previous_row = source_row
            seen_ids.add(sample_id)
    if not entries:
        raise SourceValidationError(f"{path.name} must not be empty")
    return tuple(entries)


def _validate_partition(
    raw_path: Path,
    tinybench_path: Path,
    selected: tuple[dict[str, object], ...],
    excluded: tuple[dict[str, object], ...],
) -> tuple[set[str], int]:
    """Match indexes to full rows and the exact held-out TinyBench ID set."""

    tinybench_rows = _raw_rows_by_id(tinybench_path)

    by_row: dict[int, tuple[dict[str, object], bool]] = {}
    for entry in selected:
        by_row[int(entry["source_row"])] = (entry, True)
    for entry in excluded:
        source_row = int(entry["source_row"])
        if source_row in by_row:
            raise SourceValidationError("MindCube indexes overlap on source_row")
        by_row[source_row] = (entry, False)

    selected_images: set[str] = set()
    seen_ids: set[str] = set()
    seen_tinybench_ids: set[str] = set()
    raw_count = 0
    with raw_path.open("r", encoding="utf-8") as file:
        for source_row, line in enumerate(file):
            raw_count += 1
            indexed = by_row.get(source_row)
            if indexed is None:
                raise SourceValidationError(
                    f"MindCube source row {source_row} is missing from both indexes"
                )
            entry, keep = indexed
            sample_id = _raw_id(line, raw_path, source_row + 1)
            if sample_id in seen_ids:
                raise SourceValidationError(f"duplicate MindCube raw id: {sample_id}")
            seen_ids.add(sample_id)
            tinybench_row = tinybench_rows.get(sample_id)
            if tinybench_row is not None:
                row = tinybench_row
                seen_tinybench_ids.add(sample_id)
            else:
                row = _parse_json_object(line, raw_path, source_row + 1)
                if row.get("id") != sample_id:
                    raise SourceValidationError(
                        f"MindCube raw id mismatch at source row {source_row}"
                    )
            if sample_id != entry["id"]:
                raise SourceValidationError(
                    f"MindCube index id mismatch at source row {source_row}"
                )
            scene_type = mindcube_scene_type(str(sample_id))
            if scene_type != entry["scene_type"]:
                raise SourceValidationError(
                    f"MindCube scene type mismatch at source row {source_row}"
                )
            images = _raw_images(row, raw_path, source_row + 1)
            if len(images) != entry["image_count"]:
                raise SourceValidationError(
                    f"MindCube image count mismatch at source row {source_row}"
                )
            if keep:
                if tinybench_row is not None or scene_type == "rotation":
                    raise SourceValidationError(
                        "MindCube selection contains a held-out or rotation record"
                    )
                selected_images.update(images)
            else:
                reason = entry["reason"]
                if tinybench_row is not None:
                    if reason != MINDCUBE_TINYBENCH_EXCLUSION_REASON:
                        raise SourceValidationError(
                            "TinyBench row has the wrong MindCube exclusion reason"
                        )
                elif (
                    scene_type != "rotation"
                    or reason != MINDCUBE_ROTATION_EXCLUSION_REASON
                ):
                    raise SourceValidationError(
                        "non-TinyBench exclusion must be a rotation record"
                    )
    if raw_count != len(by_row):
        raise SourceValidationError("MindCube indexes contain out-of-range source rows")
    if seen_tinybench_ids != set(tinybench_rows):
        raise SourceValidationError(
            "MindCube TinyBench exclusion contains IDs absent from the full corpus"
        )
    return selected_images, len(tinybench_rows)


def _validate_counts(
    value: object,
    selected: tuple[dict[str, object], ...],
    excluded: tuple[dict[str, object], ...],
    selected_images: set[str],
    *,
    tinybench_count: int,
) -> None:
    """Validate manifest counts needed by the recipe contract."""

    if not isinstance(value, Mapping):
        raise SourceValidationError("MindCube manifest counts must be an object")
    required = {
        "source_records": len(selected) + len(excluded),
        "tinybench_records": tinybench_count,
        "selected_records": len(selected),
        "excluded_records": len(excluded),
        "excluded_by_reason": _exclusion_reason_histogram(excluded),
        "selected_unique_images": len(selected_images),
        "selected_by_image_count": _image_count_histogram(selected),
        "excluded_by_image_count": _image_count_histogram(excluded),
    }
    for field, expected in required.items():
        if value.get(field) != expected:
            raise SourceValidationError(
                f"MindCube manifest count {field!r} does not match indexes"
            )


def _validate_media_inventory(
    root: Path,
    value: object,
    selected_images: set[str],
    *,
    strict: bool,
) -> None:
    """Validate exact selected-media membership, sizes, and optional hashes."""

    if not isinstance(value, list):
        raise SourceValidationError("MindCube manifest media must be a list")
    seen: set[str] = set()
    previous = ""
    for index, item in enumerate(value):
        if not isinstance(item, Mapping) or set(item) != {
            "path",
            "byte_size",
            "sha256",
        }:
            raise SourceValidationError(f"MindCube media[{index}] contract is invalid")
        relative = _portable_path(item.get("path"), f"media[{index}] path").as_posix()
        byte_size = item.get("byte_size")
        digest = item.get("sha256")
        if type(byte_size) is not int or byte_size < 0:
            raise SourceValidationError(f"MindCube media[{index}] byte_size is invalid")
        try:
            validate_sha256_digest(digest, f"MindCube media[{index}] sha256")
        except ValueError as error:
            raise SourceValidationError(str(error)) from error
        if relative <= previous or relative in seen:
            raise SourceValidationError(
                "MindCube media inventory must be unique and path-sorted"
            )
        path = root.joinpath(*PurePosixPath(relative).parts)
        if not path.is_file() or path.stat().st_size != byte_size:
            raise SourceValidationError(f"MindCube media is missing or changed: {path}")
        if strict and file_sha256(path) != digest:
            raise SourceValidationError(f"MindCube media SHA-256 changed: {path}")
        seen.add(relative)
        previous = relative
    if seen != selected_images:
        raise SourceValidationError(
            "MindCube media inventory does not match selected raw records"
        )


def mindcube_scene_type(sample_id: str) -> str:
    """Normalize the stable scene family encoded by a MindCube sample ID."""

    prefix = sample_id.split("_", 1)[0]
    mapping = {
        "among": "among",
        "around": "around",
        "aroundnew": "around",
        "rotation": "rotation",
    }
    try:
        return mapping[prefix]
    except KeyError as error:
        raise SourceValidationError(
            f"unknown MindCube sample ID prefix: {sample_id!r}"
        ) from error


def _raw_rows_by_id(path: Path) -> dict[str, dict[str, object]]:
    """Read one valid MindCube JSONL into a unique ID mapping."""

    rows: dict[str, dict[str, object]] = {}
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            row = _parse_json_object(line, path, line_number)
            sample_id = row.get("id")
            if not isinstance(sample_id, str) or not sample_id:
                raise SourceValidationError(
                    f"{path.name} line {line_number} requires a non-empty id"
                )
            if sample_id in rows:
                raise SourceValidationError(
                    f"duplicate MindCube ID in {path.name}: {sample_id}"
                )
            rows[sample_id] = row
    if not rows:
        raise SourceValidationError(f"{path.name} must not be empty")
    return rows


def _raw_id(line: str, path: Path, line_number: int) -> str:
    """Extract the leading ID before parsing a potentially damaged raw row."""

    match = _RAW_ID_PATTERN.match(line)
    if match is None:
        raise SourceValidationError(
            f"{path.name} line {line_number} has no leading string id"
        )
    return match.group(1)


def _raw_images(
    row: Mapping[str, object],
    path: Path,
    line_number: int,
) -> tuple[str, ...]:
    """Validate source-relative image paths in one raw annotation."""

    value = row.get("images")
    if not isinstance(value, list) or len(value) < 2:
        raise SourceValidationError(
            f"{path.name} line {line_number} requires at least two images"
        )
    images: list[str] = []
    for item in value:
        images.append(_portable_path(item, "raw image").as_posix())
    return tuple(images)


def _portable_path(value: object, name: str) -> PurePosixPath:
    """Validate one non-empty source-relative POSIX path."""

    if not isinstance(value, str) or not value:
        raise SourceValidationError(f"MindCube {name} must be a non-empty string")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.name:
        raise SourceValidationError(f"unsafe MindCube {name}: {value}")
    return path


def _read_json_object(path: Path, name: str) -> dict[str, Any]:
    """Read one JSON object with a source-facing error."""

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SourceValidationError(f"cannot read {name}: {path}") from error
    if not isinstance(value, dict):
        raise SourceValidationError(f"{name} must be a JSON object")
    return value


def _parse_json_object(line: str, path: Path, line_number: int) -> dict[str, Any]:
    """Parse one JSONL object with precise physical provenance."""

    try:
        value = json.loads(line)
    except json.JSONDecodeError as error:
        raise SourceValidationError(
            f"invalid JSON in {path.name} line {line_number}: {error}"
        ) from error
    if not isinstance(value, dict):
        raise SourceValidationError(
            f"{path.name} line {line_number} must be a JSON object"
        )
    return value


def _required_index_string(
    entry: Mapping[str, object],
    field: str,
    path: Path,
    line_number: int,
) -> str:
    """Read one required string from a generated index row."""

    value = entry.get(field)
    if not isinstance(value, str) or not value:
        raise SourceValidationError(
            f"{path.name} line {line_number} requires non-empty {field}"
        )
    return value


def _image_count_histogram(entries: tuple[dict[str, object], ...]) -> dict[str, int]:
    """Return the stable string-keyed image-count histogram."""

    counts = Counter(int(entry["image_count"]) for entry in entries)
    return {str(key): counts[key] for key in sorted(counts)}


def _exclusion_reason_histogram(
    entries: tuple[dict[str, object], ...],
) -> dict[str, int]:
    """Return stable counts for benchmark and scene-family exclusions."""

    counts = Counter(str(entry["reason"]) for entry in entries)
    return {key: counts[key] for key in sorted(counts)}


def _sha256_bytes(value: bytes) -> str:
    """Return one SHA-256 digest without exposing hashlib to callers."""

    return hashlib.sha256(value).hexdigest()
