"""Validated local source for manifest-bound MV-STRIDE selections."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
from typing import Any

from data.pipeline.error import SourceValidationError
from data.pipeline.source.base import Source
from data.pipeline.source.input import LocalJsonlInput, SourceInput
from data.recipe.mv_stride.constants import (
    MV_STRIDE_FORMAT,
    MV_STRIDE_LEVELS,
    MV_STRIDE_MANIFEST_FILE,
    MV_STRIDE_MAX_IMAGES,
    MV_STRIDE_MIN_IMAGES,
    MV_STRIDE_SELECTION_FILE,
    MV_STRIDE_SOURCE_ID,
    MV_STRIDE_SOURCES,
)
from data.recipe.published_index import (
    PUBLISHED_INDEX_FORMAT,
    published_manifest_file,
    validate_published_source,
)
from data.utils.digest import file_sha256, framed_sha256, validate_sha256_digest
from data.utils.path import validate_path_segment


_MANIFEST_FIELDS = frozenset(
    {
        "category_targets",
        "constraints",
        "format",
        "index",
        "seed",
        "selected_stats",
        "source_files",
        "source_targets",
        "target_total",
    }
)
_INDEX_FIELDS = frozenset(
    {
        "answer_option",
        "category",
        "id",
        "image_count",
        "image_group_sha256",
        "level",
        "scene_name",
        "source",
        "source_file",
        "source_row",
    }
)
_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
_FIRST_ROUND_FORMAT = "first_round/uniform_hash_sample/v1"


@dataclass(frozen=True)
class MVStrideSource(Source):
    """Atomic annotations plus one manifest-bound Level II/III selection index."""

    root: Path | None = None
    source_id: str = MV_STRIDE_SOURCE_ID
    revision: str | None = None
    manifest_file: str = MV_STRIDE_MANIFEST_FILE
    selection_file: str = MV_STRIDE_SELECTION_FILE
    source_manifest_file: str = MV_STRIDE_MANIFEST_FILE

    def __post_init__(self) -> None:
        """Validate optional bound source identity."""

        validate_path_segment(self.source_id, "source_id")
        if self.revision is not None:
            validate_sha256_digest(self.revision, "revision")
        if self.root is not None:
            object.__setattr__(self, "root", Path(self.root).expanduser().resolve())
        _validate_relative_file(self.manifest_file, "manifest_file")
        _validate_relative_file(self.selection_file, "selection_file")
        _validate_relative_file(self.source_manifest_file, "source_manifest_file")

    @classmethod
    def from_path(cls, source: Path) -> MVStrideSource:
        """Bind one prepared MV-STRIDE root and validate its fast contract."""

        root, manifest_file = _normalize_source(source)
        revision, selection_file, source_manifest_file = _validate_prepared_source(
            root,
            manifest_file=manifest_file,
            strict=False,
        )
        return cls(
            root=root,
            revision=revision,
            manifest_file=manifest_file,
            selection_file=selection_file,
            source_manifest_file=source_manifest_file,
        )

    def validate_input(self, source_input: SourceInput) -> None:
        """Match this live source to one declarative local input."""

        if not isinstance(source_input, LocalJsonlInput):
            raise ValueError(
                "MVStrideSource requires LocalJsonlInput, got "
                f"{type(source_input).__name__}"
            )
        if self.revision is None:
            raise ValueError("MV-STRIDE source revision has not been resolved")
        actual = {"source_id": self.source_id, "revision": self.revision}
        expected = {
            "source_id": source_input.source_id,
            "revision": source_input.revision,
        }
        if actual != expected:
            raise ValueError(
                "MV-STRIDE source does not match the declared source input: "
                f"actual={actual}, expected={expected}"
            )

    def resolve(
        self,
        source: Path | None = None,
        strict: bool = False,
    ) -> Path:
        """Validate and return the prepared MV-STRIDE root."""

        candidate = source or self.root
        if candidate is None:
            raise SourceValidationError(
                "MV-STRIDE source is unbound; pass --source or prepare the cache"
            )
        if source is None:
            if self.root is None:
                raise AssertionError("bound MV-STRIDE root is missing")
            root = self.root
            manifest_file = self.manifest_file
        else:
            root, manifest_file = _normalize_source(candidate)
        revision, selection_file, source_manifest_file = _validate_prepared_source(
            root,
            manifest_file=manifest_file,
            strict=strict,
        )
        if self.root is not None and root != self.root:
            raise SourceValidationError("MV-STRIDE source path changed after binding")
        if manifest_file != self.manifest_file:
            raise SourceValidationError(
                "MV-STRIDE selection manifest changed after binding"
            )
        if selection_file != self.selection_file:
            raise SourceValidationError(
                "MV-STRIDE selection index changed after binding"
            )
        if source_manifest_file != self.source_manifest_file:
            raise SourceValidationError(
                "MV-STRIDE source manifest changed after binding"
            )
        if self.revision is not None and revision != self.revision:
            raise SourceValidationError(
                "MV-STRIDE source revision changed after binding"
            )
        return root

    def validate(self, source: Path, strict: bool = False) -> None:
        """Validate one prepared MV-STRIDE root."""

        self.resolve(source, strict=strict)


def _normalize_source(source: Path) -> tuple[Path, str]:
    """Resolve a dataset root, selection JSONL, or selection manifest."""

    candidate = source.expanduser().resolve()
    if candidate.is_file():
        if candidate.suffix == ".jsonl":
            manifest_path = candidate.with_suffix(".manifest.json")
            if not manifest_path.is_file():
                raise SourceValidationError(
                    f"missing manifest for MV-STRIDE selection: {manifest_path}"
                )
        elif candidate.name.endswith(".manifest.json"):
            manifest_path = candidate
        else:
            raise SourceValidationError(
                "explicit MV-STRIDE source must be a selection JSONL or manifest"
            )
        if manifest_path.parent.name != "processed":
            raise SourceValidationError(
                "explicit MV-STRIDE selection must be inside processed/"
            )
        root = manifest_path.parent.parent.resolve()
        if not (
            (root / MV_STRIDE_MANIFEST_FILE).is_file()
            or (root / published_manifest_file("MV-STRIDE")).is_file()
        ):
            raise SourceValidationError(f"cannot locate MV-STRIDE root for {candidate}")
        return root, manifest_path.relative_to(root).as_posix()
    root = candidate
    published = published_manifest_file("MV-STRIDE")
    manifest_file = published if (root / published).is_file() else MV_STRIDE_MANIFEST_FILE
    manifest_path = root / manifest_file
    if not manifest_path.is_file():
        raise SourceValidationError(
            f"missing prepared MV-STRIDE manifest: {manifest_path}"
        )
    return root, manifest_file


def _validate_prepared_source(
    root: Path,
    *,
    manifest_file: str,
    strict: bool,
) -> tuple[str, str, str]:
    """Validate the selection, bound annotations, and optional image inventory."""

    _validate_relative_file(manifest_file, "manifest_file")
    manifest_path = root.joinpath(*PurePosixPath(manifest_file).parts)
    manifest = _read_json_object(manifest_path, "MV-STRIDE selection manifest")
    if manifest.get("format") == PUBLISHED_INDEX_FORMAT:
        revision, selection_file = validate_published_source(
            root, manifest_file, "MV-STRIDE", strict=strict
        )
        _validate_index(root / selection_file)
        return revision, selection_file, manifest_file
    if manifest.get("format") == _FIRST_ROUND_FORMAT:
        return _validate_derived_selection(
            root,
            manifest_path=manifest_path,
            manifest=manifest,
            strict=strict,
        )
    if set(manifest) != _MANIFEST_FIELDS:
        raise SourceValidationError(
            "MV-STRIDE selection manifest has unexpected or missing fields"
        )
    if manifest.get("format") != MV_STRIDE_FORMAT:
        raise SourceValidationError("unsupported MV-STRIDE selection format")
    _validate_constraints(manifest.get("constraints"))

    index_contract = _file_contract(manifest.get("index"), "selection index")
    index_name = PurePosixPath(index_contract[0])
    if index_name.is_absolute() or len(index_name.parts) != 1:
        raise SourceValidationError(
            "MV-STRIDE manifest index file must be a local filename"
        )
    index_path = _validate_file(
        manifest_path.parent,
        index_contract[:3],
        "selection index",
        check_digest=strict,
    )
    selection_file = index_path.relative_to(root).as_posix()
    source_files = manifest.get("source_files")
    if not isinstance(source_files, Mapping) or set(source_files) != set(
        MV_STRIDE_SOURCES
    ):
        raise SourceValidationError(
            "MV-STRIDE source_files must contain infinigen and scannetpp"
        )
    for source_name in MV_STRIDE_SOURCES:
        _validate_source_files(root, source_name, source_files[source_name], strict)

    target_total = manifest.get("target_total")
    if type(target_total) is not int or target_total <= 0:
        raise SourceValidationError("MV-STRIDE target_total must be positive")
    if index_contract[3] != target_total:
        raise SourceValidationError("MV-STRIDE index record count is inconsistent")
    source_targets = manifest.get("source_targets")
    if (
        not isinstance(source_targets, Mapping)
        or set(source_targets) != set(MV_STRIDE_SOURCES)
        or any(
            type(value) is not int or value < 0 for value in source_targets.values()
        )
        or sum(source_targets.values()) != target_total
    ):
        raise SourceValidationError("MV-STRIDE source target counts are inconsistent")
    if strict:
        counts = _validate_index(index_path)
        if sum(counts.values()) != target_total:
            raise SourceValidationError("MV-STRIDE selection row count is inconsistent")
        normalized_counts = {
            source_name: counts.get(source_name, 0)
            for source_name in MV_STRIDE_SOURCES
        }
        if dict(source_targets) != normalized_counts:
            raise SourceValidationError(
                "MV-STRIDE source target counts are inconsistent"
            )
    return file_sha256(manifest_path), selection_file, manifest_file


def _validate_derived_selection(
    root: Path,
    *,
    manifest_path: Path,
    manifest: Mapping[str, object],
    strict: bool,
) -> tuple[str, str, str]:
    """Validate a derived selection against the canonical audited index."""

    if manifest.get("dataset") != "MV-STRIDE":
        raise SourceValidationError("derived manifest is not for MV-STRIDE")
    base_revision, base_selection_file, _ = _validate_prepared_source(
        root,
        manifest_file=MV_STRIDE_MANIFEST_FILE,
        strict=strict,
    )
    source_contract = _file_contract(manifest.get("source_index"), "source index")
    source_path = root / base_selection_file
    if (
        PurePosixPath(source_contract[0]).name != source_path.name
        or source_contract[1] != source_path.stat().st_size
        or source_contract[2] != file_sha256(source_path)
    ):
        raise SourceValidationError("derived MV-STRIDE source index changed")
    selection_contract = _file_contract(
        manifest.get("selected_index"), "selection index"
    )
    selection_path = manifest_path.with_suffix("").with_suffix(".jsonl")
    if PurePosixPath(selection_contract[0]).name != selection_path.name:
        raise SourceValidationError("derived MV-STRIDE selection filename changed")
    _validate_file(
        selection_path.parent,
        (selection_path.name, selection_contract[1], selection_contract[2]),
        "selection index",
    )
    counts = _validate_index(selection_path)
    if selection_contract[3] != sum(counts.values()):
        raise SourceValidationError(
            "derived MV-STRIDE selection record count is inconsistent"
        )
    revision = framed_sha256(
        (
            b"mv_stride/derived_selection/v1",
            base_revision.encode("ascii"),
            file_sha256(manifest_path).encode("ascii"),
            selection_contract[2].encode("ascii"),
        )
    )
    return (
        revision,
        selection_path.relative_to(root).as_posix(),
        MV_STRIDE_MANIFEST_FILE,
    )


def _validate_relative_file(value: str, field_name: str) -> None:
    """Require one portable non-traversing file path relative to the source root."""

    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty string")
    logical = PurePosixPath(value)
    if logical.is_absolute() or ".." in logical.parts or not logical.name:
        raise ValueError(f"{field_name} must be a safe relative file path")


def _validate_constraints(value: object) -> None:
    """Require the approved Level II/III and 2-6 image selection boundary."""

    if not isinstance(value, Mapping):
        raise SourceValidationError("MV-STRIDE constraints must be an object")
    if value.get("accepted_levels") != list(MV_STRIDE_LEVELS):
        raise SourceValidationError("MV-STRIDE accepted levels changed")
    if value.get("image_count_range") != [
        MV_STRIDE_MIN_IMAGES,
        MV_STRIDE_MAX_IMAGES,
    ]:
        raise SourceValidationError("MV-STRIDE image count range changed")


def _validate_source_files(
    root: Path,
    source_name: str,
    value: object,
    strict: bool,
) -> None:
    """Validate one source's annotation/config and optional image inventory."""

    if not isinstance(value, Mapping) or set(value) != {
        "annotation",
        "config",
        "image_inventory",
    }:
        raise SourceValidationError(f"invalid MV-STRIDE {source_name} source contract")
    for role in ("annotation", "config"):
        contract = _file_contract(value.get(role), f"{source_name} {role}")
        path = PurePosixPath(contract[0])
        if path.is_absolute() or ".." in path.parts:
            raise SourceValidationError(f"unsafe MV-STRIDE {role} path")
        _validate_file(
            root,
            contract[:3],
            f"{source_name} {role}",
            check_digest=(strict or role == "config"),
        )
    inventory = value.get("image_inventory")
    if not isinstance(inventory, Mapping) or set(inventory) != {
        "files",
        "byte_size",
    }:
        raise SourceValidationError(f"invalid MV-STRIDE {source_name} image inventory")
    expected_files = inventory.get("files")
    expected_bytes = inventory.get("byte_size")
    if (
        type(expected_files) is not int
        or expected_files <= 0
        or type(expected_bytes) is not int
        or expected_bytes <= 0
    ):
        raise SourceValidationError(
            f"invalid MV-STRIDE {source_name} image inventory values"
        )
    image_root = root / "images" / source_name
    if not image_root.is_dir():
        raise SourceValidationError(f"missing MV-STRIDE image root: {image_root}")
    if strict:
        paths = tuple(
            path
            for path in image_root.rglob("*")
            if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
        )
        if len(paths) != expected_files:
            raise SourceValidationError(
                f"MV-STRIDE {source_name} image file count changed"
            )
        if sum(path.stat().st_size for path in paths) != expected_bytes:
            raise SourceValidationError(
                f"MV-STRIDE {source_name} image byte size changed"
            )


def _file_contract(
    value: object,
    name: str,
) -> tuple[str, int, str, int | None]:
    """Parse one size/hash contract with an optional record count."""

    if not isinstance(value, Mapping):
        raise SourceValidationError(f"MV-STRIDE {name} contract is invalid")
    path_fields = {field for field in ("file", "path") if field in value}
    required = {"byte_size", "sha256"}
    if (
        len(path_fields) != 1
        or not required.issubset(value)
        or set(value) - (required | path_fields | {"records", "image_counts"})
    ):
        raise SourceValidationError(f"MV-STRIDE {name} contract is invalid")
    path = value.get(next(iter(path_fields)))
    byte_size = value.get("byte_size")
    digest = value.get("sha256")
    records = value.get("records")
    if not isinstance(path, str) or not path:
        raise SourceValidationError(f"MV-STRIDE {name} file is invalid")
    if type(byte_size) is not int or byte_size < 0:
        raise SourceValidationError(f"MV-STRIDE {name} byte_size is invalid")
    try:
        validate_sha256_digest(digest, f"MV-STRIDE {name} sha256")
    except ValueError as error:
        raise SourceValidationError(str(error)) from error
    if records is not None and (type(records) is not int or records <= 0):
        raise SourceValidationError(f"MV-STRIDE {name} records is invalid")
    return path, byte_size, str(digest), records


def _validate_file(
    base: Path,
    contract: tuple[str, int, str],
    name: str,
    *,
    check_digest: bool = True,
) -> Path:
    """Validate one bound file's path, size, and SHA-256."""

    relative, expected_size, expected_digest = contract
    logical = PurePosixPath(relative)
    if logical.is_absolute() or ".." in logical.parts or not logical.name:
        raise SourceValidationError(f"unsafe MV-STRIDE {name} path")
    path = base.joinpath(*logical.parts)
    if not path.is_file():
        raise SourceValidationError(f"missing MV-STRIDE {name}: {path}")
    if path.stat().st_size != expected_size:
        raise SourceValidationError(f"MV-STRIDE {name} size has changed")
    if check_digest and file_sha256(path) != expected_digest:
        raise SourceValidationError(f"MV-STRIDE {name} SHA-256 has changed")
    return path


def _validate_index(path: Path) -> Counter[str]:
    """Validate ordered lightweight entries without loading them all."""

    counts: Counter[str] = Counter()
    previous: tuple[int, int] | None = None
    source_order = {source: index for index, source in enumerate(MV_STRIDE_SOURCES)}
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            value = _json_line(line, path, line_number)
            if set(value) != _INDEX_FIELDS:
                raise SourceValidationError(
                    f"MV-STRIDE index line {line_number} has invalid fields"
                )
            source = value.get("source")
            source_row = value.get("source_row")
            if (
                source not in source_order
                or type(source_row) is not int
                or source_row < 0
            ):
                raise SourceValidationError(
                    f"MV-STRIDE index line {line_number} has invalid source location"
                )
            ordering = (source_order[str(source)], source_row)
            if previous is not None and ordering <= previous:
                raise SourceValidationError("MV-STRIDE index is not strictly ordered")
            previous = ordering
            expected_id = f"{source}:{source_row:06d}"
            image_count = value.get("image_count")
            answer_option = value.get("answer_option")
            if value.get("id") != expected_id:
                raise SourceValidationError("MV-STRIDE index id/source row mismatch")
            if (
                type(image_count) is not int
                or not MV_STRIDE_MIN_IMAGES <= image_count <= MV_STRIDE_MAX_IMAGES
                or value.get("level") not in MV_STRIDE_LEVELS
            ):
                raise SourceValidationError(
                    f"MV-STRIDE index line {line_number} violates selection bounds"
                )
            if answer_option is not None and answer_option not in {"A", "B", "C", "D"}:
                raise SourceValidationError(
                    f"MV-STRIDE index line {line_number} has invalid answer_option"
                )
            for field_name in (
                "category",
                "scene_name",
                "source_file",
                "image_group_sha256",
            ):
                field_value = value.get(field_name)
                if not isinstance(field_value, str) or not field_value:
                    raise SourceValidationError(
                        f"MV-STRIDE index line {line_number} has invalid {field_name}"
                    )
            try:
                validate_sha256_digest(
                    value["image_group_sha256"],
                    "MV-STRIDE image_group_sha256",
                )
            except ValueError as error:
                raise SourceValidationError(str(error)) from error
            counts[str(source)] += 1
    if not counts:
        raise SourceValidationError("MV-STRIDE selection index must not be empty")
    return counts


def _read_json_object(path: Path, name: str) -> dict[str, Any]:
    """Read one JSON object with a source-validation error boundary."""

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SourceValidationError(f"cannot read {name}: {path}") from error
    if not isinstance(value, dict):
        raise SourceValidationError(f"{name} must be a JSON object")
    return value


def _json_line(line: str, path: Path, line_number: int) -> dict[str, Any]:
    """Parse one index line into a JSON object."""

    try:
        value = json.loads(line)
    except json.JSONDecodeError as error:
        raise SourceValidationError(
            f"invalid JSON in {path.name} line {line_number}"
        ) from error
    if not isinstance(value, dict):
        raise SourceValidationError(
            f"{path.name} line {line_number} must be a JSON object"
        )
    return value
