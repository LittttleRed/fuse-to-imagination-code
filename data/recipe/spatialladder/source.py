"""Validated local source for SpatialLadder multi-view selections."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath

from data.pipeline.error import SourceValidationError
from data.pipeline.source.base import Source
from data.pipeline.source.input import LocalJsonlInput, SourceInput
from data.recipe.published_index import (
    PUBLISHED_INDEX_FORMAT,
    published_manifest_file,
    validate_published_source,
)
from data.recipe.spatialladder.constants import (
    SPATIALLADDER_EXCLUDED_FILE,
    SPATIALLADDER_FORMAT,
    SPATIALLADDER_MANIFEST_FILE,
    SPATIALLADDER_QUESTION_TYPES,
    SPATIALLADDER_RAW_FILE,
    SPATIALLADDER_SELECTION_FILE,
    SPATIALLADDER_SOURCE_ID,
    SPATIALLADDER_SUPPORTED_QUESTION_TYPES,
    SPATIALLADDER_TASK_SELECTION_FORMAT,
)
from data.utils.digest import file_sha256, framed_sha256, validate_sha256_digest
from data.utils.json import canonical_json_bytes
from data.utils.path import validate_path_segment


_FIRST_ROUND_FORMAT = "first_round/uniform_hash_sample/v1"
_INDEX_FIELDS = frozenset(
    {"question_id", "source_row", "data_type", "question_type", "image_count"}
)


@dataclass(frozen=True)
class SpatialLadderSource(Source):
    """Raw SpatialLadder rows plus one manifest-bound approved selection."""

    root: Path | None = None
    source_id: str = SPATIALLADDER_SOURCE_ID
    revision: str | None = None
    manifest_file: str = SPATIALLADDER_MANIFEST_FILE
    selection_file: str = SPATIALLADDER_SELECTION_FILE

    def __post_init__(self) -> None:
        """Validate optional identity and portable control paths."""

        validate_path_segment(self.source_id, "source_id")
        if self.revision is not None:
            validate_sha256_digest(self.revision, "revision")
        if self.root is not None:
            object.__setattr__(self, "root", Path(self.root).expanduser().resolve())
        _portable_path(self.manifest_file, "manifest_file")
        _portable_path(self.selection_file, "selection_file")

    @classmethod
    def from_path(cls, source: Path) -> SpatialLadderSource:
        """Bind a dataset root, processed JSONL, or processed manifest."""

        root, manifest_file = _normalize_source(source)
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
        """Match this live source to one declarative local input."""

        if not isinstance(source_input, LocalJsonlInput):
            raise ValueError(
                "SpatialLadderSource requires LocalJsonlInput, got "
                f"{type(source_input).__name__}"
            )
        if self.revision is None:
            raise ValueError("SpatialLadder source revision has not been resolved")
        if (self.source_id, self.revision) != (
            source_input.source_id,
            source_input.revision,
        ):
            raise ValueError("SpatialLadder source does not match declared input")

    def selection_policy(self) -> tuple[str, tuple[str, ...]]:
        """Describe explicit task selections without changing legacy mappings."""

        if self.root is not None:
            manifest = _read_json_object(
                self.root / self.manifest_file, "SpatialLadder selection manifest"
            )
            if manifest.get("format") == SPATIALLADDER_TASK_SELECTION_FORMAT:
                return SPATIALLADDER_TASK_SELECTION_FORMAT, _task_types(manifest)
            if manifest.get("format") == PUBLISHED_INDEX_FORMAT:
                return PUBLISHED_INDEX_FORMAT, SPATIALLADDER_SUPPORTED_QUESTION_TYPES
        return SPATIALLADDER_FORMAT, SPATIALLADDER_QUESTION_TYPES

    def resolve(self, source: Path | None = None, strict: bool = False) -> Path:
        """Validate and return the bound SpatialLadder root."""

        candidate = source or self.root
        if candidate is None:
            raise SourceValidationError(
                "SpatialLadder source is unbound; pass --source or prepare the cache"
            )
        if source is None:
            if self.root is None:
                raise AssertionError("bound SpatialLadder root is missing")
            root = self.root
            manifest_file = self.manifest_file
        else:
            root, manifest_file = _normalize_source(candidate)
        revision, selection_file = _validate_prepared_source(
            root,
            manifest_file=manifest_file,
            strict=strict,
        )
        if self.root is not None and root != self.root:
            raise SourceValidationError("SpatialLadder root changed after binding")
        if manifest_file != self.manifest_file:
            raise SourceValidationError(
                "SpatialLadder selection manifest changed after binding"
            )
        if selection_file != self.selection_file:
            raise SourceValidationError(
                "SpatialLadder selection index changed after binding"
            )
        if self.revision is not None and revision != self.revision:
            raise SourceValidationError("SpatialLadder revision changed after binding")
        return root

    def validate(self, source: Path, strict: bool = False) -> None:
        """Validate one prepared SpatialLadder source."""

        self.resolve(source, strict=strict)


def _normalize_source(source: Path) -> tuple[Path, str]:
    """Resolve a dataset root, processed JSONL, or processed manifest."""

    candidate = source.expanduser().resolve()
    if candidate.is_dir():
        published = published_manifest_file("SpatialLadder")
        manifest_file = (
            published if (candidate / published).is_file() else SPATIALLADDER_MANIFEST_FILE
        )
        manifest = candidate / manifest_file
        if not manifest.is_file():
            raise SourceValidationError(
                f"missing SpatialLadder selection manifest: {manifest}"
            )
        return candidate, manifest_file
    if not candidate.is_file():
        raise SourceValidationError(f"SpatialLadder source does not exist: {candidate}")
    if candidate.suffix == ".jsonl":
        manifest = candidate.with_suffix(".manifest.json")
        if not manifest.is_file():
            raise SourceValidationError(
                f"missing manifest for SpatialLadder selection: {manifest}"
            )
    elif candidate.name.endswith(".manifest.json"):
        manifest = candidate
    else:
        raise SourceValidationError(
            "explicit SpatialLadder source must be a selection JSONL or manifest"
        )
    processed = next(
        (
            parent
            for parent in manifest.parents
            if parent.name == "processed"
            and (parent.parent / SPATIALLADDER_RAW_FILE).is_file()
        ),
        None,
    )
    if processed is None:
        raise SourceValidationError(
            "explicit SpatialLadder selection must be inside processed/"
        )
    root = processed.parent
    return root, manifest.relative_to(root).as_posix()


def _validate_prepared_source(
    root: Path,
    *,
    manifest_file: str,
    strict: bool,
) -> tuple[str, str]:
    """Validate the canonical source and one selected subset."""

    manifest_path = root.joinpath(*_portable_path(manifest_file, "manifest_file").parts)
    manifest = _read_json_object(manifest_path, "SpatialLadder selection manifest")
    if manifest.get("format") == PUBLISHED_INDEX_FORMAT:
        revision, selection_file = validate_published_source(
            root, manifest_file, "SpatialLadder", strict=strict
        )
        _validate_index(
            root / selection_file,
            question_types=SPATIALLADDER_SUPPORTED_QUESTION_TYPES,
        )
        return revision, selection_file
    if manifest.get("format") == SPATIALLADDER_TASK_SELECTION_FORMAT:
        return _validate_task_selection(root, manifest_path, manifest, strict=strict)
    canonical_path = root / SPATIALLADDER_MANIFEST_FILE
    canonical = _read_json_object(canonical_path, "SpatialLadder source manifest")
    canonical_revision = _validate_canonical_source(
        root,
        manifest=canonical,
        strict=strict,
    )
    if manifest_path == canonical_path:
        return canonical_revision, SPATIALLADDER_SELECTION_FILE
    if manifest.get("format") != _FIRST_ROUND_FORMAT:
        raise SourceValidationError("unsupported SpatialLadder selection format")
    if manifest.get("dataset") != "SpatialLadder":
        raise SourceValidationError("derived manifest is not for SpatialLadder")
    source_contract = _file_contract(manifest.get("source_index"), "source index")
    source_path = root / SPATIALLADDER_SELECTION_FILE
    if (
        PurePosixPath(source_contract[0]).name != source_path.name
        or source_contract[1] != source_path.stat().st_size
        or source_contract[2] != file_sha256(source_path)
    ):
        raise SourceValidationError("derived SpatialLadder source index changed")
    selected_contract = _file_contract(
        manifest.get("selected_index"), "selection index"
    )
    selected_path = manifest_path.with_suffix("").with_suffix(".jsonl")
    if PurePosixPath(selected_contract[0]).name != selected_path.name:
        raise SourceValidationError("derived SpatialLadder selection filename changed")
    _validate_direct_file(selected_path, selected_contract, "selection index")
    selected_count = _validate_index(selected_path)
    selected_payload = manifest.get("selected_index")
    assert isinstance(selected_payload, Mapping)
    if selected_payload.get("records") != selected_count:
        raise SourceValidationError(
            "derived SpatialLadder selection count is inconsistent"
        )
    revision = framed_sha256(
        (
            b"spatialladder/derived_selection/v1",
            canonical_revision.encode("ascii"),
            file_sha256(manifest_path).encode("ascii"),
            selected_contract[2].encode("ascii"),
        )
    )
    return revision, selected_path.relative_to(root).as_posix()


def _validate_canonical_source(
    root: Path,
    *,
    manifest: Mapping[str, object],
    strict: bool,
) -> str:
    """Validate the approved 8-view selection and selected media inventory."""

    if manifest.get("format") != SPATIALLADDER_FORMAT:
        raise SourceValidationError("unsupported SpatialLadder source format")
    revision = manifest.get("revision")
    try:
        validate_sha256_digest(revision, "SpatialLadder revision")
    except ValueError as error:
        raise SourceValidationError(str(error)) from error
    unsigned = dict(manifest)
    unsigned.pop("revision", None)
    if revision != hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest():
        raise SourceValidationError("SpatialLadder manifest revision is invalid")
    expected_filter = {
        "data_type": "multi_view",
        "exclusion_precedence": [
            "data_type_not_multi_view",
            "image_count_not_eight",
            "question_type_not_selected",
        ],
        "image_count": 8,
        "question_types": list(SPATIALLADDER_QUESTION_TYPES),
    }
    if manifest.get("filter") != expected_filter:
        raise SourceValidationError("SpatialLadder filter policy changed")
    source_contract = _file_contract(manifest.get("source"), "raw annotation")
    if source_contract[0] != SPATIALLADDER_RAW_FILE:
        raise SourceValidationError("SpatialLadder raw annotation path changed")
    _validate_root_file(root, source_contract, "raw annotation", digest=True)
    indexes = manifest.get("indexes")
    if not isinstance(indexes, Mapping) or set(indexes) != {"selection", "excluded"}:
        raise SourceValidationError("SpatialLadder indexes contract is invalid")
    selection_contract = _file_contract(indexes["selection"], "selection index")
    excluded_contract = _file_contract(indexes["excluded"], "excluded index")
    if selection_contract[0] != SPATIALLADDER_SELECTION_FILE:
        raise SourceValidationError("SpatialLadder selection path changed")
    if excluded_contract[0] != SPATIALLADDER_EXCLUDED_FILE:
        raise SourceValidationError("SpatialLadder excluded path changed")
    selection_path = _validate_root_file(
        root, selection_contract, "selection index", digest=True
    )
    _validate_root_file(root, excluded_contract, "excluded index", digest=True)
    selected_count = _validate_index(selection_path)
    if selected_count != _contract_records(indexes["selection"], "selection index"):
        raise SourceValidationError("SpatialLadder selection count changed")
    _validate_media(root, manifest.get("media"), strict=strict)
    return str(revision)


def _task_types(manifest: Mapping[str, object]) -> tuple[str, ...]:
    """Require an explicit supported eight-view task policy."""

    policy = manifest.get("filter")
    if not isinstance(policy, Mapping):
        raise SourceValidationError("SpatialLadder task selection requires a filter")
    types = policy.get("question_types")
    if (
        policy.get("data_type") != "multi_view"
        or policy.get("image_count") != 8
        or not isinstance(types, list)
        or not types
        or any(item not in SPATIALLADDER_SUPPORTED_QUESTION_TYPES for item in types)
        or len(set(types)) != len(types)
    ):
        raise SourceValidationError("unsupported SpatialLadder task selection policy")
    return tuple(types)


def _validate_task_selection(
    root: Path,
    manifest_path: Path,
    manifest: Mapping[str, object],
    *,
    strict: bool,
) -> tuple[str, str]:
    """Bind a standalone prepared task index to raw annotations and its media."""

    if manifest.get("dataset") != "SpatialLadder":
        raise SourceValidationError("task selection is not for SpatialLadder")
    types = _task_types(manifest)
    unsigned = dict(manifest)
    revision = unsigned.pop("revision", None)
    if revision != hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest():
        raise SourceValidationError("SpatialLadder manifest revision is invalid")
    source_contract = _file_contract(manifest.get("source"), "raw annotation")
    if source_contract[0] != SPATIALLADDER_RAW_FILE:
        raise SourceValidationError("SpatialLadder raw annotation path changed")
    _validate_root_file(root, source_contract, "raw annotation", digest=True)
    index = manifest.get("selected_index")
    contract = _file_contract(index, "selection index")
    selected = manifest_path.with_suffix("").with_suffix(".jsonl")
    if contract[0] != selected.relative_to(root).as_posix():
        raise SourceValidationError("SpatialLadder selection path changed")
    _validate_direct_file(selected, contract, "selection index")
    if _validate_index(selected, question_types=types) != _contract_records(
        index, "selection index"
    ):
        raise SourceValidationError("SpatialLadder selection count changed")
    _validate_media(root, manifest.get("media"), strict=strict)
    return str(revision), contract[0]


def _validate_index(
    path: Path, *, question_types: tuple[str, ...] = SPATIALLADDER_QUESTION_TYPES
) -> int:
    """Validate one ordered retained selection and return its row count."""

    previous = -1
    count = 0
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            row = _json_line(line, path, line_number)
            if set(row) != _INDEX_FIELDS:
                raise SourceValidationError(
                    f"{path.name} line {line_number} has invalid fields"
                )
            source_row = row.get("source_row")
            question_id = row.get("question_id")
            if type(source_row) is not int or source_row <= previous:
                raise SourceValidationError(
                    "SpatialLadder source_row values must be strictly increasing"
                )
            if type(question_id) is not int or question_id <= 0:
                raise SourceValidationError("SpatialLadder question_id is invalid")
            if row.get("data_type") != "multi_view" or row.get("image_count") != 8:
                raise SourceValidationError("SpatialLadder selection bounds changed")
            if row.get("question_type") not in question_types:
                raise SourceValidationError("SpatialLadder question type changed")
            previous = source_row
            count += 1
    if count == 0:
        raise SourceValidationError("SpatialLadder selection must not be empty")
    return count


def _validate_media(root: Path, value: object, *, strict: bool) -> None:
    """Validate sorted selected-media contracts."""

    if not isinstance(value, list) or not value:
        raise SourceValidationError("SpatialLadder media inventory must be a list")
    previous = ""
    for index, item in enumerate(value):
        contract = _file_contract(item, f"media[{index}]")
        if contract[0] <= previous:
            raise SourceValidationError(
                "SpatialLadder media inventory must be path-sorted"
            )
        _validate_root_file(
            root,
            contract,
            f"media[{index}]",
            digest=strict,
        )
        previous = contract[0]


def _file_contract(value: object, name: str) -> tuple[str, int, str]:
    """Parse one portable file, byte-size, and SHA-256 contract."""

    if not isinstance(value, Mapping):
        raise SourceValidationError(f"invalid SpatialLadder {name} contract")
    path_fields = {field for field in ("file", "path") if field in value}
    if len(path_fields) != 1 or not {"byte_size", "sha256"} <= set(value):
        raise SourceValidationError(f"invalid SpatialLadder {name} contract")
    relative = _portable_path(
        value.get(next(iter(path_fields))), f"{name} file"
    ).as_posix()
    byte_size = value.get("byte_size")
    digest = value.get("sha256")
    if type(byte_size) is not int or byte_size < 0:
        raise SourceValidationError(f"invalid SpatialLadder {name} byte_size")
    try:
        validate_sha256_digest(digest, f"SpatialLadder {name} sha256")
    except ValueError as error:
        raise SourceValidationError(str(error)) from error
    return relative, byte_size, str(digest)


def _contract_records(value: object, name: str) -> int:
    """Read a positive record count from one file contract."""

    if not isinstance(value, Mapping):
        raise SourceValidationError(f"invalid SpatialLadder {name} contract")
    records = value.get("records")
    if type(records) is not int or records <= 0:
        raise SourceValidationError(f"invalid SpatialLadder {name} records")
    return records


def _validate_root_file(
    root: Path,
    contract: tuple[str, int, str],
    name: str,
    *,
    digest: bool,
) -> Path:
    """Validate one source-root-relative file contract."""

    path = root.joinpath(*PurePosixPath(contract[0]).parts)
    _validate_direct_file(path, contract, name, digest=digest)
    return path


def _validate_direct_file(
    path: Path,
    contract: tuple[str, int, str],
    name: str,
    *,
    digest: bool = True,
) -> None:
    """Validate one already-resolved file path."""

    if not path.is_file():
        raise SourceValidationError(f"missing SpatialLadder {name}: {path}")
    if path.stat().st_size != contract[1]:
        raise SourceValidationError(f"SpatialLadder {name} size changed")
    if digest and file_sha256(path) != contract[2]:
        raise SourceValidationError(f"SpatialLadder {name} SHA-256 changed")


def _portable_path(value: object, name: str) -> PurePosixPath:
    """Require one portable non-traversing relative path."""

    if not isinstance(value, str) or not value:
        raise SourceValidationError(f"{name} must be a non-empty string")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.name:
        raise SourceValidationError(f"unsafe {name}: {value}")
    return path


def _read_json_object(path: Path, name: str) -> dict[str, object]:
    """Read one required JSON object."""

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SourceValidationError(f"cannot read {name}: {path}") from error
    if not isinstance(value, dict):
        raise SourceValidationError(f"{name} must contain a JSON object")
    return value


def _json_line(line: str, path: Path, line_number: int) -> dict[str, object]:
    """Parse one line-delimited JSON object."""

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
