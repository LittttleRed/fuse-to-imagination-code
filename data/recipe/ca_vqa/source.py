"""Validated local source for prepared CA-VQA selections."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
from data.recipe.ca_vqa.constants import (
    CA_VQA_FORMAT,
    CA_VQA_MANIFEST_FILE,
    CA_VQA_RECORDS_FILE,
    CA_VQA_SOURCE_ID,
    CA_VQA_STATE_FILE,
    CA_VQA_TASKS,
)
from data.utils.digest import file_sha256, framed_sha256, validate_sha256_digest
from data.utils.json import canonical_json_bytes
from data.utils.path import validate_path_segment


_FIRST_ROUND_FORMAT = "first_round/uniform_hash_sample/v1"


@dataclass(frozen=True)
class CAVQASource(Source):
    """Prepared CA-VQA records, RGB frames, and one selected JSONL index."""

    root: Path | None = None
    source_id: str = CA_VQA_SOURCE_ID
    revision: str | None = None
    manifest_file: str = CA_VQA_MANIFEST_FILE
    selection_file: str = CA_VQA_RECORDS_FILE

    def __post_init__(self) -> None:
        """Validate optional identity and source-relative control paths."""

        validate_path_segment(self.source_id, "source_id")
        if self.revision is not None:
            validate_sha256_digest(self.revision, "revision")
        if self.root is not None:
            object.__setattr__(self, "root", Path(self.root).expanduser().resolve())
        _portable_path(self.manifest_file, "manifest_file")
        _portable_path(self.selection_file, "selection_file")

    @classmethod
    def from_path(cls, source: Path) -> CAVQASource:
        """Bind a CA-VQA root, processed JSONL, or processed manifest."""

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
                "CAVQASource requires LocalJsonlInput, got "
                f"{type(source_input).__name__}"
            )
        if self.revision is None:
            raise ValueError("CA-VQA source revision has not been resolved")
        if (self.source_id, self.revision) != (
            source_input.source_id,
            source_input.revision,
        ):
            raise ValueError("CA-VQA source does not match declared input")

    def resolve(self, source: Path | None = None, strict: bool = False) -> Path:
        """Validate and return the bound CA-VQA source root."""

        candidate = source or self.root
        if candidate is None:
            raise SourceValidationError(
                "CA-VQA source is unbound; pass --source or prepare the cache"
            )
        if source is None:
            if self.root is None:
                raise AssertionError("bound CA-VQA root is missing")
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
            raise SourceValidationError("CA-VQA root changed after binding")
        if manifest_file != self.manifest_file:
            raise SourceValidationError(
                "CA-VQA selection manifest changed after binding"
            )
        if selection_file != self.selection_file:
            raise SourceValidationError("CA-VQA selection index changed after binding")
        if self.revision is not None and revision != self.revision:
            raise SourceValidationError("CA-VQA revision changed after binding")
        return root

    def validate(self, source: Path, strict: bool = False) -> None:
        """Validate one prepared CA-VQA source."""

        self.resolve(source, strict=strict)


def _normalize_source(source: Path) -> tuple[Path, str]:
    """Resolve a source root, processed JSONL, or processed manifest."""

    candidate = source.expanduser().resolve()
    if candidate.is_dir():
        published = published_manifest_file("CA-VQA")
        manifest_file = (
            published if (candidate / published).is_file() else CA_VQA_MANIFEST_FILE
        )
        manifest = candidate / manifest_file
        if not manifest.is_file():
            raise SourceValidationError(
                f"missing CA-VQA source manifest: {manifest}; run "
                "scripts/datasets/ca_vqa/finalize_source.py"
            )
        return candidate, manifest_file
    if not candidate.is_file():
        raise SourceValidationError(f"CA-VQA source does not exist: {candidate}")
    if candidate.suffix == ".jsonl":
        manifest = candidate.with_suffix(".manifest.json")
        if not manifest.is_file():
            raise SourceValidationError(
                f"missing manifest for CA-VQA selection: {manifest}"
            )
    elif candidate.name.endswith(".manifest.json"):
        manifest = candidate
    else:
        raise SourceValidationError(
            "explicit CA-VQA source must be a processed JSONL or manifest"
        )
    if manifest.parent.name != "processed":
        raise SourceValidationError("explicit CA-VQA selection must be in processed/")
    root = manifest.parent.parent.resolve()
    if not (
        (root / CA_VQA_MANIFEST_FILE).is_file()
        or (root / published_manifest_file("CA-VQA")).is_file()
    ):
        raise SourceValidationError(f"cannot locate CA-VQA root for {candidate}")
    return root, manifest.relative_to(root).as_posix()


def _validate_prepared_source(
    root: Path,
    *,
    manifest_file: str,
    strict: bool,
) -> tuple[str, str]:
    """Validate the local source manifest and one selected record index."""

    manifest_path = root.joinpath(*_portable_path(manifest_file, "manifest_file").parts)
    manifest = _read_json_object(manifest_path, "CA-VQA selection manifest")
    if manifest.get("format") == PUBLISHED_INDEX_FORMAT:
        revision, selection_file = validate_published_source(
            root, manifest_file, "CA-VQA", strict=strict
        )
        if not (root / CA_VQA_RECORDS_FILE).is_file():
            raise SourceValidationError(
                "published CA-VQA selection requires downloaded records.jsonl"
            )
        _validate_records(root / selection_file, published=True)
        return revision, selection_file

    source_manifest_path = root / CA_VQA_MANIFEST_FILE
    source_manifest = _read_json_object(source_manifest_path, "CA-VQA source manifest")
    source_revision = _validate_source_manifest(
        root,
        source_manifest,
        strict=strict,
    )
    if manifest_path == source_manifest_path:
        return source_revision, CA_VQA_RECORDS_FILE
    if manifest.get("format") != _FIRST_ROUND_FORMAT:
        raise SourceValidationError("unsupported CA-VQA selection format")
    if manifest.get("dataset") != "CA-VQA":
        raise SourceValidationError("derived manifest is not for CA-VQA")
    source_contract = _file_contract(manifest.get("source_index"), "source index")
    records_path = root / CA_VQA_RECORDS_FILE
    if (
        PurePosixPath(source_contract[0]).name != records_path.name
        or source_contract[1] != records_path.stat().st_size
        or source_contract[2] != file_sha256(records_path)
    ):
        raise SourceValidationError("derived CA-VQA source index changed")
    selection_contract = _file_contract(
        manifest.get("selected_index"), "selection index"
    )
    selection_path = manifest_path.with_suffix("").with_suffix(".jsonl")
    if PurePosixPath(selection_contract[0]).name != selection_path.name:
        raise SourceValidationError("derived CA-VQA selection filename changed")
    _validate_direct_file(selection_path, selection_contract, "selection index")
    selected_count, _ = _validate_records(selection_path)
    selected_payload = manifest.get("selected_index")
    assert isinstance(selected_payload, Mapping)
    if selected_payload.get("records") != selected_count:
        raise SourceValidationError("derived CA-VQA selection count changed")
    revision = framed_sha256(
        (
            b"ca_vqa/derived_selection/v1",
            source_revision.encode("ascii"),
            file_sha256(manifest_path).encode("ascii"),
            selection_contract[2].encode("ascii"),
        )
    )
    return revision, selection_path.relative_to(root).as_posix()


def _validate_source_manifest(
    root: Path,
    manifest: Mapping[str, object],
    *,
    strict: bool,
) -> str:
    """Validate prepared records and exact consumed RGB media membership."""

    if manifest.get("format") != CA_VQA_FORMAT:
        raise SourceValidationError("unsupported CA-VQA source format")
    revision = manifest.get("revision")
    try:
        validate_sha256_digest(revision, "CA-VQA source revision")
    except ValueError as error:
        raise SourceValidationError(str(error)) from error
    unsigned = dict(manifest)
    unsigned.pop("revision", None)
    if revision != hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest():
        raise SourceValidationError("CA-VQA source manifest revision is invalid")
    records_contract = _file_contract(manifest.get("records"), "records")
    state_contract = _file_contract(manifest.get("sampling_state"), "sampling state")
    if records_contract[0] != CA_VQA_RECORDS_FILE:
        raise SourceValidationError("CA-VQA records path changed")
    if state_contract[0] != CA_VQA_STATE_FILE:
        raise SourceValidationError("CA-VQA sampling state path changed")
    records_path = _validate_root_file(root, records_contract, "records", digest=True)
    _validate_root_file(root, state_contract, "sampling state", digest=True)
    record_count, referenced_images = _validate_records(records_path)
    counts = manifest.get("counts")
    if not isinstance(counts, Mapping) or counts.get("records") != record_count:
        raise SourceValidationError("CA-VQA manifest record count changed")
    media = manifest.get("media")
    if not isinstance(media, list) or not media:
        raise SourceValidationError("CA-VQA media inventory must be a list")
    seen: set[str] = set()
    previous = ""
    for index, item in enumerate(media):
        contract = _file_contract(item, f"media[{index}]")
        if contract[0] <= previous:
            raise SourceValidationError("CA-VQA media inventory is not path-sorted")
        if strict:
            _validate_root_file(
                root,
                contract,
                f"media[{index}]",
                digest=True,
            )
        seen.add(contract[0])
        previous = contract[0]
    if seen != referenced_images or counts.get("unique_images") != len(seen):
        raise SourceValidationError("CA-VQA media inventory membership changed")
    return str(revision)


def _validate_records(path: Path, *, published: bool = False) -> tuple[int, set[str]]:
    """Validate prepared task rows and return referenced RGB paths."""

    seen_ids: set[str] = set()
    images: set[str] = set()
    count = 0
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            row = _json_line(line, path, line_number)
            sample_id = row.get("id")
            task = row.get("task")
            image_values = row.get("images")
            image_count = row.get("image_count")
            if not isinstance(sample_id, str) or not sample_id or sample_id in seen_ids:
                raise SourceValidationError(f"invalid CA-VQA id at line {line_number}")
            if task not in CA_VQA_TASKS:
                raise SourceValidationError(
                    f"invalid CA-VQA task at line {line_number}"
                )
            if not isinstance(image_values, Sequence) or isinstance(
                image_values, str | bytes
            ):
                raise SourceValidationError(
                    f"invalid CA-VQA images at line {line_number}"
                )
            if (
                type(image_count) is not int
                or image_count != len(image_values)
                or not 2 <= image_count <= 5
            ):
                raise SourceValidationError(
                    f"invalid CA-VQA image_count at line {line_number}"
                )
            for value in image_values:
                images.add(_portable_path(value, "image path").as_posix())
            if published:
                if set(row) != {"id", "task", "image_count", "images", "source"}:
                    raise SourceValidationError(
                        f"published CA-VQA row contains non-locator fields at line {line_number}"
                    )
                if not isinstance(row.get("source"), Mapping):
                    raise SourceValidationError(
                        f"invalid CA-VQA source at line {line_number}"
                    )
            else:
                for field in ("question", "answer", "stratum", "visual_group_id"):
                    if not isinstance(row.get(field), str) or not row[field]:
                        raise SourceValidationError(
                            f"invalid CA-VQA {field} at line {line_number}"
                        )
            seen_ids.add(sample_id)
            count += 1
    if count == 0:
        raise SourceValidationError("CA-VQA selection must not be empty")
    return count, images


def _file_contract(value: object, name: str) -> tuple[str, int, str]:
    """Parse one file/path, byte-size, and SHA-256 contract."""

    if not isinstance(value, Mapping):
        raise SourceValidationError(f"invalid CA-VQA {name} contract")
    path_fields = {field for field in ("file", "path") if field in value}
    if len(path_fields) != 1 or not {"byte_size", "sha256"} <= set(value):
        raise SourceValidationError(f"invalid CA-VQA {name} contract")
    relative = _portable_path(
        value.get(next(iter(path_fields))), f"{name} path"
    ).as_posix()
    byte_size = value.get("byte_size")
    digest = value.get("sha256")
    if type(byte_size) is not int or byte_size < 0:
        raise SourceValidationError(f"invalid CA-VQA {name} byte_size")
    try:
        validate_sha256_digest(digest, f"CA-VQA {name} sha256")
    except ValueError as error:
        raise SourceValidationError(str(error)) from error
    return relative, byte_size, str(digest)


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
    """Validate one resolved file path against size and optional digest."""

    if not path.is_file():
        raise SourceValidationError(f"missing CA-VQA {name}: {path}")
    if path.stat().st_size != contract[1]:
        raise SourceValidationError(f"CA-VQA {name} size changed")
    if digest and file_sha256(path) != contract[2]:
        raise SourceValidationError(f"CA-VQA {name} SHA-256 changed")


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
