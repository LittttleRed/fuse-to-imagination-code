"""Validated local source for SPAR-7M-RGBD train selections."""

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
from data.recipe.spar_7m_rgbd.constants import (
    SPAR_QUALITY_CATEGORIES,
    SPAR_SELECTION_FILE,
    SPAR_SELECTION_MANIFEST_FILE,
    SPAR_SOURCE_ID,
    SPAR_UPSTREAM_MANIFEST_FILE,
)
from data.utils.digest import file_sha256, framed_sha256, validate_sha256_digest
from data.utils.json import canonical_json_bytes
from data.utils.path import validate_path_segment


_QUALITY_MANIFEST_FORMAT = "spar_7m_rgbd/quality_train_scene_balanced_selection/v1"
_FIRST_ROUND_MANIFEST_FORMAT = "first_round/uniform_hash_sample/v1"
_POSE_FILTERED_MANIFEST_FORMAT = "spar_7m_rgbd/pose_filtered_train_selection/v1"
_UPSTREAM_MANIFEST_FORMAT = "spar_7m_rgbd/2to8_category_selection/v1"
_INDEX_FIELDS = frozenset(
    {
        "category",
        "declared_format",
        "id",
        "image_count",
        "source",
        "source_file",
        "source_row",
        "split",
    }
)


@dataclass(frozen=True)
class SPARSource(Source):
    """SPAR raw QA files plus one manifest-bound train selection index."""

    root: Path | None = None
    source_id: str = SPAR_SOURCE_ID
    revision: str | None = None
    manifest_file: str = SPAR_SELECTION_MANIFEST_FILE
    selection_file: str = SPAR_SELECTION_FILE

    def __post_init__(self) -> None:
        """Validate optional identity and source-relative control paths."""

        validate_path_segment(self.source_id, "source_id")
        if self.revision is not None:
            validate_sha256_digest(self.revision, "revision")
        _portable_path(self.manifest_file, "manifest_file")
        _portable_path(self.selection_file, "selection_file")
        if self.root is not None:
            object.__setattr__(self, "root", Path(self.root).expanduser().resolve())

    @classmethod
    def from_path(cls, source: Path) -> SPARSource:
        """Bind a SPAR root, selection JSONL, or selection manifest."""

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
                "SPARSource requires LocalJsonlInput, got "
                f"{type(source_input).__name__}"
            )
        if self.revision is None:
            raise ValueError("SPAR source revision has not been resolved")
        actual = {"source_id": self.source_id, "revision": self.revision}
        expected = {
            "source_id": source_input.source_id,
            "revision": source_input.revision,
        }
        if actual != expected:
            raise ValueError(
                "SPAR source does not match the declared input: "
                f"actual={actual}, expected={expected}"
            )

    def resolve(
        self,
        source: Path | None = None,
        strict: bool = False,
    ) -> Path:
        """Validate and return the SPAR source root."""

        candidate = source or self.root
        if candidate is None:
            raise SourceValidationError(
                "SPAR source is unbound; pass a prepared root or selection"
            )
        if source is None:
            if self.root is None:
                raise AssertionError("bound SPAR root is missing")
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
            raise SourceValidationError("SPAR source root changed after binding")
        if manifest_file != self.manifest_file:
            raise SourceValidationError("SPAR selection manifest changed after binding")
        if selection_file != self.selection_file:
            raise SourceValidationError("SPAR selection index changed after binding")
        if self.revision is not None and revision != self.revision:
            raise SourceValidationError("SPAR source revision changed after binding")
        return root

    def validate(self, source: Path, strict: bool = False) -> None:
        """Validate one prepared SPAR source."""

        self.resolve(source, strict=strict)


def _normalize_source(source: Path) -> tuple[Path, str]:
    """Resolve a SPAR root, selection JSONL, or selection manifest path."""

    candidate = source.expanduser().resolve()
    if candidate.is_dir():
        published = published_manifest_file("SPAR-7M-RGBD")
        manifest_file = (
            published if (candidate / published).is_file() else SPAR_SELECTION_MANIFEST_FILE
        )
        manifest = candidate / manifest_file
        if not manifest.is_file():
            raise SourceValidationError(f"missing SPAR selection manifest: {manifest}")
        return candidate, manifest_file
    if not candidate.is_file():
        raise SourceValidationError(f"SPAR source does not exist: {candidate}")
    root = _find_spar_root(candidate)
    if candidate.suffix == ".jsonl":
        manifest = candidate.with_suffix(".manifest.json")
        if not manifest.is_file():
            raise SourceValidationError(
                f"missing manifest for SPAR selection: {manifest}"
            )
    elif candidate.name.endswith(".manifest.json"):
        manifest = candidate
    else:
        raise SourceValidationError(
            "explicit SPAR source must be a selection JSONL or manifest"
        )
    return root, manifest.relative_to(root).as_posix()


def _find_spar_root(path: Path) -> Path:
    """Find the nearest ancestor containing the official processed manifest."""

    for parent in path.parents:
        if (
            (parent / SPAR_SELECTION_MANIFEST_FILE).is_file()
            or (parent / published_manifest_file("SPAR-7M-RGBD")).is_file()
        ):
            return parent
    raise SourceValidationError(f"cannot locate SPAR root for {path}")


def _validate_prepared_source(
    root: Path,
    *,
    manifest_file: str,
    strict: bool,
) -> tuple[str, str]:
    """Validate one train-only selection and its bound raw QA annotations."""

    manifest_path = root.joinpath(*_portable_path(manifest_file, "manifest_file").parts)
    manifest = _read_json_object(manifest_path, "SPAR selection manifest")
    if manifest.get("format") == PUBLISHED_INDEX_FORMAT:
        revision, selection_file = validate_published_source(
            root, manifest_file, "SPAR-7M-RGBD", strict=strict
        )
        _validate_selection(root / selection_file)
        return revision, selection_file

    upstream_path = root / SPAR_UPSTREAM_MANIFEST_FILE
    upstream = _read_manifest(upstream_path, _UPSTREAM_MANIFEST_FORMAT)
    upstream_revision = _manifest_revision(upstream, "SPAR upstream manifest")

    quality_path = root / SPAR_SELECTION_MANIFEST_FILE
    quality = _read_manifest(quality_path, _QUALITY_MANIFEST_FORMAT)
    quality_revision = _manifest_revision(quality, "SPAR quality manifest")
    quality_upstream = quality.get("upstream")
    if (
        not isinstance(quality_upstream, Mapping)
        or quality_upstream.get("revision") != upstream_revision
    ):
        raise SourceValidationError("SPAR quality manifest upstream revision changed")

    manifest_format = manifest.get("format")
    parent_revision = quality_revision
    if manifest_format == _QUALITY_MANIFEST_FORMAT:
        if manifest_path != quality_path:
            raise SourceValidationError(
                "SPAR quality manifest must use its canonical path"
            )
        selection_contract = _file_contract(manifest.get("index"), "selection index")
        selection_path = manifest_path.parent / selection_contract[0]
    elif manifest_format == _FIRST_ROUND_MANIFEST_FORMAT:
        if manifest.get("dataset") != "SPAR-7M-RGBD":
            raise SourceValidationError("first-round manifest is not for SPAR-7M-RGBD")
        source_contract = _file_contract(manifest.get("source_index"), "source index")
        if PurePosixPath(source_contract[0]).name != PurePosixPath(
            SPAR_SELECTION_FILE
        ).name or source_contract[2] != file_sha256(root / SPAR_SELECTION_FILE):
            raise SourceValidationError("first-round SPAR source index changed")
        selection_contract = _file_contract(
            manifest.get("selected_index"), "selection index"
        )
        selection_path = manifest_path.with_suffix("").with_suffix(".jsonl")
        if PurePosixPath(selection_contract[0]).name != selection_path.name:
            raise SourceValidationError("first-round SPAR selection filename changed")
    elif manifest_format == _POSE_FILTERED_MANIFEST_FORMAT:
        if manifest.get("dataset") != "SPAR-7M-RGBD":
            raise SourceValidationError(
                "pose-filtered manifest is not for SPAR-7M-RGBD"
            )
        indexes = upstream.get("indexes")
        if not isinstance(indexes, Mapping):
            raise SourceValidationError("SPAR upstream indexes must be an object")
        upstream_contract = _file_contract(
            indexes.get("quality_categories"),
            "upstream quality-candidate index",
        )
        source_contract = _file_contract(manifest.get("source_index"), "source index")
        if source_contract != upstream_contract:
            raise SourceValidationError("pose-filtered SPAR source index changed")
        _validate_file(
            upstream_path,
            source_contract,
            "pose-filter source index",
            digest=strict,
        )
        selection_contract = _file_contract(
            manifest.get("selected_index"), "selection index"
        )
        selection_path = manifest_path.with_suffix("").with_suffix(".jsonl")
        if PurePosixPath(selection_contract[0]).name != selection_path.name:
            raise SourceValidationError("pose-filtered SPAR selection filename changed")
        parent_revision = upstream_revision
    else:
        raise SourceValidationError("unsupported SPAR selection manifest format")
    _validate_file(
        selection_path,
        selection_contract,
        "selection index",
        digest=True,
        direct=True,
    )
    selection_file = selection_path.relative_to(root).as_posix()
    selected_files = _validate_selection(selection_path)

    source_contracts = upstream.get("source_files")
    if not isinstance(source_contracts, list):
        raise SourceValidationError("SPAR upstream source_files must be an array")
    contracts: dict[str, tuple[str, int, str]] = {}
    for value in source_contracts:
        contract = _file_contract(value, "raw QA file")
        contracts[contract[0]] = contract
    missing = selected_files - contracts.keys()
    if missing:
        raise SourceValidationError(
            f"SPAR selection references unbound QA files: {sorted(missing)[:3]}"
        )
    for relative in sorted(selected_files):
        contract = contracts[relative]
        _validate_file(
            root / relative,
            contract,
            "raw QA file",
            digest=strict,
            direct=True,
        )

    revision = framed_sha256(
        (
            b"spar_7m_rgbd/selected_source/v1",
            parent_revision.encode("ascii"),
            file_sha256(manifest_path).encode("ascii"),
            file_sha256(selection_path).encode("ascii"),
        )
    )
    return revision, selection_file


def _validate_selection(path: Path) -> set[str]:
    """Validate train-only selected rows and return referenced QA files."""

    source_files: set[str] = set()
    seen: set[tuple[str, int]] = set()
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise SourceValidationError(
                    f"invalid SPAR selection JSON at line {line_number}"
                ) from error
            if not isinstance(row, dict) or set(row) != _INDEX_FIELDS:
                raise SourceValidationError(
                    f"SPAR selection line {line_number} has invalid fields"
                )
            if row.get("split") != "train":
                raise SourceValidationError(
                    f"SPAR selection line {line_number} is not train"
                )
            category = row.get("category")
            if category not in SPAR_QUALITY_CATEGORIES:
                raise SourceValidationError(
                    f"SPAR selection line {line_number} has invalid category"
                )
            if row.get("declared_format") != "select":
                raise SourceValidationError(
                    f"SPAR selection line {line_number} is not select format"
                )
            image_count = row.get("image_count")
            source_row = row.get("source_row")
            source_file = row.get("source_file")
            if type(image_count) is not int or not 2 <= image_count <= 8:
                raise SourceValidationError(
                    f"SPAR selection line {line_number} has invalid image_count"
                )
            if type(source_row) is not int or source_row < 0:
                raise SourceValidationError(
                    f"SPAR selection line {line_number} has invalid source_row"
                )
            logical = _portable_path(source_file, "source_file")
            if "train" not in logical.parts:
                raise SourceValidationError(
                    f"SPAR selection line {line_number} references non-train QA"
                )
            identity = (logical.as_posix(), source_row)
            if identity in seen:
                raise SourceValidationError(f"duplicate SPAR selection row: {identity}")
            seen.add(identity)
            source_files.add(logical.as_posix())
    if not seen:
        raise SourceValidationError("SPAR selection must not be empty")
    return source_files


def _read_manifest(path: Path, expected_format: str) -> dict[str, object]:
    """Read one manifest and require its format."""

    value = _read_json_object(path, "SPAR manifest")
    if value.get("format") != expected_format:
        raise SourceValidationError(f"unsupported SPAR manifest format: {path}")
    return value


def _manifest_revision(manifest: Mapping[str, object], name: str) -> str:
    """Validate and return one self-hashed manifest revision."""

    revision = manifest.get("revision")
    try:
        validate_sha256_digest(revision, f"{name} revision")
    except ValueError as error:
        raise SourceValidationError(str(error)) from error
    unsigned = dict(manifest)
    unsigned.pop("revision")
    expected = hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()
    if revision != expected:
        raise SourceValidationError(f"{name} revision is invalid")
    return str(revision)


def _file_contract(value: object, name: str) -> tuple[str, int, str]:
    """Parse one file, byte-size, and SHA-256 contract."""

    if not isinstance(value, Mapping) or not {"file", "byte_size", "sha256"} <= set(
        value
    ):
        raise SourceValidationError(f"invalid SPAR {name} contract")
    relative = _portable_path(value.get("file"), f"{name} file").as_posix()
    byte_size = value.get("byte_size")
    digest = value.get("sha256")
    if type(byte_size) is not int or byte_size < 0:
        raise SourceValidationError(f"invalid SPAR {name} byte_size")
    try:
        validate_sha256_digest(digest, f"SPAR {name} sha256")
    except ValueError as error:
        raise SourceValidationError(str(error)) from error
    return relative, byte_size, str(digest)


def _validate_file(
    path: Path,
    contract: tuple[str, int, str],
    name: str,
    *,
    digest: bool,
    direct: bool = False,
) -> None:
    """Validate one file against its immutable contract."""

    candidate = path if direct else path.parent / contract[0]
    if not candidate.is_file():
        raise SourceValidationError(f"missing SPAR {name}: {candidate}")
    if candidate.stat().st_size != contract[1]:
        raise SourceValidationError(f"SPAR {name} size changed: {candidate}")
    if digest and file_sha256(candidate) != contract[2]:
        raise SourceValidationError(f"SPAR {name} SHA-256 changed: {candidate}")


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
