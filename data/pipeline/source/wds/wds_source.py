"""Resolution and receipt validation for published Project WDS datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from data.pipeline.error import SourceValidationError
from data.pipeline.source.base import Source
from data.pipeline.source.input import SourceInput, WDSInput
from data.utils.digest import validate_sha256_digest
from data.utils.json import canonical_json_text
from data.utils.path import validate_path_segment
from data.wds.error import WDSValidationError
from data.wds.manifest import DatasetManifest
from data.wds.validation.dataset import validate_published_dataset


@dataclass(frozen=True)
class WDSSource(Source):
    """One immutable published Project WDS dataset revision."""

    dataset_id: str
    revision: str

    def __post_init__(self) -> None:
        """Validate the portable dataset identity and SHA-256 revision."""

        validate_path_segment(self.dataset_id, "dataset_id")
        validate_sha256_digest(self.revision, "revision")

    @classmethod
    def from_root(cls, root: Path) -> WDSSource:
        """Read the declared WDS identity from an explicit dataset root."""

        try:
            manifest = DatasetManifest.read(
                root.expanduser().resolve() / "dataset.json"
            )
        except (OSError, TypeError, UnicodeError, ValueError) as error:
            raise SourceValidationError(
                f"cannot read WDS source identity from {root}: {error}"
            ) from error
        return cls(manifest.dataset_id, manifest.revision)

    def validate_input(self, source_input: SourceInput) -> None:
        """Match this live WDS dataset to one declarative WDS source input."""

        if not isinstance(source_input, WDSInput):
            raise ValueError(
                f"WDSSource requires WDSInput, got {type(source_input).__name__}"
            )

        actual = {"dataset_id": self.dataset_id, "revision": self.revision}
        expected = {
            "dataset_id": source_input.dataset_id,
            "revision": source_input.revision,
        }
        if actual != expected:
            raise ValueError(
                "WDS source does not match the declared source input: "
                f"actual={canonical_json_text(actual)}, "
                f"expected={canonical_json_text(expected)}"
            )

    def resolve(
        self,
        source: Path | None = None,
        strict: bool = False,
    ) -> Path:
        """Validate and return an explicit local WDS revision root."""

        if source is None:
            raise SourceValidationError("local WDS source path is required")
        self.validate(source, strict=strict)
        return source.expanduser().resolve()

    def validate(self, source: Path, strict: bool = False) -> None:
        """Audit the receipt and optionally verify all WDS content bytes."""

        root = source.expanduser().resolve()
        try:
            manifest = validate_published_dataset(root, strict=strict)
            if manifest.dataset_id != self.dataset_id:
                raise ValueError(
                    "WDS dataset_id does not match the expected source identity"
                )
            if manifest.revision != self.revision:
                raise ValueError(
                    "WDS revision does not match the expected source identity"
                )
        except (ValueError, WDSValidationError) as error:
            raise SourceValidationError(str(error)) from error
