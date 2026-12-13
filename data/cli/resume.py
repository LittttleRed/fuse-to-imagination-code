"""Explicit WDS recovery across implementation-only build changes."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from data.pipeline.builder.incomplete import (
    IncompleteDatasetManifest,
    compute_build_id,
)
from data.utils.json import canonical_json_bytes
from data.wds.manifest import DatasetManifest, WDSStorage
from data.wds.spec import WDSBuildSpec


def resolve_forced_resume_spec(
    current: WDSBuildSpec,
    output: Path,
    *,
    storage: WDSStorage,
) -> tuple[WDSBuildSpec, dict[str, object] | None]:
    """Reuse one build with matching external invocation parameters.

    A matching published dataset is treated as complete. Otherwise, exactly one
    compatible incomplete staging directory may be selected. Code revision and
    transform implementation metadata are intentionally ignored; source identity,
    shard target, output storage, and ordered transform names must still match.
    The returned event makes this explicit override visible in the durable run log.
    """

    if output.exists():
        return _resolve_published(current, output, storage=storage)
    if not output.parent.exists():
        return current, None

    exact_build_id = compute_build_id(current, storage=storage)
    exact_staging = output.parent / f".{output.name}.incomplete-{exact_build_id}"
    if exact_staging.exists():
        return current, None

    prefix = f".{output.name}.incomplete-"
    incomplete_specs: list[tuple[Path, WDSBuildSpec]] = []
    compatible: list[tuple[Path, WDSBuildSpec]] = []
    for path in sorted(output.parent.iterdir(), key=lambda candidate: candidate.name):
        if not path.name.startswith(prefix):
            continue
        manifest_path = path / "dataset.incomplete.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = IncompleteDatasetManifest.read(manifest_path)
        except (OSError, TypeError, UnicodeError, ValueError) as error:
            raise ValueError(
                f"cannot inspect forced-resume staging {path}: {error}"
            ) from error
        if manifest.storage != storage:
            continue
        candidate = manifest.to_build_spec()
        incomplete_specs.append((path, candidate))
        if _same_forced_resume_parameters(current, candidate):
            compatible.append((path, candidate))

    if not compatible:
        if incomplete_specs:
            paths = ", ".join(str(path) for path, _spec in incomplete_specs)
            raise ValueError(
                "--force-resume found incomplete builds, but their output parameters "
                f"differ from the current invocation: {paths}"
            )
        return current, None
    if len(compatible) != 1:
        paths = ", ".join(str(path) for path, _spec in compatible)
        raise ValueError(
            "--force-resume requires exactly one parameter-compatible "
            f"incomplete build; found {len(compatible)}: {paths}"
        )

    path, selected = compatible[0]
    return selected, _forced_resume_event(
        current,
        selected,
        location=path,
        state="incomplete",
        storage=storage,
    )


def _resolve_published(
    current: WDSBuildSpec,
    output: Path,
    *,
    storage: WDSStorage,
) -> tuple[WDSBuildSpec, dict[str, object] | None]:
    """Select a compatible publication so completed sources remain reusable."""

    try:
        manifest = DatasetManifest.read(output / "dataset.json")
    except (OSError, TypeError, UnicodeError, ValueError) as error:
        raise ValueError(
            f"cannot inspect forced-resume publication {output}: {error}"
        ) from error
    if manifest.storage != storage:
        raise ValueError(
            "--force-resume cannot change WDS storage: "
            f"expected {storage}, found {manifest.storage}"
        )

    selected = manifest.to_build_spec()
    if selected == current:
        return current, None
    if not _same_forced_resume_parameters(current, selected):
        raise ValueError(
            "--force-resume refuses a publication whose output parameters "
            f"differ from the current invocation: {output}"
        )
    return selected, _forced_resume_event(
        current,
        selected,
        location=output,
        state="published",
        storage=storage,
    )


def _same_forced_resume_parameters(
    current: WDSBuildSpec,
    candidate: WDSBuildSpec,
) -> bool:
    """Compare user-visible parameters while ignoring implementation identity."""

    return _forced_resume_parameters(current) == _forced_resume_parameters(candidate)


def _forced_resume_parameters(spec: WDSBuildSpec) -> bytes:
    """Serialize the external parameters that must remain stable on force-resume."""

    return canonical_json_bytes(
        {
            "dataset_id": spec.dataset_id,
            "inputs": spec.inputs_dict(),
            "target_bytes": spec.target_bytes,
            "transforms": [_transform_name(value) for value in spec.transforms],
        }
    )


def _transform_name(config: Mapping[str, object]) -> str:
    """Return one validated ordered transform name from build metadata."""

    name = config.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("transform build metadata requires a name")
    return name


def _forced_resume_event(
    current: WDSBuildSpec,
    selected: WDSBuildSpec,
    *,
    location: Path,
    state: str,
    storage: WDSStorage,
) -> dict[str, object]:
    """Describe the explicit implementation-identity override for logging."""

    return {
        "event": "wds_forced_resume",
        "state": state,
        "location": str(location),
        "build_id": compute_build_id(selected, storage=storage),
        "manifest_code_revision": selected.code_revision,
        "runtime_code_revision": current.code_revision,
        "ignored_identity_fields": [
            "code_revision",
            "transform_implementation_metadata",
        ],
    }
