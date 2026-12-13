"""Self-contained WDS staging replacement contracts."""

import asyncio
import os
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import pytest

from data.pipeline.builder import DatasetBuildSession, PublishedDataset
from data.pipeline.builder.self_contained.builder import SelfContainedWDSBuilder
from data.pipeline.error import WDSBuildError
from data.pipeline.record import ProcessedRecord
from data.wds.spec import WDSBuildSpec


type WDSBuildDriver = Callable[
    [Iterable[ProcessedRecord], WDSBuildSpec, Path, bool],
    PublishedDataset,
]


def _output_root(tmp_path: Path) -> Path:
    """Return one absent final publication root."""

    output_root = tmp_path / "output"
    return output_root


def _staging(output: Path) -> Path:
    """Return the only matching sibling staging root."""

    return next(output.parent.glob(f".{output.name}.incomplete-*"))


async def _return_records(
    records: tuple[ProcessedRecord, ...],
) -> tuple[ProcessedRecord, ...]:
    """Return one transformed batch."""

    return records


@pytest.mark.parametrize(
    "relative_path",
    [".", "dataset.incomplete.json", "records", "shards"],
)
def test_resume_rejects_symlinked_recovery_artifact(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
    relative_path: str,
) -> None:
    """Reject symlinked staging roots, manifests, and execution directories."""

    output_root = _output_root(tmp_path)
    opened = SelfContainedWDSBuilder().prepare(wds_spec, output_root)
    assert isinstance(opened, DatasetBuildSession)
    opened.close()

    staging = _staging(output_root)
    artifact = staging if relative_path == "." else staging / relative_path
    is_directory = artifact.is_dir()
    external = tmp_path / f"external-{artifact.name}"
    artifact.rename(external)
    artifact.symlink_to(external, target_is_directory=is_directory)

    with pytest.raises(WDSBuildError, match="symlink"):
        SelfContainedWDSBuilder().prepare(wds_spec, output_root)


def test_resume_ignores_unreferenced_special_recovery_artifact(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
) -> None:
    """Do not pre-scan recovery-only content that no operation consumes."""

    output_root = _output_root(tmp_path)
    opened = SelfContainedWDSBuilder().prepare(wds_spec, output_root)
    assert isinstance(opened, DatasetBuildSession)
    opened.close()

    staging = _staging(output_root)
    os.mkfifo(staging / "records" / "unexpected.pipe")

    resumed = SelfContainedWDSBuilder().prepare(wds_spec, output_root)
    assert isinstance(resumed, DatasetBuildSession)
    published = resumed.finish()

    assert published.root.is_dir()
    assert not (published.root / "records").exists()


@pytest.mark.parametrize(
    ("relative_path", "replacement"),
    [
        ("dataset.incomplete.json", "directory"),
        ("records", "file"),
        ("shards", "file"),
    ],
)
def test_resume_requires_recovery_path_roles(
    tmp_path: Path,
    wds_spec: WDSBuildSpec,
    relative_path: str,
    replacement: str,
) -> None:
    """Require control files and execution directories to keep their roles."""

    output_root = _output_root(tmp_path)
    opened = SelfContainedWDSBuilder().prepare(wds_spec, output_root)
    assert isinstance(opened, DatasetBuildSession)
    opened.close()

    staging = _staging(output_root)
    artifact = staging / relative_path
    artifact.rename(tmp_path / f"original-{artifact.name}")
    if replacement == "directory":
        artifact.mkdir()
    else:
        artifact.write_bytes(b"not a directory")

    with pytest.raises(WDSBuildError, match="regular file|real directory"):
        SelfContainedWDSBuilder().prepare(wds_spec, output_root)


def test_resume_rejects_nested_checkpoint_media_symlink(
    tmp_path: Path,
    processed_records: tuple[ProcessedRecord, ...],
    wds_spec: WDSBuildSpec,
) -> None:
    """Reject a referenced media symlink when its checkpoint is consumed."""

    output_root = _output_root(tmp_path)
    opened = SelfContainedWDSBuilder().prepare(wds_spec, output_root)
    assert isinstance(opened, DatasetBuildSession)
    asyncio.run(
        opened.process_batch(
            processed_records[:2],
            _return_records,
        )
    )
    opened.close()

    staging = _staging(output_root)
    media_root = next(
        checkpoint / "media"
        for checkpoint in (staging / "records").glob("*.record")
        if any((checkpoint / "media").iterdir())
    )
    payload = next(media_root.iterdir())
    payload.rename(tmp_path / "original-media")
    external = tmp_path / "external-media"
    external.write_bytes(b"payload")
    payload.symlink_to(external)

    resumed = SelfContainedWDSBuilder().prepare(wds_spec, output_root)
    assert isinstance(resumed, DatasetBuildSession)
    with pytest.raises(WDSBuildError, match="symlink"):
        asyncio.run(
            resumed.process_batch(
                processed_records[:2],
                _return_records,
            )
        )


def test_force_build_from_scratch_discards_matching_checkpoints(
    tmp_path: Path,
    processed_records: tuple[ProcessedRecord, ...],
    wds_spec: WDSBuildSpec,
    build_self_contained_wds: WDSBuildDriver,
) -> None:
    """Explicitly discard an exact interrupted build before consuming inputs."""

    opened = SelfContainedWDSBuilder().prepare(wds_spec, _output_root(tmp_path))
    assert isinstance(opened, DatasetBuildSession)
    asyncio.run(
        opened.process_batch(
            processed_records[:2],
            _return_records,
        )
    )
    output = _output_root(tmp_path)
    previous_staging = _staging(output)
    assert (previous_staging / "dataset.incomplete.json").is_file()
    opened.close()

    published = build_self_contained_wds(
        processed_records,
        wds_spec,
        output,
        True,
    )

    assert published.root.is_dir()
    assert not list(output.parent.glob(f".{output.name}.incomplete-*"))


def test_force_discards_receipted_staging_and_rebuilds(
    tmp_path: Path,
    processed_records: tuple[ProcessedRecord, ...],
    wds_spec: WDSBuildSpec,
    monkeypatch: pytest.MonkeyPatch,
    build_self_contained_wds: WDSBuildDriver,
) -> None:
    """Treat force as authoritative even after staging has been receipted."""

    def interrupt_publication(*args: object, **kwargs: object) -> None:
        """Simulate process loss immediately before the final sibling rename."""

        raise RuntimeError("interrupted before publication rename")

    with monkeypatch.context() as context:
        context.setattr(
            "data.pipeline.builder.self_contained.finalization."
            "atomic_publish_staging",
            interrupt_publication,
        )
        with pytest.raises(RuntimeError, match="before publication rename"):
            build_self_contained_wds(
                processed_records,
                wds_spec,
                tmp_path / "output",
                False,
            )

    output = _output_root(tmp_path)
    staging = _staging(output)
    assert (staging / "_SUCCESS").is_file()
    consumed = False

    def records() -> Iterator[ProcessedRecord]:
        """Expose whether force reruns transforms instead of recovering staging."""

        nonlocal consumed
        consumed = True
        yield from processed_records

    published = build_self_contained_wds(
        records(),
        wds_spec,
        output,
        True,
    )

    assert consumed
    assert published.root.is_dir()
    assert not list(output.parent.glob(f".{output.name}.incomplete-*"))
