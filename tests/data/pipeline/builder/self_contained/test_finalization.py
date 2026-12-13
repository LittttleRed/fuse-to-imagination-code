"""Self-contained WDS finalized-staging recovery contracts."""

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import pytest

from data.pipeline.builder import PublishedDataset
from data.pipeline.record import ProcessedRecord
from data.wds.spec import WDSBuildSpec
from data.wds.validation.dataset import (
    validate_published_dataset,
    validate_staged_dataset,
)


type WDSBuildDriver = Callable[
    [Iterable[ProcessedRecord], WDSBuildSpec, Path, bool],
    PublishedDataset,
]


def _staging(output: Path) -> Path:
    """Return the only matching sibling staging root."""

    return next(output.parent.glob(f".{output.name}.incomplete-*"))


def test_resume_finishes_validated_content_after_success_marker_interruption(
    tmp_path: Path,
    processed_records: tuple[ProcessedRecord, ...],
    wds_spec: WDSBuildSpec,
    monkeypatch: pytest.MonkeyPatch,
    build_self_contained_wds: WDSBuildDriver,
) -> None:
    """Publish canonical content without replay after a final marker crash."""

    def interrupt_success_marker(*args: object, **kwargs: object) -> None:
        """Simulate process loss after recovery artifacts have been removed."""

        raise RuntimeError("interrupted before success marker")

    with monkeypatch.context() as context:
        context.setattr(
            "data.pipeline.builder.self_contained.finalization.write_success_marker",
            interrupt_success_marker,
        )
        with pytest.raises(RuntimeError, match="interrupted before success marker"):
            build_self_contained_wds(
                processed_records,
                wds_spec,
                tmp_path / "output",
                False,
            )

    staging = _staging(tmp_path / "output")
    assert not (staging / "dataset.incomplete.json").exists()
    assert all(
        (staging / name).is_file()
        for name in (
            "dataset.json",
            "records.parquet",
            "shard-manifest.jsonl",
        )
    )

    consumed = False

    def records() -> Iterator[ProcessedRecord]:
        """Fail the test if finalization recovery consumes transformed input."""

        nonlocal consumed
        consumed = True
        yield from processed_records

    validation_calls = 0

    def count_validation(*args: object, **kwargs: object) -> object:
        """Count the one independent audit required for recovered content."""

        nonlocal validation_calls
        validation_calls += 1
        return validate_staged_dataset(*args, **kwargs)  # type: ignore[arg-type]

    with monkeypatch.context() as context:
        context.setattr(
            "data.pipeline.builder.self_contained.finalization.validate_staged_dataset",
            count_validation,
        )
        published = build_self_contained_wds(
            records(),
            wds_spec,
            tmp_path / "output",
            False,
        )

    assert not consumed
    assert validation_calls == 1
    assert validate_published_dataset(published.root, strict=True).revision == (
        published.revision
    )


def test_new_publication_does_not_run_postwrite_strict_validation(
    tmp_path: Path,
    processed_records: tuple[ProcessedRecord, ...],
    wds_spec: WDSBuildSpec,
    monkeypatch: pytest.MonkeyPatch,
    build_self_contained_wds: WDSBuildDriver,
) -> None:
    """Rely on producer-integrated checks for bytes written in this process."""

    def reject_validation(*args: object, **kwargs: object) -> object:
        """Fail if normal finalization attempts a strict readback."""

        raise AssertionError("new publication must not run strict validation")

    monkeypatch.setattr(
        "data.pipeline.builder.self_contained.finalization.validate_staged_dataset",
        reject_validation,
    )

    published = build_self_contained_wds(
        processed_records,
        wds_spec,
        tmp_path / "output",
        False,
    )

    assert published.root.is_dir()
