"""Stable self-contained WDS builder exports."""

from data.pipeline.builder.self_contained import (
    SelfContainedWDSBuilder as ExportedBuilder,
)
from data.pipeline.builder.self_contained.builder import SelfContainedWDSBuilder
from data.pipeline.builder.wds import WDSBuilder


def test_self_contained_package_exports_builder() -> None:
    """Expose the concrete backend against the common WDS lifecycle."""

    assert ExportedBuilder is SelfContainedWDSBuilder
    assert issubclass(SelfContainedWDSBuilder, WDSBuilder)
