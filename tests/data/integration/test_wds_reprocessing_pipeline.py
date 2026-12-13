"""Project WDS input-to-output pipeline integration tests."""

from pathlib import Path

import pyarrow.parquet as pq

from data.pipeline import DatasetPipeline
from data.pipeline.builder import PublishedDataset
from data.pipeline.builder.self_contained import SelfContainedWDSBuilder
from data.pipeline.source.input import WDSInput
from data.pipeline.source.wds import WDSSource, WDSReader
from data.wds.manifest import DatasetManifest
from data.wds.spec import WDSBuildSpec


_CODE_REVISION = "0123456789abcdef0123456789abcdef01234567"


def test_wds_can_be_read_and_republished_without_revision_in_its_path(
    tmp_path: Path,
    self_contained_dataset: PublishedDataset,
) -> None:
    """Use manifest identity while keeping both user-facing roots revisionless."""

    source = WDSSource.from_root(self_contained_dataset.root)
    output = tmp_path / "synthetic_identity"
    spec = WDSBuildSpec(
        dataset_id="synthetic_identity",
        inputs=(
            WDSInput(
                dataset_id=source.dataset_id,
                revision=source.revision,
            ),
        ),
        code_revision=_CODE_REVISION,
        target_bytes=5000,
        transforms=(),
    )

    published = DatasetPipeline(
        WDSReader(source, batch_size=2),
        builder=SelfContainedWDSBuilder(),
    ).run(
        source=self_contained_dataset.root,
        output=output,
        spec=spec,
    )

    assert isinstance(published, PublishedDataset)
    assert published.root == output
    assert published.root.name == "synthetic_identity"
    assert pq.read_table(published.root / "records.parquet").num_rows == 4
    manifest = DatasetManifest.read(published.root / "dataset.json")
    assert manifest.dataset_id == "synthetic_identity"
    assert manifest.revision == published.revision
    assert manifest.inputs == spec.inputs
