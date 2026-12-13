"""Tests for reusable Combine-BEV transform resolution."""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from data.combine_bev import (
    PLAN_BEV_TRAJECTORY_TRANSFORM_NAME,
    CombineBevProviders,
    VGGT_TRANSFORM_NAME,
    resolve_transform,
    transform_names,
)
from data.combine_bev.contracts.manifest import CombineBevManifest
from data.combine_bev.transforms import (
    PlanAndGenerateBevTrajectoryTransform,
    VGGTTransform,
)
from data.pipeline.record import ProcessedRecord


class _EvidenceProvider:
    """Minimal evidence provider used for factory tests."""

    name = "evidence"

    async def prepare(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
    ) -> Mapping[str, object]:
        """Return deterministic placeholder evidence."""

        return {"record_id": record.record_id}


class _TrajectoryProvider:
    """Minimal trajectory provider used for factory tests."""

    name = "trajectory"

    async def construct(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
    ) -> Mapping[str, object]:
        """Return deterministic placeholder trajectory state."""

        return {"record_id": record.record_id}


def test_transform_names_are_stable_and_ordered() -> None:
    """Expose both Combine-BEV transforms in canonical execution order."""

    assert transform_names() == (
        VGGT_TRANSFORM_NAME,
        PLAN_BEV_TRAJECTORY_TRANSFORM_NAME,
    )


def test_resolve_transform_binds_provider_bundle() -> None:
    """Create configured transforms from one reusable provider bundle."""

    providers = CombineBevProviders(
        estimated_evidence=_EvidenceProvider(),
        visual_trajectory=_TrajectoryProvider(),
    )

    evidence = resolve_transform(
        VGGT_TRANSFORM_NAME,
        {"cache": "frozen"},
        providers,
    )
    trajectory = resolve_transform(
        PLAN_BEV_TRAJECTORY_TRANSFORM_NAME,
        {"max_steps": 3},
        providers,
    )

    assert isinstance(evidence, VGGTTransform)
    assert evidence.build_config()["config"] == {"cache": "frozen"}
    assert isinstance(trajectory, PlanAndGenerateBevTrajectoryTransform)
    assert trajectory.build_config()["config"] == {
        "max_steps": 3,
        "execution": "concurrent_per_reader_batch",
    }


def test_resolve_transform_rejects_unknown_name() -> None:
    """Fail closed rather than silently ignoring unknown transform names."""

    providers = CombineBevProviders(
        estimated_evidence=_EvidenceProvider(),
        visual_trajectory=_TrajectoryProvider(),
    )

    with pytest.raises(ValueError, match="unknown Combine-BEV transform"):
        resolve_transform("missing", {}, providers)


def test_provider_bundle_requires_named_providers() -> None:
    """Require providers to expose stable names for build provenance."""

    with pytest.raises(ValueError, match="estimated_evidence.name"):
        CombineBevProviders(
            estimated_evidence=object(),
            visual_trajectory=_TrajectoryProvider(),
        )
