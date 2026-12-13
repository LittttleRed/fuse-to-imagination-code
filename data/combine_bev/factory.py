"""Reusable Combine-BEV transform factory for dataset recipes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from data.pipeline import Transform
from data.combine_bev.transforms import (
    PLAN_BEV_TRAJECTORY_TRANSFORM_NAME,
    PlanAndGenerateBevTrajectoryTransform,
    VGGT_TRANSFORM_NAME,
    VGGTEvidenceProvider,
    VGGTTransform,
    VisualTrajectoryProvider,
)


@dataclass(frozen=True)
class CombineBevProviders:
    """Provider bundle required to instantiate Combine-BEV transforms."""

    estimated_evidence: VGGTEvidenceProvider
    visual_trajectory: VisualTrajectoryProvider

    def __post_init__(self) -> None:
        """Validate provider identities before recipes expose the transforms."""

        _validate_provider(self.estimated_evidence, "estimated_evidence")
        _validate_provider(self.visual_trajectory, "visual_trajectory")


def transform_names() -> tuple[str, ...]:
    """Return Combine-BEV transform names in recipe registration order."""

    return (
        VGGT_TRANSFORM_NAME,
        PLAN_BEV_TRAJECTORY_TRANSFORM_NAME,
    )


def resolve_transform(
    name: str,
    config: Mapping[str, object],
    providers: CombineBevProviders,
) -> Transform:
    """Create one configured Combine-BEV transform for a recipe."""

    if name == VGGT_TRANSFORM_NAME:
        return VGGTTransform(
            provider=providers.estimated_evidence,
            config=config,
        )
    if name == PLAN_BEV_TRAJECTORY_TRANSFORM_NAME:
        return PlanAndGenerateBevTrajectoryTransform(
            provider=providers.visual_trajectory,
            config=config,
        )
    raise ValueError(f"unknown Combine-BEV transform: {name}")


def _validate_provider(provider: object, field_name: str) -> None:
    """Require provider objects to expose stable non-empty names."""

    name = getattr(provider, "name", None)
    if not isinstance(name, str) or not name:
        raise ValueError(f"{field_name}.name must be a non-empty string")
