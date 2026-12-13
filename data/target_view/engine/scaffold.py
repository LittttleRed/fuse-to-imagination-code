"""Temporary target-view engine used before Stage 7 assembly is wired."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from data.pipeline.record import ProcessedRecord
from data.spatial_interleave.contracts import SpatialInterleaveManifest
from data.target_view.contracts.result import TargetViewResult


@dataclass(frozen=True)
class TargetViewScaffoldEngine:
    """Return a deliberate v5 abstention without invoking model providers."""

    reason: str = "target_view_provider_not_configured"
    name: str = "target_view_scaffold"
    version: str = "v1"

    def __post_init__(self) -> None:
        """Validate the configured semantic abstention reason."""

        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("reason must be a non-empty string")

    def build_config(self) -> dict[str, object]:
        """Return stable scaffold identity for build metadata."""

        return {
            "implementation": "scaffold",
            "emits": "abstained_target_view_v5",
            "reason": self.reason,
        }

    async def construct(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
        bev_evidence: Mapping[str, object],
        bev_trajectory: Mapping[str, object],
    ) -> TargetViewResult:
        """Return a schema-stable abstention with dependency status summaries."""

        return TargetViewResult(
            status="abstained",
            reason=self.reason,
            record_id=record.record_id,
            question=manifest.question,
            method="scaffold",
            dependencies={
                "estimated_evidence_status": _status(bev_evidence),
                "bev_trajectory_status": _state_status(bev_trajectory),
                "source_image_ids": [image.image_id for image in manifest.images],
            },
        )


def _status(payload: Mapping[str, object]) -> object:
    """Return a compact status without imposing an upstream result schema."""

    return payload.get("status") or payload.get("schema_version")


def _state_status(payload: Mapping[str, object]) -> object:
    """Return the visual-trajectory state status when present."""

    state = payload.get("state")
    if isinstance(state, Mapping):
        return state.get("status")
    return _status(payload)
