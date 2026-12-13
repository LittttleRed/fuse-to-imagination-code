"""Typed visual-action steps consumed by interleave reasoning."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from data.utils.artifacts import ArtifactRef
from data.utils.json import freeze_json, normalize_json
from data.utils.path import validate_path_segment


ReasoningActionKind = Literal["combine_bev", "target_view"]
ReasoningLineageRole = Literal["final_visible"]


@dataclass(frozen=True)
class ReasoningVisualStep:
    """One verifier-approved image paired with its pre-generation action."""

    step_id: str
    action_kind: ReasoningActionKind
    helper_id: str
    helper_media_id: str
    helper_artifact: ArtifactRef
    lineage_role: ReasoningLineageRole
    parent_media_ids: tuple[str, ...] = ()
    camera_intent: str | None = None
    provenance: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate action-specific fields and freeze replay provenance."""

        validate_path_segment(self.step_id, "reasoning step_id")
        validate_path_segment(self.helper_id, "reasoning helper_id")
        validate_path_segment(self.helper_media_id, "reasoning helper_media_id")
        if not isinstance(self.helper_artifact, ArtifactRef):
            raise TypeError("helper_artifact must be ArtifactRef")
        if not self.helper_artifact.artifact_type.startswith("image/"):
            raise ValueError("reasoning helper artifact must be an image")
        if self.lineage_role != "final_visible":
            raise ValueError(f"unsupported lineage role: {self.lineage_role}")
        if self.action_kind == "combine_bev":
            if len(self.parent_media_ids) < 2:
                raise ValueError(
                    "combine_bev reasoning steps require at least two parents"
                )
            if len(set(self.parent_media_ids)) != len(self.parent_media_ids):
                raise ValueError("combine_bev parent media IDs must be unique")
            if self.camera_intent is not None:
                raise ValueError("combine_bev reasoning steps cannot set camera_intent")
        elif self.action_kind == "target_view":
            if self.parent_media_ids:
                raise ValueError(
                    "target_view reasoning steps cannot set parent media IDs"
                )
            if (
                not isinstance(self.camera_intent, str)
                or not self.camera_intent.strip()
            ):
                raise ValueError("target_view reasoning steps require camera_intent")
            object.__setattr__(self, "camera_intent", self.camera_intent.strip())
        else:
            raise ValueError(f"unsupported reasoning action kind: {self.action_kind}")
        for media_id in self.parent_media_ids:
            validate_path_segment(media_id, "reasoning parent media_id")
        provenance = freeze_json(self.provenance or {})
        if not isinstance(provenance, Mapping):
            raise TypeError("reasoning step provenance must be a JSON object")
        object.__setattr__(self, "provenance", provenance)

    def to_dict(self) -> dict[str, object]:
        """Return complete replay metadata without defining model visibility."""

        payload: dict[str, object] = {
            "step_id": self.step_id,
            "action_kind": self.action_kind,
            "helper_id": self.helper_id,
            "helper_media_id": self.helper_media_id,
            "helper_artifact": self.helper_artifact.to_dict(),
            "lineage_role": self.lineage_role,
            "answer_conditioned": True,
            "provenance": normalize_json(self.provenance),
        }
        if self.parent_media_ids:
            payload["parent_media_ids"] = list(self.parent_media_ids)
        if self.camera_intent is not None:
            payload["camera_intent"] = self.camera_intent
        return payload
