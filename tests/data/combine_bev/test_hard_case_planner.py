"""Tests for the one-shot camera-aware hard-case BEV planner."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence

from data.combine_bev.contracts.manifest import CombineBevImage, CombineBevManifest
from data.combine_bev.engine.camera_context import CAMERA_CONTEXT_SCHEMA
from data.combine_bev.engine.hard_case_planner import OpenAIJsonHardCaseBevPlanner
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from provider.vlm import ChatMessage, VLMJsonRetryPolicy


class _Invoker:
    """Capture one planner request and return a complete fusion tree."""

    def __init__(self) -> None:
        self.calls: list[Sequence[ChatMessage]] = []

    async def __call__(
        self,
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Return one deterministic two-step plan."""

        self.calls.append(messages)
        return {
            "fusion_plan": [
                {
                    "step_index": 1,
                    "input_image_ids": ["1", "2"],
                    "output_image_id": "5",
                    "reason_summary": "Fuse the nearby pair first.",
                },
                {
                    "step_index": 2,
                    "input_image_ids": ["5", "3", "4"],
                    "output_image_id": "6",
                    "reason_summary": "Add the remaining task-relevant views.",
                },
            ],
            "final_image_id": "6",
            "plan_summary": "Use a progressive two-step fusion.",
        }


def test_hard_case_planner_sends_sources_gt_and_frozen_camera_context() -> None:
    """Expose only source images plus compact frozen camera geometry."""

    invoker = _Invoker()
    planner = OpenAIJsonHardCaseBevPlanner(
        invoke_json=invoker,
        max_plan_steps=3,
        retry_policy=VLMJsonRetryPolicy(max_attempts=1),
    )

    result = asyncio.run(planner.plan(_record(), _manifest(), _evidence()))

    assert result.plan.to_dict()["compact_order"] == ["1,2->5", "5,3,4->6"]
    assert result.semantic_attempts == 1
    assert len(invoker.calls) == 1
    messages = invoker.calls[0]
    assert len(messages) == 2
    content = messages[1]["content"]
    assert isinstance(content, list)
    assert len(content) == 5
    planner_input = json.loads(content[0]["text"])
    assert planner_input["question"] == "Where is the chair?"
    assert planner_input["answer"] == "B"
    assert planner_input["planning_contract"] == {
        "generated_image_ids": ["5", "6", "7"],
        "inputs_per_step": [2, 3, 4],
        "max_plan_steps": 3,
        "mode": "one_shot_complete_fusion_tree",
        "require_all_sources_in_final_lineage": False,
        "source_image_ids": ["1", "2", "3", "4"],
    }
    assert "overlap_pairs" not in planner_input
    assert "global_geometry_views" not in planner_input


def _manifest() -> CombineBevManifest:
    """Create one four-image hard-case manifest."""

    return CombineBevManifest(
        question="Where is the chair?",
        answer="B",
        images=tuple(
            CombineBevImage(image_id=str(index), media_id=f"m{index}")
            for index in range(1, 5)
        ),
    )


def _record() -> ProcessedRecord:
    """Create one record with four inline image payloads."""

    return ProcessedRecord(
        subset="default",
        split="train",
        id="hard-case",
        media=tuple(
            MediaInput(
                media_id=f"m{index}",
                extension="png",
                mime_type="image/png",
                payload=f"image-{index}".encode(),
            )
            for index in range(1, 5)
        ),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )


def _evidence() -> dict[str, object]:
    """Return valid frozen camera context plus omitted legacy evidence."""

    return {
        "camera_context": {
            "schema_version": CAMERA_CONTEXT_SCHEMA,
            "scene": {
                "scene_scale": 2.0,
                "coordinate_frame_id": "frame-1",
            },
            "images": [
                {
                    "image_id": str(index),
                    "position_xyz": {"x": float(index), "y": 0.0, "z": 0.0},
                    "forward_xyz": {"x": 0.0, "y": 0.0, "z": 1.0},
                }
                for index in range(1, 5)
            ],
        },
        "overlap_pairs": [{"must": "not be forwarded"}],
        "global_geometry_views": [{"must": "not be forwarded"}],
    }
