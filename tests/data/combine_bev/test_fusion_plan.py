"""Tests for complete hard-case Combine-BEV fusion plans."""

from __future__ import annotations

import pytest

from data.combine_bev.contracts.fusion_plan import (
    parse_hard_case_fusion_plan,
    source_lineage_by_image_id,
)


def test_parse_hard_case_plan_builds_ordered_recursive_lineage() -> None:
    """Accept one executable tree and preserve canonical source order."""

    plan = parse_hard_case_fusion_plan(
        {
            "fusion_plan": [
                {
                    "step_index": 1,
                    "input_image_ids": ["1", "2"],
                    "output_image_id": "5",
                    "reason_summary": "Build the first nearby cluster.",
                },
                {
                    "step_index": 2,
                    "input_image_ids": ["5", "4", "3"],
                    "output_image_id": "6",
                    "reason_summary": "Add the remaining useful views.",
                },
            ],
            "final_image_id": "6",
            "plan_summary": "Progressively fuse the scene.",
        },
        source_image_ids=("1", "2", "3", "4"),
        max_plan_steps=4,
    )

    assert plan.final_source_image_ids == ("1", "2", "3", "4")
    assert source_lineage_by_image_id(
        plan,
        source_image_ids=("1", "2", "3", "4"),
    )["6"] == ("1", "2", "3", "4")
    assert plan.to_dict()["compact_order"] == ["1,2->5", "5,4,3->6"]


def test_parse_hard_case_plan_allows_omitting_unneeded_source() -> None:
    """Do not impose the removed all-source final-lineage constraint."""

    plan = parse_hard_case_fusion_plan(
        {
            "fusion_plan": [
                {
                    "step_index": 1,
                    "input_image_ids": ["1", "2"],
                    "output_image_id": "5",
                    "reason_summary": "Build a useful base.",
                },
                {
                    "step_index": 2,
                    "input_image_ids": ["5", "3"],
                    "output_image_id": "6",
                    "reason_summary": "Add the task-relevant third view.",
                },
            ],
            "final_image_id": "6",
            "plan_summary": "Image 4 is not needed for this question.",
        },
        source_image_ids=("1", "2", "3", "4"),
        max_plan_steps=4,
    )

    assert plan.final_source_image_ids == ("1", "2", "3")


def test_parse_hard_case_plan_rejects_unavailable_virtual_input() -> None:
    """Reject a generated image consumed before its producer exists."""

    with pytest.raises(ValueError, match="unavailable IDs"):
        parse_hard_case_fusion_plan(
            {
                "fusion_plan": [
                    {
                        "step_index": 1,
                        "input_image_ids": ["1", "6"],
                        "output_image_id": "5",
                        "reason_summary": "Invalid forward reference.",
                    }
                ],
                "final_image_id": "5",
                "plan_summary": "Invalid plan.",
            },
            source_image_ids=("1", "2", "3", "4"),
            max_plan_steps=4,
        )
