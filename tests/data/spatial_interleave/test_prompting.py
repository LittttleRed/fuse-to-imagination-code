"""Tests for spatial interleave prompt template loaders."""

from __future__ import annotations

from pathlib import Path

from data.spatial_interleave.prompts.builders import (
    build_interleave_reasoning_system_prompt,
    build_static_scene_compatibility_system_prompt,
)


def test_static_scene_prompt_loads_external_default_template() -> None:
    """Load the strict binary task policy from its domain-owned text file."""

    prompt = build_static_scene_compatibility_system_prompt()

    assert '{"decision":"pass"}' in prompt
    assert '{"decision":"reject"}' in prompt
    assert "All task-critical evidence" in prompt
    assert "random temporal order" in prompt
    assert "different timesteps" in prompt
    assert "what comes next" in prompt
    assert "capture order is irrelevant to the answer" in prompt
    assert "only the camera pose changes" in prompt


def test_static_scene_prompt_supports_explicit_template_path(
    tmp_path: Path,
) -> None:
    """Keep template loading testable without replacing production files."""

    template = tmp_path / "prompt.txt"
    template.write_text("  custom prompt\n", encoding="utf-8")

    assert build_static_scene_compatibility_system_prompt(template) == ("custom prompt")


def test_interleave_reasoning_prompt_defines_prefix_and_camera_boundaries() -> None:
    """Keep GT-conditioned reasoning prefix-valid and camera data semantic."""

    prompt = build_interleave_reasoning_system_prompt()

    assert "private geometric information about the true camera poses" in prompt
    assert "next_action tells you what image you must plan next" in prompt
    assert "combine_bev followed by K image IDs" in prompt
    assert "generate_target_view means" in prompt
    assert "Do not replace, reorder, omit, or add any selected image" in prompt
    assert "do not change the action type" in prompt
    assert "write in the first person" in prompt
    assert "final_readback_and_answer signal" in prompt
    assert "establish a causal chain from the RGB images" in prompt
    assert "without knowing the camera offset" in prompt
    assert "using the image facts above as evidence" in prompt
    assert "private camera data, structural image, world scale" in prompt
    assert "may only help you check your explanation" in prompt
    assert "derive it from facts in the RGB images" in prompt
    assert "expected arrangement of key objects" in prompt
    assert "the new view should realize the requested viewpoint" in prompt
    assert "The final request is final_readback_and_answer" in prompt
    assert "I am ready to give the answer" in prompt
    assert "express an image-generation intent" in prompt
    assert "Use English and do not use any other language" in prompt
    assert '"visual_plan": "..."' in prompt
    assert "current_analysis" not in prompt
    assert "next_action_reasoning" not in prompt
    assert "answer_transition" not in prompt
