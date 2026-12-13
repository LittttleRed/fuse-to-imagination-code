"""Tests for Combine-BEV prompt builders."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest

from data.utils.artifacts import ArtifactRef
from data.combine_bev.contracts.evidence import VGGTOverlapPair
from data.combine_bev.contracts.manifest import CombineBevImage, CombineBevManifest
from data.combine_bev.contracts.pool import register_generated_image, source_image_pool
from data.combine_bev.contracts.state import (
    FusionPoolOverlapEvidence,
    FusionPoolOverlapItem,
)
from data.combine_bev.prompts.builders import (
    build_bev_generation_prompt,
    build_direct_key_objects_payload,
    build_direct_key_objects_system_prompt,
    build_generated_image_event_payload,
    build_object_correspondence_prompt,
    build_planner_bootstrap_payload,
    build_planner_system_prompt,
)


_DIGEST = "0" * 64
_PLANNER_TEMPLATE = (
    Path(__file__).parents[3]
    / "data"
    / "combine_bev"
    / "prompts"
    / "templates"
    / "combine_bev_select_images_system.txt"
)
_STAGE6_PLANNER_TEMPLATE_SHA256 = (
    "2e06d7ffcd988353d82efcb8fb632ba0ff273bb2d0ac8afebdb5b1be8d043472"
)


def _manifest() -> CombineBevManifest:
    """Create one prompt test manifest."""

    return CombineBevManifest(
        question="Where is the red backpack?",
        answer="D",
        options={"A": "Southwest", "D": "Northeast"},
        images=(
            CombineBevImage(image_id="1", media_id="m1"),
            CombineBevImage(image_id="2", media_id="m2"),
        ),
    )


def _artifact() -> ArtifactRef:
    """Return one deterministic generated-image artifact."""

    return ArtifactRef(
        artifact_id="helper",
        artifact_type="image/png",
        uri="artifacts/helper.png",
        sha256=_DIGEST,
    )


def test_planner_system_prompt_exposes_only_current_tools() -> None:
    """Keep planner tools aligned with the Combine-BEV contract."""

    prompt = build_planner_system_prompt()

    template_bytes = _PLANNER_TEMPLATE.read_bytes()

    assert sha256(template_bytes).hexdigest() == _STAGE6_PLANNER_TEMPLATE_SHA256
    assert prompt == template_bytes.decode("utf-8").format()
    assert "strong planning multimodal VLM" in prompt
    assert "select_images" in prompt
    assert "stop" in prompt
    assert "select_pair" not in prompt
    assert "If A and B have some overlap, and B and C have some overlap" in prompt
    assert "Every call to `select_images` must output `key_objects`" in prompt


def test_direct_key_object_prompt_uses_simple_annotation_schema() -> None:
    """Keep the Qwen annotation task independent from planner tools."""

    prompt = build_direct_key_objects_system_prompt()

    assert '"key_objects"' in prompt
    assert "select_images" not in prompt
    assert '"tool_use"' not in prompt


def test_direct_key_object_payload_contains_fixed_ids_and_answer() -> None:
    """Attach the fixed images and compact semantic context."""

    manifest = _manifest()
    payload = build_direct_key_objects_payload(
        manifest=manifest,
        image_pool=source_image_pool(manifest),
        selected_image_ids=("1", "2"),
    )
    content = json.loads(payload.content_text)

    assert content == {
        "question": "Where is the red backpack?",
        "answer": "D",
        "image_ids": ["1", "2"],
    }
    assert payload.image_ids == ("1", "2")
    assert payload.artifacts == ()


def test_direct_key_object_payload_accepts_generated_pool_image() -> None:
    """Allow the second deterministic stage to annotate helper plus source."""

    manifest = _manifest()
    image_pool = register_generated_image(
        source_image_pool(manifest),
        selected_image_ids=("1", "2"),
        artifact=_artifact(),
    )

    payload = build_direct_key_objects_payload(
        manifest=manifest,
        image_pool=image_pool,
        selected_image_ids=("3", "1"),
    )

    assert payload.image_ids == ("3", "1")


def test_bootstrap_payload_lists_sources_and_compact_overlap_scores() -> None:
    """Build the bootstrap JSON shape."""

    payload = build_planner_bootstrap_payload(
        manifest=_manifest(),
        image_pool=source_image_pool(_manifest()),
        overlap_pairs=(
            VGGTOverlapPair(
                image_ids=("1", "2"),
                rank=1,
                score=0.123456,
                left_overlap_rate=0.12,
                right_overlap_rate=0.13,
                distance_threshold=0.05,
            ),
        ),
    )

    assert payload.image_ids == ("1", "2")
    assert payload.artifacts == ()
    content = json.loads(payload.content_text)
    assert content["question"] == "Where is the red backpack?"
    assert content["answer"] == "D"
    assert content["available_original_image_ids"] == ["1", "2"]
    assert content["pair_overlap_candidates"] == [
        {
            "image_ids": ["1", "2"],
            "overlap_score": "0.123",
        }
    ]
    assert "global_geometry_views" not in content


def test_generated_image_event_requires_generated_pool_entry() -> None:
    """Describe accepted helper images added to the planner image pool."""

    pool = register_generated_image(
        source_image_pool(_manifest()),
        selected_image_ids=("1", "2"),
        artifact=_artifact(),
    )
    payload = build_generated_image_event_payload(pool[-1])

    assert payload.image_ids == ("3",)
    content = json.loads(payload.content_text)
    assert content == {
        "event": "new_fusion_image",
        "image": {
            "image_id": "3",
            "parent_ids": ["1", "2"],
            "origin_image_ids": ["1", "2"],
        },
    }

    with pytest.raises(ValueError, match="generated"):
        build_generated_image_event_payload(pool[0])


def test_generated_image_event_distinguishes_parents_origins_and_overlap() -> None:
    """Expose direct parents, recursive origins, and optional planning evidence."""

    first_pool = register_generated_image(
        source_image_pool(_manifest()),
        selected_image_ids=("1", "2"),
        artifact=_artifact(),
    )
    overlap = FusionPoolOverlapEvidence(
        distance_threshold_ratio=0.02,
        items=(
            FusionPoolOverlapItem("3", "fusion", ("parent", "fusion"), 0.25),
            FusionPoolOverlapItem("2", "original", ("parent",), 0.5),
        ),
    )
    nested_pool = register_generated_image(
        first_pool,
        selected_image_ids=("3", "2"),
        artifact=ArtifactRef(
            artifact_id="helper-4",
            artifact_type="image/png",
            uri="artifacts/helper-4.png",
            sha256=_DIGEST,
        ),
        overlap_with_pool_images=overlap,
    )

    event = build_generated_image_event_payload(nested_pool[-1])
    content = json.loads(event.content_text)

    assert content["image"]["parent_ids"] == ["3", "2"]
    assert content["image"]["origin_image_ids"] == ["1", "2"]
    assert content["overlap_with_pool_images"] == overlap.to_dict()


def test_bev_generation_prompt_is_english_and_preserves_chinese_source() -> None:
    """Build the English Seedream prompt and retain its Chinese source text."""

    prompt = build_bev_generation_prompt(
        manifest=_manifest(),
        selected_image_ids=("1", "2"),
    )

    expected_cn = (
        "你的任务是为同一真实场景生成一张融合后的辅助图片。"
        "前 2 张输入图片是当前被选中的场景图片，"
        "最后一张是这 2 张图在同一三维坐标系下提取点云子集"
        "并共同渲染得到的点云图，倒数第二张是同一视角、同一结构的"
        "关键物体标注版。请综合这些参考，渲染出一张真实、"
        "自然、结构一致的俯瞰图。\n\n"
        "要求：\n"
        "- 保留前 2 张图片和点云参考图中能够确定的关键物体"
        "及其相对空间位置。\n"
        "- 你唯一的任务是对最后一张点云进行补全，"
        "包括合理补全点云缝隙，用墙壁，地板等结构"
        "补全图像边缘上下左右全部空白像素。\n"
        "- 最后一张点云图是你唯一的3D结构参考，请你以它的物体位置为准。\n"
        "- 你应保留全部的标记物品及所在图片内容，"
        "不应因为某张原图看似完整而舍弃其他图片中物体，也禁止原样返回原图。\n"
        "- 输出应当像真实相机拍到的自然场景图，而不是点云可视化图，"
        "禁止任何形式的留白。\n"
        "- 不要新增原场景中不存在的物体，不要改变点云中物体形状。\n"
        "- 不要输出文字、符号、边框、白边、留白画布、点云图或拼贴感，"
        "禁止任何形式的留白，模拟真实相机从上向下拍摄的高角度俯视图片。"
    )
    chinese_template = (
        Path(__file__).parents[3]
        / "data/combine_bev/prompts/templates/combine_bev_fusion_prompt_cn.txt"
    )
    assert (
        chinese_template.read_text(encoding="utf-8").strip().format(selected_count=2)
        == expected_cn
    )
    expected_en = (
        "Your task is to generate one fused auxiliary image of the same real scene. "
        "The first 2 input images are the currently selected scene images. "
        "The last image is a point-cloud image jointly rendered from point-cloud "
        "subsets extracted from these 2 images in the same 3D coordinate system; "
        "the second-to-last image is its key-object-annotated version with the same "
        "viewpoint and structure. Combine these references to render a realistic, "
        "natural, structurally consistent overhead view.\n\n"
        "Requirements:\n"
        "- Preserve the key objects identifiable in the first 2 images and the "
        "point-cloud reference image, as well as their relative spatial positions.\n"
        "- Your only task is to complete the last point-cloud image. This includes "
        "reasonably filling gaps in the point cloud and filling every blank pixel "
        "along the top, bottom, left, and right edges of the image with structures "
        "such as walls and floors.\n"
        "- The last point-cloud image is your only 3D structural reference; follow "
        "its object positions.\n"
        "- Preserve all marked objects and the image content in which they appear. "
        "Do not omit objects from other images merely because one original image "
        "appears complete, and do not return an original image unchanged.\n"
        "- The output should look like a natural scene photograph captured by a real "
        "camera, not a point-cloud visualization. Do not leave any blank areas of "
        "any kind.\n"
        "- Do not add objects absent from the original scene or change the shapes "
        "of objects in the point cloud.\n"
        "- Do not output text, symbols, frames, white borders, blank canvas, a "
        "point-cloud image, or a collage-like image. Do not leave any blank areas "
        "of any kind. Simulate a high-angle image captured by a real camera looking "
        "downward from above."
    )
    assert prompt == expected_en
    assert "Question:" not in prompt


def test_object_correspondence_prompt_requests_center_points_and_four_objects() -> None:
    """Build the Stage5 point-pair prompt without leaking global pool ids."""

    prompt = build_object_correspondence_prompt(
        manifest=_manifest(),
        selected_image_count=2,
        helper_image_id=3,
    )

    assert "Parent images use image_id 1 through 2" in prompt
    assert "The helper image uses image_id 3" in prompt
    assert (
        "`source_point_xy` and non-null `helper_point_xy` use discrete normalized "
        "`[x,y]` coordinates with a range of `[0,1000]`"
    ) in prompt
    assert "set `helper_point_xy` to null" in prompt
    assert "source_point_xy" in prompt
    assert "Return at most 4 objects" in prompt
    assert "bbox" not in prompt.lower()
    assert "Where is the red backpack?" in prompt

    with pytest.raises(ValueError, match="helper_image_id"):
        build_object_correspondence_prompt(
            manifest=_manifest(),
            selected_image_count=2,
            helper_image_id=4,
        )
