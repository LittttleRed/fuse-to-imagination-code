"""Tests for prefix-safe interleave reasoning VLM requests."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

import data.spatial_interleave.reasoning.provider as reasoning_provider_module
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.spatial_interleave.contracts import (
    SpatialInterleaveImage,
    SpatialInterleaveManifest,
)
from data.spatial_interleave.reasoning.provider import (
    OpenAIJsonInterleaveReasoningProvider,
)
from data.utils.artifact_store import LocalArtifactStore
from data.utils.provider_failure import ProviderContentRejectedError
from provider.vlm import ChatMessage, VLMConfig, build_prompt_cache_key


def _png_bytes(color: str) -> bytes:
    """Encode one small valid source image."""

    buffer = BytesIO()
    Image.new("RGB", (5, 4), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _fixture(
    tmp_path: Path,
) -> tuple[
    LocalArtifactStore,
    ProcessedRecord,
    SpatialInterleaveManifest,
    dict[str, object],
    dict[str, object],
]:
    """Build one BEV action followed by one semantic target-view action."""

    store = LocalArtifactStore(tmp_path / "artifacts")
    fusion = store.put_pil_image("fusion", Image.new("RGB", (6, 5), "green"))
    target = store.put_pil_image("target", Image.new("RGB", (6, 5), "blue"))
    record = ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(
            MediaInput("source-1", "png", "image/png", _png_bytes("red")),
            MediaInput("source-2", "png", "image/png", _png_bytes("yellow")),
            MediaInput(
                "combine_bev_helper_3",
                "png",
                "image/png",
                store.path_for(fusion),
            ),
            MediaInput(
                "target_view_001",
                "png",
                "image/png",
                store.path_for(target),
            ),
        ),
        items=(
            RecordItem(type="text", role="user", text="Question without answer?"),
            RecordItem(
                type="image",
                role="user",
                media_id="source-1",
                media_role="understanding",
            ),
            RecordItem(
                type="image",
                role="user",
                media_id="source-2",
                media_role="understanding",
            ),
            RecordItem(
                type="image",
                role="assistant",
                media_id="combine_bev_helper_3",
                media_role="generation",
            ),
            RecordItem(
                type="image",
                role="assistant",
                media_id="target_view_001",
                media_role="generation",
            ),
        ),
        metadata={},
    )
    manifest = SpatialInterleaveManifest(
        question="Question without answer?",
        answer="secret-answer-9173",
        images=(
            SpatialInterleaveImage("1", "source-1"),
            SpatialInterleaveImage("2", "source-2"),
        ),
    )
    trajectory = {
        "state": {
            "image_pool": [
                {
                    "image_id": "1",
                    "kind": "source",
                    "media_id": "source-1",
                },
                {
                    "image_id": "2",
                    "kind": "source",
                    "media_id": "source-2",
                },
                {
                    "image_id": "3",
                    "kind": "generated",
                    "parent_image_ids": ["1", "2"],
                    "artifact": fusion.to_dict(),
                },
            ],
            "attempts": [
                {
                    "attempt_id": "attempt-1",
                    "selected_image_ids": ["1", "2"],
                    "status": "accepted",
                    "generated_image": fusion.to_dict(),
                }
            ],
        }
    }
    target_view = {
        "status": "accepted",
        "accepted_views": [
            {
                "candidate_id": "target-view-candidate-0001",
                "media_id": "target_view_001",
                "artifact": target.to_dict(),
                "planner_reason_summary": (
                    "Observe the occlusion relation between the chair and table "
                    "from the corridor."
                ),
                "requested_camera": {
                    "position": [987.654, 2.0, 3.0],
                    "look_at": [4.0, 5.0, 6.0],
                },
            }
        ],
    }
    return store, record, manifest, trajectory, target_view


def _request_from_messages(messages: Sequence[ChatMessage]) -> Mapping[str, object]:
    """Decode the structured text part of one multimodal request."""

    content = messages[-1]["content"]
    assert isinstance(content, list)
    text_part = content[0]
    assert isinstance(text_part, Mapping)
    text = text_part["text"]
    assert isinstance(text, str)
    payload = json.loads(text)
    assert isinstance(payload, Mapping)
    return payload


async def _run_provider(
    tmp_path: Path,
) -> tuple[Mapping[str, object], list[Mapping[str, object]]]:
    """Run one fake three-round VLM conversation."""

    store, record, manifest, trajectory, target_view = _fixture(tmp_path)
    requests: list[Mapping[str, object]] = []

    async def invoke(messages: Sequence[ChatMessage]) -> Mapping[str, object]:
        request = _request_from_messages(messages)
        requests.append(request)
        event = request["event"]
        if event == "initial_action":
            return {
                "visual_plan": (
                    "The two original images contain complementary scene regions. "
                    "Next, I should fuse images 1 and 2 into a unified bird's-eye "
                    "layout."
                )
            }
        if event == "readback_and_next_action":
            return {
                "visual_plan": (
                    "The bird's-eye view shows the relative table-and-chair layout, "
                    "but their front-back relation after occlusion remains unclear. "
                    "I should inspect them from the corridor to expose the missing "
                    "occlusion evidence."
                )
            }
        return {
            "visual_plan": (
                "The first-person image adds the occlusion relation, and the "
                "available evidence is sufficient to answer. I am ready to give "
                "the answer."
            )
        }

    provider = OpenAIJsonInterleaveReasoningProvider(
        artifact_store=store,
        invoke_json=invoke,
    )
    result = await provider.construct(
        record,
        manifest,
        {},
        trajectory,
        target_view,
    )
    return result, requests


def test_provider_reveals_only_prefix_images_and_semantic_camera_intent(
    tmp_path: Path,
) -> None:
    """Expose GT supervision while hiding future pixels and numeric camera data."""

    result, requests = asyncio.run(_run_provider(tmp_path))

    assert result["status"] == "accepted"
    assert len(requests) == 3
    assert len(requests[0]["image_inputs"]) == 2
    assert "image_inputs" not in requests[1]
    assert "image_inputs" not in requests[2]
    assert [
        round_payload["visible_image_count"] for round_payload in result["rounds"]
    ] == [2, 3, 4]
    assert requests[0]["next_action"]["selected_image_indices"] == [1, 2]
    target_action = requests[1]["next_action"]
    assert target_action == {
        "action_kind": "target_view",
        "camera_intent": (
            "Observe the occlusion relation between the chair and table from the "
            "corridor."
        ),
    }
    serialized = json.dumps(requests, ensure_ascii=False)
    assert requests[0]["task"]["ground_truth_answer"] == "secret-answer-9173"
    assert "secret-answer-9173" in serialized
    assert "987.654" not in serialized
    assert "requested_camera" not in serialized
    assert "prior_reasoning" not in serialized
    assert "future_helper_pixels_visible" not in serialized
    assert "visible_images" not in serialized
    assert "task" not in requests[1]
    assert "task" not in requests[2]
    assert "next_action" not in requests[2]
    assert requests[0]["response_schema"] == {"visual_plan": "non_empty_string"}
    assert requests[1]["response_schema"] == {"visual_plan": "non_empty_string"}
    assert requests[2]["response_schema"] == {"visual_plan": "non_empty_string"}
    assert [item["type"] for item in result["items"]] == [
        "text",
        "image",
        "image",
        "text",
        "image",
        "text",
        "image",
        "text",
        "text",
    ]
    assert result["items"][3]["text"] == (
        "The two original images contain complementary scene regions. Next, I "
        "should fuse images 1 and 2 into a unified bird's-eye layout."
    )
    assert result["items"][5]["text"] == (
        "The bird's-eye view shows the relative table-and-chair layout, but their "
        "front-back relation after occlusion remains unclear. I should inspect "
        "them from the corridor to expose the missing occlusion evidence."
    )
    assert result["items"][7]["text"] == (
        "The first-person image adds the occlusion relation, and the available "
        "evidence is sufficient to answer. I am ready to give the answer."
    )
    assert result["items"][8]["text"] == "secret-answer-9173"
    assert result["answer_visible_to_vlm"] is True
    assert result["verification"] == {
        "method": "ground_truth_conditioned_canonical_answer",
        "ground_truth_visible_to_vlm": True,
        "final_answer_source": "canonical_manifest",
        "model_answer_verification": False,
    }


def test_provider_uses_canonical_answer_without_model_answer_verification(
    tmp_path: Path,
) -> None:
    """Materialize the canonical GT without asking the writer to repeat it."""

    result, requests = asyncio.run(_run_provider(tmp_path))

    assert result["status"] == "accepted"
    assert result["reason"] == "accepted_ground_truth_conditioned"
    assert result["items"][-1]["text"] == "secret-answer-9173"
    assert "final_answer" not in requests[-1]["response_schema"]
    assert len(requests) == 3


def test_provider_hides_failed_suffix_from_partial_prefix_reasoning(
    tmp_path: Path,
) -> None:
    """Expose only accepted helper pixels and actions after a later fusion fails."""

    store, record, manifest, trajectory, _ = _fixture(tmp_path)
    rejected = store.put_pil_image(
        "private-rejected-fusion",
        Image.new("RGB", (6, 5), "purple"),
    )
    state = trajectory["state"]
    state["status"] = "abstained"
    state["stop_reason"] = "private-verifier-failure-reason"
    state["attempts"].append(
        {
            "attempt_id": "private-rejected-attempt",
            "selected_image_ids": ["3", "2"],
            "status": "rejected",
            "generated_image": rejected.to_dict(),
        }
    )
    helper_media = next(
        media for media in record.media if media.media_id == "combine_bev_helper_3"
    )
    assert isinstance(helper_media.payload, Path)
    helper_bytes = helper_media.payload.read_bytes()
    helper_media.payload.unlink()
    record = replace(
        record,
        media=tuple(
            replace(media, payload=helper_bytes)
            if media.media_id == helper_media.media_id
            else media
            for media in record.media
        ),
    )
    requests: list[Mapping[str, object]] = []

    async def invoke(messages: Sequence[ChatMessage]) -> Mapping[str, object]:
        request = _request_from_messages(messages)
        requests.append(request)
        if request["event"] == "final_readback_and_answer":
            return {"visual_plan": "The accepted fusion is sufficient to answer."}
        return {
            "visual_plan": (
                "The source images show complementary evidence, so I should use "
                "the accepted fusion to unify the scene."
            )
        }

    provider = OpenAIJsonInterleaveReasoningProvider(
        artifact_store=store,
        invoke_json=invoke,
    )
    result = asyncio.run(
        provider.construct(
            record,
            manifest,
            {},
            trajectory,
            {"status": "skipped"},
        )
    )

    assert result["status"] == "accepted"
    assert result["helper_media_ids"] == ["combine_bev_helper_3"]
    assert len(requests) == 2
    serialized = json.dumps({"requests": requests, "result": result})
    assert "private-rejected-attempt" not in serialized
    assert "private-rejected-fusion" not in serialized
    assert "private-verifier-failure-reason" not in serialized


def test_provider_keeps_each_round_as_an_exact_append_only_prefix(
    tmp_path: Path,
) -> None:
    """Reuse prior multimodal turns and introduce each image exactly once."""

    store, record, manifest, trajectory, target_view = _fixture(tmp_path)
    calls: list[tuple[ChatMessage, ...]] = []

    async def invoke(messages: Sequence[ChatMessage]) -> Mapping[str, object]:
        calls.append(tuple(messages))
        event = _request_from_messages(messages)["event"]
        if event == "final_readback_and_answer":
            return {"visual_plan": "The available evidence is sufficient."}
        return {"visual_plan": "I inspected the visible evidence and next action."}

    provider = OpenAIJsonInterleaveReasoningProvider(
        artifact_store=store,
        invoke_json=invoke,
    )
    result = asyncio.run(
        provider.construct(record, manifest, {}, trajectory, target_view)
    )

    assert result["status"] == "accepted"
    assert [len(call) for call in calls] == [2, 4, 6]
    assert calls[1][:2] == calls[0]
    assert calls[2][:4] == calls[1]
    assert [_image_part_count(call[-1]) for call in calls] == [2, 1, 1]


def test_production_writer_uses_rolling_explicit_prompt_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reuse the latest prefix without exceeding OpenAI's four-breakpoint cap."""

    store, record, manifest, trajectory, target_view = _fixture(tmp_path)
    calls: list[tuple[ChatMessage, ...]] = []
    request_options: list[dict[str, object]] = []

    async def invoke(
        messages: Sequence[ChatMessage],
        **kwargs: object,
    ) -> Mapping[str, object]:
        calls.append(tuple(messages))
        request_options.append(dict(kwargs))
        event = _request_from_messages(messages)["event"]
        if event == "final_readback_and_answer":
            return {"visual_plan": "The visible evidence is sufficient."}
        return {"visual_plan": "I inspected the prefix and planned the next view."}

    monkeypatch.setattr(
        reasoning_provider_module,
        "invoke_vlm_json_async",
        invoke,
    )
    provider = OpenAIJsonInterleaveReasoningProvider(
        artifact_store=store,
        vlm_config=VLMConfig(
            api_key="secret",
            base_url="https://api.openai.com/v1",
            model="gpt-6.1-sol",
        ),
    )

    result = asyncio.run(
        provider.construct(record, manifest, {}, trajectory, target_view)
    )

    assert result["status"] == "accepted"
    assert [_prompt_cache_breakpoint_count(call) for call in calls] == [2, 3, 3]
    assert all(options["prompt_cache"] is True for options in request_options)
    expected_cache_key = build_prompt_cache_key(
        "write_interleave_reasoning",
        record.record_id,
    )
    assert all(
        options["prompt_cache_key"] == expected_cache_key for options in request_options
    )
    assert all(options["vlm_role"] == "write" for options in request_options)
    first_request = calls[2][1]["content"]
    second_request = calls[2][3]["content"]
    current_request = calls[2][-1]["content"]
    assert isinstance(first_request, list)
    assert isinstance(second_request, list)
    assert isinstance(current_request, list)
    assert "prompt_cache_breakpoint" not in first_request[-1]
    assert second_request[-1]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert current_request[-1]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert provider.build_config()["request_options"] == {
        "response_format": {"type": "json_object"},
        "prompt_cache_options": {"mode": "explicit", "ttl": "30m"},
    }


def _image_part_count(message: ChatMessage) -> int:
    """Count image parts in one multimodal message."""

    content = message["content"]
    assert isinstance(content, list)
    return sum(
        isinstance(part, Mapping) and part.get("type") == "image_url"
        for part in content
    )


def _prompt_cache_breakpoint_count(messages: Sequence[ChatMessage]) -> int:
    """Count explicit cache boundaries in one request."""

    return sum(
        isinstance(part, Mapping) and "prompt_cache_breakpoint" in part
        for message in messages
        for part in (
            message.get("content") if isinstance(message.get("content"), list) else ()
        )
    )


def test_provider_maps_exhausted_schema_retries_to_content_failure(
    tmp_path: Path,
) -> None:
    """Do not crash the pipeline when a writer repeatedly omits required fields."""

    store, record, manifest, trajectory, target_view = _fixture(tmp_path)
    calls = 0

    async def invoke(messages: Sequence[ChatMessage]) -> Mapping[str, object]:
        nonlocal calls
        assert messages
        calls += 1
        return {"current_analysis": "Only one required field was returned."}

    provider = OpenAIJsonInterleaveReasoningProvider(
        artifact_store=store,
        invoke_json=invoke,
        max_response_validation_attempts=2,
    )

    with pytest.raises(ProviderContentRejectedError) as captured:
        asyncio.run(
            provider.construct(
                record,
                manifest,
                {},
                trajectory,
                target_view,
            )
        )

    assert calls == 2
    assert captured.value.reason_code == "invalid_response_schema"
    assert captured.value.attempts == 2


def test_materialization_adds_verified_lineage_only_helper(tmp_path: Path) -> None:
    """Attach an accepted ancestor before generic items reference it."""

    store = LocalArtifactStore(tmp_path / "artifacts")
    ancestor = store.put_pil_image(
        "lineage-only",
        Image.new("RGB", (9, 7), "purple"),
    )

    async def unused_invoker(
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Fail if this materialization-only test attempts a VLM call."""

        raise AssertionError(messages)

    provider = OpenAIJsonInterleaveReasoningProvider(
        artifact_store=store,
        invoke_json=unused_invoker,
    )
    record = ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(MediaInput("source-1", "png", "image/png", _png_bytes("red")),),
        items=(RecordItem(type="text", role="user", text="Question?"),),
        metadata={},
    )
    reasoning = {
        "status": "accepted",
        "record_id": record.record_id,
        "additional_media": [
            {
                "media_id": "combine_bev_helper_3",
                "artifact": ancestor.to_dict(),
                "lineage_role": "final_visible",
            }
        ],
    }

    output = provider.materialize_record(record, reasoning)

    assert output.media[-1].media_id == "combine_bev_helper_3"
    assert output.media[-1].payload == store.path_for(ancestor)
    assert output.media[-1].width == 9
    assert output.media[-1].height == 7
