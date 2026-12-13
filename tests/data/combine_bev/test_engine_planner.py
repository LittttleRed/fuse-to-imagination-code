"""Tests for concrete Combine-BEV planner adapters."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence

import pytest

from data.combine_bev.contracts.manifest import CombineBevImage, CombineBevManifest
from data.combine_bev.contracts.pool import register_generated_image, source_image_pool
from data.combine_bev.engine.loop import BevTrajectoryContext
from data.combine_bev.engine.planner import (
    OpenAIJsonBevKeyObjectAnnotator,
    OpenAIJsonBevPlanner,
    local_artifact_image_uri_resolver,
    local_artifact_uri_resolver,
)
from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef
from data.utils.provider_failure import ProviderContentRejectedError
from provider.vlm import ChatMessage, VLMConfig, VLMTransportConfig


_DIGEST = "0" * 64


def _manifest() -> CombineBevManifest:
    """Create a minimal planner manifest."""

    return CombineBevManifest(
        question="Where is the backpack?",
        answer="D",
        options={"D": "Northeast"},
        images=(
            CombineBevImage(image_id="1", media_id="m1"),
            CombineBevImage(image_id="2", media_id="m2"),
        ),
    )


def _record() -> ProcessedRecord:
    """Create one record with inline source image payloads."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(
            MediaInput(
                media_id="m1",
                extension="png",
                mime_type="image/png",
                payload=b"image-1",
            ),
            MediaInput(
                media_id="m2",
                extension="png",
                mime_type="image/png",
                payload=b"image-2",
            ),
        ),
        items=(RecordItem(type="text", role="user", text="question"),),
        metadata={},
    )


def _context(
    *,
    image_pool,
    step_index: int = 1,
) -> BevTrajectoryContext:
    """Build a planner context."""

    return BevTrajectoryContext(
        step_index=step_index,
        image_pool=tuple(image_pool),
        attempts=(),
    )


def _evidence() -> dict[str, object]:
    """Return one compact estimated-evidence payload."""

    return {
        "overlap_pairs": [
            {
                "image_ids": ["1", "2"],
                "rank": 1,
                "score": 0.123456,
                "status": "kept",
                "metrics": {
                    "left_overlap_rate": 0.1,
                    "right_overlap_rate": 0.2,
                    "distance_threshold": 0.05,
                },
            }
        ],
        "global_geometry_views": [
            _global_geometry_view_payload(1),
            _global_geometry_view_payload(2),
        ],
    }


def _global_geometry_view_payload(index: int) -> dict[str, object]:
    """Return one serialized non-pool global geometry reference."""

    return {
        "view_id": f"global_geometry_view_{index:02d}",
        "source_image_ids": [str(index)],
        "role": "global_3d_geometry_reference_only",
        "virtual_camera": {
            "center": [float(index - 1), 0.0, 0.0],
            "forward": [0.0, 0.0, 1.0],
            "y_down": [0.0, 1.0, 0.0],
        },
        "artifact": {
            "artifact_id": f"geometry-{index}",
            "artifact_type": "image/png",
            "uri": f"artifacts/geometry-{index}.png",
            "sha256": _DIGEST,
            "metadata": {},
        },
    }


def _artifact(artifact_id: str) -> ArtifactRef:
    """Return one deterministic generated-image artifact."""

    return ArtifactRef(
        artifact_id=artifact_id,
        artifact_type="image/png",
        uri=f"artifacts/{artifact_id}.png",
        sha256=_DIGEST,
    )


def _key_objects_payload(*image_ids: str) -> list[dict[str, object]]:
    """Return planner annotations covering the requested images."""

    return [
        {
            "image_id": image_id,
            "object_name": "Shared Object",
            "point_xy": [400.4, 500.6],
        }
        for image_id in image_ids
    ]


class _ScriptedJsonInvoker:
    """Record VLM requests and return predefined JSON objects."""

    def __init__(self, payloads: list[Mapping[str, object]]) -> None:
        self._payloads = payloads
        self.calls: list[list[ChatMessage]] = []

    async def __call__(
        self,
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Return the next scripted payload."""

        self.calls.append(list(messages))
        if not self._payloads:
            raise RuntimeError("scripted invoker exhausted")
        return self._payloads.pop(0)


def _uri_resolver(
    record: ProcessedRecord,
    entry,
) -> str:
    """Return deterministic image URIs for adapter tests."""

    return f"data:image/png;base64,{entry.image_id}"


def test_key_object_annotator_returns_points_for_code_fixed_images() -> None:
    """Keep direct image selection in code and expose only points to annotation."""

    invoker = _ScriptedJsonInvoker([{"key_objects": _key_objects_payload("1", "2")}])
    annotator = OpenAIJsonBevKeyObjectAnnotator(
        image_uri_resolver=_uri_resolver,
        invoke_json=invoker,
    )

    key_objects = asyncio.run(
        annotator.annotate_key_objects(
            _record(),
            _manifest(),
            _context(image_pool=source_image_pool(_manifest())),
            ("1", "2"),
        )
    )

    assert [item.image_id for item in key_objects] == ["1", "2"]
    assert [item.object_name for item in key_objects] == [
        "shared_object",
        "shared_object",
    ]
    messages = invoker.calls[0]
    assert "select_images" not in str(messages[0]["content"])
    assert '"answer": "D"' in str(messages[1]["content"])
    assert _image_url_parts(messages[1]) == [
        "data:image/png;base64,1",
        "data:image/png;base64,2",
    ]


def test_key_object_annotator_retries_malformed_semantic_response() -> None:
    """Repair valid JSON whose key-object items violate the response schema."""

    invoker = _ScriptedJsonInvoker(
        [
            {"key_objects": ["chair", "table"]},
            {"key_objects": _key_objects_payload("1", "2")},
        ]
    )
    annotator = OpenAIJsonBevKeyObjectAnnotator(
        image_uri_resolver=_uri_resolver,
        invoke_json=invoker,
    )

    key_objects = asyncio.run(
        annotator.annotate_key_objects(
            _record(),
            _manifest(),
            _context(image_pool=source_image_pool(_manifest())),
            ("1", "2"),
        )
    )

    assert [item.image_id for item in key_objects] == ["1", "2"]
    assert len(invoker.calls) == 2
    assert "key_objects[0] must be a JSON object" in str(invoker.calls[1][-1])


def test_key_object_annotator_build_config_records_annotation_role() -> None:
    """Record that the direct route uses the annotation endpoint."""

    config = VLMConfig(
        api_key="annotation-secret",
        base_url="https://annotation.example/v1",
        model="qwen3.8-27b",
    )
    annotator = OpenAIJsonBevKeyObjectAnnotator(vlm_config=config)

    build = annotator.build_config()
    assert build["vlm_role"] == "annotation"
    assert build["selection_policy"] == "code_fixed_active_pool_images"
    assert build["response_schema"] == "key_objects_only"
    assert "annotation-secret" not in str(build)


def test_planner_initializes_history_with_sources_and_overlap_context() -> None:
    invoker = _ScriptedJsonInvoker(
        [
            {
                "tool_use": {
                    "name": "select_images",
                    "arguments": {
                        "image_ids": ["1", "2"],
                        "key_objects": _key_objects_payload("1", "2"),
                        "reason_summary": "best overlap",
                    },
                }
            }
        ]
    )
    planner = OpenAIJsonBevPlanner(
        image_uri_resolver=_uri_resolver,
        invoke_json=invoker,
    )

    action = asyncio.run(
        planner.choose_action(
            _record(),
            _manifest(),
            _evidence(),
            _context(image_pool=source_image_pool(_manifest())),
        )
    )

    assert action.tool_name == "select_images"
    assert action.selected_image_ids == ("1", "2")
    messages = invoker.calls[0]
    assert messages[0]["role"] == "system"
    assert "select_images" in str(messages[0]["content"])
    assert '"overlap_score": "0.123"' in str(messages[1]["content"])
    assert _image_url_parts(messages[1]) == [
        "data:image/png;base64,1",
        "data:image/png;base64,2",
    ]
    bootstrap = json.loads(str(messages[1]["content"][0]["text"]))
    assert "global_geometry_views" not in bootstrap


def test_planner_retries_empty_reason_summary_without_charging_a_step() -> None:
    """Repair a schema-valid JSON envelope with an invalid required field."""

    invalid = {
        "tool_use": {
            "name": "select_images",
            "arguments": {
                "image_ids": ["1", "2"],
                "key_objects": _key_objects_payload("1", "2"),
                "reason_summary": "",
            },
        }
    }
    valid = {
        "tool_use": {
            "name": "select_images",
            "arguments": {
                "image_ids": ["1", "2"],
                "key_objects": _key_objects_payload("1", "2"),
                "reason_summary": "Fuse the overlapping source views.",
            },
        }
    }
    invoker = _ScriptedJsonInvoker([invalid, valid])
    planner = OpenAIJsonBevPlanner(
        image_uri_resolver=_uri_resolver,
        invoke_json=invoker,
    )

    action = asyncio.run(
        planner.choose_action(
            _record(),
            _manifest(),
            _evidence(),
            _context(image_pool=source_image_pool(_manifest())),
        )
    )

    assert action.reason_summary == "Fuse the overlapping source views."
    assert len(invoker.calls) == 2
    assert "reason_summary must be a non-empty string" in str(invoker.calls[1][-1])


def test_planner_appends_assistant_json_and_new_generated_image_event() -> None:
    invoker = _ScriptedJsonInvoker(
        [
            {
                "tool_use": {
                    "name": "select_images",
                    "arguments": {
                        "image_ids": ["1", "2"],
                        "key_objects": _key_objects_payload("1", "2"),
                        "reason_summary": "best overlap",
                    },
                }
            },
            {
                "tool_use": {
                    "name": "stop",
                    "arguments": {"reason_summary": "enough context"},
                }
            },
        ]
    )
    planner = OpenAIJsonBevPlanner(
        image_uri_resolver=_uri_resolver,
        invoke_json=invoker,
    )
    record = _record()
    manifest = _manifest()
    source_pool = source_image_pool(manifest)

    asyncio.run(
        planner.choose_action(
            record,
            manifest,
            _evidence(),
            _context(image_pool=source_pool),
        )
    )
    generated_pool = register_generated_image(
        source_pool,
        selected_image_ids=("1", "2"),
        artifact=_artifact("helper"),
    )
    action = asyncio.run(
        planner.choose_action(
            record,
            manifest,
            _evidence(),
            _context(image_pool=generated_pool, step_index=2),
        )
    )

    assert action.tool_name == "stop"
    second_messages = invoker.calls[1]
    assert second_messages[2]["role"] == "assistant"
    assert json.loads(str(second_messages[2]["content"]))["tool_use"]["name"] == (
        "select_images"
    )
    assert json.loads(str(second_messages[2]["content"]))["tool_use"]["arguments"][
        "key_objects"
    ][0] == {
        "image_id": "1",
        "object_name": "shared_object",
        "point_xy": [400, 501],
    }
    assert '"event": "new_fusion_image"' in str(second_messages[3]["content"])
    assert _image_url_parts(second_messages[3]) == ["data:image/png;base64,3"]


def test_planner_appends_feedback_after_rejected_initial_stop() -> None:
    """Keep the invalid action and corrective feedback in planner history."""

    invoker = _ScriptedJsonInvoker(
        [
            {
                "tool_use": {
                    "name": "stop",
                    "arguments": {"reason_summary": "sources are enough"},
                }
            },
            {
                "tool_use": {
                    "name": "select_images",
                    "arguments": {
                        "image_ids": ["1", "2"],
                        "key_objects": _key_objects_payload("1", "2"),
                        "reason_summary": "fuse once before stopping",
                    },
                }
            },
        ]
    )
    planner = OpenAIJsonBevPlanner(
        image_uri_resolver=_uri_resolver,
        invoke_json=invoker,
    )
    record = _record()
    manifest = _manifest()
    context = _context(image_pool=source_image_pool(manifest))

    first_action = asyncio.run(
        planner.choose_action(record, manifest, _evidence(), context)
    )
    planner.notify_initial_stop_rejected(record.record_id)
    second_action = asyncio.run(
        planner.choose_action(record, manifest, _evidence(), context)
    )

    assert first_action.tool_name == "stop"
    assert second_action.tool_name == "select_images"
    second_messages = invoker.calls[1]
    assert second_messages[2]["role"] == "assistant"
    assert '"name":"stop"' in str(second_messages[2]["content"])
    assert second_messages[3]["role"] == "user"
    assert "Call select_images at least once" in str(second_messages[3]["content"])


def test_planner_clear_record_releases_transient_history() -> None:
    """Avoid retaining per-record VLM context after a trajectory finishes."""

    invoker = _ScriptedJsonInvoker(
        [
            {
                "tool_use": {
                    "name": "select_images",
                    "arguments": {
                        "image_ids": ["1", "2"],
                        "key_objects": _key_objects_payload("1", "2"),
                        "reason_summary": "best overlap",
                    },
                }
            }
        ]
    )
    planner = OpenAIJsonBevPlanner(
        image_uri_resolver=_uri_resolver,
        invoke_json=invoker,
    )
    record = _record()

    asyncio.run(
        planner.choose_action(
            record,
            _manifest(),
            _evidence(),
            _context(image_pool=source_image_pool(_manifest())),
        )
    )
    assert record.record_id in planner._histories

    planner.clear_record(record.record_id)

    assert record.record_id not in planner._histories
    assert record.record_id not in planner._announced_generated_ids


def test_planner_build_config_records_effective_vlm_config() -> None:
    """Provider-backed build identity includes non-secret model configuration."""

    planner = OpenAIJsonBevPlanner(
        vlm_config=VLMConfig(
            api_key="secret",
            base_url="https://vlm.example/v1",
            model="planner-model",
        ),
        temperature=0.1,
    )

    assert planner.build_config()["vlm_role"] == "planner"
    assert planner.build_config()["vlm_config"] == {
        "provider": "openai_compatible",
        "base_url": "https://vlm.example/v1",
        "model": "planner-model",
        "max_concurrency": 8,
        "transport": VLMTransportConfig().to_dict(),
    }
    assert planner.build_config()["temperature"] == pytest.approx(0.1)
    assert planner.build_config()["request_options"] == {
        "response_format": {"type": "json_object"}
    }
    assert planner.build_config()["retry_policy"] == {
        "max_attempts": 3,
        "initial_delay_seconds": 1.0,
        "backoff_multiplier": 2.0,
        "retryable_errors": [
            "response_format_generation_aborted",
            "invalid_json_response",
        ],
    }


def test_planner_requires_explicit_vlm_config_for_provider_path() -> None:
    """Do not let production planner behavior depend on ambient env vars."""

    with pytest.raises(ValueError, match="vlm_config is required"):
        OpenAIJsonBevPlanner()


def test_planner_local_artifact_resolver_embeds_generated_images(tmp_path) -> None:
    """Generated local artifacts should be sent to VLMs as data URLs."""

    store = LocalArtifactStore(tmp_path)
    helper = store.put_bytes(
        "helper",
        b"generated-image",
        artifact_type="image/png",
        suffix=".png",
    )
    pool = register_generated_image(
        source_image_pool(_manifest()),
        selected_image_ids=("1", "2"),
        artifact=helper,
    )
    resolver = local_artifact_image_uri_resolver(store)

    assert resolver(_record(), pool[-1]).startswith("data:image/png;base64,")


def test_planner_local_artifact_resolver_embeds_geometry_references(tmp_path) -> None:
    """Non-pool global geometry artifacts should use the same local store."""

    store = LocalArtifactStore(tmp_path)
    geometry = store.put_bytes(
        "geometry",
        b"geometry-image",
        artifact_type="image/png",
        suffix=".png",
    )

    assert local_artifact_uri_resolver(store)(geometry).startswith(
        "data:image/png;base64,"
    )


def test_planner_validates_vlm_action_against_pool() -> None:
    invalid = {
        "tool_use": {
            "name": "select_images",
            "arguments": {
                "image_ids": ["1", "missing"],
                "key_objects": _key_objects_payload("1", "missing"),
                "reason_summary": "bad id",
            },
        }
    }
    invoker = _ScriptedJsonInvoker([invalid, invalid, invalid])
    planner = OpenAIJsonBevPlanner(
        image_uri_resolver=_uri_resolver,
        invoke_json=invoker,
    )

    with pytest.raises(ProviderContentRejectedError) as captured:
        asyncio.run(
            planner.choose_action(
                _record(),
                _manifest(),
                _evidence(),
                _context(image_pool=source_image_pool(_manifest())),
            )
        )
    assert captured.value.reason_code == "invalid_response_schema"
    assert captured.value.attempts == 3


def test_planner_rejects_global_geometry_reference_as_selection() -> None:
    """Keep non-pool geometry attachment ids outside select_images actions."""

    invalid = {
        "tool_use": {
            "name": "select_images",
            "arguments": {
                "image_ids": ["1", "global_geometry_view_01"],
                "key_objects": _key_objects_payload("1", "global_geometry_view_01"),
                "reason_summary": "invalid geometry selection",
            },
        }
    }
    planner = OpenAIJsonBevPlanner(
        image_uri_resolver=_uri_resolver,
        invoke_json=_ScriptedJsonInvoker([invalid, invalid, invalid]),
    )

    with pytest.raises(ProviderContentRejectedError):
        asyncio.run(
            planner.choose_action(
                _record(),
                _manifest(),
                _evidence(),
                _context(image_pool=source_image_pool(_manifest())),
            )
        )


def test_default_resolver_encodes_source_media_as_data_url() -> None:
    planner = OpenAIJsonBevPlanner(
        invoke_json=_ScriptedJsonInvoker(
            [
                {
                    "tool_use": {
                        "name": "stop",
                        "arguments": {"reason_summary": "enough"},
                    }
                }
            ]
        )
    )

    action = asyncio.run(
        planner.choose_action(
            _record(),
            _manifest(),
            _evidence(),
            _context(image_pool=source_image_pool(_manifest())),
        )
    )

    assert action.tool_name == "stop"


def _image_url_parts(message: ChatMessage) -> list[str]:
    """Extract image URLs from one multimodal chat message."""

    content = message["content"]
    assert isinstance(content, list)
    urls: list[str] = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "image_url":
            image_url = part["image_url"]
            assert isinstance(image_url, dict)
            urls.append(str(image_url["url"]))
    return urls
