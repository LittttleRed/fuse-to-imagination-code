"""Tests for the static-scene compatibility transform and VLM adapter."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence

import pytest

from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.pipeline.rejection import (
    PIPELINE_REJECTION_METADATA_KEY,
    record_is_rejected,
)
from data.spatial_interleave.contracts import (
    DERIVED_METADATA_KEY,
    SPATIAL_INTERLEAVE_METADATA_KEY,
    STATIC_SCENE_COMPATIBILITY_KEY,
    STATIC_SCENE_COMPATIBILITY_SCHEMA,
    SpatialInterleaveImage,
    SpatialInterleaveManifest,
)
from data.spatial_interleave.providers import (
    OpenAIJsonStaticSceneCompatibilityProvider,
)
from data.spatial_interleave.transforms import (
    STATIC_SCENE_COMPATIBILITY_PROMPT_VERSION,
    STATIC_SCENE_COMPATIBILITY_TRANSFORM_NAME,
    StaticSceneCompatibilityTransform,
    StaticSceneDecision,
)
from data.utils.json import canonical_json_text, normalize_json
from data.utils.provider_failure import ProviderContentRejectedError
from provider.vlm import ChatMessage, VLMConfig, VLMTransportConfig


class _FakeProvider:
    """Return deterministic per-record binary decisions without network calls."""

    name = "fake_static_scene_classifier"
    version = "test"

    def __init__(
        self,
        decisions: Mapping[str, StaticSceneDecision],
    ) -> None:
        """Bind decisions by canonical record ID and initialize call tracking."""

        self._decisions = decisions
        self.calls: list[str] = []

    async def classify(
        self,
        record: ProcessedRecord,
        manifest: SpatialInterleaveManifest,
    ) -> StaticSceneDecision:
        """Return one configured decision after validating question access."""

        assert manifest.question
        self.calls.append(record.id)
        return self._decisions[record.id]


def _record(
    sample_id: str,
    *,
    question: str = "Where is the chair relative to the table?",
    answer: str = "DO_NOT_SEND_THIS_ANSWER",
) -> ProcessedRecord:
    """Create one canonical spatial-interleave test record."""

    manifest = SpatialInterleaveManifest(
        question=question,
        answer=answer,
        options={"A": "left", "B": "right"},
        images=(
            SpatialInterleaveImage(image_id="1", media_id="m0"),
            SpatialInterleaveImage(image_id="2", media_id="m1"),
        ),
        metadata={
            "question_type": "spatial_relation",
            "source_file": "records.jsonl",
        },
    )
    return ProcessedRecord(
        subset="default",
        split="test",
        id=sample_id,
        media=(
            MediaInput("m0", "jpg", "image/jpeg", b"left"),
            MediaInput("m1", "jpg", "image/jpeg", b"right"),
        ),
        items=(RecordItem(type="text", role="user", text=question),),
        metadata={SPATIAL_INTERLEAVE_METADATA_KEY: manifest.to_metadata()},
    )


def test_transform_marks_binary_decisions_and_preserves_records() -> None:
    """Keep pass/reject records in source order and reject only incompatible ones."""

    records = (_record("pass_sample"), _record("reject_sample"))
    original_metadata = [normalize_json(record.metadata) for record in records]
    provider = _FakeProvider({"pass_sample": "pass", "reject_sample": "reject"})
    transform = StaticSceneCompatibilityTransform(provider=provider)

    output = asyncio.run(transform.apply(records))

    assert tuple(record.id for record in output) == (
        "pass_sample",
        "reject_sample",
    )
    assert provider.calls == ["pass_sample", "reject_sample"]
    assert [normalize_json(record.metadata) for record in records] == original_metadata
    assert not record_is_rejected(output[0])
    assert record_is_rejected(output[1])
    for record, decision in zip(output, ("pass", "reject"), strict=True):
        spatial = record.metadata[SPATIAL_INTERLEAVE_METADATA_KEY]
        assert isinstance(spatial, Mapping)
        derived = spatial[DERIVED_METADATA_KEY]
        assert isinstance(derived, Mapping)
        assert derived[STATIC_SCENE_COMPATIBILITY_KEY] == {
            "schema_version": STATIC_SCENE_COMPATIBILITY_SCHEMA,
            "decision": decision,
            "prompt_version": STATIC_SCENE_COMPATIBILITY_PROMPT_VERSION,
        }
    assert PIPELINE_REJECTION_METADATA_KEY not in output[0].metadata


def test_transform_empty_batch_does_not_call_provider() -> None:
    """Return the canonical empty batch without provider work."""

    provider = _FakeProvider({})
    transform = StaticSceneCompatibilityTransform(provider=provider)

    assert asyncio.run(transform.apply(())) == ()
    assert provider.calls == []


def test_transform_build_config_uses_spatial_transform_identity_format() -> None:
    """Use the same provider/config structure as adjacent spatial transforms."""

    provider = _FakeProvider({})
    transform = StaticSceneCompatibilityTransform(provider=provider)

    assert transform.name == STATIC_SCENE_COMPATIBILITY_TRANSFORM_NAME
    assert transform.build_config() == {
        "name": STATIC_SCENE_COMPATIBILITY_TRANSFORM_NAME,
        "provider": {
            "name": "fake_static_scene_classifier",
            "version": "test",
        },
        "config": {
            "enabled": True,
            "schema_version": STATIC_SCENE_COMPATIBILITY_SCHEMA,
            "prompt_version": STATIC_SCENE_COMPATIBILITY_PROMPT_VERSION,
            "execution": "concurrent_per_reader_batch",
        },
    }
    assert isinstance(normalize_json(transform.build_config()), dict)


def test_disabled_transform_is_a_provider_free_passthrough() -> None:
    """Skip classification without fabricating a static-scene pass decision."""

    records = (_record("first"), _record("second"))
    transform = StaticSceneCompatibilityTransform(enabled=False)

    output = asyncio.run(transform.apply(records))

    assert output == records
    assert transform.build_config() == {
        "name": STATIC_SCENE_COMPATIBILITY_TRANSFORM_NAME,
        "provider": None,
        "config": {
            "enabled": False,
            "schema_version": STATIC_SCENE_COMPATIBILITY_SCHEMA,
            "prompt_version": STATIC_SCENE_COMPATIBILITY_PROMPT_VERSION,
            "execution": "disabled_passthrough",
        },
    }


def test_vlm_request_excludes_answer_and_unapproved_metadata() -> None:
    """Expose only task semantics needed by the answer-free classifier."""

    captured: list[Sequence[ChatMessage]] = []

    async def invoke(
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Capture one request and return a valid binary decision."""

        captured.append(messages)
        return {"decision": "pass"}

    record = _record(
        "camera_motion",
        question="The camera moved between two views. Where is the static chair?",
    )
    manifest = SpatialInterleaveManifest.from_record(record)
    provider = OpenAIJsonStaticSceneCompatibilityProvider(invoke_json=invoke)

    decision = asyncio.run(provider.classify(record, manifest))

    assert decision == "pass"
    assert len(captured) == 1
    request_text = canonical_json_text(captured[0])
    assert "DO_NOT_SEND_THIS_ANSWER" not in request_text
    assert "source_file" not in request_text
    system_content = captured[0][0]["content"]
    assert isinstance(system_content, str)
    assert "translation, rotation, viewpoint changes" in system_content
    assert "non-camera entity" in system_content
    assert "different timesteps" in system_content
    user_content = captured[0][1]["content"]
    assert isinstance(user_content, str)
    assert json.loads(user_content) == {
        "question": "The camera moved between two views. Where is the static chair?",
        "options": {"A": "left", "B": "right"},
        "task_metadata": {"question_type": "spatial_relation"},
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"decision": "PASS"},
        {"decision": "reject", "rationale": "moving object"},
        {"status": "reject"},
    ],
)
def test_vlm_provider_rejects_non_binary_response(
    payload: Mapping[str, object],
) -> None:
    """Fail clearly instead of coercing malformed provider output to reject."""

    async def invoke(
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Return one malformed fake response."""

        assert messages
        return payload

    record = _record("sample")
    provider = OpenAIJsonStaticSceneCompatibilityProvider(invoke_json=invoke)

    with pytest.raises(ProviderContentRejectedError) as captured:
        asyncio.run(
            provider.classify(
                record,
                SpatialInterleaveManifest.from_record(record),
            )
        )
    assert captured.value.reason_code == "invalid_response_schema"
    assert captured.value.attempts == 3


def test_vlm_provider_build_config_redacts_credentials() -> None:
    """Record model identity and decoding without persisting the API key."""

    provider = OpenAIJsonStaticSceneCompatibilityProvider(
        vlm_config=VLMConfig(
            api_key="secret-key",
            base_url="https://vlm.example/v1",
            model="vlm-default",
        ),
        model="vlm-override",
        temperature=0.25,
    )

    config = provider.build_config()

    assert config["vlm_config"] == {
        "provider": "openai_compatible",
        "base_url": "https://vlm.example/v1",
        "model": "vlm-default",
        "max_concurrency": 8,
        "transport": VLMTransportConfig().to_dict(),
    }
    assert config["model_override"] == "vlm-override"
    assert config["temperature"] == 0.25
    assert config["request_timeout_seconds"] == 120.0
    assert config["request_options"] == {"response_format": {"type": "json_object"}}
    assert config["retry_policy"] == {
        "max_attempts": 3,
        "initial_delay_seconds": 1.0,
        "backoff_multiplier": 2.0,
        "retryable_errors": [
            "response_format_generation_aborted",
            "invalid_json_response",
        ],
    }
    assert isinstance(config["prompt_sha256"], str)
    assert len(config["prompt_sha256"]) == 64
    assert "secret-key" not in canonical_json_text(config)


def test_vlm_provider_propagates_failure_without_marking_reject() -> None:
    """Keep transport failure distinct from a valid business rejection."""

    async def invoke(
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Raise one synthetic provider transport failure."""

        assert messages
        raise RuntimeError("provider unavailable")

    record = _record("sample")
    provider = OpenAIJsonStaticSceneCompatibilityProvider(invoke_json=invoke)

    with pytest.raises(RuntimeError, match="provider unavailable"):
        asyncio.run(
            provider.classify(
                record,
                SpatialInterleaveManifest.from_record(record),
            )
        )


def test_vlm_provider_bounds_request_time() -> None:
    """Cancel a stalled request using the build-bound timeout."""

    async def invoke(
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Simulate a provider request that does not complete promptly."""

        assert messages
        await asyncio.sleep(1.0)
        return {"decision": "pass"}

    record = _record("sample")
    provider = OpenAIJsonStaticSceneCompatibilityProvider(
        invoke_json=invoke,
        request_timeout_seconds=0.001,
    )

    with pytest.raises(TimeoutError):
        asyncio.run(
            provider.classify(
                record,
                SpatialInterleaveManifest.from_record(record),
            )
        )
