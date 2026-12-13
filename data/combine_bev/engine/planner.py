"""Concrete Combine-BEV planner adapters backed by shared VLM providers."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeAlias

from data.combine_bev.contracts.evidence import VGGTOverlapPair
from data.combine_bev.contracts.key_objects import PlannerKeyObject
from data.combine_bev.contracts.manifest import CombineBevManifest
from data.combine_bev.contracts.planner import (
    PlannerAction,
    parse_key_objects_for_images,
    parse_planner_action_for_pool,
)
from data.combine_bev.contracts.state import ImagePoolEntry
from data.combine_bev.engine.loop import BevTrajectoryContext
from data.combine_bev.prompts.builders import (
    PromptPayload,
    build_direct_key_objects_payload,
    build_direct_key_objects_system_prompt,
    build_generated_image_event_payload,
    build_planner_bootstrap_payload,
    build_planner_system_prompt,
)
from data.pipeline.record import MediaInput, ProcessedRecord
from data.utils.async_cpu import run_io_bound
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef
from data.utils.provider_failure import invalid_provider_response_schema
from provider.vlm import (
    ChatMessage,
    VLMConfig,
    VLMJsonRetryPolicy,
    image_data_url,
    invoke_vlm_json_async,
    multimodal_message,
    text_message,
    vlm_json_request_options,
)


ImageUriResolver: TypeAlias = Callable[[ProcessedRecord, ImagePoolEntry], str]
ArtifactUriResolver: TypeAlias = Callable[[ArtifactRef], str]
VLMJsonInvoker: TypeAlias = Callable[
    [Sequence[ChatMessage]],
    Awaitable[Mapping[str, object]],
]


@dataclass
class OpenAIJsonBevKeyObjectAnnotator:
    """Annotation VLM that points objects for one fixed source-image fusion."""

    image_uri_resolver: ImageUriResolver | None = None
    invoke_json: VLMJsonInvoker | None = None
    vlm_config: VLMConfig | None = None
    model: str | None = None
    temperature: float = 0.0
    retry_policy: VLMJsonRetryPolicy = field(default_factory=VLMJsonRetryPolicy)
    name: str = "openai_json_bev_key_object_annotator"

    def __post_init__(self) -> None:
        """Reject hidden provider configuration on the real VLM path."""

        if self.invoke_json is None and self.vlm_config is None:
            raise ValueError("vlm_config is required when invoke_json is not provided")

    def build_config(self) -> dict[str, object]:
        """Return effective key-object annotator configuration for build identity."""

        return {
            "vlm_role": "annotation",
            "vlm_config": (
                self.vlm_config.to_dict() if self.vlm_config is not None else None
            ),
            "model_override": self.model,
            "temperature": self.temperature,
            "request_options": (
                vlm_json_request_options(self.model or self.vlm_config.model)
                if self.invoke_json is None and self.vlm_config is not None
                else None
            ),
            "retry_policy": (
                self.retry_policy.to_dict() if self.invoke_json is None else None
            ),
            "custom_vlm_invoker": self.invoke_json is not None,
            "custom_image_uri_resolver": self.image_uri_resolver is not None,
            "selection_policy": "code_fixed_active_pool_images",
            "response_schema": "key_objects_only",
        }

    async def annotate_key_objects(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
    ) -> tuple[PlannerKeyObject, ...]:
        """Point key objects without exposing planning tools to the annotation VLM."""

        payload = build_direct_key_objects_payload(
            manifest=manifest,
            image_pool=context.image_pool,
            selected_image_ids=selected_image_ids,
        )
        messages = [
            text_message("system", build_direct_key_objects_system_prompt()),
            await run_io_bound(
                _payload_message,
                record,
                context.image_pool,
                payload,
                self.image_uri_resolver or _default_image_uri_resolver,
                _default_artifact_uri_resolver,
                task_name="combine_bev.encode_direct_annotation_context",
            ),
        ]
        request_messages = list(messages)
        for attempt in range(1, self.retry_policy.max_attempts + 1):
            response = await self._invoke(request_messages)
            try:
                key_objects = parse_key_objects_for_images(
                    response,
                    image_ids=selected_image_ids,
                )
                _validate_direct_key_object_counts(
                    key_objects,
                    selected_image_ids,
                )
                return key_objects
            except (TypeError, ValueError) as error:
                if attempt >= self.retry_policy.max_attempts:
                    raise invalid_provider_response_schema(
                        provider=_provider_name(self.vlm_config, self.name),
                        operation="combine_bev.annotate_key_objects",
                        attempts=attempt,
                    ) from error
                _append_response_validation_feedback(
                    request_messages,
                    response,
                    error,
                    instruction=(
                        "Return only a JSON object with a valid key_objects array "
                        "using the exact schema from the system prompt."
                    ),
                )
        raise AssertionError("key-object validation retry loop ended unexpectedly")

    async def _invoke(
        self,
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Call the injected invoker or shared annotation provider facade."""

        if self.invoke_json is not None:
            return await self.invoke_json(messages)
        return await invoke_vlm_json_async(
            messages,
            config=self.vlm_config,
            model=self.model,
            temperature=self.temperature,
            retry_policy=self.retry_policy,
            vlm_role="annotation",
        )


def _validate_direct_key_object_counts(
    key_objects: Sequence[PlannerKeyObject],
    selected_image_ids: Sequence[str],
) -> None:
    """Require the direct annotation response to emit one or two points per image."""

    counts = {
        image_id: sum(item.image_id == image_id for item in key_objects)
        for image_id in selected_image_ids
    }
    invalid = {
        image_id: count for image_id, count in counts.items() if count not in {1, 2}
    }
    if invalid:
        raise ValueError(
            f"direct key_objects must contain one or two points per image: {invalid}"
        )


@dataclass
class OpenAIJsonBevPlanner:
    """Stateful Combine-BEV planner using an OpenAI-compatible JSON VLM."""

    image_uri_resolver: ImageUriResolver | None = None
    artifact_uri_resolver: ArtifactUriResolver | None = None
    invoke_json: VLMJsonInvoker | None = None
    vlm_config: VLMConfig | None = None
    model: str | None = None
    temperature: float = 0.0
    retry_policy: VLMJsonRetryPolicy = field(default_factory=VLMJsonRetryPolicy)
    name: str = "openai_json_bev_planner"
    _histories: dict[str, list[dict[str, object]]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )
    _announced_generated_ids: dict[str, set[str]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        """Reject hidden provider configuration on the real VLM path."""

        if self.invoke_json is None and self.vlm_config is None:
            raise ValueError("vlm_config is required when invoke_json is not provided")

    def build_config(self) -> dict[str, object]:
        """Return effective planner configuration for build identity."""

        return {
            "vlm_role": "planner",
            "vlm_config": (
                self.vlm_config.to_dict() if self.vlm_config is not None else None
            ),
            "model_override": self.model,
            "temperature": self.temperature,
            "request_options": (
                vlm_json_request_options(self.model or self.vlm_config.model)
                if self.invoke_json is None and self.vlm_config is not None
                else None
            ),
            "retry_policy": (
                self.retry_policy.to_dict() if self.invoke_json is None else None
            ),
            "custom_vlm_invoker": self.invoke_json is not None,
            "custom_image_uri_resolver": self.image_uri_resolver is not None,
            "custom_artifact_uri_resolver": self.artifact_uri_resolver is not None,
            "history_scope": "record_id",
        }

    def clear_record(self, record_id: str) -> None:
        """Release transient VLM history for one completed record."""

        self._histories.pop(record_id, None)
        self._announced_generated_ids.pop(record_id, None)

    def notify_initial_stop_rejected(self, record_id: str) -> None:
        """Append corrective feedback after an invalid initial stop action."""

        history = self._histories.get(record_id)
        if history is None:
            raise RuntimeError(
                "cannot reject initial stop before planner history is initialized"
            )
        history.append(
            text_message(
                "user",
                (
                    "No image fusion has been performed yet, so stop cannot be "
                    "called. Call select_images at least once to select the images "
                    "and key objects that need to be fused."
                ),
            )
        )

    async def choose_action(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
    ) -> PlannerAction:
        """Ask the VLM for one planner action and append its JSON to history."""

        record_key = record.record_id
        messages = await run_io_bound(
            self._history_for_record,
            record=record,
            manifest=manifest,
            estimated_evidence=estimated_evidence,
            context=context,
            task_name="combine_bev.encode_planner_bootstrap",
        )
        await run_io_bound(
            self._append_new_generated_images,
            record=record,
            record_key=record_key,
            image_pool=context.image_pool,
            messages=messages,
            task_name="combine_bev.encode_planner_updates",
        )

        for attempt in range(1, self.retry_policy.max_attempts + 1):
            payload = dict(await self._invoke(messages))
            try:
                action = parse_planner_action_for_pool(
                    payload,
                    context.image_pool,
                )
            except (TypeError, ValueError) as error:
                if attempt >= self.retry_policy.max_attempts:
                    raise invalid_provider_response_schema(
                        provider=_provider_name(self.vlm_config, self.name),
                        operation="combine_bev.choose_action",
                        attempts=attempt,
                    ) from error
                _append_response_validation_feedback(
                    messages,
                    payload,
                    error,
                    instruction=(
                        "Return exactly one valid tool_use JSON object using the "
                        "schema and currently available image IDs."
                    ),
                )
                continue
            messages.append(text_message("assistant", _compact_json(action.to_dict())))
            return action
        raise AssertionError("planner validation retry loop ended unexpectedly")

    async def _invoke(
        self,
        messages: Sequence[ChatMessage],
    ) -> Mapping[str, object]:
        """Call the injected invoker or the shared provider facade."""

        if self.invoke_json is not None:
            return await self.invoke_json(messages)
        return await invoke_vlm_json_async(
            messages,
            config=self.vlm_config,
            model=self.model,
            temperature=self.temperature,
            retry_policy=self.retry_policy,
            vlm_role="planner",
        )

    def _history_for_record(
        self,
        *,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
    ) -> list[dict[str, object]]:
        """Initialize or return one record-scoped planner history."""

        record_key = record.record_id
        history = self._histories.get(record_key)
        if history is not None:
            return history

        source_pool = tuple(
            entry for entry in context.image_pool if entry.kind == "source"
        )
        bootstrap = build_planner_bootstrap_payload(
            manifest=manifest,
            image_pool=source_pool,
            overlap_pairs=_parse_overlap_pairs(estimated_evidence),
        )
        history = [
            text_message("system", build_planner_system_prompt()),
            _payload_message(
                record,
                source_pool,
                bootstrap,
                self._image_uri_resolver(),
                self._artifact_uri_resolver(),
            ),
        ]
        self._histories[record_key] = history
        self._announced_generated_ids[record_key] = set()
        return history

    def _append_new_generated_images(
        self,
        *,
        record: ProcessedRecord,
        record_key: str,
        image_pool: Sequence[ImagePoolEntry],
        messages: list[dict[str, object]],
    ) -> None:
        """Append accepted generated images that have not entered history yet."""

        announced = self._announced_generated_ids.setdefault(record_key, set())
        generated_entries = [
            entry
            for entry in image_pool
            if entry.kind == "generated" and entry.image_id not in announced
        ]
        for entry in generated_entries:
            payload = build_generated_image_event_payload(entry)
            messages.append(
                _payload_message(
                    record,
                    (entry,),
                    payload,
                    self._image_uri_resolver(),
                    self._artifact_uri_resolver(),
                )
            )
            announced.add(entry.image_id)

    def _image_uri_resolver(self) -> ImageUriResolver:
        """Return the configured resolver or the default local resolver."""

        return self.image_uri_resolver or _default_image_uri_resolver

    def _artifact_uri_resolver(self) -> ArtifactUriResolver:
        """Return the configured non-pool artifact resolver or the default."""

        return self.artifact_uri_resolver or _default_artifact_uri_resolver


def local_artifact_image_uri_resolver(
    artifact_store: LocalArtifactStore,
) -> ImageUriResolver:
    """Build an image resolver that embeds generated local artifacts as data URLs."""

    def resolve(record: ProcessedRecord, entry: ImagePoolEntry) -> str:
        if entry.kind == "source":
            media = _media_by_id(record, entry.media_id)
            return image_data_url(media.payload, media.mime_type)
        if entry.artifact is None:
            raise ValueError("generated image entries require artifact references")
        return image_data_url(
            artifact_store.path_for(entry.artifact),
            entry.artifact.artifact_type,
        )

    return resolve


def local_artifact_uri_resolver(
    artifact_store: LocalArtifactStore,
) -> ArtifactUriResolver:
    """Build a resolver that embeds local non-pool artifacts as data URLs."""

    def resolve(artifact: ArtifactRef) -> str:
        return image_data_url(
            artifact_store.path_for(artifact),
            artifact.artifact_type,
        )

    return resolve


def _payload_message(
    record: ProcessedRecord,
    image_pool: Sequence[ImagePoolEntry],
    payload: PromptPayload,
    image_uri_resolver: ImageUriResolver,
    artifact_uri_resolver: ArtifactUriResolver,
) -> dict[str, object]:
    """Build one multimodal user message for a prompt payload."""

    entries_by_id = {entry.image_id: entry for entry in image_pool}
    image_urls = [
        _resolve_image_url(record, entries_by_id[image_id], image_uri_resolver)
        for image_id in payload.image_ids
    ]
    image_urls.extend(
        _resolve_artifact_url(artifact, artifact_uri_resolver)
        for artifact in payload.artifacts
    )
    return multimodal_message("user", text=payload.content_text, image_urls=image_urls)


def _resolve_image_url(
    record: ProcessedRecord,
    entry: ImagePoolEntry,
    image_uri_resolver: ImageUriResolver,
) -> str:
    """Resolve and validate one image URI for VLM context attachment."""

    uri = image_uri_resolver(record, entry)
    if not isinstance(uri, str) or not uri:
        raise ValueError(
            f"image_uri_resolver returned an invalid URI for {entry.image_id}"
        )
    return uri


def _default_image_uri_resolver(
    record: ProcessedRecord,
    entry: ImagePoolEntry,
) -> str:
    """Resolve source media to data URLs and generated artifacts to their URI."""

    if entry.kind == "source":
        media = _media_by_id(record, entry.media_id)
        return image_data_url(media.payload, media.mime_type)
    if entry.artifact is None:
        raise ValueError("generated image entries require artifact references")
    local_path = entry.artifact.metadata.get("local_path")
    if isinstance(local_path, str) and local_path:
        return image_data_url(Path(local_path), entry.artifact.artifact_type)
    return entry.artifact.uri


def _resolve_artifact_url(
    artifact: ArtifactRef,
    artifact_uri_resolver: ArtifactUriResolver,
) -> str:
    """Resolve and validate one non-pool artifact URI."""

    uri = artifact_uri_resolver(artifact)
    if not isinstance(uri, str) or not uri:
        raise ValueError(
            f"artifact_uri_resolver returned an invalid URI for {artifact.artifact_id}"
        )
    return uri


def _default_artifact_uri_resolver(artifact: ArtifactRef) -> str:
    """Resolve one artifact from local-path metadata or its portable URI."""

    local_path = artifact.metadata.get("local_path")
    if isinstance(local_path, str) and local_path:
        return image_data_url(Path(local_path), artifact.artifact_type)
    return artifact.uri


def _media_by_id(record: ProcessedRecord, media_id: str | None) -> MediaInput:
    """Return one media payload by id."""

    if media_id is None:
        raise ValueError("source image entries require media_id")
    for media in record.media:
        if media.media_id == media_id:
            return media
    raise ValueError(f"record media does not contain media_id: {media_id}")


def _parse_overlap_pairs(
    estimated_evidence: Mapping[str, object],
) -> tuple[VGGTOverlapPair, ...]:
    """Parse overlap-pair dicts from estimated evidence metadata."""

    raw_pairs = estimated_evidence.get("overlap_pairs", ())
    if not isinstance(raw_pairs, Sequence) or isinstance(
        raw_pairs, str | bytes | bytearray
    ):
        raise TypeError("estimated_evidence.overlap_pairs must be a JSON array")

    pairs: list[VGGTOverlapPair] = []
    for item in raw_pairs:
        if not isinstance(item, Mapping):
            raise TypeError("overlap pair entries must be JSON objects")
        metrics = item.get("metrics")
        if not isinstance(metrics, Mapping):
            raise TypeError("overlap pair metrics must be a JSON object")
        image_ids = item.get("image_ids")
        if not isinstance(image_ids, Sequence) or isinstance(
            image_ids, str | bytes | bytearray
        ):
            raise TypeError("overlap pair image_ids must be a JSON array")
        if len(image_ids) != 2:
            raise ValueError("overlap pair image_ids must contain exactly two ids")
        pairs.append(
            VGGTOverlapPair(
                image_ids=(str(image_ids[0]), str(image_ids[1])),
                rank=int(item["rank"]),
                score=float(item["score"]),
                status=str(item.get("status", "kept")),
                retention_reason=str(
                    item.get("retention_reason", "above_overlap_threshold")
                ),
                left_overlap_rate=float(metrics["left_overlap_rate"]),
                right_overlap_rate=float(metrics["right_overlap_rate"]),
                distance_threshold=float(metrics["distance_threshold"]),
            )
        )
    return tuple(pairs)


def _append_response_validation_feedback(
    messages: list[ChatMessage],
    response: Mapping[str, object],
    error: TypeError | ValueError,
    *,
    instruction: str,
) -> None:
    """Keep a rejected response in context and request one schema correction."""

    messages.extend(
        (
            text_message("assistant", _compact_json(response)),
            text_message(
                "user",
                _compact_json(
                    {
                        "event": "vlm_response_schema_rejected",
                        "validation_error": str(error),
                        "instruction": instruction,
                    }
                ),
            ),
        )
    )


def _provider_name(config: VLMConfig | None, fallback: str) -> str:
    """Resolve a stable provider name for record-scoped content failures."""

    return config.provider if config is not None else fallback


def _compact_json(payload: Mapping[str, object]) -> str:
    """Serialize VLM output back into history as compact JSON."""

    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
