"""Strict result contract for the target-view BEV-sufficiency filter."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from data.utils.json import freeze_json, normalize_json


TargetViewEntryDecision = Literal["bev_sufficient", "target_view_required"]
_RESPONSE_FIELDS = {"decision", "reason_summary"}


@dataclass(frozen=True)
class TargetViewEntryFilterResult:
    """One answer-free decision made before target-view reconstruction."""

    decision: TargetViewEntryDecision
    reason_summary: str
    source_image_ids: tuple[str, ...]
    accepted_bev_helper_ids: tuple[str, ...]
    prompt_version: str
    prompt_sha256: str
    response: Mapping[str, object]

    def __post_init__(self) -> None:
        """Validate decision, provenance, and immutable raw response."""

        if self.decision not in {"bev_sufficient", "target_view_required"}:
            raise ValueError(f"unsupported target-view entry decision: {self.decision}")
        for value, field_name in (
            (self.reason_summary, "reason_summary"),
            (self.prompt_version, "prompt_version"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        source_image_ids = _string_ids(self.source_image_ids, "source_image_ids")
        helper_ids = _string_ids(
            self.accepted_bev_helper_ids,
            "accepted_bev_helper_ids",
        )
        if set(source_image_ids) & set(helper_ids):
            raise ValueError("source and BEV helper image IDs must not overlap")
        if (
            not isinstance(self.prompt_sha256, str)
            or len(self.prompt_sha256) != 64
            or any(
                character not in "0123456789abcdef" for character in self.prompt_sha256
            )
        ):
            raise ValueError("prompt_sha256 must be a lowercase SHA256 digest")
        response = freeze_json(self.response)
        if not isinstance(response, Mapping):
            raise TypeError("entry-filter response must be a JSON object")
        canonical = parse_target_view_entry_filter_response(response)
        if canonical != (self.decision, self.reason_summary.strip()):
            raise ValueError("entry-filter fields must match the raw response")
        object.__setattr__(self, "reason_summary", self.reason_summary.strip())
        object.__setattr__(self, "source_image_ids", source_image_ids)
        object.__setattr__(self, "accepted_bev_helper_ids", helper_ids)
        object.__setattr__(self, "response", response)

    @property
    def should_skip_target_view(self) -> bool:
        """Return whether BEV evidence already makes target-view generation redundant."""

        return self.decision == "bev_sufficient"

    def to_dict(self) -> dict[str, object]:
        """Return the complete portable filtering decision."""

        return {
            "schema_version": "target_view/entry_filter/v1",
            "decision": self.decision,
            "reason_summary": self.reason_summary,
            "answer_visible_to_filter": False,
            "source_image_ids": list(self.source_image_ids),
            "accepted_bev_helper_ids": list(self.accepted_bev_helper_ids),
            "prompt": {
                "version": self.prompt_version,
                "sha256": self.prompt_sha256,
            },
            "response": normalize_json(self.response),
        }


def parse_target_view_entry_filter_response(
    payload: Mapping[str, object],
) -> tuple[TargetViewEntryDecision, str]:
    """Parse one exact BEV-sufficiency response."""

    normalized = normalize_json(payload)
    if not isinstance(normalized, Mapping):
        raise TypeError("target-view entry-filter response must be a JSON object")
    if set(normalized) != _RESPONSE_FIELDS:
        raise ValueError(
            "target-view entry-filter response must contain exactly "
            f"{sorted(_RESPONSE_FIELDS)!r}"
        )
    decision = normalized.get("decision")
    if decision not in {"bev_sufficient", "target_view_required"}:
        raise ValueError("entry-filter decision is unsupported")
    reason = normalized.get("reason_summary")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("entry-filter reason_summary must be a non-empty string")
    return decision, reason.strip()


def target_view_entry_filter_prompt_sha256(prompt: str) -> str:
    """Return the lowercase digest stored with one rendered filter prompt."""

    if not isinstance(prompt, str) or not prompt:
        raise ValueError("entry-filter prompt must be a non-empty string")
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _string_ids(values: Sequence[str], field_name: str) -> tuple[str, ...]:
    """Validate one ordered unique sequence of non-empty image IDs."""

    if isinstance(values, str | bytes | bytearray):
        raise TypeError(f"{field_name} must be a sequence of strings")
    result = tuple(values)
    if any(not isinstance(value, str) or not value for value in result):
        raise ValueError(f"{field_name} must contain non-empty strings")
    if len(result) != len(set(result)):
        raise ValueError(f"{field_name} must not contain duplicates")
    return result
