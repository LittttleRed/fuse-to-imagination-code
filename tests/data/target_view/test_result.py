"""Tests for portable target-view result contracts."""

from __future__ import annotations

import pytest

from data.target_view.contracts.result import (
    TARGET_VIEW_RESULT_SCHEMA,
    TargetViewResult,
)


def test_abstained_result_serializes_current_terminal_state() -> None:
    """Serialize a complete abstention without accepted media."""

    result = TargetViewResult(
        status="abstained",
        reason="budget_exhausted",
        record_id="default/test/sample",
        question="Question?",
        method="stage7_frozen_scene_target_view",
        dependencies={"source_image_ids": ["1", "2"]},
        entry_filter={"decision": "target_view_required"},
        unsupported_components=("strict_entity_orientation",),
    )

    payload = result.to_dict()

    assert payload["schema_version"] == TARGET_VIEW_RESULT_SCHEMA
    assert payload["status"] == "abstained"
    assert payload["accepted_views"] == []
    assert payload["dependencies"] == {"source_image_ids": ["1", "2"]}
    assert payload["entry_filter"] == {"decision": "target_view_required"}


def test_result_rejects_inconsistent_terminal_status() -> None:
    """Prevent an abstention from silently publishing accepted views."""

    with pytest.raises(ValueError, match="cannot have accepted_views"):
        TargetViewResult(
            status="abstained",
            reason="not_accepted",
            record_id="default/test/sample",
            question="Question?",
            method="test",
            dependencies={},
            accepted_views=({"candidate_id": "candidate-1"},),
        )
