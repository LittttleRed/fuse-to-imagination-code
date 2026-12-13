"""Tests for shared Combine-BEV terminal-state policy."""

from __future__ import annotations

import pytest

from data.combine_bev.terminal import (
    combine_bev_accepted_helper_ids,
    combine_bev_is_partial_prefix,
    combine_bev_is_reasoning_usable,
    combine_bev_is_usable,
    combine_bev_terminal_status,
)


@pytest.mark.parametrize("status", ("accepted", "stopped"))
def test_successful_terminal_states_are_usable(status: str) -> None:
    """Allow both normal terminal states to reach downstream stages."""

    trajectory = {"state": {"status": status}}

    assert combine_bev_terminal_status(trajectory) == status
    assert combine_bev_is_usable(trajectory)


def test_legacy_planner_budget_exhaustion_remains_usable() -> None:
    """Preserve compatibility with bounded legacy planner termination."""

    trajectory = {
        "state": {
            "status": "abstained",
            "stop_reason": "abstained_planner_step_budget_exhausted",
        }
    }

    assert combine_bev_is_usable(trajectory)


def test_failed_abstention_is_not_usable() -> None:
    """Reject an actual Combine-BEV failure before later generation."""

    trajectory = {
        "state": {
            "status": "abstained",
            "stop_reason": "abstained_verifier_budget_exhausted",
        }
    }

    assert not combine_bev_is_usable(trajectory)
    assert not combine_bev_is_reasoning_usable(trajectory)
    assert not combine_bev_is_partial_prefix(trajectory)


def test_failed_trajectory_exposes_verified_prefix_only_to_reasoning() -> None:
    """Keep a verified prefix for reasoning without enabling target-view work."""

    trajectory = {
        "state": {
            "status": "abstained",
            "stop_reason": "abstained_verifier_budget_exhausted",
            "image_pool": [
                {"image_id": "1", "kind": "source"},
                {"image_id": "3", "kind": "generated"},
                {"image_id": "4", "kind": "generated"},
                {"image_id": "5", "kind": "generated"},
            ],
        }
    }

    assert not combine_bev_is_usable(trajectory)
    assert combine_bev_is_reasoning_usable(trajectory)
    assert combine_bev_is_partial_prefix(trajectory)
    assert combine_bev_accepted_helper_ids(trajectory) == ("3", "4", "5")


def test_non_verifier_failure_does_not_become_a_reasoning_prefix() -> None:
    """Do not learn Qwen or infrastructure failure as a normal visual stop."""

    trajectory = {
        "state": {
            "status": "abstained",
            "stop_reason": "abstained_qwen_completion_quality_exhausted",
            "image_pool": [
                {"image_id": "1", "kind": "source"},
                {"image_id": "3", "kind": "generated"},
            ],
        }
    }

    assert not combine_bev_is_usable(trajectory)
    assert not combine_bev_is_reasoning_usable(trajectory)
    assert not combine_bev_is_partial_prefix(trajectory)


def test_unknown_terminal_state_fails_closed() -> None:
    """Do not infer semantics for an unrecognized terminal status."""

    with pytest.raises(ValueError, match="unsupported Combine-BEV"):
        combine_bev_is_usable({"state": {"status": "complete"}})
