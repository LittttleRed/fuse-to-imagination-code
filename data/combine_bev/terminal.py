"""Terminal-state policy shared by downstream Combine-BEV consumers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


_SUCCESSFUL_STATUSES = frozenset({"accepted", "stopped"})
_LEGACY_PLANNER_BUDGET_EXHAUSTED_REASON = "abstained_planner_step_budget_exhausted"
_PARTIAL_PREFIX_REASON = "abstained_verifier_budget_exhausted"
COMBINE_BEV_REJECTION_REASON = "combine_bev_not_successful"


def combine_bev_terminal_status(trajectory: Mapping[str, object]) -> str:
    """Return one validated terminal status from a Combine-BEV trajectory."""

    state = trajectory.get("state")
    if not isinstance(state, Mapping):
        raise ValueError("Combine-BEV visual trajectory requires a state object")
    status = state.get("status")
    if status not in {"accepted", "abstained", "stopped"}:
        raise ValueError(f"unsupported Combine-BEV trajectory status: {status!r}")
    return status


def combine_bev_is_usable(trajectory: Mapping[str, object]) -> bool:
    """Return whether target-view synthesis may consume this BEV terminal state."""

    status = combine_bev_terminal_status(trajectory)
    if status in _SUCCESSFUL_STATUSES:
        return True
    state = trajectory["state"]
    if not isinstance(state, Mapping):
        raise TypeError("Combine-BEV visual trajectory state must be an object")
    return state.get("stop_reason") == _LEGACY_PLANNER_BUDGET_EXHAUSTED_REASON


def combine_bev_is_reasoning_usable(trajectory: Mapping[str, object]) -> bool:
    """Return whether verified BEV output can support final reasoning.

    A failed later fusion does not invalidate helpers already accepted into the
    image pool. Target-view synthesis still requires a normally usable terminal
    state, while final reasoning may replay the verifier-approved prefix.
    """

    if combine_bev_is_usable(trajectory):
        return True
    state = trajectory["state"]
    if not isinstance(state, Mapping):
        raise TypeError("Combine-BEV visual trajectory state must be an object")
    return state.get("stop_reason") == _PARTIAL_PREFIX_REASON and bool(
        combine_bev_accepted_helper_ids(trajectory)
    )


def combine_bev_is_partial_prefix(trajectory: Mapping[str, object]) -> bool:
    """Return whether only a verifier-approved BEV prefix remains usable."""

    return not combine_bev_is_usable(trajectory) and combine_bev_is_reasoning_usable(
        trajectory
    )


def combine_bev_accepted_helper_ids(
    trajectory: Mapping[str, object],
) -> tuple[str, ...]:
    """Return verified helper IDs retained by the terminal BEV state."""

    state = trajectory.get("state")
    if not isinstance(state, Mapping):
        raise ValueError("Combine-BEV visual trajectory requires a state object")
    raw_pool = state.get("image_pool", ())
    if not isinstance(raw_pool, Sequence) or isinstance(
        raw_pool,
        str | bytes | bytearray,
    ):
        raise TypeError("Combine-BEV trajectory state.image_pool must be an array")

    helper_ids: list[str] = []
    for entry in raw_pool:
        if not isinstance(entry, Mapping):
            raise TypeError("Combine-BEV image_pool entries must be JSON objects")
        if entry.get("kind") != "generated":
            continue
        image_id = entry.get("image_id")
        if not isinstance(image_id, str) or not image_id:
            raise ValueError(
                "generated Combine-BEV image requires a non-empty image_id"
            )
        helper_ids.append(image_id)
    return tuple(helper_ids)
