"""Tests for attempt-scoped Combine-BEV reconstruction handoff."""

from __future__ import annotations

import pytest

from data.combine_bev.engine.reconstruction_cache import AttemptReconstructionCache


def test_attempt_reconstruction_cache_is_single_consumer() -> None:
    """Reject duplicate writes and remove entries when Stage4 takes them."""

    cache = AttemptReconstructionCache()
    reconstruction = object()
    cache.put(
        record_id="default/test/sample",
        attempt_index=1,
        ordered_image_ids=("1", "2"),
        reconstruction=reconstruction,
    )

    with pytest.raises(RuntimeError, match="duplicate full-pool reconstruction"):
        cache.put(
            record_id="default/test/sample",
            attempt_index=1,
            ordered_image_ids=("1", "2"),
            reconstruction=object(),
        )

    peeked = cache.peek(record_id="default/test/sample", attempt_index=1)
    assert peeked.reconstruction is reconstruction
    entry = cache.take(record_id="default/test/sample", attempt_index=1)
    assert entry.reconstruction is reconstruction
    with pytest.raises(RuntimeError, match="missing full-pool reconstruction"):
        cache.take(record_id="default/test/sample", attempt_index=1)


def test_attempt_reconstruction_cache_reuses_selection_for_retries() -> None:
    """Expose one Stage3 reconstruction to each retry without rerunning VGGT."""

    cache = AttemptReconstructionCache()
    reconstruction = object()
    cache.put(
        record_id="default/test/sample",
        attempt_index=1,
        ordered_image_ids=("1", "2"),
        reconstruction=reconstruction,
    )
    cache.take(record_id="default/test/sample", attempt_index=1)

    cache.prepare_retry(
        record_id="default/test/sample",
        guide_attempt_index=1,
        attempt_index=2,
    )

    retry = cache.take(record_id="default/test/sample", attempt_index=2)
    assert retry.reconstruction is reconstruction
    assert retry.ordered_image_ids == ("1", "2")
    cache.prepare_retry(
        record_id="default/test/sample",
        guide_attempt_index=1,
        attempt_index=3,
    )

    cache.release_selection(
        record_id="default/test/sample",
        guide_attempt_index=1,
    )
    with pytest.raises(RuntimeError, match="missing full-pool reconstruction"):
        cache.take(record_id="default/test/sample", attempt_index=3)
    with pytest.raises(RuntimeError, match="missing reusable"):
        cache.prepare_retry(
            record_id="default/test/sample",
            guide_attempt_index=1,
            attempt_index=4,
        )


def test_verification_reconstruction_requires_matching_selection() -> None:
    """Preserve Stage4 selected-parent order across the Stage5 handoff."""

    cache = AttemptReconstructionCache()
    reconstruction = object()
    cache.put_verification(
        record_id="default/test/sample",
        attempt_index=2,
        selected_image_ids=("2", "1"),
        reconstruction=reconstruction,
    )

    with pytest.raises(RuntimeError, match="selected-image order"):
        cache.take_verification(
            record_id="default/test/sample",
            attempt_index=2,
            selected_image_ids=("1", "2"),
        )
    entry = cache.take_verification(
        record_id="default/test/sample",
        attempt_index=2,
        selected_image_ids=("2", "1"),
    )
    assert entry.reconstruction is reconstruction


def test_attempt_reconstruction_cache_clears_only_one_record() -> None:
    """Release failed record state without disturbing concurrent records."""

    cache = AttemptReconstructionCache()
    for record_id in ("default/test/a", "default/test/b"):
        cache.put(
            record_id=record_id,
            attempt_index=1,
            ordered_image_ids=("1", "2"),
            reconstruction=object(),
        )
        cache.put_verification(
            record_id=record_id,
            attempt_index=1,
            selected_image_ids=("1", "2"),
            reconstruction=object(),
        )

    cache.clear_record("default/test/a")

    with pytest.raises(RuntimeError, match="missing reusable"):
        cache.prepare_retry(
            record_id="default/test/a",
            guide_attempt_index=1,
            attempt_index=2,
        )
    with pytest.raises(RuntimeError, match="missing full-pool reconstruction"):
        cache.take(record_id="default/test/a", attempt_index=1)
    with pytest.raises(RuntimeError, match="missing verification reconstruction"):
        cache.take_verification(
            record_id="default/test/a",
            attempt_index=1,
            selected_image_ids=("1", "2"),
        )
    assert (
        cache.take(
            record_id="default/test/b",
            attempt_index=1,
        ).record_id
        == "default/test/b"
    )
    cache.prepare_retry(
        record_id="default/test/b",
        guide_attempt_index=1,
        attempt_index=2,
    )
    assert (
        cache.take(
            record_id="default/test/b",
            attempt_index=2,
        ).record_id
        == "default/test/b"
    )
    assert (
        cache.take_verification(
            record_id="default/test/b",
            attempt_index=1,
            selected_image_ids=("1", "2"),
        ).record_id
        == "default/test/b"
    )
