"""Bounded in-memory handoff for selection- and attempt-scoped VGGT state."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CachedPoolReconstruction:
    """One Stage3 full-pool reconstruction retained until Stage4 verification."""

    record_id: str
    attempt_index: int
    ordered_image_ids: tuple[str, ...]
    reconstruction: object

    def __post_init__(self) -> None:
        """Validate the cache identity and ordered pool coverage."""

        if not self.record_id:
            raise ValueError("record_id must not be empty")
        if self.attempt_index <= 0:
            raise ValueError("attempt_index must be positive")
        if len(self.ordered_image_ids) < 2:
            raise ValueError("cached pool reconstruction requires at least two images")
        if any(not image_id for image_id in self.ordered_image_ids):
            raise ValueError("cached pool image ids must not be empty")
        if len(self.ordered_image_ids) != len(set(self.ordered_image_ids)):
            raise ValueError("cached pool image ids must be unique")
        if self.reconstruction is None:
            raise ValueError("cached reconstruction must not be None")


@dataclass(frozen=True)
class CachedVerificationReconstruction:
    """One Stage4 parent-helper reconstruction retained for Stage5."""

    record_id: str
    attempt_index: int
    selected_image_ids: tuple[str, ...]
    reconstruction: object

    def __post_init__(self) -> None:
        """Validate attempt identity and selected-parent ordering."""

        if not self.record_id:
            raise ValueError("record_id must not be empty")
        if self.attempt_index <= 0:
            raise ValueError("attempt_index must be positive")
        if len(self.selected_image_ids) < 2:
            raise ValueError("verification reconstruction requires two parents")
        if any(not image_id for image_id in self.selected_image_ids):
            raise ValueError("selected image ids must not be empty")
        if len(self.selected_image_ids) != len(set(self.selected_image_ids)):
            raise ValueError("selected image ids must be unique")
        if self.reconstruction is None:
            raise ValueError("cached reconstruction must not be None")


class AttemptReconstructionCache:
    """Store bounded Stage3 and Stage4 VGGT handoffs across selection retries."""

    def __init__(self) -> None:
        """Create an empty record-scoped cache."""

        self._entries: dict[tuple[str, int], CachedPoolReconstruction] = {}
        self._selection_templates: dict[tuple[str, int], CachedPoolReconstruction] = {}
        self._selection_attempts: dict[tuple[str, int], set[int]] = {}
        self._verification_entries: dict[
            tuple[str, int], CachedVerificationReconstruction
        ] = {}

    def put(
        self,
        *,
        record_id: str,
        attempt_index: int,
        ordered_image_ids: tuple[str, ...],
        reconstruction: object,
    ) -> None:
        """Retain one completed Stage3 reconstruction for Stage4."""

        entry = CachedPoolReconstruction(
            record_id=record_id,
            attempt_index=attempt_index,
            ordered_image_ids=tuple(ordered_image_ids),
            reconstruction=reconstruction,
        )
        key = (entry.record_id, entry.attempt_index)
        if key in self._entries or key in self._selection_templates:
            raise RuntimeError(
                "duplicate full-pool reconstruction cache entry for "
                f"{record_id} attempt {attempt_index}"
            )
        self._entries[key] = entry
        self._selection_templates[key] = entry
        self._selection_attempts[key] = {attempt_index}

    def prepare_retry(
        self,
        *,
        record_id: str,
        guide_attempt_index: int,
        attempt_index: int,
    ) -> None:
        """Make one selection reconstruction available to a later retry."""

        selection_key = (record_id, guide_attempt_index)
        template = self._selection_templates.get(selection_key)
        if template is None:
            raise RuntimeError(
                "missing reusable full-pool reconstruction cache entry for "
                f"{record_id} guide attempt {guide_attempt_index}"
            )
        attempt_indices = self._selection_attempts[selection_key]
        target_key = (record_id, attempt_index)
        if attempt_index in attempt_indices or target_key in self._entries:
            raise RuntimeError(
                "duplicate full-pool reconstruction retry entry for "
                f"{record_id} attempt {attempt_index}"
            )
        self._entries[target_key] = CachedPoolReconstruction(
            record_id=record_id,
            attempt_index=attempt_index,
            ordered_image_ids=template.ordered_image_ids,
            reconstruction=template.reconstruction,
        )
        attempt_indices.add(attempt_index)

    def release_selection(
        self,
        *,
        record_id: str,
        guide_attempt_index: int,
    ) -> None:
        """Release a reusable Stage3 template and all unconsumed retry entries."""

        selection_key = (record_id, guide_attempt_index)
        self._selection_templates.pop(selection_key, None)
        attempt_indices = self._selection_attempts.pop(selection_key, set())
        for attempt_index in attempt_indices:
            self._entries.pop((record_id, attempt_index), None)

    def take(self, *, record_id: str, attempt_index: int) -> CachedPoolReconstruction:
        """Remove and return the Stage3 reconstruction for one attempt."""

        key = (record_id, attempt_index)
        try:
            return self._entries.pop(key)
        except KeyError as error:
            raise RuntimeError(
                "missing full-pool reconstruction cache entry for "
                f"{record_id} attempt {attempt_index}"
            ) from error

    def peek(self, *, record_id: str, attempt_index: int) -> CachedPoolReconstruction:
        """Return one Stage3 reconstruction without consuming the verifier handoff."""

        key = (record_id, attempt_index)
        try:
            return self._entries[key]
        except KeyError as error:
            raise RuntimeError(
                "missing full-pool reconstruction cache entry for "
                f"{record_id} attempt {attempt_index}"
            ) from error

    def find(
        self,
        *,
        record_id: str,
        attempt_index: int,
    ) -> CachedPoolReconstruction | None:
        """Return one cached reconstruction when it has already been prepared."""

        return self._entries.get((record_id, attempt_index))

    def discard(self, *, record_id: str, attempt_index: int) -> None:
        """Release one attempt entry when Stage4 rejects before overlap."""

        self._entries.pop((record_id, attempt_index), None)

    def put_verification(
        self,
        *,
        record_id: str,
        attempt_index: int,
        selected_image_ids: tuple[str, ...],
        reconstruction: object,
    ) -> None:
        """Retain one completed Stage4 reconstruction for Stage5."""

        entry = CachedVerificationReconstruction(
            record_id=record_id,
            attempt_index=attempt_index,
            selected_image_ids=tuple(selected_image_ids),
            reconstruction=reconstruction,
        )
        key = (entry.record_id, entry.attempt_index)
        if key in self._verification_entries:
            raise RuntimeError(
                "duplicate verification reconstruction cache entry for "
                f"{record_id} attempt {attempt_index}"
            )
        self._verification_entries[key] = entry

    def take_verification(
        self,
        *,
        record_id: str,
        attempt_index: int,
        selected_image_ids: tuple[str, ...],
    ) -> CachedVerificationReconstruction:
        """Remove and return a Stage4 reconstruction for the same selection."""

        key = (record_id, attempt_index)
        entry = self._verification_entries.get(key)
        if entry is None:
            raise RuntimeError(
                "missing verification reconstruction cache entry for "
                f"{record_id} attempt {attempt_index}"
            )
        if entry.selected_image_ids != tuple(selected_image_ids):
            raise RuntimeError(
                "verification reconstruction selected-image order does not match"
            )
        del self._verification_entries[key]
        return entry

    def discard_verification(self, *, record_id: str, attempt_index: int) -> None:
        """Release Stage4 reconstruction when Stage5 has no usable objects."""

        self._verification_entries.pop((record_id, attempt_index), None)

    def clear_record(self, record_id: str) -> None:
        """Release every remaining reconstruction for one completed record."""

        for entries in (
            self._entries,
            self._selection_templates,
            self._selection_attempts,
            self._verification_entries,
        ):
            keys = [key for key in entries if key[0] == record_id]
            for key in keys:
                del entries[key]

    def to_dict(self) -> dict[str, object]:
        """Return the non-persistent cache policy for build metadata."""

        return {
            "type": "selection_and_attempt_scoped_memory",
            "retention": [
                "stage3_selection_template_until_retry_completion",
                "stage3_attempt_until_stage4",
                "stage4_attempt_until_stage5",
            ],
            "persistent": False,
        }
