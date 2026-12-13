"""Pre-generation verification and bounded repair for hard-case fusion plans."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.spatial import cKDTree

from data.combine_bev.contracts.fusion_plan import (
    FusionPlanStep,
    HardCaseFusionPlan,
    parse_hard_case_fusion_plan,
    source_lineage_by_image_id,
)
from data.combine_bev.contracts.manifest import CombineBevManifest
from data.combine_bev.engine.vggt_execution import run_vggt_reconstruction
from data.combine_bev.engine.vggt_utils import (
    as_numpy_array,
    background_keep_mask,
    estimate_scene_scale,
    summarize_values,
    vggt_view_colors,
)
from data.combine_bev.provider_identity import provider_identity
from data.pipeline.record import ProcessedRecord
from data.utils.async_cpu import run_cpu_bound, run_io_bound
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef


class PlanVerifierReconstructor(Protocol):
    """VGGT surface required by plan-level source-coverage checks."""

    name: str

    def reconstruct(self, image_sources: Sequence[Path | bytes]) -> object:
        """Reconstruct one ordered source-image subset."""


@dataclass(frozen=True)
class FusionPlanPostVerifierConfig:
    """Configure the accepted one-way incremental-value policy."""

    confidence_percentile: float = 70.0
    distance_threshold_ratio: float = 0.02
    redundant_coverage_threshold: float = 0.95
    max_points_per_view: int = 100_000
    min_points_per_group: int = 100
    mask_white_background: bool = True
    mask_black_background: bool = False

    def __post_init__(self) -> None:
        """Validate finite thresholds and positive point bounds."""

        for name in (
            "confidence_percentile",
            "distance_threshold_ratio",
            "redundant_coverage_threshold",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        if not 0.0 <= self.confidence_percentile <= 100.0:
            raise ValueError("confidence_percentile must be in [0, 100]")
        if not 0.0 < self.distance_threshold_ratio <= 1.0:
            raise ValueError("distance_threshold_ratio must be in (0, 1]")
        if not 0.0 <= self.redundant_coverage_threshold <= 1.0:
            raise ValueError("redundant_coverage_threshold must be in [0, 1]")
        if self.max_points_per_view <= 0:
            raise ValueError("max_points_per_view must be positive")
        if self.min_points_per_group <= 0:
            raise ValueError("min_points_per_group must be positive")
        for name in ("mask_white_background", "mask_black_background"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a boolean")

    def to_dict(self) -> dict[str, object]:
        """Return the fixed operating point selected by the experiment."""

        return {
            "method": "new_source_points_covered_by_recursive_parent_points",
            "confidence_percentile": self.confidence_percentile,
            "distance_threshold_ratio": self.distance_threshold_ratio,
            "redundant_coverage_threshold": self.redundant_coverage_threshold,
            "threshold_comparison": ">=",
            "max_points_per_view": self.max_points_per_view,
            "min_points_per_group": self.min_points_per_group,
            "mask_white_background": self.mask_white_background,
            "mask_black_background": self.mask_black_background,
        }


@dataclass(frozen=True)
class FusionPlanPostVerification:
    """Effective fusion plan plus complete pre-generation diagnostics."""

    effective_plan: HardCaseFusionPlan | None
    diagnostics: Mapping[str, object]
    artifact: ArtifactRef


@dataclass(frozen=True)
class FusionPlanPostVerifier:
    """Reject or repair redundant hard-case steps before Seedream is called."""

    reconstructor: PlanVerifierReconstructor
    artifact_store: LocalArtifactStore
    config: FusionPlanPostVerifierConfig = field(
        default_factory=FusionPlanPostVerifierConfig
    )
    name: str = "combine_bev_fusion_plan_post_verifier"
    version: str = "v1"

    def build_config(self) -> dict[str, object]:
        """Return stable component identity for transform hashing."""

        return {
            "config": self.config.to_dict(),
            "reconstructor": provider_identity(self.reconstructor),
            "artifact_store": self.artifact_store.to_dict(),
            "repair_policy": "only_one_redundant_step_in_exact_three_step_plan",
            "single_step_four_plus_policy": "reject",
        }

    def preflight(self) -> None:
        """Validate the shared VGGT runtime without loading model weights."""

        preflight = getattr(self.reconstructor, "preflight", None)
        if preflight is None:
            return
        if not callable(preflight):
            raise TypeError("reconstructor.preflight must be callable")
        if preflight() is not None:
            raise TypeError("reconstructor.preflight must return None")

    async def verify(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        plan: HardCaseFusionPlan,
    ) -> FusionPlanPostVerification:
        """Apply the accepted redundancy policy and persist its decision."""

        source_ids = tuple(image.image_id for image in manifest.images)
        payloads = _source_payloads(record, manifest)
        cache: dict[tuple[str, ...], object] = {}
        original_steps = len(plan.steps)
        if original_steps == 1:
            effective_plan = None
            diagnostics = _policy_diagnostics(
                decision="reject_record_single_fusion_for_four_plus_sources",
                original_step_count=original_steps,
                effective_step_count=None,
                config=self.config,
            )
        else:
            initial = await self._verify_plan(
                plan,
                source_ids=source_ids,
                source_payloads=payloads,
                reconstruction_cache=cache,
            )
            effective_plan, diagnostics = await self._apply_policy(
                plan,
                initial=initial,
                source_ids=source_ids,
                source_payloads=payloads,
                reconstruction_cache=cache,
            )
        artifact = await run_io_bound(
            self.artifact_store.scoped(record.id).put_json,
            "hard-case-plan-post-verification",
            diagnostics,
            artifact_type=(
                "application/vnd.unified-spatial-reasoning."
                "combine-bev-plan-post-verification+json"
            ),
            metadata={"provider": self.name, "version": self.version},
            task_name="combine_bev.persist_plan_post_verification",
        )
        return FusionPlanPostVerification(
            effective_plan=effective_plan,
            diagnostics=diagnostics,
            artifact=artifact,
        )

    async def _apply_policy(
        self,
        plan: HardCaseFusionPlan,
        *,
        initial: Mapping[str, object],
        source_ids: tuple[str, ...],
        source_payloads: Mapping[str, Path | bytes],
        reconstruction_cache: dict[tuple[str, ...], object],
    ) -> tuple[HardCaseFusionPlan | None, dict[str, object]]:
        """Accept, reject, or collapse one redundant step."""

        original_step_count = len(plan.steps)
        if bool(initial["passed"]):
            return plan, _policy_diagnostics(
                decision="accept_original_plan",
                original_step_count=original_step_count,
                effective_step_count=original_step_count,
                config=self.config,
                initial=initial,
            )
        if original_step_count != 3:
            return None, _policy_diagnostics(
                decision="reject_record_redundant_step_without_repair_budget",
                original_step_count=original_step_count,
                effective_step_count=None,
                config=self.config,
                initial=initial,
            )
        rejected_step_index = _positive_integer(
            initial.get("rejected_step_index"),
            "rejected_step_index",
        )
        repaired_plan, repair = _collapse_redundant_step(
            plan,
            source_image_ids=source_ids,
            redundant_step_index=rejected_step_index,
        )
        if repaired_plan is None:
            return None, _policy_diagnostics(
                decision="reject_record_redundant_step_not_safely_mergeable",
                original_step_count=original_step_count,
                effective_step_count=None,
                config=self.config,
                initial=initial,
                repair=repair,
            )
        if len(repaired_plan.steps) == 1:
            return None, _policy_diagnostics(
                decision="reject_record_repair_degenerated_to_single_fusion",
                original_step_count=original_step_count,
                effective_step_count=1,
                config=self.config,
                initial=initial,
                repair=repair,
            )
        repaired = await self._verify_plan(
            repaired_plan,
            source_ids=source_ids,
            source_payloads=source_payloads,
            reconstruction_cache=reconstruction_cache,
        )
        if not bool(repaired["passed"]):
            return None, _policy_diagnostics(
                decision="reject_record_repaired_plan_still_redundant",
                original_step_count=original_step_count,
                effective_step_count=len(repaired_plan.steps),
                config=self.config,
                initial=initial,
                repaired=repaired,
                repair=repair,
            )
        return repaired_plan, _policy_diagnostics(
            decision="accept_repaired_two_step_plan",
            original_step_count=original_step_count,
            effective_step_count=len(repaired_plan.steps),
            config=self.config,
            initial=initial,
            repaired=repaired,
            repair=repair,
        )

    async def _verify_plan(
        self,
        plan: HardCaseFusionPlan,
        *,
        source_ids: tuple[str, ...],
        source_payloads: Mapping[str, Path | bytes],
        reconstruction_cache: dict[tuple[str, ...], object],
    ) -> dict[str, object]:
        """Check direct-new source coverage for each incremental fusion step."""

        lineage = source_lineage_by_image_id(plan, source_image_ids=source_ids)
        source_set = set(source_ids)
        diagnostics: list[dict[str, object]] = []
        vggt_calls = 0
        rejected_step_index: int | None = None
        for step in plan.steps:
            selected_source_ids = lineage[step.output_image_id]
            fusion_inputs = tuple(
                image_id
                for image_id in step.input_image_ids
                if image_id not in source_set
            )
            history_source_set = {
                source_id
                for image_id in fusion_inputs
                for source_id in lineage[image_id]
            }
            new_source_ids = tuple(
                image_id
                for image_id in step.input_image_ids
                if image_id in source_set and image_id not in history_source_set
            )
            history_source_ids = tuple(
                image_id
                for image_id in selected_source_ids
                if image_id in history_source_set
            )
            if not new_source_ids or not history_source_ids:
                diagnostics.append(
                    _not_applicable_step(
                        step,
                        new_source_ids=new_source_ids,
                        history_source_ids=history_source_ids,
                    )
                )
                continue
            reconstruction = reconstruction_cache.get(selected_source_ids)
            reused = reconstruction is not None
            if reconstruction is None:
                reconstruction = await run_vggt_reconstruction(
                    self.reconstructor,
                    tuple(
                        source_payloads[image_id] for image_id in selected_source_ids
                    ),
                )
                reconstruction_cache[selected_source_ids] = reconstruction
                vggt_calls += 1
            step_diagnostics = await run_cpu_bound(
                _evaluate_step,
                reconstruction,
                step=step,
                selected_source_ids=selected_source_ids,
                new_source_ids=new_source_ids,
                history_source_ids=history_source_ids,
                reconstruction_reused=reused,
                config=self.config,
                task_name="combine_bev.verify_fusion_plan_incremental_value",
            )
            diagnostics.append(step_diagnostics)
            if bool(step_diagnostics["rejected"]):
                rejected_step_index = step.step_index
                break
        return {
            "schema_version": "combine_bev/fusion_plan_post_verifier/v1",
            "passed": rejected_step_index is None,
            "decision": (
                "accept_plan"
                if rejected_step_index is None
                else "reject_record_redundant_fusion_step"
            ),
            "rejected_step_index": rejected_step_index,
            "checked_step_count": sum(
                item.get("status") == "checked" for item in diagnostics
            ),
            "evaluated_step_count": len(diagnostics),
            "vggt_reconstruction_call_count": vggt_calls,
            "config": self.config.to_dict(),
            "steps": diagnostics,
        }


def _evaluate_step(
    reconstruction: object,
    *,
    step: FusionPlanStep,
    selected_source_ids: tuple[str, ...],
    new_source_ids: tuple[str, ...],
    history_source_ids: tuple[str, ...],
    reconstruction_reused: bool,
    config: FusionPlanPostVerifierConfig,
) -> dict[str, object]:
    """Compute one aggregate one-way point-coverage decision."""

    points_by_id: dict[str, np.ndarray] = {}
    extraction_by_id: dict[str, dict[str, object]] = {}
    for view_index, image_id in enumerate(selected_source_ids):
        points, extraction = _extract_view_points(
            reconstruction,
            view_index=view_index,
            config=config,
        )
        points_by_id[image_id] = points
        extraction_by_id[image_id] = extraction
    new_points = _concatenate_points(points_by_id, new_source_ids)
    history_points = _concatenate_points(points_by_id, history_source_ids)
    scene_points = _concatenate_nonempty((new_points, history_points))
    scene_scale = estimate_scene_scale(scene_points)
    distance_threshold = scene_scale * config.distance_threshold_ratio
    sufficient = (
        new_points.shape[0] >= config.min_points_per_group
        and history_points.shape[0] >= config.min_points_per_group
    )
    if sufficient:
        tree = cKDTree(history_points)
        distances, _ = tree.query(new_points, k=1)
        distance_array = np.asarray(distances, dtype=np.float32)
        coverage = float(np.mean(distance_array <= distance_threshold))
        rejected = coverage >= config.redundant_coverage_threshold
        status = "checked"
        nearest_summary = summarize_values(distance_array)
    else:
        coverage = None
        rejected = False
        status = "insufficient_points"
        nearest_summary = {"count": 0}
    return {
        "step_index": step.step_index,
        "input_image_ids": list(step.input_image_ids),
        "output_image_id": step.output_image_id,
        "selected_source_image_ids": list(selected_source_ids),
        "new_source_image_ids": list(new_source_ids),
        "recursive_parent_source_image_ids": list(history_source_ids),
        "status": status,
        "reconstruction_reused": reconstruction_reused,
        "new_point_count": int(new_points.shape[0]),
        "recursive_parent_point_count": int(history_points.shape[0]),
        "scene_scale": float(scene_scale),
        "distance_threshold": float(distance_threshold),
        "new_points_covered_by_recursive_parents": coverage,
        "redundant_coverage_threshold": config.redundant_coverage_threshold,
        "nearest_recursive_parent_distance": nearest_summary,
        "view_extraction": extraction_by_id,
        "rejected": rejected,
    }


def _extract_view_points(
    reconstruction: object,
    *,
    view_index: int,
    config: FusionPlanPostVerifierConfig,
) -> tuple[np.ndarray, dict[str, object]]:
    """Extract a deterministic confidence/background-filtered point subset."""

    world_points = as_numpy_array(
        getattr(reconstruction, "world_points"),
        dtype=np.float32,
    )
    confidence = as_numpy_array(
        getattr(reconstruction, "world_points_conf"),
        dtype=np.float32,
    )
    if world_points.ndim != 4 or world_points.shape[-1] != 3:
        raise ValueError("world_points must have shape [views, height, width, 3]")
    if confidence.shape != world_points.shape[:-1]:
        raise ValueError("world_points_conf must match world_points spatial shape")
    colors = vggt_view_colors(reconstruction.image_tensor, view_index)
    points = world_points[view_index].reshape(-1, 3)
    values = confidence[view_index].reshape(-1)
    flat_colors = colors.reshape(-1, 3)
    keep = np.isfinite(points).all(axis=1)
    keep &= np.isfinite(values) & (values > 1e-5)
    keep &= background_keep_mask(
        flat_colors,
        mask_white_background=config.mask_white_background,
        mask_black_background=config.mask_black_background,
    )
    valid_count = int(np.count_nonzero(keep))
    threshold = 0.0
    if valid_count > 0 and config.confidence_percentile > 0.0:
        threshold = float(np.percentile(values[keep], config.confidence_percentile))
        keep &= values >= threshold
    filtered = points[keep].astype(np.float32, copy=False)
    before_cap = int(filtered.shape[0])
    if before_cap > config.max_points_per_view:
        indices = np.linspace(
            0,
            before_cap - 1,
            num=config.max_points_per_view,
            dtype=np.int64,
        )
        filtered = filtered[indices]
    return filtered, {
        "valid_foreground_point_count": valid_count,
        "confidence_threshold": threshold,
        "point_count_before_cap": before_cap,
        "point_count": int(filtered.shape[0]),
    }


def _collapse_redundant_step(
    plan: HardCaseFusionPlan,
    *,
    source_image_ids: tuple[str, ...],
    redundant_step_index: int,
) -> tuple[HardCaseFusionPlan | None, dict[str, object]]:
    """Fold one redundant step into its immediately preceding producer."""

    steps = [step.to_dict() for step in plan.steps]
    redundant_offset = redundant_step_index - 1
    producer_offset = redundant_offset - 1
    if producer_offset < 0 or redundant_offset >= len(steps):
        return None, {
            "status": "not_mergeable",
            "reason": "redundant step has no immediately preceding producer",
            "redundant_step_index": redundant_step_index,
        }
    producer = steps[producer_offset]
    redundant = steps[redundant_offset]
    producer_output = str(producer["output_image_id"])
    redundant_output = str(redundant["output_image_id"])
    redundant_inputs = tuple(str(value) for value in redundant["input_image_ids"])
    if producer_output not in redundant_inputs:
        return None, {
            "status": "not_mergeable",
            "reason": "redundant step does not consume the immediately prior output",
            "redundant_step_index": redundant_step_index,
        }
    producer_inputs = tuple(str(value) for value in producer["input_image_ids"])
    merged_inputs = tuple(
        dict.fromkeys(
            (
                *producer_inputs,
                *(value for value in redundant_inputs if value != producer_output),
            )
        )
    )
    if len(merged_inputs) not in {2, 3, 4}:
        return None, {
            "status": "not_mergeable",
            "reason": "merged step violates the two-to-four input contract",
            "merged_input_image_ids": list(merged_inputs),
        }
    producer["input_image_ids"] = list(merged_inputs)
    producer["reason_summary"] = (
        f"{producer['reason_summary']} Post-verifier folded redundant step "
        f"{redundant_step_index} into this step."
    )
    surviving = steps[:redundant_offset] + steps[redundant_offset + 1 :]
    for downstream in surviving[producer_offset + 1 :]:
        inputs = tuple(str(value) for value in downstream["input_image_ids"])
        rewritten = tuple(
            producer_output if value == redundant_output else value for value in inputs
        )
        if len(rewritten) != len(set(rewritten)):
            return None, {
                "status": "not_mergeable",
                "reason": "downstream alias replacement duplicates one input",
            }
        downstream["input_image_ids"] = list(rewritten)
    normalized = _renumber_steps(surviving, source_image_ids=source_image_ids)
    candidate = {
        "fusion_plan": normalized,
        "final_image_id": normalized[-1]["output_image_id"],
        "plan_summary": (
            f"{plan.plan_summary} Post-verifier merged redundant step "
            f"{redundant_step_index}."
        ),
    }
    parsed = parse_hard_case_fusion_plan(
        candidate,
        source_image_ids=source_image_ids,
        max_plan_steps=len(normalized),
    )
    return parsed, {
        "status": "merged",
        "redundant_step_index": redundant_step_index,
        "removed_output_image_id": redundant_output,
        "merged_input_image_ids_before_renumber": list(merged_inputs),
        "effective_compact_order": parsed.to_dict()["compact_order"],
    }


def _renumber_steps(
    steps: Sequence[Mapping[str, object]],
    *,
    source_image_ids: Sequence[str],
) -> list[dict[str, object]]:
    """Renumber surviving outputs and rewrite dependencies canonically."""

    next_output = max(int(image_id) for image_id in source_image_ids) + 1
    source_set = set(source_image_ids)
    output_mapping: dict[str, str] = {}
    normalized: list[dict[str, object]] = []
    for offset, step in enumerate(steps):
        inputs: list[str] = []
        for value in step["input_image_ids"]:
            image_id = str(value)
            if image_id in source_set:
                inputs.append(image_id)
            else:
                inputs.append(output_mapping[image_id])
        old_output = str(step["output_image_id"])
        new_output = str(next_output + offset)
        output_mapping[old_output] = new_output
        normalized.append(
            {
                "step_index": offset + 1,
                "input_image_ids": inputs,
                "output_image_id": new_output,
                "reason_summary": str(step["reason_summary"]),
            }
        )
    return normalized


def _policy_diagnostics(
    *,
    decision: str,
    original_step_count: int,
    effective_step_count: int | None,
    config: FusionPlanPostVerifierConfig,
    initial: Mapping[str, object] | None = None,
    repaired: Mapping[str, object] | None = None,
    repair: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build one complete portable policy result."""

    return {
        "schema_version": "combine_bev/fusion_plan_post_policy/v1",
        "passed": decision.startswith("accept_"),
        "decision": decision,
        "original_step_count": original_step_count,
        "effective_step_count": effective_step_count,
        "repair_applied": repair is not None and repair.get("status") == "merged",
        "repair": repair,
        "initial_verification": initial,
        "repaired_verification": repaired,
        "config": config.to_dict(),
    }


def _not_applicable_step(
    step: FusionPlanStep,
    *,
    new_source_ids: tuple[str, ...],
    history_source_ids: tuple[str, ...],
) -> dict[str, object]:
    """Describe a first-stage or fusion-only step with no value comparison."""

    return {
        "step_index": step.step_index,
        "input_image_ids": list(step.input_image_ids),
        "output_image_id": step.output_image_id,
        "new_source_image_ids": list(new_source_ids),
        "recursive_parent_source_image_ids": list(history_source_ids),
        "status": "not_applicable",
        "reason": "requires direct-new sources and recursive fusion parents",
        "rejected": False,
    }


def _source_payloads(
    record: ProcessedRecord,
    manifest: CombineBevManifest,
) -> dict[str, Path | bytes]:
    """Resolve every ordered source image to a VGGT-readable payload."""

    media_by_id = {media.media_id: media for media in record.media}
    payloads: dict[str, Path | bytes] = {}
    for image in manifest.images:
        media = media_by_id.get(image.media_id)
        if media is None or not isinstance(media.payload, Path | bytes):
            raise TypeError(f"source payload is missing or invalid: {image.image_id}")
        payloads[image.image_id] = media.payload
    return payloads


def _concatenate_points(
    points_by_id: Mapping[str, np.ndarray],
    image_ids: Sequence[str],
) -> np.ndarray:
    """Concatenate selected per-view points in stable source order."""

    return _concatenate_nonempty(
        tuple(points_by_id[image_id] for image_id in image_ids)
    )


def _concatenate_nonempty(values: Sequence[np.ndarray]) -> np.ndarray:
    """Concatenate non-empty XYZ arrays or return one typed empty array."""

    nonempty = tuple(value for value in values if value.shape[0] > 0)
    if not nonempty:
        return np.empty((0, 3), dtype=np.float32)
    return np.concatenate(nonempty, axis=0).astype(np.float32, copy=False)


def _positive_integer(value: object, name: str) -> int:
    """Read one positive integer without accepting booleans."""

    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value
