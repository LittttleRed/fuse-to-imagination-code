"""Complete fusion-plan contracts for hard-case Combine-BEV records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from data.utils.path import validate_path_segment


INPUTS_PER_FUSION_STEP: tuple[int, ...] = (2, 3, 4)


@dataclass(frozen=True)
class FusionPlanStep:
    """One executable node in a complete virtual fusion tree."""

    step_index: int
    input_image_ids: tuple[str, ...]
    output_image_id: str
    reason_summary: str

    def __post_init__(self) -> None:
        """Validate the normalized step contract."""

        if type(self.step_index) is not int or self.step_index <= 0:
            raise ValueError("step_index must be a positive integer")
        _validate_image_ids(self.input_image_ids, "input_image_ids")
        if len(self.input_image_ids) not in INPUTS_PER_FUSION_STEP:
            raise ValueError("fusion steps must select between two and four images")
        validate_path_segment(self.output_image_id, "output_image_id")
        if not self.output_image_id.isdecimal() or int(self.output_image_id) <= 0:
            raise ValueError("output_image_id must be a positive integer image ID")
        if not self.reason_summary.strip():
            raise ValueError("reason_summary must not be empty")

    def to_dict(self) -> dict[str, object]:
        """Return the canonical JSON representation."""

        return {
            "step_index": self.step_index,
            "input_image_ids": list(self.input_image_ids),
            "output_image_id": self.output_image_id,
            "reason_summary": self.reason_summary,
        }


@dataclass(frozen=True)
class HardCaseFusionPlan:
    """A complete, executable fusion tree returned by the hard-case planner."""

    steps: tuple[FusionPlanStep, ...]
    final_image_id: str
    plan_summary: str
    final_source_image_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate the normalized complete-plan contract."""

        if not self.steps:
            raise ValueError("steps must not be empty")
        if self.final_image_id != self.steps[-1].output_image_id:
            raise ValueError("final_image_id must equal the final step output")
        if not self.plan_summary.strip():
            raise ValueError("plan_summary must not be empty")
        _validate_image_ids(self.final_source_image_ids, "final_source_image_ids")

    def to_dict(self) -> dict[str, object]:
        """Return the canonical plan and compact execution order."""

        return {
            "fusion_plan": [step.to_dict() for step in self.steps],
            "final_image_id": self.final_image_id,
            "plan_summary": self.plan_summary,
            "final_source_image_ids": list(self.final_source_image_ids),
            "compact_order": [
                f"{','.join(step.input_image_ids)}->{step.output_image_id}"
                for step in self.steps
            ],
        }


def parse_hard_case_fusion_plan(
    payload: Mapping[str, object],
    *,
    source_image_ids: Sequence[str],
    max_plan_steps: int,
) -> HardCaseFusionPlan:
    """Validate one complete acyclic plan against its original source pool."""

    if type(max_plan_steps) is not int or max_plan_steps <= 0:
        raise ValueError("max_plan_steps must be a positive integer")
    expected_fields = {"fusion_plan", "final_image_id", "plan_summary"}
    unexpected = sorted(set(payload) - expected_fields)
    missing = sorted(expected_fields - set(payload))
    if unexpected or missing:
        raise ValueError(
            f"top-level fields differ: missing={missing}, unexpected={unexpected}"
        )

    source_ids = _image_ids(source_image_ids, "source_image_ids")
    source_numbers = tuple(int(value) for value in source_ids)
    raw_steps = payload.get("fusion_plan")
    if not isinstance(raw_steps, Sequence) or isinstance(
        raw_steps, str | bytes | bytearray
    ):
        raise TypeError("fusion_plan must be a JSON array")
    if not raw_steps:
        raise ValueError("fusion_plan must contain at least one step")
    if len(raw_steps) > max_plan_steps:
        raise ValueError(f"fusion_plan exceeds max_plan_steps={max_plan_steps}")

    active_ids = set(source_ids)
    lineages: dict[str, tuple[str, ...]] = {
        image_id: (image_id,) for image_id in source_ids
    }
    generated_ids: list[str] = []
    consumed_generated_ids: set[str] = set()
    steps: list[FusionPlanStep] = []
    generated_start = max(source_numbers) + 1
    for offset, raw_step in enumerate(raw_steps):
        if not isinstance(raw_step, Mapping):
            raise TypeError(f"fusion_plan[{offset}] must be a JSON object")
        expected_step_fields = {
            "step_index",
            "input_image_ids",
            "output_image_id",
            "reason_summary",
        }
        unexpected_step = sorted(set(raw_step) - expected_step_fields)
        missing_step = sorted(expected_step_fields - set(raw_step))
        if unexpected_step or missing_step:
            raise ValueError(
                f"fusion_plan[{offset}] fields differ: missing={missing_step}, "
                f"unexpected={unexpected_step}"
            )

        step_index = offset + 1
        if _positive_integer(raw_step.get("step_index"), "step_index") != step_index:
            raise ValueError(f"fusion_plan[{offset}].step_index must be {step_index}")
        input_ids = _image_ids(
            _required_sequence(raw_step, "input_image_ids"),
            f"fusion_plan[{offset}].input_image_ids",
        )
        if len(input_ids) not in INPUTS_PER_FUSION_STEP:
            raise ValueError(
                f"fusion_plan[{offset}] must select between two and four images"
            )
        unavailable = sorted(set(input_ids) - active_ids)
        if unavailable:
            raise ValueError(
                f"fusion_plan[{offset}] references unavailable IDs: {unavailable}"
            )

        expected_output_id = str(generated_start + offset)
        output_id = _image_id(raw_step.get("output_image_id"), "output_image_id")
        if output_id != expected_output_id:
            raise ValueError(
                f"fusion_plan[{offset}].output_image_id must be {expected_output_id!r}"
            )
        reason_summary = _required_string(raw_step, "reason_summary")
        lineage_members = {
            source_id for input_id in input_ids for source_id in lineages[input_id]
        }
        lineages[output_id] = tuple(
            source_id for source_id in source_ids if source_id in lineage_members
        )
        consumed_generated_ids.update(
            image_id for image_id in input_ids if image_id in generated_ids
        )
        active_ids.add(output_id)
        generated_ids.append(output_id)
        steps.append(
            FusionPlanStep(
                step_index=step_index,
                input_image_ids=input_ids,
                output_image_id=output_id,
                reason_summary=reason_summary,
            )
        )

    final_image_id = _image_id(payload.get("final_image_id"), "final_image_id")
    if final_image_id != generated_ids[-1]:
        raise ValueError("final_image_id must equal the final step output_image_id")
    dead_intermediates = sorted(
        set(generated_ids[:-1]) - consumed_generated_ids,
        key=int,
    )
    if dead_intermediates:
        raise ValueError(
            f"non-final generated images are not consumed: {dead_intermediates}"
        )
    return HardCaseFusionPlan(
        steps=tuple(steps),
        final_image_id=final_image_id,
        plan_summary=_required_string(payload, "plan_summary"),
        final_source_image_ids=lineages[final_image_id],
    )


def source_lineage_by_image_id(
    plan: HardCaseFusionPlan,
    *,
    source_image_ids: Sequence[str],
) -> dict[str, tuple[str, ...]]:
    """Expand every virtual fusion output into ordered original source IDs."""

    source_ids = _image_ids(source_image_ids, "source_image_ids")
    lineage: dict[str, tuple[str, ...]] = {
        image_id: (image_id,) for image_id in source_ids
    }
    for step in plan.steps:
        members = {
            source_id
            for input_id in step.input_image_ids
            for source_id in lineage[input_id]
        }
        lineage[step.output_image_id] = tuple(
            source_id for source_id in source_ids if source_id in members
        )
    return lineage


def _required_sequence(
    payload: Mapping[str, object],
    key: str,
) -> Sequence[object]:
    """Read one required JSON array field."""

    value = payload.get(key)
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise TypeError(f"{key} must be a JSON array")
    return value


def _image_ids(values: Sequence[object], name: str) -> tuple[str, ...]:
    """Normalize one non-empty sequence of unique positive image IDs."""

    image_ids = tuple(_image_id(value, name) for value in values)
    _validate_image_ids(image_ids, name)
    return image_ids


def _validate_image_ids(values: Sequence[str], name: str) -> None:
    """Validate non-empty unique positive numeric image IDs."""

    if not values:
        raise ValueError(f"{name} must not be empty")
    if len(values) != len(set(values)):
        raise ValueError(f"{name} must contain unique image IDs")
    for value in values:
        validate_path_segment(value, name)
        if not value.isdecimal() or int(value) <= 0:
            raise ValueError(f"{name} must contain positive integer image IDs")


def _image_id(value: object, name: str) -> str:
    """Normalize one positive integer image ID from string or number form."""

    if type(value) is int:
        number = value
    elif isinstance(value, str) and value.isdigit():
        number = int(value)
    else:
        raise TypeError(f"{name} must be a positive integer image ID")
    if number <= 0:
        raise ValueError(f"{name} must be a positive integer image ID")
    return str(number)


def _positive_integer(value: object, name: str) -> int:
    """Normalize one positive integer without accepting booleans."""

    if type(value) is int:
        number = value
    elif isinstance(value, str) and value.isdigit():
        number = int(value)
    else:
        raise TypeError(f"{name} must be a positive integer")
    if number <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return number


def _required_string(payload: Mapping[str, object], key: str) -> str:
    """Read one required non-empty string field."""

    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()
