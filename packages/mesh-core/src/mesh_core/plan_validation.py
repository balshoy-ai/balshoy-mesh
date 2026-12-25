"""Validation of plan graphs against registry capabilities."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from mesh_contracts import Plan, Step
from pydantic import ValidationError

from mesh_core.errors import PlanValidationError

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

DEFAULT_MAX_PLAN_STEPS = 16

type PlanInput = Plan | Mapping[str, Any] | str


def validate_plan(
    plan: PlanInput,
    *,
    allowed_task_types: Collection[str],
    max_steps: int = DEFAULT_MAX_PLAN_STEPS,
) -> Plan:
    """Validate a raw or parsed plan against contract and registry limits.

    Args:
        plan: Plan instance, mapping, or JSON object text.
        allowed_task_types: Task types known to the registry.
        max_steps: Maximum number of steps allowed in one plan.

    Returns:
        The validated Plan instance.

    Raises:
        PlanValidationError: If any structural or capability issue is found.
        ValueError: If max_steps is not positive.
    """
    if max_steps < 1:
        msg = "max_steps must be positive"
        raise ValueError(msg)

    if isinstance(plan, Plan):
        steps = list(plan.steps)
    else:
        steps, parse_issues = _parse_steps(plan)
        if parse_issues:
            raise PlanValidationError(parse_issues)

    issues = [
        *_graph_issues(steps),
        *_task_type_issues(steps, allowed_task_types),
        *_size_issues(steps, max_steps),
    ]
    if issues:
        raise PlanValidationError(issues)
    if isinstance(plan, Plan):
        return plan
    return Plan(steps=steps)


def _parse_steps(plan: Mapping[str, Any] | str) -> tuple[list[Step], list[str]]:
    raw, decode_issues = _decode_plan(plan)
    if raw is None:
        return [], decode_issues
    raw_steps = raw.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        return [], ["plan must contain a non-empty 'steps' list"]
    return _parse_step_list(raw_steps)


def _decode_plan(plan: Mapping[str, Any] | str) -> tuple[Mapping[str, Any] | None, list[str]]:
    raw: object = plan
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            return None, [f"plan is not valid JSON: {exc.msg}"]
    if not isinstance(raw, Mapping):
        return None, ["plan must be a mapping or JSON object"]
    return raw, []


def _parse_step_list(raw_steps: list[Any]) -> tuple[list[Step], list[str]]:
    steps: list[Step] = []
    issues: list[str] = []
    for index, raw_step in enumerate(raw_steps):
        if not isinstance(raw_step, Mapping):
            issues.append(f"step at index {index} must be a mapping")
            continue
        try:
            steps.append(Step.model_validate(raw_step))
        except ValidationError as exc:
            issues.append(f"invalid step at index {index}: {_format_validation_error(exc)}")
    return steps, issues


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors():
        location = ".".join(str(loc_part) for loc_part in error["loc"])
        prefix = f"{location}: " if location else ""
        parts.append(f"{prefix}{error['msg']}")
    return "; ".join(parts) if parts else str(exc)


def _graph_issues(steps: Sequence[Step]) -> list[str]:
    duplicate_issues = _duplicate_id_issues(steps)
    if duplicate_issues:
        return duplicate_issues
    dependency_issues = _dependency_issues(steps)
    if dependency_issues:
        return dependency_issues
    return _cycle_issues(steps)


def _duplicate_id_issues(steps: Sequence[Step]) -> list[str]:
    ids = [step.id for step in steps]
    duplicates = sorted({step_id for step_id in ids if ids.count(step_id) > 1})
    if duplicates:
        return [f"duplicate step ids: {', '.join(duplicates)}"]
    return []


def _dependency_issues(steps: Sequence[Step]) -> list[str]:
    known = {step.id for step in steps}
    issues: list[str] = []
    for step in steps:
        missing = [dep for dep in step.depends_on if dep not in known]
        if missing:
            issues.append(f"step {step.id!r} depends on unknown steps: {', '.join(missing)}")
    return issues


def _cycle_issues(steps: Sequence[Step]) -> list[str]:
    ids = [step.id for step in steps]
    indegree = dict.fromkeys(ids, 0)
    dependents: dict[str, list[str]] = {step_id: [] for step_id in ids}
    for step in steps:
        for dep in step.depends_on:
            dependents[dep].append(step.id)
            indegree[step.id] += 1

    ready = deque(step_id for step_id in ids if indegree[step_id] == 0)
    while ready:
        node = ready.popleft()
        for child in dependents[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)

    cycle_nodes = sorted(step_id for step_id in ids if indegree[step_id] > 0)
    if cycle_nodes:
        return [f"plan contains a dependency cycle involving: {', '.join(cycle_nodes)}"]
    return []


def _task_type_issues(steps: Sequence[Step], allowed_task_types: Collection[str]) -> list[str]:
    allowed = set(allowed_task_types)
    return [
        f"step {step.id!r} uses unknown task_type {step.task_type!r}" for step in steps if step.task_type not in allowed
    ]


def _size_issues(steps: Sequence[Step], max_steps: int) -> list[str]:
    if len(steps) > max_steps:
        return [f"plan has {len(steps)} steps which exceeds max_steps={max_steps}"]
    return []


__all__ = ["DEFAULT_MAX_PLAN_STEPS", "PlanInput", "validate_plan"]
