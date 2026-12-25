"""Unit tests for plan validation, fake planning, and retry feedback."""

from __future__ import annotations

import json

import pytest
from mesh_agents import seed_manifests
from mesh_contracts import Plan, Step
from mesh_core import (
    BROKEN_PLANS,
    PLAN_FIXTURES,
    FakePlanner,
    PlanError,
    PlanValidationError,
    plan_with_retry,
    validate_plan,
)
from mesh_registry import CapabilityCatalogEntry, CapabilityRegistry

ALLOWED_TASK_TYPES = {"extract", "keyword_lookup", "summarize", "translate"}


def _catalog() -> list[CapabilityCatalogEntry]:
    with CapabilityRegistry() as registry:
        for manifest in seed_manifests():
            registry.register(manifest)
        return registry.catalog()


def test_fake_planner_returns_preset_plan_and_records_call() -> None:
    """FakePlanner returns the plan fixture for a request and records its input."""
    plan = Plan(steps=[Step(id="summary", task_type="summarize", instruction="Hello.")])
    planner = FakePlanner({"request": plan})
    catalog = _catalog()

    candidate = planner.plan("request", catalog)

    assert candidate is plan
    assert len(planner.calls) == 1
    assert planner.calls[0].request == "request"
    assert planner.calls[0].catalog == tuple(catalog)
    assert planner.calls[0].feedback is None


def test_fake_planner_unknown_request_raises_plan_error() -> None:
    """A missing fixture request fails explicitly instead of returning an empty plan."""
    planner = FakePlanner({"known": PLAN_FIXTURES["simple"]})

    with pytest.raises(PlanError, match="no fixture"):
        planner.plan("unknown", [])


def test_plan_with_retry_passes_validation_feedback_to_next_attempt() -> None:
    """A broken first candidate triggers a second planner call with explicit feedback."""
    planner = FakePlanner({"request": [BROKEN_PLANS["cycle"], PLAN_FIXTURES["simple"]]})
    catalog = _catalog()

    plan = plan_with_retry(planner, "request", catalog=catalog, max_attempts=3)

    assert [step.id for step in plan.steps] == ["summary"]
    assert len(planner.calls) == 2
    assert planner.calls[0].feedback is None
    feedback = planner.calls[1].feedback
    assert feedback is not None
    assert "cycle" in feedback


def test_plan_with_retry_exhaustion_raises_plan_error() -> None:
    """Repeated invalid plans stop after max_attempts with the last issues."""
    planner = FakePlanner({"request": BROKEN_PLANS["unknown-task-type"]})
    catalog = _catalog()

    with pytest.raises(PlanError, match="after 3 attempts") as exc_info:
        plan_with_retry(planner, "request", catalog=catalog, max_attempts=3)

    assert "unregistered_task" in str(exc_info.value)
    assert len(planner.calls) == 3
    for call in planner.calls[1:]:
        assert call.feedback is not None
        assert "unregistered_task" in call.feedback


@pytest.mark.parametrize(
    ("fixture_name", "expected_issue"),
    [
        ("cycle", "dependency cycle"),
        ("dangling-dependency", "unknown steps: missing"),
        ("unknown-task-type", "unknown task_type 'unregistered_task'"),
        ("duplicate-ids", "duplicate step ids: dup"),
        ("too-many-steps", "exceeds max_steps=16"),
        ("self-dependency", "must not depend on itself"),
        ("empty", "non-empty 'steps'"),
        ("not-json", "not valid JSON"),
    ],
)
def test_validate_plan_rejects_broken_fixtures(fixture_name: str, expected_issue: str) -> None:
    """Every broken plan fixture fails validation with an actionable issue."""
    with pytest.raises(PlanValidationError) as exc_info:
        validate_plan(BROKEN_PLANS[fixture_name], allowed_task_types=ALLOWED_TASK_TYPES)

    assert exc_info.value.issues
    assert expected_issue in str(exc_info.value)


def test_validate_plan_accepts_json_string_and_plan_instance() -> None:
    """Valid raw JSON and pre-parsed plans both validate and return a Plan."""
    raw = json.dumps(PLAN_FIXTURES["chain"])
    validated_from_json = validate_plan(raw, allowed_task_types=ALLOWED_TASK_TYPES)
    parsed = Plan.model_validate(PLAN_FIXTURES["chain"])
    validated_from_plan = validate_plan(parsed, allowed_task_types=ALLOWED_TASK_TYPES)

    assert validated_from_json == parsed
    assert validated_from_plan is parsed


def test_validate_plan_enforces_custom_step_limit() -> None:
    """A plan exceeding a caller-provided max_steps is rejected."""
    with pytest.raises(PlanValidationError, match="max_steps=2"):
        validate_plan(PLAN_FIXTURES["fan-in"], allowed_task_types=ALLOWED_TASK_TYPES, max_steps=2)


def test_validate_plan_rejects_non_positive_step_limit() -> None:
    """A non-positive max_steps argument is a programming error."""
    with pytest.raises(ValueError, match="max_steps must be positive"):
        validate_plan(PLAN_FIXTURES["simple"], allowed_task_types=ALLOWED_TASK_TYPES, max_steps=0)
