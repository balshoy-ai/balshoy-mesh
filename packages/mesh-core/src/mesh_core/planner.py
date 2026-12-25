"""Planner contract, fixture-driven fake planner, and validation retry loop."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from mesh_contracts import Plan

from mesh_core.errors import PlanError, PlanValidationError
from mesh_core.plan_validation import DEFAULT_MAX_PLAN_STEPS, validate_plan
from mesh_core.planner_fixtures import PLAN_FIXTURES

if TYPE_CHECKING:
    from mesh_registry import CapabilityCatalogEntry

type PlanOutput = Plan | Mapping[str, Any] | str
type PlanFixture = PlanOutput | Sequence[PlanOutput]


@runtime_checkable
class Planner(Protocol):
    """Transport-neutral contract for generating a plan from a request."""

    def plan(
        self,
        request: str,
        catalog: Sequence[CapabilityCatalogEntry],
        *,
        feedback: str | None = None,
    ) -> PlanOutput:
        """Return a candidate plan for the request and registry catalog."""
        ...


@dataclass(frozen=True, slots=True)
class PlannerCall:
    """Recorded invocation of a planner."""

    request: str
    catalog: tuple[CapabilityCatalogEntry, ...]
    feedback: str | None


class FakePlanner:
    """Fixture-backed planner that returns preset plans by request text.

    A fixture may be a single plan or a sequence of plans consumed one per
    call, which lets tests exercise retry feedback without a real model.
    """

    def __init__(self, plans: Mapping[str, PlanFixture] | None = None) -> None:
        source = PLAN_FIXTURES if plans is None else plans
        self._fixtures = {request: _normalize_fixture(fixture) for request, fixture in source.items()}
        self._call_counts: dict[str, int] = {}
        self._calls: list[PlannerCall] = []

    @property
    def calls(self) -> tuple[PlannerCall, ...]:
        """Return recorded calls in invocation order."""
        return tuple(self._calls)

    def plan(
        self,
        request: str,
        catalog: Sequence[CapabilityCatalogEntry],
        *,
        feedback: str | None = None,
    ) -> PlanOutput:
        """Return the next fixture for the request, repeating the last one."""
        fixture = self._fixtures.get(request)
        if fixture is None:
            msg = f"FakePlanner has no fixture for request {request!r}"
            raise PlanError(msg)
        self._calls.append(PlannerCall(request=request, catalog=tuple(catalog), feedback=feedback))
        index = self._call_counts.get(request, 0)
        self._call_counts[request] = index + 1
        return fixture[min(index, len(fixture) - 1)]


def _normalize_fixture(fixture: PlanFixture) -> tuple[PlanOutput, ...]:
    if isinstance(fixture, (Plan, Mapping, str)):
        return (fixture,)
    return tuple(fixture)


def plan_with_retry(
    planner: Planner,
    request: str,
    *,
    catalog: Sequence[CapabilityCatalogEntry],
    max_attempts: int = 3,
    max_steps: int = DEFAULT_MAX_PLAN_STEPS,
) -> Plan:
    """Generate a plan and retry with validation feedback until it is valid.

    Args:
        planner: Planner implementation producing candidate plans.
        request: Natural-language request to plan for.
        catalog: Registry capability catalog used for task type validation.
        max_attempts: Maximum number of planner invocations.
        max_steps: Maximum number of steps allowed in one plan.

    Returns:
        A validated Plan instance.

    Raises:
        ValueError: If max_attempts is not positive.
        PlanError: If every attempt fails validation.
    """
    if max_attempts < 1:
        msg = "max_attempts must be positive"
        raise ValueError(msg)

    allowed_task_types = {entry.task_type for entry in catalog}
    feedback: str | None = None
    last_error: PlanValidationError | None = None
    for attempt in range(1, max_attempts + 1):
        candidate = planner.plan(request, catalog, feedback=feedback)
        try:
            return validate_plan(
                candidate,
                allowed_task_types=allowed_task_types,
                max_steps=max_steps,
            )
        except PlanValidationError as exc:
            last_error = exc
            feedback = (
                f"Plan validation failed (attempt {attempt}/{max_attempts}): "
                f"{'; '.join(exc.issues)}. Fix the issues and return a valid plan."
            )
    msg = f"planner failed to produce a valid plan after {max_attempts} attempts: {last_error}"
    raise PlanError(msg) from last_error


__all__ = ["FakePlanner", "PlanFixture", "PlanOutput", "Planner", "PlannerCall", "plan_with_retry"]
