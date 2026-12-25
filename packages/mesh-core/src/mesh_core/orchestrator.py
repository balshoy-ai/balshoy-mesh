"""End-to-end orchestration of planning, execution, and finalization."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from mesh_core.errors import OrchestrationError
from mesh_core.finalizer import DeterministicFinalizer
from mesh_core.models import OrchestrationResult
from mesh_core.plan_validation import DEFAULT_MAX_PLAN_STEPS
from mesh_core.planner import plan_with_retry

if TYPE_CHECKING:
    from mesh_registry import CapabilityRegistry

    from mesh_core.executor import Executor
    from mesh_core.finalizer import Finalizer
    from mesh_core.planner import Planner


class Orchestrator:
    """Run the planner -> executor -> finalizer pipeline for a request."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        registry: CapabilityRegistry,
        planner: Planner,
        executor: Executor,
        finalizer: Finalizer | None = None,
        max_plan_attempts: int = 3,
        max_plan_steps: int = DEFAULT_MAX_PLAN_STEPS,
    ) -> None:
        if max_plan_attempts < 1:
            msg = "max_plan_attempts must be positive"
            raise ValueError(msg)
        self._registry = registry
        self._planner = planner
        self._executor = executor
        self._finalizer = finalizer or DeterministicFinalizer()
        self._max_plan_attempts = max_plan_attempts
        self._max_plan_steps = max_plan_steps

    @property
    def finalizer(self) -> Finalizer:
        """Return the finalizer used by the orchestrator."""
        return self._finalizer

    def run(self, request: str, *, workflow_id: str | None = None) -> OrchestrationResult:
        """Plan, execute, and finalize one request.

        Raises:
            OrchestrationError: If the request is blank.
            PlanError: If no valid plan can be produced.
            FinalizationError: If step results cannot be finalized.
        """
        if not request.strip():
            msg = "request must not be blank"
            raise OrchestrationError(msg)
        resolved_workflow_id = workflow_id or _default_workflow_id(request)
        catalog = self._registry.catalog()
        plan = plan_with_retry(
            self._planner,
            request,
            catalog=catalog,
            max_attempts=self._max_plan_attempts,
            max_steps=self._max_plan_steps,
        )
        execution = self._executor.execute(plan, workflow_id=resolved_workflow_id)
        final_result = self._finalizer.finalize(plan, execution)
        return OrchestrationResult(
            workflow_id=resolved_workflow_id,
            plan=plan,
            execution=execution,
            final_result=final_result,
        )


def _default_workflow_id(request: str) -> str:
    digest = hashlib.sha256(request.encode("utf-8")).hexdigest()[:16]
    return f"wf-{digest}"


__all__ = ["Orchestrator"]
