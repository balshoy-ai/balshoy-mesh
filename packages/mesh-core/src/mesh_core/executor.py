"""Deterministic DAG execution for validated plans."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

from mesh_contracts import DEFAULT_RUN_TIMEOUT_SECONDS, Plan, StepResult

from mesh_core.errors import ExecutionError, MeshCoreError, RoutingError
from mesh_core.models import ExecutionResult, StepRequest

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mesh_contracts import Step

    from mesh_core.provider import ProviderResolver
    from mesh_core.router import Router


class Executor:
    """Run plan steps in topological order and propagate dependency results."""

    def __init__(
        self,
        *,
        router: Router,
        resolver: ProviderResolver,
        timeout_seconds: float = DEFAULT_RUN_TIMEOUT_SECONDS,
    ) -> None:
        self._router = router
        self._resolver = resolver
        self._timeout_seconds = timeout_seconds

    def execute(self, plan: Plan, *, workflow_id: str = "workflow") -> ExecutionResult:
        """Execute every step, stopping dependents of failed steps."""
        order = topological_order(plan)
        steps = {step.id: step for step in plan.steps}
        results: dict[str, StepResult] = {}
        for step_id in order:
            step = steps[step_id]
            blocked = _blocked_result(step, results)
            if blocked is not None:
                results[step_id] = blocked
                continue
            results[step_id] = self._run_step(step, workflow_id=workflow_id, results=results)
        return ExecutionResult(workflow_id=workflow_id, order=tuple(order), results=results)

    def _run_step(
        self,
        step: Step,
        *,
        workflow_id: str,
        results: Mapping[str, StepResult],
    ) -> StepResult:
        try:
            spec = self._router.route(step.task_type)
        except RoutingError as exc:
            return StepResult.failure(f"routing_error: {exc}")
        try:
            provider = self._resolver.provider_for_spec(spec)
        except MeshCoreError as exc:
            return StepResult.failure(f"runtime_error: {exc}")

        request = StepRequest(
            workflow_id=workflow_id,
            step_id=step.id,
            task_type=step.task_type,
            instruction=step.instruction,
            dependencies={dep: results[dep] for dep in step.depends_on},
            timeout_seconds=self._timeout_seconds,
        )
        return provider.run(request)


def topological_order(plan: Plan) -> list[str]:
    """Return a deterministic topological order following plan step order."""
    ids = [step.id for step in plan.steps]
    indegree = dict.fromkeys(ids, 0)
    dependents: dict[str, list[str]] = {step_id: [] for step_id in ids}
    for step in plan.steps:
        for dep in step.depends_on:
            dependents[dep].append(step.id)
            indegree[step.id] += 1

    ready = deque(step_id for step_id in ids if indegree[step_id] == 0)
    order: list[str] = []
    while ready:
        node = ready.popleft()
        order.append(node)
        for child in dependents[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)

    if len(order) != len(plan.steps):
        msg = "plan contains a dependency cycle"
        raise ExecutionError(msg)
    return order


def _blocked_result(step: Step, results: Mapping[str, StepResult]) -> StepResult | None:
    failed = [dep for dep in step.depends_on if results[dep].status == "error"]
    if not failed:
        return None
    details = "; ".join(f"{dep}: {results[dep].error}" for dep in failed)
    return StepResult.failure(f"dependency_failed: {details}")


__all__ = ["Executor", "topological_order"]
