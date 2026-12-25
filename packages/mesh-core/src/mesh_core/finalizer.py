"""Deterministic and agent-backed finalization of executed plan results."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from mesh_contracts import StepResult, validate_payload

from mesh_core.errors import FinalizationError
from mesh_core.models import FinalResult, TokenUsage

if TYPE_CHECKING:
    from mesh_contracts import Agent, Plan, Step

    from mesh_core.models import ExecutionResult


@runtime_checkable
class Finalizer(Protocol):
    """Contract for assembling step results into one final answer."""

    def finalize(self, plan: Plan, execution: ExecutionResult) -> FinalResult:
        """Assemble all step results in topological order without dropping facts."""
        ...


def estimate_tokens(text: str) -> int:
    """Estimate deterministic token usage by counting whitespace-separated words."""
    return len(text.split())


def _render_step_body(result: StepResult) -> str:
    if result.status == "error":
        return f"error: {result.error}"
    if result.result_ref is not None:
        ref = result.result_ref
        parts = [f"artifact: {ref.name}", f"uri={ref.uri}", f"sha256={ref.sha256}"]
        if ref.size_bytes is not None:
            parts.append(f"size_bytes={ref.size_bytes}")
        return " ".join(parts)
    return json.dumps(result.output, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _ordered_steps(plan: Plan, execution: ExecutionResult) -> list[tuple[Step, StepResult]]:
    steps = {step.id: step for step in plan.steps}
    if set(execution.results) != set(steps) or set(execution.order) != set(steps) or len(execution.order) != len(steps):
        msg = "execution results do not match plan steps"
        raise FinalizationError(msg)
    ordered: list[tuple[Step, StepResult]] = []
    for step_id in execution.order:
        step = steps.get(step_id)
        result = execution.results.get(step_id)
        if step is None or result is None:
            msg = f"missing execution data for step {step_id!r}"
            raise FinalizationError(msg)
        ordered.append((step, result))
    return ordered


def _step_sections(ordered: list[tuple[Step, StepResult]]) -> tuple[tuple[str, ...], TokenUsage]:
    sections: list[str] = []
    prompt_tokens = 0
    completion_tokens = 0
    for step, result in ordered:
        body = _render_step_body(result)
        sections.append(f"## {step.id} ({step.task_type})\n{body}")
        prompt_tokens += estimate_tokens(step.instruction)
        completion_tokens += estimate_tokens(body)
    usage = TokenUsage.from_counts(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    return tuple(sections), usage


def _collect_errors(ordered: list[tuple[Step, StepResult]]) -> tuple[str, ...]:
    return tuple(f"{step.id}: {result.error}" for step, result in ordered if result.status == "error")


class DeterministicFinalizer:
    """Merge results in topological order as canonical, lossless sections.

    Merge semantics: each executed step produces one section headed by its id
    and task type. Inline outputs are rendered as canonical sorted JSON, artifact
    references keep uri and sha256, and failed steps keep their explicit error.
    Everything is joined in execution order, so the answer is reproducible.
    """

    def finalize(self, plan: Plan, execution: ExecutionResult) -> FinalResult:
        """Merge step results deterministically and sum per-step token estimates."""
        ordered = _ordered_steps(plan, execution)
        sections, usage = _step_sections(ordered)
        answer = "\n\n".join(sections)
        return FinalResult(answer=answer, usage=usage, errors=_collect_errors(ordered))


class AgentFinalizer:
    """Finalize through a dedicated agent exposing the ``finalize`` capability.

    Step errors are appended explicitly to the agent answer so they can never
    be hidden by the model output.
    """

    def __init__(self, agent: Agent) -> None:
        if "finalize" not in agent.spec.capabilities:
            msg = f"agent {agent.spec.id!r} does not provide the 'finalize' capability"
            raise FinalizationError(msg)
        self._agent = agent

    @property
    def agent(self) -> Agent:
        """Return the finalize-capable agent used by this finalizer."""
        return self._agent

    def finalize(self, plan: Plan, execution: ExecutionResult) -> FinalResult:
        """Call the finalize agent with canonical step data and validate its answer."""
        ordered = _ordered_steps(plan, execution)
        payload = self._build_payload(ordered)
        try:
            output = self._agent.run(payload)
        except Exception as exc:
            msg = f"finalize agent {self._agent.spec.id!r} failed: {type(exc).__name__}: {exc}"
            raise FinalizationError(msg) from exc
        if not isinstance(output, dict):
            msg = "finalize agent returned a non-object output"
            raise FinalizationError(msg)
        validate_payload(output, self._agent.spec.output_schema, name="output")
        answer = output.get("answer")
        if not isinstance(answer, str):
            msg = "finalize agent output must contain a string 'answer'"
            raise FinalizationError(msg)
        errors = _collect_errors(ordered)
        if errors:
            details = "\n".join(f"- {error}" for error in errors)
            answer = f"{answer}\n\nStep errors:\n{details}"
        prompt_tokens = estimate_tokens(_canonical_json(payload))
        completion_tokens = estimate_tokens(answer)
        usage = TokenUsage.from_counts(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
        return FinalResult(answer=answer, usage=usage, errors=errors)

    @staticmethod
    def _build_payload(ordered: list[tuple[Step, StepResult]]) -> dict[str, Any]:
        steps: list[dict[str, Any]] = []
        for step, result in ordered:
            entry: dict[str, Any] = {
                "id": step.id,
                "task_type": step.task_type,
                "instruction": step.instruction,
                "status": result.status,
            }
            if result.output is not None:
                entry["output"] = result.output
            if result.result_ref is not None:
                entry["result_ref"] = result.result_ref.model_dump(mode="json")
            if result.error is not None:
                entry["error"] = result.error
            steps.append(entry)
        return {"steps": steps}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


__all__ = ["AgentFinalizer", "DeterministicFinalizer", "Finalizer", "estimate_tokens"]
