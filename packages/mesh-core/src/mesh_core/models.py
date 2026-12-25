"""Shared models for agent transport providers."""

from __future__ import annotations

from typing import Any, Literal

from mesh_contracts import DEFAULT_RUN_TIMEOUT_SECONDS, PROTOCOL_VERSION, Plan, StepResult
from pydantic import BaseModel, ConfigDict, Field


class CoreModel(BaseModel):
    """Base model for mesh-core values."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class AgentHealth(CoreModel):
    """Transport-neutral health report returned by any agent provider."""

    state: Literal["serving", "not_serving", "unknown"]
    message: str = ""
    protocol_version: str = PROTOCOL_VERSION
    agent_id: str = ""
    agent_version: str = ""

    @property
    def serving(self) -> bool:
        """Return whether the provider reported a healthy serving state."""
        return self.state == "serving"


class StepRequest(CoreModel):
    """Transport-neutral invocation of one workflow step."""

    workflow_id: str = "workflow"
    step_id: str = "step"
    task_type: str = ""
    instruction: str = ""
    payload: dict[str, Any] | None = None
    dependencies: dict[str, StepResult] = Field(default_factory=dict)
    timeout_seconds: float = DEFAULT_RUN_TIMEOUT_SECONDS
    protocol_version: str = PROTOCOL_VERSION


class ExecutionResult(CoreModel):
    """Results of executing a plan in deterministic topological order."""

    workflow_id: str
    order: tuple[str, ...]
    results: dict[str, StepResult]


class TokenUsage(CoreModel):
    """Deterministic token usage estimated as a sum over plan steps."""

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)

    @classmethod
    def from_counts(cls, *, prompt_tokens: int, completion_tokens: int) -> TokenUsage:
        """Create usage from prompt and completion counts."""
        return cls(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )


class FinalResult(CoreModel):
    """Finalized answer assembled from executed step results."""

    answer: str
    usage: TokenUsage
    errors: tuple[str, ...] = ()


class OrchestrationResult(CoreModel):
    """Complete result of running planner, executor, and finalizer for one request."""

    workflow_id: str
    plan: Plan
    execution: ExecutionResult
    final_result: FinalResult


__all__ = [
    "AgentHealth",
    "ExecutionResult",
    "FinalResult",
    "OrchestrationResult",
    "StepRequest",
    "TokenUsage",
]
