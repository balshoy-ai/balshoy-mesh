"""Shared models for agent transport providers."""

from __future__ import annotations

from typing import Any, Literal

from mesh_contracts import DEFAULT_RUN_TIMEOUT_SECONDS, PROTOCOL_VERSION, StepResult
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


__all__ = ["AgentHealth", "ExecutionResult", "StepRequest"]
