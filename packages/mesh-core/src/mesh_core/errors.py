"""Domain errors raised by orchestrator transport resolution."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


class MeshCoreError(Exception):
    """Base error for mesh-core components."""


class RuntimeResolutionError(MeshCoreError):
    """Raised when an agent runtime cannot be resolved or instantiated."""


class UnsupportedRuntimeError(RuntimeResolutionError):
    """Raised when an agent runtime kind is not supported by the PoC."""


class PlanError(MeshCoreError):
    """Base error for plan generation failures."""


class PlanValidationError(PlanError):
    """Raised when a plan violates the contract or registry capabilities."""

    def __init__(self, issues: Sequence[str]) -> None:
        self.issues = tuple(issues)
        super().__init__("; ".join(self.issues))


class RoutingError(MeshCoreError):
    """Raised when no agent can be selected for a task type."""


class ExecutionError(MeshCoreError):
    """Raised when a plan cannot be executed."""


class FinalizationError(MeshCoreError):
    """Raised when step results cannot be assembled into a final answer."""


class OrchestrationError(MeshCoreError):
    """Raised when a workflow request cannot be orchestrated."""
