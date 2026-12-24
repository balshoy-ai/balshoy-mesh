"""Transport-neutral agent provider contract."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from mesh_contracts import AgentSpec, StepResult

    from mesh_core.models import AgentHealth, StepRequest


@runtime_checkable
class AgentProvider(Protocol):
    """Common interface implemented by in-process and gRPC agent adapters."""

    @property
    def spec(self) -> AgentSpec:
        """Return the AgentSpec exposed by this provider."""
        ...

    def get_spec(self) -> AgentSpec:
        """Fetch or return the AgentSpec exposed by this provider."""
        ...

    def health(self) -> AgentHealth:
        """Return the provider health report."""
        ...

    def run(self, request: StepRequest) -> StepResult:
        """Execute one workflow step and return its structured result."""
        ...

    def close(self) -> None:
        """Release transport resources."""
        ...


__all__ = ["AgentProvider"]
