"""Task-type routing on top of the capability registry."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mesh_registry import AgentNotFoundError, CapabilityNotFoundError, CapabilityRegistry

from mesh_core.errors import RoutingError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mesh_contracts import AgentSpec


class Router:
    """Select an active agent for a task type with defaults and fallback."""

    def __init__(
        self,
        registry: CapabilityRegistry,
        *,
        default_agents: Mapping[str, str] | None = None,
        fallback_agent_id: str | None = None,
    ) -> None:
        self._registry = registry
        self._default_agents = dict(default_agents or {})
        self._fallback_agent_id = fallback_agent_id

    @property
    def fallback_agent_id(self) -> str | None:
        """Return the configured fallback agent id, if any."""
        return self._fallback_agent_id

    def route(self, task_type: str, *, preferred_agent_id: str | None = None) -> AgentSpec:
        """Resolve an agent spec for a task type.

        Explicit and per-task-type preferred agents take precedence over the
        registry defaults. Unknown task types use the configured fallback agent
        or raise RoutingError when no fallback is available.
        """
        preferred = preferred_agent_id if preferred_agent_id is not None else self._default_agents.get(task_type)
        try:
            return self._registry.resolve(task_type, preferred_agent_id=preferred)
        except CapabilityNotFoundError as exc:
            fallback_id = self._fallback_agent_id
            if fallback_id is None:
                msg = f"no active agent provides task_type {task_type!r} and no fallback agent is configured"
                raise RoutingError(msg) from exc
            return self._resolve_fallback(task_type, fallback_id)

    def _resolve_fallback(self, task_type: str, fallback_id: str) -> AgentSpec:
        try:
            return self._registry.get(fallback_id)
        except AgentNotFoundError as exc:
            msg = f"fallback agent {fallback_id!r} is not available for task_type {task_type!r}"
            raise RoutingError(msg) from exc


__all__ = ["Router"]
