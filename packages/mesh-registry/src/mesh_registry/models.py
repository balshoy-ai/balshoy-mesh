"""Public registry metadata models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mesh_contracts import AgentSpec


class AgentStatus(StrEnum):
    """Lifecycle status of a registered agent version."""

    ACTIVE = "active"
    DEPRECATED = "deprecated"
    DISABLED = "disabled"


@dataclass(frozen=True)
class AgentRecord:
    """Stored record connecting an agent spec to its lifecycle metadata."""

    spec: AgentSpec
    protocol_version: str
    status: AgentStatus = AgentStatus.ACTIVE
    registered_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass(frozen=True)
class AgentReference:
    """Compact reference to a registered agent version."""

    agent_id: str
    version: str


@dataclass(frozen=True)
class CapabilityCatalogEntry:
    """Planner-facing capability summary built from active registry records."""

    task_type: str
    description: str
    agents: tuple[AgentReference, ...]


@dataclass(frozen=True)
class RegistryHealth:
    """Health report for the capability registry."""

    status: str
    backend: str
    agent_count: int
    capability_count: int
