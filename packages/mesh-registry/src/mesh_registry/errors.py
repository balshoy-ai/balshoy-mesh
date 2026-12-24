"""Domain errors raised by the capability registry."""

from __future__ import annotations


class RegistryError(Exception):
    """Base class for capability registry failures."""


class AgentNotFoundError(RegistryError):
    """Raised when an agent or agent version is not registered."""


class AgentAlreadyExistsError(RegistryError):
    """Raised when an agent id and version pair is already registered."""


class SchemaConflictError(RegistryError):
    """Raised when an existing agent version is re-registered with different schemas."""


class CapabilityNotFoundError(RegistryError):
    """Raised when no active agent provides the requested capability."""


class InvalidStatusTransitionError(RegistryError):
    """Raised when a status update uses an unknown agent status."""
