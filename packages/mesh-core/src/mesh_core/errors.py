"""Domain errors raised by orchestrator transport resolution."""

from __future__ import annotations


class MeshCoreError(Exception):
    """Base error for mesh-core components."""


class RuntimeResolutionError(MeshCoreError):
    """Raised when an agent runtime cannot be resolved or instantiated."""


class UnsupportedRuntimeError(RuntimeResolutionError):
    """Raised when an agent runtime kind is not supported by the PoC."""
