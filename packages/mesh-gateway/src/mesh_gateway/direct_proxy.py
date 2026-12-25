"""Interface and flag for the deferred direct-proxy path."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from mesh_gateway.schemas import ChatCompletionRequest


class DirectProxyConfig(BaseModel):
    """Configuration flag for routing simple requests directly to a model.

    The implementation is deferred; the flag only controls whether the gateway
    reports the feature as unavailable instead of silently ignoring it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    model: str | None = None


@runtime_checkable
class DirectProxyPolicy(Protocol):
    """Interface for deciding whether a request qualifies for direct proxying."""

    def should_proxy(self, request: ChatCompletionRequest) -> bool:
        """Return True when the request is simple enough for direct proxying."""
        ...


__all__ = ["DirectProxyConfig", "DirectProxyPolicy"]
