"""Unit tests for task-type routing and fallback behavior."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from mesh_agents import keyword_lookup, seed_manifests
from mesh_contracts import PROTOCOL_VERSION, AgentManifest, parse_manifest
from mesh_core import Router, RoutingError
from mesh_registry import AgentStatus, CapabilityRegistry

if TYPE_CHECKING:
    from collections.abc import Iterator


def _manifest(agent_id: str, *, capability: str = "keyword_lookup", version: str = "1.0.0") -> AgentManifest:
    spec = keyword_lookup.spec.model_copy(update={"id": agent_id, "version": version, "capabilities": [capability]})
    return parse_manifest({"protocol_version": PROTOCOL_VERSION, "spec": spec.model_dump(mode="json")})


@pytest.fixture
def registry() -> Iterator[CapabilityRegistry]:
    """Provide a registry with two agents sharing one capability and a summarizer."""
    with CapabilityRegistry() as instance:
        for manifest in seed_manifests():
            instance.register(manifest)
        instance.register(_manifest("alt_lookup"))
        yield instance


def test_router_uses_configured_default_for_multiple_candidates(registry: CapabilityRegistry) -> None:
    """Multiple agents exposing one task type resolve to the configured default."""
    router = Router(registry, default_agents={"keyword_lookup": "keyword_lookup"})

    spec = router.route("keyword_lookup")

    assert spec.id == "keyword_lookup"


def test_router_preferred_agent_overrides_default(registry: CapabilityRegistry) -> None:
    """An explicit preferred agent takes precedence over the router default."""
    router = Router(registry, default_agents={"keyword_lookup": "keyword_lookup"})

    spec = router.route("keyword_lookup", preferred_agent_id="alt_lookup")

    assert spec.id == "alt_lookup"


def test_router_skips_disabled_agents(registry: CapabilityRegistry) -> None:
    """Routing only considers active agents after status changes."""
    registry.set_status("alt_lookup", "1.0.0", AgentStatus.DISABLED)
    router = Router(registry, default_agents={"keyword_lookup": "alt_lookup"})

    spec = router.route("keyword_lookup")

    assert spec.id == "keyword_lookup"


def test_router_unknown_task_type_raises_routing_error(registry: CapabilityRegistry) -> None:
    """An unknown task type without fallback fails explicitly."""
    router = Router(registry)

    with pytest.raises(RoutingError, match="unknown_task"):
        router.route("unknown_task")


def test_router_uses_fallback_for_unknown_task_type(registry: CapabilityRegistry) -> None:
    """A configured fallback agent receives requests for unknown task types."""
    router = Router(registry, fallback_agent_id="summarize")

    spec = router.route("unknown_task")

    assert spec.id == "summarize"
    assert router.fallback_agent_id == "summarize"


def test_router_missing_fallback_raises_routing_error(registry: CapabilityRegistry) -> None:
    """A configured but unavailable fallback agent produces a routing error."""
    router = Router(registry, fallback_agent_id="ghost")

    with pytest.raises(RoutingError, match="ghost"):
        router.route("unknown_task")
