"""Tests for the SQLite-backed capability registry."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

import pytest
from mesh_agents import seed_manifests
from mesh_contracts import PROTOCOL_VERSION, ManifestValidationError
from mesh_registry import (
    AgentAlreadyExistsError,
    AgentNotFoundError,
    AgentStatus,
    CapabilityCatalogEntry,
    CapabilityNotFoundError,
    CapabilityRegistry,
    InvalidStatusTransitionError,
    SchemaConflictError,
)


def _manifest(
    *,
    agent_id: str = "keyword_lookup",
    version: str = "1.0.0",
    capabilities: list[str] | None = None,
    description: str = "Deterministic keyword lookup tool.",
    input_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "spec": {
            "id": agent_id,
            "version": version,
            "capabilities": capabilities or ["keyword_lookup"],
            "description": description,
            "input_schema": input_schema
            or {
                "type": "object",
                "properties": {"keywords": {"type": "array", "items": {"type": "string"}}},
                "required": ["keywords"],
                "additionalProperties": False,
            },
            "output_schema": {
                "type": "object",
                "properties": {"matches": {"type": "array", "items": {"type": "string"}}},
                "required": ["matches"],
                "additionalProperties": False,
            },
            "runtime": {"kind": "inprocess", "entrypoint": "mesh_agents.stubs:keyword_lookup"},
        },
    }


@pytest.fixture
def registry() -> CapabilityRegistry:
    """Provide an isolated in-memory registry for each test."""
    with CapabilityRegistry() as instance:
        yield instance


def test_register_and_get_by_id_and_version(registry: CapabilityRegistry) -> None:
    """A registered manifest is retrievable by id and exact version."""
    spec = registry.register(_manifest())

    assert registry.get("keyword_lookup") == spec
    assert registry.get("keyword_lookup", "1.0.0") == spec
    assert registry.list() == [spec]
    record = registry.get_record("keyword_lookup", "1.0.0")
    assert record.status == AgentStatus.ACTIVE
    assert record.protocol_version == PROTOCOL_VERSION


def test_register_seed_agents_and_build_catalog(registry: CapabilityRegistry) -> None:
    """Seed agents register, resolve by task type, and project into the catalog."""
    manifests = seed_manifests()
    assert len(manifests) >= 3
    assert {manifest.spec.id for manifest in manifests} >= {"keyword_lookup", "summarize", "extract"}

    for manifest in manifests:
        registry.register(manifest)

    resolved = registry.resolve("keyword_lookup")
    assert resolved.id == "keyword_lookup"
    assert resolved.runtime.kind == "inprocess"
    assert resolved.input_schema["required"] == ["keywords"]

    catalog = registry.catalog()
    task_types = [entry.task_type for entry in catalog]
    assert task_types == sorted(task_types)
    assert {"keyword_lookup", "summarize", "extract"} <= set(task_types)
    for entry in catalog:
        assert isinstance(entry, CapabilityCatalogEntry)
        assert entry.description
        assert entry.agents


def test_duplicate_registration_is_rejected(registry: CapabilityRegistry) -> None:
    """Registering the same id and version twice fails."""
    registry.register(_manifest())

    with pytest.raises(AgentAlreadyExistsError):
        registry.register(_manifest())


def test_incompatible_schema_conflict_is_rejected(registry: CapabilityRegistry) -> None:
    """Re-registering an existing version with different schemas fails explicitly."""
    registry.register(_manifest())
    conflicting = _manifest(
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        }
    )

    with pytest.raises(SchemaConflictError, match="incompatible schemas"):
        registry.register(conflicting)


@pytest.mark.parametrize(
    "bad_manifest",
    [
        pytest.param("{", id="broken-json"),
        pytest.param({"protocol_version": "9.9.9", "spec": {}}, id="bad-protocol"),
        pytest.param({"protocol_version": PROTOCOL_VERSION, "spec": {}}, id="missing-spec"),
    ],
)
def test_register_rejects_invalid_manifest(registry: CapabilityRegistry, bad_manifest: Any) -> None:
    """Manifest validation runs before anything is stored."""
    with pytest.raises(ManifestValidationError):
        registry.register(bad_manifest)
    assert registry.list() == []


def test_get_missing_agent_and_version(registry: CapabilityRegistry) -> None:
    """Unknown agents and versions raise AgentNotFoundError."""
    with pytest.raises(AgentNotFoundError):
        registry.get("unknown")
    with pytest.raises(AgentNotFoundError):
        registry.get_record("unknown")

    registry.register(_manifest())
    with pytest.raises(AgentNotFoundError):
        registry.get("keyword_lookup", "2.0.0")
    with pytest.raises(AgentNotFoundError):
        registry.get_record("keyword_lookup", "2.0.0")


def test_versions_resolve_to_latest_active(registry: CapabilityRegistry) -> None:
    """Numeric version ordering picks 1.10.0 over 1.2.0 and skips inactive versions."""
    registry.register(_manifest(version="1.0.0"))
    registry.register(_manifest(version="1.2.0"))
    registry.register(_manifest(version="1.10.0"))

    assert registry.get("keyword_lookup").version == "1.10.0"
    assert registry.get("keyword_lookup", "1.2.0").version == "1.2.0"

    registry.set_status("keyword_lookup", "1.10.0", AgentStatus.DEPRECATED)
    assert registry.get("keyword_lookup").version == "1.2.0"
    assert registry.resolve("keyword_lookup").version == "1.2.0"

    registry.set_status("keyword_lookup", "1.2.0", AgentStatus.DISABLED)
    assert registry.get("keyword_lookup").version == "1.0.0"
    assert [spec.version for spec in registry.list(status=AgentStatus.DEPRECATED)] == ["1.10.0"]
    assert len(registry.list(status=AgentStatus.DISABLED)) == 1


def test_inactive_only_agent_is_not_resolved(registry: CapabilityRegistry) -> None:
    """A capability with only inactive agents cannot be resolved or cataloged."""
    registry.register(_manifest())
    registry.set_status("keyword_lookup", "1.0.0", AgentStatus.DISABLED)

    with pytest.raises(AgentNotFoundError, match="no active version"):
        registry.get("keyword_lookup")
    with pytest.raises(CapabilityNotFoundError):
        registry.resolve("keyword_lookup")
    assert registry.catalog() == []


def test_unknown_status_and_capability_errors(registry: CapabilityRegistry) -> None:
    """Invalid status values and unknown capabilities fail with domain errors."""
    registry.register(_manifest())

    with pytest.raises(InvalidStatusTransitionError):
        registry.set_status("keyword_lookup", "1.0.0", "broken")
    with pytest.raises(InvalidStatusTransitionError):
        registry.list(status="broken")
    with pytest.raises(CapabilityNotFoundError):
        registry.resolve("nonexistent")


def test_list_filters_by_capability_and_status(registry: CapabilityRegistry) -> None:
    """Listing supports capability and status filters."""
    registry.register(seed_manifests()[0])
    registry.register(seed_manifests()[1])
    registry.set_status("summarize", "1.0.0", AgentStatus.DEPRECATED)

    summaries = registry.list(capability="summarize")
    assert [spec.id for spec in summaries] == ["summarize"]
    active = registry.list(status=AgentStatus.ACTIVE)
    assert "summarize" not in {spec.id for spec in active}
    assert "keyword_lookup" in {spec.id for spec in active}


def test_resolve_prefers_default_and_groups_catalog(registry: CapabilityRegistry) -> None:
    """Resolve honors preferred/default agents and catalog groups shared capabilities."""
    registry.register(_manifest(agent_id="keyword_a", description="First keyword tool."))
    registry.register(_manifest(agent_id="keyword_b", description="Second keyword tool."))

    assert registry.resolve("keyword_lookup").id == "keyword_a"
    assert registry.resolve("keyword_lookup", preferred_agent_id="keyword_b").id == "keyword_b"

    with CapabilityRegistry(default_agents={"keyword_lookup": "keyword_b"}) as with_default:
        with_default.register(_manifest(agent_id="keyword_a"))
        with_default.register(_manifest(agent_id="keyword_b"))
        assert with_default.resolve("keyword_lookup").id == "keyword_b"
        entry = with_default.catalog()[0]
        assert [ref.agent_id for ref in entry.agents] == ["keyword_a", "keyword_b"]


def test_health_reports_ok_and_counts(registry: CapabilityRegistry) -> None:
    """Health reports backend status and active metadata counts."""
    empty = registry.health()
    assert empty.status == "ok"
    assert empty.backend == "sqlite"
    assert empty.agent_count == 0
    assert empty.capability_count == 0

    for manifest in seed_manifests():
        registry.register(manifest)
    health = registry.health()
    assert health.agent_count == len(seed_manifests())
    assert health.capability_count >= 4


def test_sqlite_persistence_across_restart(tmp_path: Path) -> None:
    """Registered metadata survives closing and reopening a file-backed registry."""
    path = tmp_path / "registry.sqlite3"
    with CapabilityRegistry(path) as first:
        first.register(_manifest())
    assert path.exists()

    with CapabilityRegistry(path) as second:
        assert second.get("keyword_lookup").version == "1.0.0"


def test_registered_manifest_is_not_mutated_by_input(registry: CapabilityRegistry) -> None:
    """Registration validates a defensive copy of the manifest mapping."""
    manifest = _manifest()
    original = copy.deepcopy(manifest)
    registry.register(manifest)
    manifest["spec"]["id"] = "changed"

    assert registry.get("keyword_lookup").id == "keyword_lookup"
    assert original["spec"]["id"] == "keyword_lookup"
