"""SQLite-backed capability registry for agent metadata."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import TracebackType

from mesh_contracts import AgentManifest, AgentSpec, parse_manifest

from mesh_registry.errors import (
    AgentAlreadyExistsError,
    AgentNotFoundError,
    CapabilityNotFoundError,
    InvalidStatusTransitionError,
    RegistryError,
    SchemaConflictError,
)
from mesh_registry.models import (
    AgentRecord,
    AgentReference,
    AgentStatus,
    CapabilityCatalogEntry,
    RegistryHealth,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS agents (
    agent_id TEXT NOT NULL,
    version TEXT NOT NULL,
    protocol_version TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    status TEXT NOT NULL,
    registered_at TEXT NOT NULL,
    PRIMARY KEY (agent_id, version)
)
"""


def _version_key(version: str) -> tuple[tuple[int, int | str], ...]:
    parts = re.split(r"[.\-+]", version)
    return tuple((0, int(part)) if part.isdigit() else (1, part) for part in parts)


def _parse_status(status: AgentStatus | str) -> AgentStatus:
    try:
        return AgentStatus(status)
    except ValueError as exc:
        msg = f"unknown agent status: {status!r}"
        raise InvalidStatusTransitionError(msg) from exc


class CapabilityRegistry(AbstractContextManager["CapabilityRegistry"]):
    """SQLite-backed registry of agent manifests, versions, and statuses."""

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        default_agents: Mapping[str, str] | None = None,
    ) -> None:
        self._path = str(path)
        if self._path != ":memory:":
            Path(self._path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(self._path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute(_SCHEMA)
        self._connection.commit()
        self._default_agents = dict(default_agents or {})

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the registry connection when leaving a context manager."""
        self.close()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._connection.close()

    def register(
        self,
        manifest: AgentManifest | Mapping[str, Any] | str | bytes,
        *,
        status: AgentStatus | str = AgentStatus.ACTIVE,
    ) -> AgentSpec:
        """Validate and register an agent manifest.

        Raises:
            ManifestValidationError: If the manifest violates the contract.
            SchemaConflictError: If the same agent id and version is already
                registered with different input or output schemas.
            AgentAlreadyExistsError: If the same agent id and version is
                already registered.
            InvalidStatusTransitionError: If the status value is unknown.
        """
        parsed = manifest if isinstance(manifest, AgentManifest) else parse_manifest(manifest)
        spec = parsed.spec
        agent_status = _parse_status(status)
        with self._lock:
            existing = self._select_spec(spec.id, spec.version)
            if existing is not None:
                if existing.input_schema != spec.input_schema or existing.output_schema != spec.output_schema:
                    msg = f"agent {spec.id!r} version {spec.version!r} already exists with incompatible schemas"
                    raise SchemaConflictError(msg)
                msg = f"agent {spec.id!r} version {spec.version!r} is already registered"
                raise AgentAlreadyExistsError(msg)

            registered_at = datetime.now(UTC).isoformat()
            with self._connection:
                self._connection.execute(
                    """
                    INSERT INTO agents (agent_id, version, protocol_version, spec_json, status, registered_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        spec.id,
                        spec.version,
                        parsed.protocol_version,
                        parsed.model_dump_json(),
                        agent_status.value,
                        registered_at,
                    ),
                )
        return spec

    def get(self, agent_id: str, version: str | None = None) -> AgentSpec:
        """Return an agent spec by id and optional version.

        Without a version, returns the latest active version by semantic
        version order.

        Raises:
            AgentNotFoundError: If no matching agent record exists.
        """
        with self._lock:
            if version is not None:
                spec = self._select_spec(agent_id, version)
                if spec is None:
                    msg = f"agent {agent_id!r} version {version!r} not found"
                    raise AgentNotFoundError(msg)
                return spec
            record = self._latest_record(agent_id, statuses={AgentStatus.ACTIVE})
            if record is None:
                if self._select_any_record(agent_id) is None:
                    msg = f"agent {agent_id!r} not found"
                    raise AgentNotFoundError(msg)
                msg = f"agent {agent_id!r} has no active version"
                raise AgentNotFoundError(msg)
            return record.spec

    def get_record(self, agent_id: str, version: str | None = None) -> AgentRecord:
        """Return a stored record including status and registration metadata."""
        with self._lock:
            if version is not None:
                row = self._select_row(agent_id, version)
                if row is None:
                    msg = f"agent {agent_id!r} version {version!r} not found"
                    raise AgentNotFoundError(msg)
                return self._row_to_record(row)
            record = self._latest_record(agent_id, statuses=None)
            if record is None:
                msg = f"agent {agent_id!r} not found"
                raise AgentNotFoundError(msg)
            return record

    def list(
        self,
        *,
        capability: str | None = None,
        status: AgentStatus | str | None = None,
    ) -> list[AgentSpec]:
        """List agent specs, optionally filtered by capability and status."""
        status_filter = None if status is None else _parse_status(status)
        with self._lock:
            records = self._all_records()
        result: list[AgentSpec] = []
        for record in records:
            if status_filter is not None and record.status != status_filter:
                continue
            if capability is not None and capability not in record.spec.capabilities:
                continue
            result.append(record.spec)
        return result

    def set_status(self, agent_id: str, version: str, status: AgentStatus | str) -> AgentSpec:
        """Update the lifecycle status of a registered agent version."""
        agent_status = _parse_status(status)
        with self._lock:
            existing = self._select_spec(agent_id, version)
            if existing is None:
                msg = f"agent {agent_id!r} version {version!r} not found"
                raise AgentNotFoundError(msg)
            with self._connection:
                self._connection.execute(
                    "UPDATE agents SET status = ? WHERE agent_id = ? AND version = ?",
                    (agent_status.value, agent_id, version),
                )
            return existing

    def resolve(self, task_type: str, *, preferred_agent_id: str | None = None) -> AgentSpec:
        """Resolve a capability to the latest active agent that provides it.

        Selection prefers ``preferred_agent_id``, then a configured default for
        the task type, and otherwise the lexicographically first agent id.

        Raises:
            CapabilityNotFoundError: If no active agent provides the capability.
        """
        with self._lock:
            active = self._latest_active_records()
        candidates = [record.spec for record in active if task_type in record.spec.capabilities]
        if not candidates:
            msg = f"no active agent provides capability {task_type!r}"
            raise CapabilityNotFoundError(msg)
        by_id = {spec.id: spec for spec in candidates}
        for preferred in (preferred_agent_id, self._default_agents.get(task_type)):
            if preferred is not None and preferred in by_id:
                return by_id[preferred]
        return by_id[sorted(by_id)[0]]

    def catalog(self) -> list[CapabilityCatalogEntry]:
        """Build a compact capability catalog for the planner from active agents."""
        with self._lock:
            active = self._latest_active_records()
        grouped: dict[str, list[AgentSpec]] = {}
        for record in active:
            for task_type in record.spec.capabilities:
                grouped.setdefault(task_type, []).append(record.spec)

        catalog: list[CapabilityCatalogEntry] = []
        for task_type in sorted(grouped):
            specs = sorted(grouped[task_type], key=lambda spec: spec.id)
            references = tuple(AgentReference(agent_id=spec.id, version=spec.version) for spec in specs)
            catalog.append(
                CapabilityCatalogEntry(
                    task_type=task_type,
                    description=specs[0].description,
                    agents=references,
                )
            )
        return catalog

    def health(self) -> RegistryHealth:
        """Check registry connectivity and report counts."""
        try:
            with self._lock:
                self._connection.execute("SELECT 1").fetchone()
                records = self._all_records()
        except sqlite3.Error as exc:
            msg = f"registry health check failed: {exc}"
            raise RegistryError(msg) from exc
        capabilities = {
            capability
            for record in records
            if record.status == AgentStatus.ACTIVE
            for capability in record.spec.capabilities
        }
        return RegistryHealth(
            status="ok",
            backend="sqlite",
            agent_count=len(records),
            capability_count=len(capabilities),
        )

    def _select_row(self, agent_id: str, version: str) -> sqlite3.Row | None:
        return self._connection.execute(
            "SELECT * FROM agents WHERE agent_id = ? AND version = ?",
            (agent_id, version),
        ).fetchone()

    def _select_spec(self, agent_id: str, version: str) -> AgentSpec | None:
        row = self._select_row(agent_id, version)
        return None if row is None else self._row_to_record(row).spec

    def _select_any_record(self, agent_id: str) -> AgentRecord | None:
        rows = self._connection.execute(
            "SELECT * FROM agents WHERE agent_id = ?",
            (agent_id,),
        ).fetchall()
        records = [self._row_to_record(row) for row in rows]
        return max(records, key=lambda record: _version_key(record.spec.version), default=None)

    def _all_records(self) -> list[AgentRecord]:
        rows = self._connection.execute("SELECT * FROM agents").fetchall()
        records = [self._row_to_record(row) for row in rows]
        return sorted(records, key=lambda record: (record.spec.id, _version_key(record.spec.version)))

    def _latest_record(
        self,
        agent_id: str,
        *,
        statuses: set[AgentStatus] | None,
    ) -> AgentRecord | None:
        rows = self._connection.execute(
            "SELECT * FROM agents WHERE agent_id = ?",
            (agent_id,),
        ).fetchall()
        records = [self._row_to_record(row) for row in rows]
        if statuses is not None:
            records = [record for record in records if record.status in statuses]
        return max(records, key=lambda record: _version_key(record.spec.version), default=None)

    def _latest_active_records(self) -> list[AgentRecord]:
        records = self._all_records()
        latest_by_agent: dict[str, AgentRecord] = {}
        for record in records:
            if record.status != AgentStatus.ACTIVE:
                continue
            current = latest_by_agent.get(record.spec.id)
            if current is None or _version_key(record.spec.version) > _version_key(current.spec.version):
                latest_by_agent[record.spec.id] = record
        return list(latest_by_agent.values())

    def _row_to_record(self, row: sqlite3.Row) -> AgentRecord:
        manifest = AgentManifest.model_validate(json.loads(row["spec_json"]))
        return AgentRecord(
            spec=manifest.spec,
            protocol_version=manifest.protocol_version,
            status=AgentStatus(row["status"]),
            registered_at=row["registered_at"],
        )


__all__ = [
    "AgentAlreadyExistsError",
    "AgentNotFoundError",
    "CapabilityCatalogEntry",
    "CapabilityNotFoundError",
    "CapabilityRegistry",
    "SchemaConflictError",
]
