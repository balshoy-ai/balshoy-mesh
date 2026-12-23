"""Pydantic contracts shared across Balshoy Mesh packages."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from json import JSONDecodeError, loads
from typing import Any, Literal, Protocol, Self, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from mesh_contracts.constants import PROTOCOL_VERSION
from mesh_contracts.errors import ManifestValidationError, SchemaDefinitionError
from mesh_contracts.schema import validate_json_schema


class MeshModel(BaseModel):
    """Base model with strict, immutable contract semantics."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ArtifactRef(MeshModel):
    """Reference to a stored artifact such as model weights or a large result."""

    name: str = Field(min_length=1)
    uri: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int | None = Field(default=None, ge=0)

    @field_validator("sha256", mode="before")
    @classmethod
    def _normalize_sha256(cls, value: object) -> object:
        if isinstance(value, str):
            return value.lower()
        return value


class RuntimeSpec(MeshModel):
    """Description of where and how an agent runtime is launched or called."""

    kind: Literal["inprocess", "grpc", "http", "subprocess"]
    endpoint: str | None = None
    entrypoint: str | None = None

    @field_validator("endpoint", "entrypoint")
    @classmethod
    def _reject_blank_optional(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            msg = "must not be blank"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _validate_kind_fields(self) -> Self:
        if self.kind in {"grpc", "http"}:
            if self.endpoint is None:
                msg = f"runtime kind {self.kind!r} requires endpoint"
                raise ValueError(msg)
            if self.entrypoint is not None:
                msg = f"runtime kind {self.kind!r} must not set entrypoint"
                raise ValueError(msg)
        else:
            if self.entrypoint is None:
                msg = f"runtime kind {self.kind!r} requires entrypoint"
                raise ValueError(msg)
            if self.endpoint is not None:
                msg = f"runtime kind {self.kind!r} must not set endpoint"
                raise ValueError(msg)
        return self


class AgentSpec(MeshModel):
    """Metadata contract for a single agent implementation."""

    id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    capabilities: list[str] = Field(min_length=1)
    description: str = Field(min_length=1)
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    runtime: RuntimeSpec
    artifacts: list[ArtifactRef] = Field(default_factory=list)

    @field_validator("id", "version", "description")
    @classmethod
    def _reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            msg = "must not be blank"
            raise ValueError(msg)
        return value

    @field_validator("capabilities")
    @classmethod
    def _validate_capabilities(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            msg = "capabilities must not contain empty values"
            raise ValueError(msg)
        if len(set(value)) != len(value):
            msg = "capabilities must be unique"
            raise ValueError(msg)
        return value

    @field_validator("input_schema")
    @classmethod
    def _validate_input_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            validate_json_schema(value, name="input_schema")
        except SchemaDefinitionError as exc:
            raise ValueError(str(exc)) from exc
        return value

    @field_validator("output_schema")
    @classmethod
    def _validate_output_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            validate_json_schema(value, name="output_schema")
        except SchemaDefinitionError as exc:
            raise ValueError(str(exc)) from exc
        return value


class AgentManifest(MeshModel):
    """Versioned registration document for an agent."""

    protocol_version: str = PROTOCOL_VERSION
    spec: AgentSpec

    @field_validator("protocol_version")
    @classmethod
    def _validate_protocol_version(cls, value: str) -> str:
        if value != PROTOCOL_VERSION:
            msg = f"unsupported protocol_version {value!r}; expected {PROTOCOL_VERSION!r}"
            raise ValueError(msg)
        return value


class Step(MeshModel):
    """One node in a plan dependency graph."""

    id: str = Field(min_length=1)
    task_type: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    depends_on: list[str] = Field(default_factory=list)

    @field_validator("id", "task_type", "instruction")
    @classmethod
    def _reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            msg = "must not be blank"
            raise ValueError(msg)
        return value

    @field_validator("depends_on")
    @classmethod
    def _validate_depends_on(cls, value: list[str]) -> list[str]:
        if any(not dep.strip() for dep in value):
            msg = "depends_on must not contain empty values"
            raise ValueError(msg)
        if len(set(value)) != len(value):
            msg = "depends_on must not contain duplicates"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _reject_self_dependency(self) -> Self:
        if self.id in self.depends_on:
            msg = f"step {self.id!r} must not depend on itself"
            raise ValueError(msg)
        return self


def _validate_unique_step_ids(steps: Sequence[Step]) -> None:
    ids = [step.id for step in steps]
    duplicates = sorted({step_id for step_id in ids if ids.count(step_id) > 1})
    if duplicates:
        msg = f"duplicate step ids: {', '.join(duplicates)}"
        raise ValueError(msg)


def _validate_dependencies(steps: Sequence[Step]) -> None:
    known = {step.id for step in steps}
    for step in steps:
        missing = [dep for dep in step.depends_on if dep not in known]
        if missing:
            msg = f"step {step.id!r} depends on unknown steps: {', '.join(missing)}"
            raise ValueError(msg)


def _validate_acyclic(steps: Sequence[Step]) -> None:
    ids = [step.id for step in steps]
    indegree = dict.fromkeys(ids, 0)
    dependents: dict[str, list[str]] = {step_id: [] for step_id in ids}
    for step in steps:
        for dep in step.depends_on:
            dependents[dep].append(step.id)
            indegree[step.id] += 1

    ready = deque(step_id for step_id in ids if indegree[step_id] == 0)
    visited = 0
    while ready:
        node = ready.popleft()
        visited += 1
        for child in dependents[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)

    if visited != len(ids):
        cycle_nodes = sorted(step_id for step_id in ids if indegree[step_id] > 0)
        msg = f"plan contains a dependency cycle involving: {', '.join(cycle_nodes)}"
        raise ValueError(msg)


class Plan(MeshModel):
    """Validated dependency graph of steps."""

    steps: list[Step] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_graph(self) -> Self:
        _validate_unique_step_ids(self.steps)
        _validate_dependencies(self.steps)
        _validate_acyclic(self.steps)
        return self


class StepResult(MeshModel):
    """Outcome of executing one plan step."""

    status: Literal["ok", "error"]
    output: dict[str, Any] | None = None
    result_ref: ArtifactRef | None = None
    error: str | None = None

    @model_validator(mode="after")
    def _validate_outcome(self) -> Self:
        if self.status == "ok":
            if self.error is not None:
                msg = "ok result must not contain error"
                raise ValueError(msg)
            if self.output is not None and self.result_ref is not None:
                msg = "ok result must contain either output or result_ref, not both"
                raise ValueError(msg)
            if self.output is None and self.result_ref is None:
                msg = "ok result requires output or result_ref"
                raise ValueError(msg)
        else:
            if self.error is None or not self.error.strip():
                msg = "error result requires a non-empty error"
                raise ValueError(msg)
            if self.output is not None or self.result_ref is not None:
                msg = "error result must not contain output or result_ref"
                raise ValueError(msg)
        return self

    @classmethod
    def success(cls, output: dict[str, Any]) -> Self:
        """Create a successful result with inline output."""
        return cls(status="ok", output=output)

    @classmethod
    def success_ref(cls, result_ref: ArtifactRef) -> Self:
        """Create a successful result whose payload is stored as an artifact."""
        return cls(status="ok", result_ref=result_ref)

    @classmethod
    def failure(cls, error: str) -> Self:
        """Create a failed result with an explicit error message."""
        return cls(status="error", error=error)


@runtime_checkable
class Agent(Protocol):
    """Contract implemented by every executable agent."""

    spec: AgentSpec

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute the agent on a validated input payload."""
        ...


def parse_manifest(data: str | bytes | Mapping[str, Any]) -> AgentManifest:
    """Parse and validate an agent manifest from JSON text or a mapping.

    Raises:
        ManifestValidationError: If the payload is not valid JSON or does not
            satisfy the manifest contract.
    """
    if isinstance(data, str | bytes):
        try:
            decoded = loads(data)
        except JSONDecodeError as exc:
            msg = f"manifest is not valid JSON: {exc.msg}"
            raise ManifestValidationError(msg) from exc
    else:
        decoded = data

    if not isinstance(decoded, Mapping):
        msg = "manifest must be a JSON object"
        raise ManifestValidationError(msg)

    try:
        return AgentManifest.model_validate(dict(decoded))
    except ValidationError as exc:
        msg = f"manifest is invalid: {exc}"
        raise ManifestValidationError(msg) from exc
