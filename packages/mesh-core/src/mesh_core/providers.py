"""In-process and gRPC agent providers implementing the shared transport contract."""

from __future__ import annotations

import importlib
import json
import time
from typing import TYPE_CHECKING, Any, Self

import grpc
from mesh_contracts import (
    DEFAULT_RUN_TIMEOUT_SECONDS,
    MAX_INLINE_RESULT_BYTES,
    MAX_MESSAGE_BYTES,
    PROTOCOL_VERSION,
    Agent,
    AgentSpec,
    ContractError,
    RuntimeSpec,
    StepResult,
    validate_payload,
)
from mesh_contracts.proto import agent_pb2, agent_pb2_grpc
from mesh_contracts.transport import (
    encode_step_result,
    error_code_for_status,
    format_error_message,
    parse_error_detail,
    proto_to_agent_spec,
    proto_to_step_result,
    resolve_payload,
    step_result_to_proto,
)

from mesh_core.errors import RuntimeResolutionError, UnsupportedRuntimeError
from mesh_core.models import AgentHealth, StepRequest

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mesh_registry import CapabilityRegistry

    from mesh_core.provider import AgentProvider

_GRPC_OPTIONS: tuple[tuple[str, int], ...] = (
    ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
    ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
)


def _failure(code: int, message: str) -> StepResult:
    return StepResult.failure(format_error_message(code, message))


def _json_input(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _run_agent(agent: Agent, payload: dict[str, Any], spec: AgentSpec) -> dict[str, Any]:
    output = agent.run(payload)
    if not isinstance(output, dict):
        msg = "agent returned a non-object output"
        raise TypeError(msg)
    validate_payload(output, spec.output_schema, name="output")
    return output


class InProcessAgentProvider:
    """Provider that invokes a local Agent with the same semantics as gRPC."""

    def __init__(
        self,
        agent: Agent,
        *,
        spec: AgentSpec | None = None,
        artifact_store: Any | None = None,
        max_inline_bytes: int = MAX_INLINE_RESULT_BYTES,
    ) -> None:
        self._agent = agent
        self._spec = spec or agent.spec
        self._artifact_store = artifact_store
        self._max_inline_bytes = max_inline_bytes

    @property
    def spec(self) -> AgentSpec:
        """Return the AgentSpec exposed by this provider."""
        return self._spec

    def get_spec(self) -> AgentSpec:
        """Return the local AgentSpec."""
        return self._spec

    def health(self) -> AgentHealth:
        """Return a serving health report for the local agent."""
        return AgentHealth(
            state="serving",
            message="ready",
            protocol_version=PROTOCOL_VERSION,
            agent_id=self._spec.id,
            agent_version=self._spec.version,
        )

    def run(self, request: StepRequest) -> StepResult:
        """Execute the local agent and map failures into a StepResult."""
        if request.timeout_seconds <= 0:
            return _failure(agent_pb2.ERROR_CODE_TIMEOUT, "execution deadline already expired")
        start = time.monotonic()
        try:
            payload = resolve_payload(
                self._spec,
                input_payload=request.payload,
                instruction=request.instruction,
            )
            validate_payload(payload, self._spec.input_schema, name="input")
        except Exception as exc:  # noqa: BLE001
            return _failure(agent_pb2.ERROR_CODE_INVALID_INPUT, str(exc))
        try:
            output = _run_agent(self._agent, payload, self._spec)
        except Exception as exc:  # noqa: BLE001
            return _failure(agent_pb2.ERROR_CODE_AGENT_FAILURE, f"{type(exc).__name__}: {exc}")
        elapsed = time.monotonic() - start
        if elapsed > request.timeout_seconds:
            return _failure(agent_pb2.ERROR_CODE_TIMEOUT, f"agent exceeded timeout of {request.timeout_seconds} s")
        try:
            return encode_step_result(
                output,
                workflow_id=request.workflow_id,
                step_id=request.step_id,
                artifact_store=self._artifact_store,
                max_inline_bytes=self._max_inline_bytes,
            )
        except Exception as exc:  # noqa: BLE001
            return _failure(agent_pb2.ERROR_CODE_RESOURCE_EXHAUSTED, str(exc))

    def close(self) -> None:
        """Release provider resources (no-op for in-process providers)."""


class GrpcAgentProvider:
    """Provider that calls a remote AgentService over gRPC."""

    def __init__(
        self,
        endpoint: str,
        *,
        agent_id: str | None = None,
        timeout_seconds: float = DEFAULT_RUN_TIMEOUT_SECONDS,
        channel: grpc.Channel | None = None,
    ) -> None:
        if not endpoint.strip():
            msg = "gRPC endpoint must not be blank"
            raise RuntimeResolutionError(msg)
        self._endpoint = endpoint
        self._timeout_seconds = timeout_seconds
        self._expected_agent_id = agent_id
        self._spec: AgentSpec | None = None
        self._owns_channel = channel is None
        self._channel = channel or grpc.insecure_channel(endpoint, options=_GRPC_OPTIONS)
        self._stub = agent_pb2_grpc.AgentServiceStub(self._channel)
        self._closed = False

    @property
    def endpoint(self) -> str:
        """Return the gRPC endpoint this provider calls."""
        return self._endpoint

    @property
    def spec(self) -> AgentSpec:
        """Return the cached AgentSpec, fetching it via GetSpec if needed."""
        if self._spec is None:
            return self.get_spec()
        return self._spec

    def get_spec(self) -> AgentSpec:
        """Fetch the AgentSpec from the remote agent via GetSpec."""
        if self._spec is not None:
            return self._spec
        try:
            response = self._stub.GetSpec(agent_pb2.Empty(), timeout=self._timeout_seconds)
        except grpc.RpcError as exc:
            msg = f"GetSpec failed for {self._endpoint}: {self._rpc_message(exc)}"
            raise RuntimeResolutionError(msg) from exc
        spec = proto_to_agent_spec(response)
        if self._expected_agent_id is not None and spec.id != self._expected_agent_id:
            msg = f"endpoint {self._endpoint} serves agent {spec.id!r}, expected {self._expected_agent_id!r}"
            raise RuntimeResolutionError(msg)
        self._spec = spec
        return spec

    def health(self) -> AgentHealth:
        """Query the remote agent health, returning not_serving on RPC failure."""
        try:
            response = self._stub.Health(agent_pb2.Empty(), timeout=self._timeout_seconds)
        except grpc.RpcError as exc:
            return AgentHealth(state="not_serving", message=self._rpc_message(exc))
        return self._health_from_proto(response)

    def _health_from_proto(self, response: agent_pb2.HealthStatus) -> AgentHealth:
        state_map = {
            agent_pb2.HealthStatus.SERVING: "serving",
            agent_pb2.HealthStatus.NOT_SERVING: "not_serving",
        }
        return AgentHealth(
            state=state_map.get(response.state, "unknown"),
            message=response.message,
            protocol_version=response.protocol_version or PROTOCOL_VERSION,
            agent_id=response.agent_id,
            agent_version=response.agent_version,
        )

    def run(self, request: StepRequest) -> StepResult:
        """Execute a remote step and map gRPC failures into a StepResult."""
        if request.timeout_seconds <= 0:
            return _failure(agent_pb2.ERROR_CODE_TIMEOUT, "execution deadline already expired")
        proto_request = self._build_request(request)
        try:
            response = self._stub.Run(proto_request, timeout=request.timeout_seconds)
        except grpc.RpcError as exc:
            return self._failure_from_rpc(exc)
        try:
            return proto_to_step_result(response.result)
        except ContractError as exc:
            return _failure(agent_pb2.ERROR_CODE_AGENT_FAILURE, str(exc))

    def _build_request(self, request: StepRequest) -> agent_pb2.RunRequest:
        timeout_ms = max(1, round(request.timeout_seconds * 1000))
        proto_request = agent_pb2.RunRequest(
            workflow_id=request.workflow_id,
            step_id=request.step_id,
            task_type=request.task_type,
            instruction=request.instruction,
            protocol_version=request.protocol_version,
            timeout_ms=timeout_ms,
        )
        if self._spec is not None:
            proto_request.agent_id = self._spec.id
        elif self._expected_agent_id is not None:
            proto_request.agent_id = self._expected_agent_id
        for step_id, result in request.dependencies.items():
            proto_request.dependencies[step_id].CopyFrom(step_result_to_proto(result))
        if request.payload is not None:
            proto_request.input_json = _json_input(request.payload)
        return proto_request

    def _failure_from_rpc(self, exc: grpc.RpcError) -> StepResult:
        detail = parse_error_detail(self._safe_details(exc), self._safe_metadata(exc))
        if detail is not None and detail.code != agent_pb2.ERROR_CODE_UNSPECIFIED:
            return _failure(int(detail.code), detail.message)
        status_code = exc.code() if hasattr(exc, "code") else None
        code = (
            error_code_for_status(status_code)
            if isinstance(status_code, grpc.StatusCode)
            else (agent_pb2.ERROR_CODE_AGENT_FAILURE)
        )
        return _failure(code, self._rpc_message(exc))

    def _rpc_message(self, exc: grpc.RpcError) -> str:
        detail = parse_error_detail(self._safe_details(exc), self._safe_metadata(exc))
        if detail is not None and detail.message:
            return detail.message
        details = self._safe_details(exc)
        if details:
            return details
        status_code = exc.code() if hasattr(exc, "code") else None
        return status_code.name if isinstance(status_code, grpc.StatusCode) else str(exc)

    @staticmethod
    def _safe_details(exc: grpc.RpcError) -> str | None:
        try:
            return exc.details() if hasattr(exc, "details") else None
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _safe_metadata(exc: grpc.RpcError) -> tuple[tuple[str, Any], ...] | None:
        try:
            metadata = exc.trailing_metadata() if hasattr(exc, "trailing_metadata") else None
        except Exception:  # noqa: BLE001
            return None
        return tuple(metadata) if metadata is not None else None

    def close(self) -> None:
        """Close the underlying gRPC channel if owned by this provider."""
        if self._closed:
            return
        self._closed = True
        if self._owns_channel:
            self._channel.close()

    def __enter__(self) -> Self:
        """Enter the provider context manager."""
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Close the provider channel when leaving a context manager."""
        self.close()


def load_agent_entrypoint(entrypoint: str) -> Agent:
    """Load an Agent from a ``module:attribute`` entrypoint string."""
    if ":" not in entrypoint:
        msg = f"entrypoint {entrypoint!r} must use 'module:attribute' syntax"
        raise RuntimeResolutionError(msg)
    module_name, attribute = entrypoint.split(":", 1)
    if not module_name.strip() or not attribute.strip():
        msg = f"entrypoint {entrypoint!r} must use 'module:attribute' syntax"
        raise RuntimeResolutionError(msg)
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        msg = f"failed to import module {module_name!r} for entrypoint {entrypoint!r}: {exc}"
        raise RuntimeResolutionError(msg) from exc
    try:
        agent = getattr(module, attribute)
    except AttributeError as exc:
        msg = f"entrypoint attribute {attribute!r} not found in module {module_name!r}"
        raise RuntimeResolutionError(msg) from exc
    if not (hasattr(agent, "spec") and callable(getattr(agent, "run", None))):
        msg = f"entrypoint {entrypoint!r} does not resolve to an Agent"
        raise RuntimeResolutionError(msg)
    return agent


class AgentProviderResolver:
    """Resolve registry AgentSpecs and RuntimeSpecs into AgentProvider instances."""

    def __init__(
        self,
        registry: CapabilityRegistry,
        *,
        artifact_store: Any | None = None,
        local_agents: Mapping[str, Agent] | None = None,
        max_inline_bytes: int = MAX_INLINE_RESULT_BYTES,
        grpc_timeout_seconds: float = DEFAULT_RUN_TIMEOUT_SECONDS,
    ) -> None:
        self._registry = registry
        self._artifact_store = artifact_store
        self._local_agents = dict(local_agents or {})
        self._max_inline_bytes = max_inline_bytes
        self._grpc_timeout_seconds = grpc_timeout_seconds
        self._providers: dict[tuple[str, str, str, str], AgentProvider] = {}

    def resolve(self, task_type: str, *, preferred_agent_id: str | None = None) -> AgentProvider:
        """Resolve a task type via the registry and return its provider."""
        spec = self._registry.resolve(task_type, preferred_agent_id=preferred_agent_id)
        return self.provider_for_spec(spec)

    def provider_for_agent(self, agent_id: str, version: str | None = None) -> AgentProvider:
        """Resolve an agent id via the registry and return its provider."""
        return self.provider_for_spec(self._registry.get(agent_id, version))

    def provider_for_spec(self, spec: AgentSpec) -> AgentProvider:
        """Build or return a cached provider for the given AgentSpec."""
        key = self._cache_key(spec)
        cached = self._providers.get(key)
        if cached is not None:
            return cached
        provider = self._create_provider(spec)
        self._providers[key] = provider
        return provider

    @staticmethod
    def _cache_key(spec: AgentSpec) -> tuple[str, str, str, str]:
        runtime = spec.runtime
        return (
            spec.id,
            spec.version,
            runtime.kind,
            runtime.endpoint or runtime.entrypoint or "",
        )

    def _create_provider(self, spec: AgentSpec) -> AgentProvider:
        runtime = spec.runtime
        if runtime.kind == "grpc":
            return GrpcAgentProvider(
                runtime.endpoint or "",
                agent_id=spec.id,
                timeout_seconds=self._grpc_timeout_seconds,
            )
        if runtime.kind == "inprocess":
            agent = self._resolve_inprocess_agent(spec)
            return InProcessAgentProvider(
                agent,
                spec=spec,
                artifact_store=self._artifact_store,
                max_inline_bytes=self._max_inline_bytes,
            )
        msg = f"runtime kind {runtime.kind!r} is not supported for agent {spec.id!r}"
        raise UnsupportedRuntimeError(msg)

    def _resolve_inprocess_agent(self, spec: AgentSpec) -> Agent:
        agent = self._local_agents.get(spec.id)
        if agent is None:
            entrypoint = spec.runtime.entrypoint
            if not entrypoint:
                msg = f"inprocess agent {spec.id!r} has no entrypoint"
                raise RuntimeResolutionError(msg)
            agent = load_agent_entrypoint(entrypoint)
        if agent.spec.id != spec.id:
            msg = f"entrypoint agent id {agent.spec.id!r} does not match registered id {spec.id!r}"
            raise RuntimeResolutionError(msg)
        return agent

    def close(self) -> None:
        """Close all cached providers and clear the cache."""
        for provider in self._providers.values():
            close = getattr(provider, "close", None)
            if callable(close):
                close()
        self._providers.clear()

    def __enter__(self) -> Self:
        """Enter the resolver context manager."""
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Close all cached providers when leaving a context manager."""
        self.close()


def grpc_spec_for_endpoint(spec: AgentSpec, endpoint: str) -> AgentSpec:
    """Return a copy of a spec whose runtime points at a gRPC endpoint."""
    runtime = RuntimeSpec(kind="grpc", endpoint=endpoint)
    return spec.model_copy(update={"runtime": runtime})


__all__ = [
    "AgentProviderResolver",
    "GrpcAgentProvider",
    "InProcessAgentProvider",
    "grpc_spec_for_endpoint",
    "load_agent_entrypoint",
]
