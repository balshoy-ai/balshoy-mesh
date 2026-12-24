"""gRPC AgentService servers for Balshoy Mesh agents."""

from __future__ import annotations

import json
import time
from concurrent import futures
from typing import TYPE_CHECKING, Any, Self

import grpc
from mesh_contracts import (
    MAX_INLINE_RESULT_BYTES,
    MAX_MESSAGE_BYTES,
    PROTOCOL_VERSION,
    Agent,
    AgentSpec,
    RuntimeSpec,
    StepResult,
    validate_payload,
)
from mesh_contracts.proto import agent_pb2, agent_pb2_grpc
from mesh_contracts.transport import (
    agent_spec_to_proto,
    encode_step_result,
    error_detail_to_json,
    error_detail_to_metadata,
    error_status_code,
    make_error_detail,
    resolve_payload,
    step_result_to_proto,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

_GRPC_OPTIONS: tuple[tuple[str, int], ...] = (
    ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
    ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
)


def _system_timeout_ms(timeout_ms: int, time_remaining: float | None) -> int | None:
    budgets: list[float] = []
    if timeout_ms > 0:
        budgets.append(float(timeout_ms))
    if time_remaining is not None:
        budgets.append(max(0.0, time_remaining * 1000.0))
    if not budgets:
        return None
    return int(min(budgets))


def _abort(
    context: grpc.ServicerContext,
    code: int,
    message: str,
    *,
    status_code: grpc.StatusCode | None = None,
    metadata: dict[str, str] | None = None,
) -> None:
    detail = make_error_detail(code, message, metadata=metadata)
    context.set_trailing_metadata(error_detail_to_metadata(detail))
    status = status_code if status_code is not None else error_status_code(code)
    context.abort(status, error_detail_to_json(detail))


class AgentGrpcServicer(agent_pb2_grpc.AgentServiceServicer):
    """AgentService implementation backed by a local Agent instance."""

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
        """Return the spec advertised by this servicer."""
        return self._spec

    def GetSpec(  # noqa: N802
        self,
        request: agent_pb2.Empty,
        context: grpc.ServicerContext,
    ) -> agent_pb2.AgentSpec:
        """Return the immutable AgentSpec of the running agent."""
        del request, context
        return agent_spec_to_proto(self._spec)

    def Health(  # noqa: N802
        self,
        request: agent_pb2.Empty,
        context: grpc.ServicerContext,
    ) -> agent_pb2.HealthStatus:
        """Report serving state, identity, and protocol version."""
        del request, context
        return agent_pb2.HealthStatus(
            state=agent_pb2.HealthStatus.SERVING,
            message="ready",
            protocol_version=PROTOCOL_VERSION,
            agent_id=self._spec.id,
            agent_version=self._spec.version,
        )

    def Run(  # noqa: N802
        self,
        request: agent_pb2.RunRequest,
        context: grpc.ServicerContext,
    ) -> agent_pb2.RunResponse:
        """Execute one step of a workflow."""
        start = time.monotonic()
        timeout_ms = _system_timeout_ms(request.timeout_ms, context.time_remaining())
        self._validate_request(request, timeout_ms, context)
        payload = self._resolve_request_payload(request, context)
        output = self._execute(payload, context)
        elapsed_ms = (time.monotonic() - start) * 1000.0
        if timeout_ms is not None and elapsed_ms > timeout_ms:
            _abort(
                context,
                agent_pb2.ERROR_CODE_TIMEOUT,
                f"agent exceeded timeout of {timeout_ms} ms",
            )
        result = self._encode_output(output, request, context)
        return agent_pb2.RunResponse(result=step_result_to_proto(result))

    def _validate_request(
        self,
        request: agent_pb2.RunRequest,
        timeout_ms: int | None,
        context: grpc.ServicerContext,
    ) -> None:
        if request.protocol_version and request.protocol_version != PROTOCOL_VERSION:
            _abort(
                context,
                agent_pb2.ERROR_CODE_INVALID_REQUEST,
                f"unsupported protocol_version {request.protocol_version!r}",
            )
        if request.agent_id and request.agent_id != self._spec.id:
            _abort(
                context,
                agent_pb2.ERROR_CODE_INVALID_REQUEST,
                f"request targets agent {request.agent_id!r}, server serves {self._spec.id!r}",
            )
        if request.task_type and request.task_type not in self._spec.capabilities:
            _abort(
                context,
                agent_pb2.ERROR_CODE_INVALID_REQUEST,
                f"agent {self._spec.id!r} does not support task_type {request.task_type!r}",
            )
        if timeout_ms is not None and timeout_ms <= 0:
            _abort(context, agent_pb2.ERROR_CODE_TIMEOUT, "execution deadline already expired")

    def _resolve_request_payload(
        self,
        request: agent_pb2.RunRequest,
        context: grpc.ServicerContext,
    ) -> dict[str, Any]:
        input_payload: dict[str, Any] | None = None
        if request.HasField("input_json"):
            try:
                decoded = json.loads(request.input_json)
            except json.JSONDecodeError as exc:
                _abort(
                    context,
                    agent_pb2.ERROR_CODE_INVALID_INPUT,
                    f"input_json is not valid JSON: {exc.msg}",
                )
            if not isinstance(decoded, dict):
                _abort(context, agent_pb2.ERROR_CODE_INVALID_INPUT, "input_json must be a JSON object")
            input_payload = decoded
        try:
            payload = resolve_payload(
                self._spec,
                input_payload=input_payload,
                instruction=request.instruction,
            )
            validate_payload(payload, self._spec.input_schema, name="input")
        except Exception as exc:  # noqa: BLE001
            _abort(context, agent_pb2.ERROR_CODE_INVALID_INPUT, str(exc))
        return payload

    def _execute(self, payload: dict[str, Any], context: grpc.ServicerContext) -> dict[str, Any]:
        try:
            output = self._agent.run(payload)
        except Exception as exc:  # noqa: BLE001
            _abort(
                context,
                agent_pb2.ERROR_CODE_AGENT_FAILURE,
                f"{type(exc).__name__}: {exc}",
            )
        if not isinstance(output, dict):
            _abort(context, agent_pb2.ERROR_CODE_AGENT_FAILURE, "agent returned a non-object output")
        try:
            validate_payload(output, self._spec.output_schema, name="output")
        except Exception as exc:  # noqa: BLE001
            _abort(context, agent_pb2.ERROR_CODE_AGENT_FAILURE, str(exc))
        return output

    def _encode_output(
        self,
        output: dict[str, Any],
        request: agent_pb2.RunRequest,
        context: grpc.ServicerContext,
    ) -> StepResult:
        try:
            return encode_step_result(
                output,
                workflow_id=request.workflow_id,
                step_id=request.step_id,
                artifact_store=self._artifact_store,
                max_inline_bytes=self._max_inline_bytes,
            )
        except Exception as exc:
            _abort(context, agent_pb2.ERROR_CODE_RESOURCE_EXHAUSTED, str(exc))
            raise  # pragma: no cover - _abort always raises


class GrpcAgentServer:
    """Managed gRPC server exposing one agent over AgentService."""

    def __init__(  # noqa: PLR0913
        self,
        agent: Agent,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        artifact_store: Any | None = None,
        max_inline_bytes: int = MAX_INLINE_RESULT_BYTES,
        max_workers: int = 4,
        advertise_grpc_runtime: bool = True,
        spec: AgentSpec | None = None,
    ) -> None:
        self._agent = agent
        self._host = host
        self._server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=max_workers),
            options=_GRPC_OPTIONS,
        )
        bound_port = self._server.add_insecure_port(f"{host}:{port}")
        if bound_port == 0:
            msg = f"failed to bind gRPC server on {host}:{port}"
            raise RuntimeError(msg)
        self._port = bound_port
        self._endpoint = f"{host}:{bound_port}"
        resolved_spec = spec or self._spec_with_runtime(agent.spec, advertise_grpc_runtime)
        self._servicer = AgentGrpcServicer(
            agent,
            spec=resolved_spec,
            artifact_store=artifact_store,
            max_inline_bytes=max_inline_bytes,
        )
        agent_pb2_grpc.add_AgentServiceServicer_to_server(self._servicer, self._server)
        self._started = False

    def _spec_with_runtime(self, spec: AgentSpec, advertise_grpc_runtime: bool) -> AgentSpec:
        if not advertise_grpc_runtime or spec.runtime.kind == "grpc":
            return spec
        runtime = RuntimeSpec(kind="grpc", endpoint=self._endpoint)
        return spec.model_copy(update={"runtime": runtime})

    @property
    def endpoint(self) -> str:
        """Return the bound host:port endpoint."""
        return self._endpoint

    @property
    def port(self) -> int:
        """Return the bound TCP port."""
        return self._port

    @property
    def spec(self) -> AgentSpec:
        """Return the AgentSpec advertised by the server."""
        return self._servicer.spec

    @property
    def agent(self) -> Agent:
        """Return the underlying agent instance."""
        return self._agent

    def start(self) -> GrpcAgentServer:
        """Start serving requests and return this server."""
        if not self._started:
            self._server.start()
            self._started = True
        return self

    def stop(self, grace: float | None = None) -> None:
        """Stop the gRPC server, optionally waiting for active calls."""
        self._server.stop(grace)
        self._started = False

    def wait_for_termination(self, timeout: float | None = None) -> bool:
        """Block until the server terminates or the timeout expires."""
        return self._server.wait_for_termination(timeout)

    def __enter__(self) -> Self:
        """Start the server when entering a context manager."""
        return self.start()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Stop the server when leaving a context manager."""
        self.stop()


def start_seed_servers(
    *,
    artifact_store: Any | None = None,
    max_inline_bytes: int = MAX_INLINE_RESULT_BYTES,
    host: str = "127.0.0.1",
) -> list[GrpcAgentServer]:
    """Start one gRPC server per seed stub agent on ephemeral localhost ports."""
    from mesh_agents.stubs import SEED_AGENTS  # noqa: PLC0415

    servers: list[GrpcAgentServer] = []
    for agent in SEED_AGENTS:
        server = GrpcAgentServer(
            agent,
            host=host,
            artifact_store=artifact_store,
            max_inline_bytes=max_inline_bytes,
        )
        servers.append(server.start())
    return servers


def stop_servers(servers: Iterable[GrpcAgentServer], *, grace: float | None = None) -> None:
    """Stop a collection of gRPC servers."""
    for server in servers:
        server.stop(grace)


__all__ = [
    "AgentGrpcServicer",
    "GrpcAgentServer",
    "start_seed_servers",
    "stop_servers",
]
