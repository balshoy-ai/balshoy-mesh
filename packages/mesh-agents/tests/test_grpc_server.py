"""Tests for gRPC AgentService servers serving seed stub agents."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import grpc
import pytest
from mesh_agents import GrpcAgentServer, keyword_lookup, start_seed_servers, stop_servers, summarize
from mesh_artifacts import LocalArtifactStore
from mesh_contracts import PROTOCOL_VERSION, RuntimeSpec
from mesh_contracts.proto import agent_pb2, agent_pb2_grpc
from mesh_contracts.transport import parse_error_detail, proto_to_agent_spec, proto_to_step_result

if TYPE_CHECKING:
    from pathlib import Path


def _stub(server: GrpcAgentServer) -> agent_pb2_grpc.AgentServiceStub:
    channel = grpc.insecure_channel(server.endpoint)
    return agent_pb2_grpc.AgentServiceStub(channel)


def test_server_get_spec_and_health() -> None:
    """GetSpec advertises the agent with grpc runtime and Health reports serving."""
    with GrpcAgentServer(keyword_lookup) as server:
        assert server.spec.runtime == RuntimeSpec(kind="grpc", endpoint=server.endpoint)
        with grpc.insecure_channel(server.endpoint) as channel:
            stub = agent_pb2_grpc.AgentServiceStub(channel)
            spec = proto_to_agent_spec(stub.GetSpec(agent_pb2.Empty(), timeout=5))
            assert spec.id == keyword_lookup.spec.id
            assert spec.capabilities == keyword_lookup.spec.capabilities
            assert spec.runtime.endpoint == server.endpoint

            health = stub.Health(agent_pb2.Empty(), timeout=5)
            assert health.state == agent_pb2.HealthStatus.SERVING
            assert health.protocol_version == PROTOCOL_VERSION
            assert health.agent_id == keyword_lookup.spec.id


def test_server_run_success_and_invalid_input_error_detail() -> None:
    """Run returns a StepResult and reports invalid input as structured gRPC error."""
    with GrpcAgentServer(keyword_lookup) as server:
        with grpc.insecure_channel(server.endpoint) as channel:
            stub = agent_pb2_grpc.AgentServiceStub(channel)
            request = agent_pb2.RunRequest(
                workflow_id="wf",
                step_id="s1",
                task_type="keyword_lookup",
                protocol_version=PROTOCOL_VERSION,
                agent_id="keyword_lookup",
                input_json=json.dumps({"keywords": ["mesh", "missing"]}),
                timeout_ms=5000,
            )
            response = stub.Run(request, timeout=5)
            result = proto_to_step_result(response.result)
            assert result.output == {"matches": ["mesh"]}

            bad_request = agent_pb2.RunRequest(
                workflow_id="wf",
                step_id="s1",
                task_type="keyword_lookup",
                protocol_version=PROTOCOL_VERSION,
                input_json=json.dumps({"unexpected": True}),
                timeout_ms=5000,
            )
            with pytest.raises(grpc.RpcError) as exc:
                stub.Run(bad_request, timeout=5)
            error = exc.value
            assert error.code() == grpc.StatusCode.INVALID_ARGUMENT
            detail = parse_error_detail(error.details(), error.trailing_metadata())
            assert detail is not None
            assert detail.code == agent_pb2.ERROR_CODE_INVALID_INPUT


def test_server_large_output_uses_result_ref(tmp_path: Path) -> None:
    """Outputs above the inline limit are stored in the artifact store."""
    store = LocalArtifactStore(tmp_path / "artifacts")
    long_text = "x" * 500
    with GrpcAgentServer(summarize, artifact_store=store, max_inline_bytes=32) as server:
        with grpc.insecure_channel(server.endpoint) as channel:
            stub = agent_pb2_grpc.AgentServiceStub(channel)
            request = agent_pb2.RunRequest(
                workflow_id="wf-1",
                step_id="step-1",
                task_type="summarize",
                protocol_version=PROTOCOL_VERSION,
                input_json=json.dumps({"text": long_text}),
                timeout_ms=5000,
            )
            response = stub.Run(request, timeout=5)
            result = proto_to_step_result(response.result)
            assert result.status == "ok"
            assert result.output is None
            assert result.result_ref is not None
            assert result.result_ref.name.startswith("results/wf-1/step-1-")
            assert json.loads(store.get(result.result_ref)) == {"summary": long_text[:200]}


def test_start_seed_servers_starts_each_seed_agent() -> None:
    """All seed stub agents can be served concurrently on localhost."""
    servers = start_seed_servers()
    try:
        ids = {server.spec.id for server in servers}
        assert ids == {"keyword_lookup", "summarize", "extract", "translate"}
        for server in servers:
            assert server.spec.runtime.kind == "grpc"
    finally:
        stop_servers(servers)
