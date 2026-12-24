"""End-to-end PoC-2 checks across registry, gRPC server, and core providers."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any

import pytest
from mesh_agents import GrpcAgentServer, keyword_lookup, seed_manifests, summarize
from mesh_artifacts import LocalArtifactStore
from mesh_contracts import PROTOCOL_VERSION, AgentManifest, AgentSpec, RuntimeSpec, StepResult, parse_manifest
from mesh_core import (
    AgentProviderResolver,
    GrpcAgentProvider,
    InProcessAgentProvider,
    StepRequest,
    UnsupportedRuntimeError,
)
from mesh_registry import CapabilityRegistry

if TYPE_CHECKING:
    from pathlib import Path


class _SlowAgent:
    spec = AgentSpec(
        id="slow",
        version="1.0.0",
        capabilities=["slow"],
        description="Sleeps to exercise timeouts.",
        input_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        output_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        runtime=RuntimeSpec(kind="inprocess", entrypoint="tests.test_poc2_integration:slow_agent"),
    )

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        time.sleep(0.15)
        return {"text": payload["text"]}


class _FailingAgent:
    spec = AgentSpec(
        id="failing",
        version="1.0.0",
        capabilities=["failing"],
        description="Always raises an error.",
        input_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        output_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        runtime=RuntimeSpec(kind="inprocess", entrypoint="tests.test_poc2_integration:failing_agent"),
    )

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        msg = "boom"
        raise RuntimeError(msg)


slow_agent = _SlowAgent()
failing_agent = _FailingAgent()


def _grpc_manifest(server: GrpcAgentServer, *, version: str = "1.0.0") -> AgentManifest:
    spec = server.spec.model_copy(update={"version": version})
    return parse_manifest({"protocol_version": PROTOCOL_VERSION, "spec": spec.model_dump(mode="json")})


def test_poc2_grpc_call_through_registry_resolver() -> None:
    """Registry resolves a grpc agent spec and the orchestrator calls it over localhost."""

    class _AgentStub:
        spec = keyword_lookup.spec
        run = staticmethod(keyword_lookup.run)

    with GrpcAgentServer(_AgentStub()) as server:
        assert server.spec.runtime.kind == "grpc"
        with CapabilityRegistry() as registry:
            registry.register(_grpc_manifest(server))
            with AgentProviderResolver(registry) as resolver:
                provider = resolver.resolve("keyword_lookup")
                assert isinstance(provider, GrpcAgentProvider)
                assert provider.endpoint == server.endpoint
                assert provider.health().serving
                result = provider.run(
                    StepRequest(
                        workflow_id="wf-1",
                        step_id="lookup",
                        task_type="keyword_lookup",
                        payload={"keywords": ["mesh", "grpc", "missing"]},
                    )
                )
                assert result == StepResult.success({"matches": ["mesh", "grpc"]})


def test_poc2_inprocess_and_grpc_providers_are_interchangeable(tmp_path: Path) -> None:
    """The same requests produce identical StepResults through both providers."""
    store = LocalArtifactStore(tmp_path / "artifacts")
    request = StepRequest(
        workflow_id="wf-2",
        step_id="lookup",
        task_type="keyword_lookup",
        instruction="mesh, grpc",
        payload={"keywords": ["mesh", "missing"]},
    )
    inprocess = InProcessAgentProvider(keyword_lookup, artifact_store=store)
    with GrpcAgentServer(keyword_lookup, artifact_store=store) as server:
        grpc_provider = GrpcAgentProvider(server.endpoint, agent_id="keyword_lookup")
        try:
            assert inprocess.health() == grpc_provider.health()
            assert inprocess.run(request) == grpc_provider.run(request)

            bad_request = StepRequest(
                workflow_id="wf-2",
                step_id="lookup",
                payload={"unexpected": True},
            )
            assert inprocess.run(bad_request) == grpc_provider.run(bad_request)
        finally:
            grpc_provider.close()


def test_poc2_large_output_result_ref_matches_between_providers(tmp_path: Path) -> None:
    """Large outputs map to identical result_ref values for both providers."""
    store = LocalArtifactStore(tmp_path / "artifacts")
    request = StepRequest(
        workflow_id="wf-large",
        step_id="summary",
        task_type="summarize",
        payload={"text": "x" * 1000},
    )
    inprocess = InProcessAgentProvider(summarize, artifact_store=store, max_inline_bytes=32)
    with GrpcAgentServer(summarize, artifact_store=store, max_inline_bytes=32) as server:
        grpc_provider = GrpcAgentProvider(server.endpoint, agent_id="summarize")
        try:
            inprocess_result = inprocess.run(request)
            grpc_result = grpc_provider.run(request)
        finally:
            grpc_provider.close()
    assert inprocess_result.status == "ok"
    assert inprocess_result.output is None
    assert inprocess_result.result_ref is not None
    assert inprocess_result == grpc_result
    assert json.loads(store.get(inprocess_result.result_ref)) == {"summary": "x" * 200}


def test_poc2_server_error_and_timeout_map_to_step_result() -> None:
    """Server failures and expired deadlines become explicit failed StepResults."""
    with GrpcAgentServer(failing_agent) as failing_server:
        provider = GrpcAgentProvider(failing_server.endpoint, agent_id="failing")
        try:
            result = provider.run(StepRequest(payload={"text": "hi"}))
        finally:
            provider.close()
    assert result.status == "error"
    assert result.error is not None
    assert result.error.startswith("agent_failure:")
    assert "boom" in result.error

    inprocess_failing = InProcessAgentProvider(failing_agent)
    assert inprocess_failing.run(StepRequest(payload={"text": "hi"})) == result

    with GrpcAgentServer(slow_agent) as slow_server:
        provider = GrpcAgentProvider(slow_server.endpoint, agent_id="slow")
        try:
            timeout_result = provider.run(StepRequest(payload={"text": "wait"}, timeout_seconds=0.03))
        finally:
            provider.close()
    assert timeout_result.status == "error"
    assert timeout_result.error is not None
    assert timeout_result.error.startswith("timeout:")

    inprocess_timeout = InProcessAgentProvider(slow_agent).run(
        StepRequest(payload={"text": "wait"}, timeout_seconds=0.03)
    )
    assert inprocess_timeout.status == "error"
    assert inprocess_timeout.error is not None
    assert inprocess_timeout.error.startswith("timeout:")


def test_poc2_resolver_handles_inprocess_and_grpc_runtimes() -> None:
    """RuntimeSpec resolution selects inprocess and grpc providers from the registry."""
    servers = []
    with CapabilityRegistry() as registry:
        for manifest in seed_manifests():
            registry.register(manifest)
        with AgentProviderResolver(registry) as local_resolver:
            local_provider = local_resolver.resolve("summarize")
            assert isinstance(local_provider, InProcessAgentProvider)
            assert local_provider.run(StepRequest(payload={"text": "Hello. World."})).output == {"summary": "Hello."}

        server = GrpcAgentServer(keyword_lookup).start()
        servers.append(server)
        grpc_manifest = _grpc_manifest(server, version="1.0.1")
        registry.register(grpc_manifest)
        with AgentProviderResolver(registry) as grpc_resolver:
            grpc_provider = grpc_resolver.resolve("keyword_lookup")
            assert isinstance(grpc_provider, GrpcAgentProvider)
            result = grpc_provider.run(StepRequest(payload={"keywords": ["dag"]}))
            assert result.output == {"matches": ["dag"]}

        unsupported_spec = keyword_lookup.spec.model_copy(
            update={
                "id": "http_agent",
                "capabilities": ["http_task"],
                "runtime": RuntimeSpec(kind="http", endpoint="http://localhost:8000"),
            }
        )
        unsupported_manifest = parse_manifest(
            {"protocol_version": PROTOCOL_VERSION, "spec": unsupported_spec.model_dump(mode="json")}
        )
        registry.register(unsupported_manifest)
        with AgentProviderResolver(registry) as unsupported_resolver, pytest.raises(UnsupportedRuntimeError):
            unsupported_resolver.resolve("http_task")
    for server in servers:
        server.stop()


def test_poc2_health_reports_not_serving_for_unreachable_endpoint() -> None:
    """Health checks fail softly with not_serving when the endpoint is unreachable."""
    provider = GrpcAgentProvider("127.0.0.1:1", timeout_seconds=0.2)
    try:
        health = provider.health()
    finally:
        provider.close()
    assert health.state == "not_serving"
