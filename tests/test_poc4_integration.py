"""End-to-end PoC-4 checks for finalization and the OpenAI-compatible gateway."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient
from mesh_agents import seed_agents, seed_manifests
from mesh_contracts import PROTOCOL_VERSION, AgentManifest, AgentSpec, RuntimeSpec, parse_manifest
from mesh_core import (
    PLAN_FIXTURES,
    AgentProviderResolver,
    ExecutionResult,
    Executor,
    FakePlanner,
    Orchestrator,
    Router,
)
from mesh_gateway import create_app
from mesh_registry import CapabilityRegistry


class _FailingAgent:
    spec = AgentSpec(
        id="failing",
        version="1.0.0",
        capabilities=["failing"],
        description="Always fails for error-finalization tests.",
        input_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        output_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        runtime=RuntimeSpec(kind="inprocess", entrypoint="tests.test_poc4_integration:_failing_agent"),
    )

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        msg = "boom"
        raise RuntimeError(msg)


_failing_agent = _FailingAgent()


def _failing_manifest() -> AgentManifest:
    return parse_manifest({"protocol_version": PROTOCOL_VERSION, "spec": _failing_agent.spec.model_dump(mode="json")})


def _make_client() -> TestClient:
    registry = CapabilityRegistry()
    for manifest in seed_manifests():
        registry.register(manifest)
    registry.register(_failing_manifest())
    planner = FakePlanner(
        {
            **PLAN_FIXTURES,
            "explode": {
                "steps": [
                    {"id": "fail", "task_type": "failing", "instruction": "explode", "depends_on": []},
                    {
                        "id": "dependent",
                        "task_type": "summarize",
                        "instruction": "needs result",
                        "depends_on": ["fail"],
                    },
                    {"id": "independent", "task_type": "summarize", "instruction": "Still works.", "depends_on": []},
                ]
            },
        }
    )
    local_agents = {**{agent.spec.id: agent for agent in seed_agents()}, "failing": _failing_agent}
    resolver = AgentProviderResolver(registry, local_agents=local_agents)
    executor = Executor(router=Router(registry), resolver=resolver)
    orchestrator = Orchestrator(registry=registry, planner=planner, executor=executor)
    app = create_app(orchestrator, clock=lambda: 1700000000.0)
    return TestClient(app)


def _chat(client: TestClient, content: str) -> Any:
    return client.post(
        "/v1/chat/completions",
        json={"model": "agentic-mesh", "messages": [{"role": "user", "content": content}]},
    )


def test_poc4_http_simple_request_is_reproducible_openai_response() -> None:
    """A simple HTTP request runs the full stub contour and returns a stable response."""
    client = _make_client()

    first = _chat(client, "simple")
    second = _chat(client, "simple")

    assert first.status_code == 200
    assert first.json() == second.json()
    payload = first.json()
    assert payload["model"] == "agentic-mesh"
    assert payload["object"] == "chat.completion"
    content = payload["choices"][0]["message"]["content"]
    assert "## summary (summarize)" in content
    assert '{"summary":"Hello world."}' in content
    assert payload["usage"]["total_tokens"] == payload["usage"]["prompt_tokens"] + payload["usage"]["completion_tokens"]


def test_poc4_http_chain_request_preserves_all_step_facts() -> None:
    """A dependent chain returns facts from both steps in topological order."""
    client = _make_client()

    response = _chat(client, "chain")

    assert response.status_code == 200
    content = response.json()["choices"][0]["message"]["content"]
    assert content.index("## extract (extract)") < content.index("## summary (summarize)")
    assert '{"items":["alpha","beta"]}' in content
    assert '{"summary":"alpha beta"}' in content


def test_poc4_http_fan_in_request_runs_all_stub_steps() -> None:
    """Fan-in plans execute lookup steps and summarize their combined result over HTTP."""
    client = _make_client()

    response = _chat(client, "fan-in")

    assert response.status_code == 200
    content = response.json()["choices"][0]["message"]["content"]
    assert '## lookup_a (keyword_lookup)\n{"matches":["mesh","grpc"]}' in content
    assert '## lookup_b (keyword_lookup)\n{"matches":["dag"]}' in content
    assert '{"summary":"Combined results."}' in content


def test_poc4_http_step_errors_are_explicit_in_answer() -> None:
    """Failed steps and blocked dependents are visible in the final answer."""
    client = _make_client()

    response = _chat(client, "explode")

    assert response.status_code == 200
    content = response.json()["choices"][0]["message"]["content"]
    assert "## fail (failing)\nerror: agent_failure: RuntimeError: boom" in content
    assert "## dependent (summarize)\nerror: dependency_failed:" in content
    assert '## independent (summarize)\n{"summary":"Still works."}' in content


def test_poc4_http_plan_error_returns_openai_error() -> None:
    """An unknown request has no fixture and maps to an explicit 422 plan error."""
    client = _make_client()

    response = _chat(client, "unknown-request")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "plan_error"


def test_poc4_orchestrator_usage_is_sum_over_steps() -> None:
    """Orchestrator usage equals the sum of prompt and completion tokens over all steps."""
    registry = CapabilityRegistry()
    for manifest in seed_manifests():
        registry.register(manifest)
    local_agents = {agent.spec.id: agent for agent in seed_agents()}
    with AgentProviderResolver(registry, local_agents=local_agents) as resolver:
        orchestrator = Orchestrator(
            registry=registry,
            planner=FakePlanner(PLAN_FIXTURES),
            executor=Executor(router=Router(registry), resolver=resolver),
        )
        result = orchestrator.run("fan-in")

    assert isinstance(result.execution, ExecutionResult)
    assert result.workflow_id.startswith("wf-")
    assert len(result.execution.order) == 3
    assert result.final_result.usage.prompt_tokens == 6
    assert result.final_result.usage.total_tokens == (
        result.final_result.usage.prompt_tokens + result.final_result.usage.completion_tokens
    )
