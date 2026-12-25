"""End-to-end PoC-3 checks for fake planning, routing, and DAG execution."""

from __future__ import annotations

from mesh_agents import GrpcAgentServer, keyword_lookup, seed_manifests, summarize
from mesh_contracts import PROTOCOL_VERSION, AgentManifest, StepResult, parse_manifest
from mesh_core import (
    BROKEN_PLANS,
    PLAN_FIXTURES,
    AgentProviderResolver,
    Executor,
    FakePlanner,
    GrpcAgentProvider,
    Router,
    plan_with_retry,
)
from mesh_registry import CapabilityRegistry


def _grpc_manifest(server: GrpcAgentServer, *, version: str = "1.0.0") -> AgentManifest:
    spec = server.spec.model_copy(update={"version": version})
    return parse_manifest({"protocol_version": PROTOCOL_VERSION, "spec": spec.model_dump(mode="json")})


def test_poc3_e2e_inprocess_fan_in_pipeline() -> None:
    """A fixture request produces a validated DAG whose fan-in results reach the finalizer."""
    with CapabilityRegistry() as registry:
        for manifest in seed_manifests():
            registry.register(manifest)
        planner = FakePlanner(PLAN_FIXTURES)

        plan = plan_with_retry(planner, "fan-in", catalog=registry.catalog())
        assert [step.id for step in plan.steps] == ["lookup_a", "lookup_b", "summary"]
        assert [step.task_type for step in plan.steps] == ["keyword_lookup", "keyword_lookup", "summarize"]
        assert plan.steps[2].depends_on == ["lookup_a", "lookup_b"]

        with AgentProviderResolver(registry) as resolver:
            result = Executor(router=Router(registry), resolver=resolver).execute(
                plan,
                workflow_id="poc3-inprocess",
            )

    assert result.workflow_id == "poc3-inprocess"
    assert result.order == ("lookup_a", "lookup_b", "summary")
    assert result.results["lookup_a"] == StepResult.success({"matches": ["mesh", "grpc"]})
    assert result.results["lookup_b"] == StepResult.success({"matches": ["dag"]})
    assert result.results["summary"] == StepResult.success({"summary": "Combined results."})
    assert len(planner.calls) == 1
    assert planner.calls[0].feedback is None


def test_poc3_e2e_grpc_fan_in_pipeline() -> None:
    """The same validated DAG runs through gRPC agent servers using grpc runtime specs."""
    with GrpcAgentServer(keyword_lookup) as lookup_server, GrpcAgentServer(summarize) as summary_server:
        assert lookup_server.spec.runtime.kind == "grpc"
        with CapabilityRegistry() as registry:
            registry.register(_grpc_manifest(lookup_server))
            registry.register(_grpc_manifest(summary_server))
            planner = FakePlanner(PLAN_FIXTURES)
            plan = plan_with_retry(planner, "fan-in", catalog=registry.catalog())
            with AgentProviderResolver(registry) as resolver:
                result = Executor(router=Router(registry), resolver=resolver).execute(
                    plan,
                    workflow_id="poc3-grpc",
                )
                assert isinstance(resolver.resolve("keyword_lookup"), GrpcAgentProvider)

    assert result.workflow_id == "poc3-grpc"
    assert result.order == ("lookup_a", "lookup_b", "summary")
    assert result.results["lookup_a"] == StepResult.success({"matches": ["mesh", "grpc"]})
    assert result.results["lookup_b"] == StepResult.success({"matches": ["dag"]})
    assert result.results["summary"] == StepResult.success({"summary": "Combined results."})


def test_poc3_validation_retry_then_inprocess_execution() -> None:
    """A broken fixture triggers validation feedback, then the corrected plan executes."""
    with CapabilityRegistry() as registry:
        for manifest in seed_manifests():
            registry.register(manifest)
        planner = FakePlanner(
            {
                "recover": [
                    BROKEN_PLANS["dangling-dependency"],
                    PLAN_FIXTURES["simple"],
                ]
            }
        )

        plan = plan_with_retry(planner, "recover", catalog=registry.catalog())
        assert [step.id for step in plan.steps] == ["summary"]
        assert len(planner.calls) == 2
        feedback = planner.calls[1].feedback
        assert feedback is not None
        assert "missing" in feedback

        with AgentProviderResolver(registry) as resolver:
            result = Executor(router=Router(registry), resolver=resolver).execute(
                plan,
                workflow_id="poc3-retry",
            )

    assert result.results["summary"] == StepResult.success({"summary": "Hello world."})
