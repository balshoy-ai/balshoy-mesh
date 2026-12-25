"""Unit tests for deterministic DAG execution and failure propagation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from mesh_agents import keyword_lookup, seed_manifests
from mesh_contracts import PROTOCOL_VERSION, AgentManifest, AgentSpec, Plan, Step, StepResult, parse_manifest
from mesh_core import (
    AgentHealth,
    Executor,
    Router,
    StepRequest,
    UnsupportedRuntimeError,
    topological_order,
)
from mesh_registry import CapabilityRegistry

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


def _manifest(
    agent_id: str = "failing_agent",
    *,
    capability: str = "failing",
    version: str = "1.0.0",
) -> AgentManifest:
    spec = keyword_lookup.spec.model_copy(update={"id": agent_id, "version": version, "capabilities": [capability]})
    return parse_manifest({"protocol_version": PROTOCOL_VERSION, "spec": spec.model_dump(mode="json")})


class _RecordingProvider:
    def __init__(self, spec: AgentSpec, handler: Callable[[StepRequest], StepResult] | None = None) -> None:
        self._spec = spec
        self._handler = handler
        self.requests: list[StepRequest] = []

    @property
    def spec(self) -> AgentSpec:
        return self._spec

    def get_spec(self) -> AgentSpec:
        return self._spec

    def health(self) -> AgentHealth:
        return AgentHealth(state="serving", agent_id=self._spec.id, agent_version=self._spec.version)

    def run(self, request: StepRequest) -> StepResult:
        self.requests.append(request)
        if self._handler is not None:
            return self._handler(request)
        return StepResult.success({"instruction": request.instruction})

    def close(self) -> None:
        return None


class _RecordingResolver:
    def __init__(self, handler: Callable[[StepRequest], StepResult] | None = None) -> None:
        self._handler = handler
        self.providers: dict[str, _RecordingProvider] = {}

    def provider_for_spec(self, spec: AgentSpec) -> _RecordingProvider:
        provider = self.providers.get(spec.id)
        if provider is None:
            provider = _RecordingProvider(spec, self._handler)
            self.providers[spec.id] = provider
        return provider


@pytest.fixture
def registry() -> Iterator[CapabilityRegistry]:
    """Provide a registry with seed agents plus a capability that always fails in tests."""
    with CapabilityRegistry() as instance:
        for manifest in seed_manifests():
            instance.register(manifest)
        instance.register(_manifest())
        yield instance


def _fan_in_handler(request: StepRequest) -> StepResult:
    if request.dependencies:
        return StepResult.success({"deps": sorted(request.dependencies)})
    return StepResult.success({"instruction": request.instruction})


def _failing_handler(request: StepRequest) -> StepResult:
    if request.step_id == "fail":
        return StepResult.failure("agent_failure: boom")
    return StepResult.success({"instruction": request.instruction})


def test_topological_order_is_stable_by_plan_order() -> None:
    """Topological ordering preserves plan order among simultaneously ready steps."""
    plan = Plan(
        steps=[
            Step(id="merge", task_type="summarize", instruction="merge", depends_on=["a", "b"]),
            Step(id="b", task_type="summarize", instruction="b"),
            Step(id="a", task_type="summarize", instruction="a"),
        ]
    )

    assert topological_order(plan) == ["b", "a", "merge"]


def test_executor_fan_in_passes_all_dependency_results(registry: CapabilityRegistry) -> None:
    """A dependent step receives results for every dependency keyed by step id."""
    resolver = _RecordingResolver(handler=_fan_in_handler)
    executor = Executor(router=Router(registry), resolver=resolver, timeout_seconds=2.5)
    plan = Plan(
        steps=[
            Step(id="merge", task_type="summarize", instruction="merge", depends_on=["lookup_a", "lookup_b"]),
            Step(id="lookup_b", task_type="keyword_lookup", instruction="b"),
            Step(id="lookup_a", task_type="keyword_lookup", instruction="a"),
        ]
    )

    result = executor.execute(plan, workflow_id="wf-fan-in")

    assert result.workflow_id == "wf-fan-in"
    assert result.order == ("lookup_b", "lookup_a", "merge")
    assert all(step_result.status == "ok" for step_result in result.results.values())
    assert result.results["merge"].output == {"deps": ["lookup_a", "lookup_b"]}
    merge_request = resolver.providers["summarize"].requests[0]
    assert set(merge_request.dependencies) == {"lookup_a", "lookup_b"}
    assert merge_request.dependencies["lookup_a"] == result.results["lookup_a"]
    assert merge_request.dependencies["lookup_b"] == result.results["lookup_b"]
    assert merge_request.workflow_id == "wf-fan-in"
    assert merge_request.step_id == "merge"
    assert merge_request.timeout_seconds == 2.5
    keyword_requests = resolver.providers["keyword_lookup"].requests
    assert [request.step_id for request in keyword_requests] == ["lookup_b", "lookup_a"]


def test_executor_runs_two_steps_of_same_task_type(registry: CapabilityRegistry) -> None:
    """Two independent steps sharing a task type both execute with their own inputs."""
    resolver = _RecordingResolver()
    executor = Executor(router=Router(registry), resolver=resolver)
    plan = Plan(
        steps=[
            Step(id="first", task_type="summarize", instruction="first text"),
            Step(id="second", task_type="summarize", instruction="second text"),
        ]
    )

    result = executor.execute(plan)

    assert result.order == ("first", "second")
    assert result.results["first"].output == {"instruction": "first text"}
    assert result.results["second"].output == {"instruction": "second text"}
    requests = resolver.providers["summarize"].requests
    assert [request.step_id for request in requests] == ["first", "second"]
    assert [request.instruction for request in requests] == ["first text", "second text"]


def test_executor_stops_dependents_after_step_failure(registry: CapabilityRegistry) -> None:
    """A failed step blocks its dependents while unrelated steps still run."""
    resolver = _RecordingResolver(handler=_failing_handler)
    executor = Executor(router=Router(registry), resolver=resolver)
    plan = Plan(
        steps=[
            Step(id="fail", task_type="failing", instruction="explode"),
            Step(id="dependent", task_type="summarize", instruction="needs fail", depends_on=["fail"]),
            Step(id="independent", task_type="summarize", instruction="still runs"),
        ]
    )

    result = executor.execute(plan)

    assert result.results["fail"] == StepResult.failure("agent_failure: boom")
    dependent = result.results["dependent"]
    assert dependent.status == "error"
    assert dependent.error is not None
    assert dependent.error.startswith("dependency_failed:")
    assert "fail" in dependent.error
    assert "boom" in dependent.error
    assert result.results["independent"].status == "ok"
    summarize_requests = resolver.providers["summarize"].requests
    assert [request.step_id for request in summarize_requests] == ["independent"]


def test_executor_maps_routing_error_and_blocks_dependents(registry: CapabilityRegistry) -> None:
    """An unroutable task type becomes a failed step and blocks its dependents."""
    resolver = _RecordingResolver()
    executor = Executor(router=Router(registry), resolver=resolver)
    plan = Plan(
        steps=[
            Step(id="unknown", task_type="unknown_task", instruction="x"),
            Step(id="dependent", task_type="summarize", instruction="depends", depends_on=["unknown"]),
        ]
    )

    result = executor.execute(plan)

    unknown = result.results["unknown"]
    assert unknown.status == "error"
    assert unknown.error is not None
    assert unknown.error.startswith("routing_error:")
    assert "unknown_task" in unknown.error
    dependent = result.results["dependent"]
    assert dependent.status == "error"
    assert dependent.error is not None
    assert dependent.error.startswith("dependency_failed:")
    assert resolver.providers == {}


def test_executor_maps_runtime_resolution_error(registry: CapabilityRegistry) -> None:
    """A provider resolution failure becomes an explicit runtime_error step result."""

    class _BrokenResolver:
        def provider_for_spec(self, spec: AgentSpec) -> _RecordingProvider:
            msg = f"cannot load {spec.id}"
            raise UnsupportedRuntimeError(msg)

    executor = Executor(router=Router(registry), resolver=_BrokenResolver())
    plan = Plan(steps=[Step(id="step", task_type="summarize", instruction="x")])

    result = executor.execute(plan)

    assert result.results["step"].status == "error"
    assert result.results["step"].error == "runtime_error: cannot load summarize"
