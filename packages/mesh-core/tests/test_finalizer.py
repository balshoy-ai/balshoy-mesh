"""Unit tests for deterministic and agent-backed finalizers."""

from __future__ import annotations

from typing import Any

import pytest
from mesh_contracts import AgentSpec, ArtifactRef, Plan, RuntimeSpec, Step, StepResult
from mesh_core import (
    AgentFinalizer,
    DeterministicFinalizer,
    ExecutionResult,
    FinalizationError,
    TokenUsage,
    estimate_tokens,
)

SHA256 = "a" * 64


def _plan() -> Plan:
    return Plan(
        steps=[
            Step(id="merge", task_type="summarize", instruction="merge both", depends_on=["a", "b"]),
            Step(id="b", task_type="summarize", instruction="second instruction"),
            Step(id="a", task_type="keyword_lookup", instruction="first instruction"),
        ]
    )


def _execution() -> ExecutionResult:
    return ExecutionResult(
        workflow_id="wf-test",
        order=("b", "a", "merge"),
        results={
            "b": StepResult.failure("timeout: slow agent"),
            "a": StepResult.success_ref(
                ArtifactRef(name="result.json", uri="local://result.json", sha256=SHA256, size_bytes=128)
            ),
            "merge": StepResult.success({"summary": "merged", "facts": ["x", "y"]}),
        },
    )


def test_deterministic_finalizer_preserves_facts_and_errors_in_order() -> None:
    """Results merge in execution order with inline, artifact, and error facts intact."""
    final = DeterministicFinalizer().finalize(_plan(), _execution())

    assert final.errors == ("b: timeout: slow agent",)
    sections = final.answer.split("\n\n")
    assert sections == [
        "## b (summarize)\nerror: timeout: slow agent",
        f"## a (keyword_lookup)\nartifact: result.json uri=local://result.json sha256={SHA256} size_bytes=128",
        '## merge (summarize)\n{"facts":["x","y"],"summary":"merged"}',
    ]
    assert final.usage == TokenUsage(
        prompt_tokens=6,
        completion_tokens=(
            estimate_tokens("error: timeout: slow agent")
            + estimate_tokens(f"artifact: result.json uri=local://result.json sha256={SHA256} size_bytes=128")
            + estimate_tokens('{"facts":["x","y"],"summary":"merged"}')
        ),
        total_tokens=6
        + estimate_tokens("error: timeout: slow agent")
        + estimate_tokens(f"artifact: result.json uri=local://result.json sha256={SHA256} size_bytes=128")
        + estimate_tokens('{"facts":["x","y"],"summary":"merged"}'),
    )


def test_deterministic_finalizer_rejects_mismatched_execution() -> None:
    """Missing or extra step results fail explicitly instead of producing a partial answer."""
    execution = ExecutionResult(workflow_id="wf", order=("b", "a"), results={"b": StepResult.failure("x")})

    with pytest.raises(FinalizationError, match="do not match plan steps"):
        DeterministicFinalizer().finalize(_plan(), execution)


class _FinalizeAgent:
    spec = AgentSpec(
        id="finalize_stub",
        version="1.0.0",
        capabilities=["finalize"],
        description="Stub finalizer agent.",
        input_schema={"type": "object", "properties": {"steps": {"type": "array"}}, "required": ["steps"]},
        output_schema={
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        },
        runtime=RuntimeSpec(kind="inprocess", entrypoint="tests:finalize_stub"),
    )

    def __init__(self) -> None:
        self.payloads: list[dict[str, Any]] = []

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.payloads.append(payload)
        return {"answer": "agent summary"}


def test_agent_finalizer_calls_agent_and_appends_step_errors() -> None:
    """The optional finalize agent receives canonical steps and cannot hide errors."""
    agent = _FinalizeAgent()
    final = AgentFinalizer(agent).finalize(_plan(), _execution())

    assert agent.payloads[0]["steps"][0]["id"] == "b"
    assert agent.payloads[0]["steps"][0]["error"] == "timeout: slow agent"
    assert agent.payloads[0]["steps"][1]["result_ref"]["sha256"] == SHA256
    assert final.answer.startswith("agent summary\n\nStep errors:\n- b: timeout: slow agent")
    assert final.errors == ("b: timeout: slow agent",)
    assert final.usage.total_tokens == final.usage.prompt_tokens + final.usage.completion_tokens


def test_agent_finalizer_requires_finalize_capability() -> None:
    """An agent without the finalize capability is rejected."""
    spec = _FinalizeAgent.spec.model_copy(update={"capabilities": ["other"]})

    class _WrongAgent:
        def __init__(self) -> None:
            self.spec = spec

        def run(self, payload: dict[str, Any]) -> dict[str, Any]:
            return payload

    with pytest.raises(FinalizationError, match="does not provide the 'finalize' capability"):
        AgentFinalizer(_WrongAgent())
