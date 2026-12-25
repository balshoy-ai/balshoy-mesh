"""Unit tests for the OpenAI-compatible gateway error mapping and behavior."""

from __future__ import annotations

import hashlib
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mesh_contracts import Plan, Step, StepResult
from mesh_core import (
    ExecutionResult,
    FinalizationError,
    FinalResult,
    OrchestrationError,
    OrchestrationResult,
    PlanError,
    TokenUsage,
)
from mesh_gateway import ChatCompletionRequest, DirectProxyConfig, create_app


class _RecordingRunner:
    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[str, str | None]] = []

    def run(self, request: str, *, workflow_id: str | None = None) -> OrchestrationResult:
        self.calls.append((request, workflow_id))
        if self.error is not None:
            raise self.error
        plan = Plan(steps=[Step(id="summary", task_type="summarize", instruction=request)])
        execution = ExecutionResult(
            workflow_id=workflow_id or "wf",
            order=("summary",),
            results={"summary": StepResult.success({"summary": "answer"})},
        )
        return OrchestrationResult(
            workflow_id=workflow_id or "wf",
            plan=plan,
            execution=execution,
            final_result=FinalResult(
                answer="final answer",
                usage=TokenUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
            ),
        )


def _client(
    runner: _RecordingRunner,
    **kwargs: Any,
) -> TestClient:
    app = create_app(runner, clock=lambda: 1700000000.0, **kwargs)
    return TestClient(app, raise_server_exceptions=False)


def _request_body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "agentic-mesh",
        "messages": [{"role": "user", "content": "simple"}],
    }
    body.update(overrides)
    return body


def test_chat_completion_returns_deterministic_openai_shape() -> None:
    """A valid request maps to a reproducible OpenAI response with summed usage."""
    runner = _RecordingRunner()
    client = _client(runner)

    first = client.post("/v1/chat/completions", json=_request_body())
    second = client.post("/v1/chat/completions", json=_request_body())

    assert first.status_code == 200
    assert first.json() == second.json()
    payload = first.json()
    assert payload["object"] == "chat.completion"
    assert payload["model"] == "agentic-mesh"
    assert payload["created"] == 1700000000
    assert payload["id"].startswith("chatcmpl-")
    assert payload["choices"] == [
        {"index": 0, "message": {"role": "assistant", "content": "final answer"}, "finish_reason": "stop"}
    ]
    assert payload["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    expected_workflow = f"wf-{hashlib.sha256(b'simple').hexdigest()[:16]}"
    assert runner.calls == [("simple", expected_workflow), ("simple", expected_workflow)]


def test_chat_completion_uses_last_non_empty_user_message() -> None:
    """System and assistant messages are ignored when extracting the user prompt."""
    runner = _RecordingRunner()
    client = _client(runner)
    body = _request_body(
        messages=[
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "  second  "},
        ]
    )

    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 200
    assert runner.calls[0][0] == "second"


def test_unknown_model_returns_openai_not_found_error() -> None:
    """Requests for another model fail with an OpenAI-style 404 error."""
    client = _client(_RecordingRunner())

    response = client.post("/v1/chat/completions", json=_request_body(model="gpt-4"))

    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "model_not_found"
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "model"
    assert "gpt-4" in error["message"]


@pytest.mark.parametrize(
    "body",
    [
        {"model": "agentic-mesh", "messages": []},
        {"model": "agentic-mesh", "messages": [{"role": "assistant", "content": "hi"}]},
        {"model": "agentic-mesh", "messages": [{"role": "user", "content": "   "}]},
        {"messages": [{"role": "user", "content": "hi"}]},
    ],
)
def test_invalid_requests_return_openai_validation_error(body: dict[str, Any]) -> None:
    """Schema and semantic validation errors use the OpenAI error envelope."""
    client = _client(_RecordingRunner())

    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["code"] == "invalid_request"


def test_streaming_is_rejected_explicitly() -> None:
    """Streaming is deferred and reported as an unsupported parameter."""
    client = _client(_RecordingRunner())

    response = client.post("/v1/chat/completions", json=_request_body(stream=True))

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unsupported_value"
    assert response.json()["error"]["param"] == "stream"


def test_plan_error_maps_to_422_openai_error() -> None:
    """Invalid plan generation maps to an explicit OpenAI-style 422 response."""
    client = _client(_RecordingRunner(error=PlanError("no valid plan")))

    response = client.post("/v1/chat/completions", json=_request_body())

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "plan_error"
    assert error["message"] == "no valid plan"


def test_orchestration_and_finalization_errors_map_to_openai_errors() -> None:
    """Domain failures from orchestration and finalization have distinct mappings."""
    orchestration = _client(_RecordingRunner(error=OrchestrationError("bad request")))
    finalization = _client(_RecordingRunner(error=FinalizationError("cannot merge")))

    first = orchestration.post("/v1/chat/completions", json=_request_body())
    second = finalization.post("/v1/chat/completions", json=_request_body())

    assert first.status_code == 400
    assert first.json()["error"]["code"] == "invalid_request"
    assert second.status_code == 500
    assert second.json()["error"] == {
        "message": "cannot merge",
        "type": "server_error",
        "param": None,
        "code": "finalization_error",
    }


def test_unexpected_error_hides_internal_details() -> None:
    """Unexpected exceptions return a generic OpenAI-style server error."""
    client = _client(_RecordingRunner(error=RuntimeError("secret detail")))

    response = client.post("/v1/chat/completions", json=_request_body())

    assert response.status_code == 500
    error = response.json()["error"]
    assert error["type"] == "server_error"
    assert error["code"] == "internal_error"
    assert error["message"] == "internal server error"


class _NeverProxyPolicy:
    def should_proxy(self, request: ChatCompletionRequest) -> bool:
        return False


class _AlwaysProxyPolicy:
    def should_proxy(self, request: ChatCompletionRequest) -> bool:
        return True


@pytest.mark.parametrize(
    ("config", "policy", "expected_status"),
    [
        (DirectProxyConfig(), None, 200),
        (DirectProxyConfig(enabled=True), None, 501),
        (DirectProxyConfig(enabled=True), _NeverProxyPolicy(), 200),
        (DirectProxyConfig(enabled=True), _AlwaysProxyPolicy(), 501),
    ],
)
def test_direct_proxy_flag_and_interface(
    config: DirectProxyConfig,
    policy: Any,
    expected_status: int,
) -> None:
    """The deferred direct proxy honors its flag and policy interface."""
    client = _client(_RecordingRunner(), direct_proxy=policy, direct_proxy_config=config)

    response = client.post("/v1/chat/completions", json=_request_body())

    assert response.status_code == expected_status
    if expected_status == 501:
        assert response.json()["error"]["code"] == "direct_proxy_not_implemented"


def test_clock_can_be_injected() -> None:
    """The response timestamp comes from the injected clock."""
    runner = _RecordingRunner()
    app = create_app(runner, clock=lambda: 42.0)
    client = TestClient(app)

    response = client.post("/v1/chat/completions", json=_request_body())

    assert response.json()["created"] == 42
