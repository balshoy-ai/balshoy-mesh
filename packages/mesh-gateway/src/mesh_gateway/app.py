"""FastAPI ingress gateway exposing an OpenAI-compatible chat completions API."""

from __future__ import annotations

import hashlib
import time
from typing import TYPE_CHECKING, Any, Protocol

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from mesh_core import (
    FinalizationError,
    MeshCoreError,
    OrchestrationError,
    OrchestrationResult,
    PlanError,
)

from mesh_gateway.direct_proxy import DirectProxyConfig, DirectProxyPolicy
from mesh_gateway.errors import GatewayError
from mesh_gateway.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    OpenAIErrorDetail,
    OpenAIErrorResponse,
    ResponseMessage,
    Usage,
)

if TYPE_CHECKING:
    from collections.abc import Callable


class WorkflowRunner(Protocol):
    """Anything able to run a full mesh workflow for one prompt."""

    def run(self, request: str, *, workflow_id: str | None = None) -> OrchestrationResult:
        """Run a prompt through the mesh and return its full result."""
        ...


DEFAULT_MODEL_NAME = "agentic-mesh"


def create_app(
    orchestrator: WorkflowRunner,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    direct_proxy: DirectProxyPolicy | None = None,
    direct_proxy_config: DirectProxyConfig | None = None,
    clock: Callable[[], float] = time.time,
) -> FastAPI:
    """Build a FastAPI gateway around a workflow orchestrator."""
    app = FastAPI(title="Balshoy Mesh Gateway", version="0.1.0")
    proxy_config = direct_proxy_config or DirectProxyConfig()
    state = _GatewayState(
        orchestrator=orchestrator,
        model_name=model_name,
        direct_proxy=direct_proxy,
        proxy_config=proxy_config,
        clock=clock,
    )
    _register_error_handlers(app)
    _register_routes(app, state)
    return app


class _GatewayState:
    def __init__(
        self,
        *,
        orchestrator: WorkflowRunner,
        model_name: str,
        direct_proxy: DirectProxyPolicy | None,
        proxy_config: DirectProxyConfig,
        clock: Callable[[], float],
    ) -> None:
        self.orchestrator = orchestrator
        self.model_name = model_name
        self.direct_proxy = direct_proxy
        self.proxy_config = proxy_config
        self.clock = clock


def _register_routes(app: FastAPI, state: _GatewayState) -> None:
    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
    def chat_completions(request: ChatCompletionRequest) -> ChatCompletionResponse:
        return _handle_completion(request, state)


def _handle_completion(request: ChatCompletionRequest, state: _GatewayState) -> ChatCompletionResponse:
    _validate_request_options(request, state)
    prompt = _extract_prompt(request)
    _check_direct_proxy(request, state)
    workflow_id = _workflow_id(prompt)
    result = state.orchestrator.run(prompt, workflow_id=workflow_id)
    created = int(state.clock())
    completion_id = _completion_id(request.model, prompt, workflow_id)
    return _build_response(
        result=result,
        completion_id=completion_id,
        created=created,
        model=state.model_name,
    )


def _validate_request_options(request: ChatCompletionRequest, state: _GatewayState) -> None:
    if request.stream:
        msg = "streaming is not supported by the PoC gateway"
        raise GatewayError(400, msg, code="unsupported_value", param="stream")
    if request.model != state.model_name:
        msg = f"The model '{request.model}' does not exist"
        raise GatewayError(404, msg, code="model_not_found", param="model")


def _extract_prompt(request: ChatCompletionRequest) -> str:
    for message in reversed(request.messages):
        if message.role == "user" and isinstance(message.content, str) and message.content.strip():
            return message.content.strip()
    msg = "messages must contain a non-empty user message"
    raise GatewayError(400, msg, code="invalid_request", param="messages")


def _check_direct_proxy(request: ChatCompletionRequest, state: _GatewayState) -> None:
    if not state.proxy_config.enabled:
        return
    if state.direct_proxy is None or state.direct_proxy.should_proxy(request):
        msg = "direct proxy is not implemented in the PoC"
        raise GatewayError(501, msg, code="direct_proxy_not_implemented", param="model")


def _build_response(
    *,
    result: OrchestrationResult,
    completion_id: str,
    created: int,
    model: str,
) -> ChatCompletionResponse:
    final = result.final_result
    return ChatCompletionResponse(
        id=completion_id,
        created=created,
        model=model,
        choices=[
            ChatCompletionChoice(
                message=ResponseMessage(content=final.answer),
            )
        ],
        usage=Usage(
            prompt_tokens=final.usage.prompt_tokens,
            completion_tokens=final.usage.completion_tokens,
            total_tokens=final.usage.total_tokens,
        ),
    )


def _workflow_id(prompt: str) -> str:
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    return f"wf-{digest}"


def _completion_id(model: str, prompt: str, workflow_id: str) -> str:
    digest = hashlib.sha256(f"{model}:{prompt}:{workflow_id}".encode()).hexdigest()[:24]
    return f"chatcmpl-{digest}"


def _error_response(
    status_code: int,
    message: str,
    *,
    error_type: str = "invalid_request_error",
    code: str | None = None,
    param: str | None = None,
) -> JSONResponse:
    payload = OpenAIErrorResponse(
        error=OpenAIErrorDetail(message=message, type=error_type, param=param, code=code),
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def _register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(GatewayError)
    def _gateway_error_handler(_: Request, exc: GatewayError) -> JSONResponse:
        return _error_response(
            exc.status_code,
            exc.message,
            error_type=exc.error_type,
            code=exc.code,
            param=exc.param,
        )

    @app.exception_handler(RequestValidationError)
    def _validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _error_response(400, _format_validation_error(exc), code="invalid_request")

    _register_domain_handlers(app)

    @app.exception_handler(Exception)
    def _unexpected_error_handler(_: Request, __: Exception) -> JSONResponse:
        return _error_response(500, "internal server error", error_type="server_error", code="internal_error")


def _register_domain_handlers(app: FastAPI) -> None:
    @app.exception_handler(PlanError)
    def _plan_error_handler(_: Request, exc: PlanError) -> JSONResponse:
        return _error_response(422, str(exc), code="plan_error")

    @app.exception_handler(OrchestrationError)
    def _orchestration_error_handler(_: Request, exc: OrchestrationError) -> JSONResponse:
        return _error_response(400, str(exc), code="invalid_request")

    @app.exception_handler(FinalizationError)
    def _finalization_error_handler(_: Request, exc: FinalizationError) -> JSONResponse:
        return _error_response(500, str(exc), error_type="server_error", code="finalization_error")

    @app.exception_handler(MeshCoreError)
    def _core_error_handler(_: Request, exc: MeshCoreError) -> JSONResponse:
        return _error_response(500, str(exc), error_type="server_error", code="internal_error")


def _format_validation_error(exc: RequestValidationError) -> str:
    errors: list[Any] = list(exc.errors())
    if not errors:
        return "request validation failed"
    first = errors[0]
    location = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
    message = str(first.get("msg", "invalid request"))
    return f"{location}: {message}" if location else message


__all__ = ["DEFAULT_MODEL_NAME", "WorkflowRunner", "create_app"]
