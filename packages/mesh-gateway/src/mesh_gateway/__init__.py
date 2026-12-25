"""OpenAI-compatible ingress gateway for Balshoy Mesh."""

from __future__ import annotations

from mesh_gateway.app import DEFAULT_MODEL_NAME, create_app
from mesh_gateway.direct_proxy import DirectProxyConfig, DirectProxyPolicy
from mesh_gateway.errors import GatewayError
from mesh_gateway.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    OpenAIErrorDetail,
    OpenAIErrorResponse,
    ResponseMessage,
    Usage,
)

__all__ = [
    "DEFAULT_MODEL_NAME",
    "ChatCompletionChoice",
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "ChatMessage",
    "DirectProxyConfig",
    "DirectProxyPolicy",
    "GatewayError",
    "OpenAIErrorDetail",
    "OpenAIErrorResponse",
    "ResponseMessage",
    "Usage",
    "create_app",
]
