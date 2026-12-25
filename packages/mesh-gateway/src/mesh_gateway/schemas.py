"""OpenAI-compatible request and response schemas for the gateway."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    """One chat message in an OpenAI-compatible request."""

    model_config = ConfigDict(extra="allow")

    role: str = Field(min_length=1)
    content: str | None = None


class ChatCompletionRequest(BaseModel):
    """Subset of the OpenAI chat completions request supported by the PoC."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False


class Usage(BaseModel):
    """OpenAI-compatible token usage."""

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class ResponseMessage(BaseModel):
    """Assistant message returned inside a completion choice."""

    role: Literal["assistant"] = "assistant"
    content: str


class ChatCompletionChoice(BaseModel):
    """One completion choice."""

    index: int = 0
    message: ResponseMessage
    finish_reason: Literal["stop"] = "stop"


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible chat completion response."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: Usage


class OpenAIErrorDetail(BaseModel):
    """OpenAI-compatible error body detail."""

    message: str
    type: str
    param: str | None = None
    code: str | None = None


class OpenAIErrorResponse(BaseModel):
    """OpenAI-compatible error response envelope."""

    error: OpenAIErrorDetail


__all__ = [
    "ChatCompletionChoice",
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "ChatMessage",
    "OpenAIErrorDetail",
    "OpenAIErrorResponse",
    "ResponseMessage",
    "Usage",
]
