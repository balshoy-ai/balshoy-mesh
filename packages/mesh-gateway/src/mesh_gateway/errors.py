"""Gateway-level errors mapped to OpenAI-compatible error responses."""

from __future__ import annotations


class GatewayError(Exception):
    """Error carrying HTTP status and OpenAI-compatible error metadata."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        error_type: str = "invalid_request_error",
        code: str | None = None,
        param: str | None = None,
    ) -> None:
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.code = code
        self.param = param
        super().__init__(message)


__all__ = ["GatewayError"]
