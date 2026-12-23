"""Protocol constants shared by contracts, agents, and transports."""

from __future__ import annotations

from typing import Final

PROTOCOL_VERSION: Final[str] = "0.1.0"
PROTO_PACKAGE: Final[str] = "balshoy.mesh.v1"

DEFAULT_RUN_TIMEOUT_SECONDS: Final[float] = 30.0
MAX_MESSAGE_BYTES: Final[int] = 4 * 1024 * 1024
MAX_INLINE_RESULT_BYTES: Final[int] = 256 * 1024
