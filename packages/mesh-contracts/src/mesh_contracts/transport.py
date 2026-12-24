"""Conversions between Pydantic contracts and gRPC protocol messages."""

from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING, Any

import grpc
from google.protobuf.message import DecodeError

from mesh_contracts import constants
from mesh_contracts.errors import ContractError, PayloadValidationError
from mesh_contracts.models import AgentSpec, ArtifactRef, RuntimeSpec, StepResult
from mesh_contracts.proto import agent_pb2

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

ERROR_DETAIL_METADATA_KEY = "x-mesh-error-detail-bin"

_ERROR_CODE_TOKENS: dict[int, str] = {
    agent_pb2.ERROR_CODE_INVALID_REQUEST: "invalid_request",
    agent_pb2.ERROR_CODE_INVALID_INPUT: "invalid_input",
    agent_pb2.ERROR_CODE_TIMEOUT: "timeout",
    agent_pb2.ERROR_CODE_CANCELLED: "cancelled",
    agent_pb2.ERROR_CODE_AGENT_FAILURE: "agent_failure",
    agent_pb2.ERROR_CODE_UNAVAILABLE: "unavailable",
    agent_pb2.ERROR_CODE_RESOURCE_EXHAUSTED: "resource_exhausted",
}

_ERROR_CODE_STATUS: dict[int, grpc.StatusCode] = {
    agent_pb2.ERROR_CODE_INVALID_REQUEST: grpc.StatusCode.INVALID_ARGUMENT,
    agent_pb2.ERROR_CODE_INVALID_INPUT: grpc.StatusCode.INVALID_ARGUMENT,
    agent_pb2.ERROR_CODE_TIMEOUT: grpc.StatusCode.DEADLINE_EXCEEDED,
    agent_pb2.ERROR_CODE_CANCELLED: grpc.StatusCode.CANCELLED,
    agent_pb2.ERROR_CODE_AGENT_FAILURE: grpc.StatusCode.INTERNAL,
    agent_pb2.ERROR_CODE_UNAVAILABLE: grpc.StatusCode.UNAVAILABLE,
    agent_pb2.ERROR_CODE_RESOURCE_EXHAUSTED: grpc.StatusCode.RESOURCE_EXHAUSTED,
}

_STATUS_TO_ERROR_CODE: dict[grpc.StatusCode, int] = {
    grpc.StatusCode.INVALID_ARGUMENT: agent_pb2.ERROR_CODE_INVALID_REQUEST,
    grpc.StatusCode.DEADLINE_EXCEEDED: agent_pb2.ERROR_CODE_TIMEOUT,
    grpc.StatusCode.CANCELLED: agent_pb2.ERROR_CODE_CANCELLED,
    grpc.StatusCode.UNAVAILABLE: agent_pb2.ERROR_CODE_UNAVAILABLE,
    grpc.StatusCode.RESOURCE_EXHAUSTED: agent_pb2.ERROR_CODE_RESOURCE_EXHAUSTED,
}

_RETRYABLE_CODES = {
    agent_pb2.ERROR_CODE_UNAVAILABLE,
    agent_pb2.ERROR_CODE_RESOURCE_EXHAUSTED,
}


def _json_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def artifact_ref_to_proto(ref: ArtifactRef) -> agent_pb2.ArtifactRef:
    """Convert an artifact reference to its protobuf representation."""
    message = agent_pb2.ArtifactRef(name=ref.name, uri=ref.uri, sha256=ref.sha256)
    if ref.size_bytes is not None:
        message.size_bytes = ref.size_bytes
    return message


def proto_to_artifact_ref(message: agent_pb2.ArtifactRef) -> ArtifactRef:
    """Convert a protobuf artifact reference to its contract model."""
    kwargs: dict[str, Any] = {
        "name": message.name,
        "uri": message.uri,
        "sha256": message.sha256,
    }
    if message.HasField("size_bytes"):
        kwargs["size_bytes"] = message.size_bytes
    try:
        return ArtifactRef.model_validate(kwargs)
    except ValueError as exc:
        msg = f"invalid artifact ref in proto: {exc}"
        raise ContractError(msg) from exc


def runtime_spec_to_proto(runtime: RuntimeSpec) -> agent_pb2.RuntimeSpec:
    """Convert a runtime specification to its protobuf representation."""
    message = agent_pb2.RuntimeSpec(kind=runtime.kind)
    if runtime.endpoint is not None:
        message.endpoint = runtime.endpoint
    if runtime.entrypoint is not None:
        message.entrypoint = runtime.entrypoint
    return message


def proto_to_runtime_spec(message: agent_pb2.RuntimeSpec) -> RuntimeSpec:
    """Convert a protobuf runtime specification to its contract model."""
    kwargs: dict[str, Any] = {"kind": message.kind}
    if message.HasField("endpoint"):
        kwargs["endpoint"] = message.endpoint
    if message.HasField("entrypoint"):
        kwargs["entrypoint"] = message.entrypoint
    try:
        return RuntimeSpec.model_validate(kwargs)
    except ValueError as exc:
        msg = f"invalid runtime spec in proto: {exc}"
        raise ContractError(msg) from exc


def agent_spec_to_proto(spec: AgentSpec) -> agent_pb2.AgentSpec:
    """Convert an agent specification to its protobuf representation."""
    return agent_pb2.AgentSpec(
        id=spec.id,
        version=spec.version,
        capabilities=list(spec.capabilities),
        description=spec.description,
        input_schema_json=_json_dumps(spec.input_schema),
        output_schema_json=_json_dumps(spec.output_schema),
        runtime=runtime_spec_to_proto(spec.runtime),
        artifacts=[artifact_ref_to_proto(ref) for ref in spec.artifacts],
    )


def _parse_schema_json(raw: str, *, name: str) -> dict[str, Any]:
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        msg = f"invalid {name} JSON in proto: {exc.msg}"
        raise ContractError(msg) from exc
    if not isinstance(decoded, dict):
        msg = f"{name} in proto must decode to a JSON object"
        raise ContractError(msg)
    return decoded


def proto_to_agent_spec(message: agent_pb2.AgentSpec) -> AgentSpec:
    """Convert a protobuf agent specification to its contract model."""
    try:
        return AgentSpec.model_validate(
            {
                "id": message.id,
                "version": message.version,
                "capabilities": list(message.capabilities),
                "description": message.description,
                "input_schema": _parse_schema_json(message.input_schema_json, name="input_schema"),
                "output_schema": _parse_schema_json(message.output_schema_json, name="output_schema"),
                "runtime": proto_to_runtime_spec(message.runtime),
                "artifacts": [proto_to_artifact_ref(ref) for ref in message.artifacts],
            },
        )
    except ValueError as exc:
        msg = f"invalid agent spec in proto: {exc}"
        raise ContractError(msg) from exc


def step_result_to_proto(result: StepResult) -> agent_pb2.StepResult:
    """Convert a step result to its protobuf representation."""
    message = agent_pb2.StepResult(status=result.status)
    if result.output is not None:
        message.output_json = _json_dumps(result.output)
    if result.result_ref is not None:
        message.result_ref.CopyFrom(artifact_ref_to_proto(result.result_ref))
    if result.error is not None:
        message.error = result.error
    return message


def proto_to_step_result(message: agent_pb2.StepResult) -> StepResult:
    """Convert a protobuf step result to its contract model."""
    kwargs: dict[str, Any] = {"status": message.status}
    if message.HasField("output_json"):
        try:
            output = json.loads(message.output_json)
        except json.JSONDecodeError as exc:
            msg = f"invalid output_json in step result: {exc.msg}"
            raise ContractError(msg) from exc
        if not isinstance(output, dict):
            msg = "output_json in step result must decode to a JSON object"
            raise ContractError(msg)
        kwargs["output"] = output
    if message.HasField("result_ref"):
        kwargs["result_ref"] = proto_to_artifact_ref(message.result_ref)
    if message.HasField("error"):
        kwargs["error"] = message.error
    try:
        return StepResult.model_validate(kwargs)
    except ValueError as exc:
        msg = f"invalid step result in proto: {exc}"
        raise ContractError(msg) from exc


def make_error_detail(
    code: int,
    message: str,
    *,
    retryable: bool | None = None,
    metadata: Mapping[str, str] | None = None,
) -> agent_pb2.ErrorDetail:
    """Build a structured error detail message."""
    detail = agent_pb2.ErrorDetail(
        code=code,
        message=message,
        retryable=code in _RETRYABLE_CODES if retryable is None else retryable,
    )
    if metadata:
        detail.metadata.update(metadata)
    return detail


def error_status_code(code: int) -> grpc.StatusCode:
    """Return the gRPC status code corresponding to a mesh error code."""
    return _ERROR_CODE_STATUS.get(code, grpc.StatusCode.UNKNOWN)


def error_code_for_status(status_code: grpc.StatusCode) -> int:
    """Return the mesh error code corresponding to a gRPC status code."""
    return _STATUS_TO_ERROR_CODE.get(status_code, agent_pb2.ERROR_CODE_AGENT_FAILURE)


def format_error_message(code: int, message: str | None) -> str:
    """Render a stable human-readable error string for a failed step."""
    token = _ERROR_CODE_TOKENS.get(code, "agent_failure")
    text = (message or "").strip() or token
    return f"{token}: {text}"


def error_detail_to_json(detail: agent_pb2.ErrorDetail) -> str:
    """Serialize an error detail to JSON for gRPC status details."""
    return _json_dumps(
        {
            "code": int(detail.code),
            "message": detail.message,
            "retryable": detail.retryable,
            "metadata": dict(detail.metadata),
        },
    )


def error_detail_to_metadata(
    detail: agent_pb2.ErrorDetail,
) -> tuple[tuple[str, bytes], ...]:
    """Serialize an error detail as binary trailing gRPC metadata."""
    return ((ERROR_DETAIL_METADATA_KEY, detail.SerializeToString()),)


def _parse_error_detail_json(details: str | None) -> agent_pb2.ErrorDetail | None:
    if not details:
        return None
    try:
        payload = json.loads(details)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    code = payload.get("code")
    message = payload.get("message")
    if not isinstance(code, int) or not isinstance(message, str):
        return None
    return make_error_detail(
        code,
        message,
        retryable=bool(payload.get("retryable", False)),
        metadata={str(key): str(value) for key, value in dict(payload.get("metadata") or {}).items()},
    )


def _parse_error_detail_metadata(
    trailing_metadata: Iterable[tuple[str, Any]] | None,
) -> agent_pb2.ErrorDetail | None:
    if trailing_metadata is None:
        return None
    for item in trailing_metadata:
        key, value = item
        if key != ERROR_DETAIL_METADATA_KEY:
            continue
        raw = value if isinstance(value, bytes | bytearray) else str(value).encode()
        detail = agent_pb2.ErrorDetail()
        try:
            detail.ParseFromString(bytes(raw))
        except DecodeError:
            continue
        return detail
    return None


def parse_error_detail(
    details: str | None,
    trailing_metadata: Iterable[tuple[str, Any]] | None = None,
) -> agent_pb2.ErrorDetail | None:
    """Parse an error detail from binary trailing metadata or JSON status details."""
    parsed = _parse_error_detail_metadata(trailing_metadata)
    if parsed is not None:
        return parsed
    return _parse_error_detail_json(details)


def result_artifact_name(workflow_id: str, step_id: str, data: bytes) -> str:
    """Build a deterministic artifact key for a stored step result."""
    workflow = _safe_segment(workflow_id, fallback="workflow")
    step = _safe_segment(step_id, fallback="step")
    digest = hashlib.sha256(data).hexdigest()[:16]
    return f"results/{workflow}/{step}-{digest}.json"


def _safe_segment(value: str, *, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("._-")
    return cleaned[:64] or fallback


def encode_step_result(
    output: dict[str, Any],
    *,
    workflow_id: str,
    step_id: str,
    artifact_store: Any | None = None,
    max_inline_bytes: int = constants.MAX_INLINE_RESULT_BYTES,
) -> StepResult:
    """Encode an agent output inline or as an artifact reference when large."""
    data = _json_dumps(output).encode("utf-8")
    if len(data) <= max_inline_bytes:
        return StepResult.success(output)
    if artifact_store is None:
        msg = f"output size {len(data)} exceeds inline limit {max_inline_bytes} and no artifact store is configured"
        raise ContractError(msg)
    name = result_artifact_name(workflow_id, step_id, data)
    ref = artifact_store.put(data, name=name)
    if not isinstance(ref, ArtifactRef):
        ref = ArtifactRef.model_validate(ref)
    return StepResult.success_ref(ref)


def _instruction_json(instruction: str) -> dict[str, Any] | None:
    stripped = instruction.strip()
    if not stripped.startswith("{"):
        return None
    try:
        decoded = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return decoded if isinstance(decoded, dict) else None


def _fallback_payload(spec: AgentSpec, instruction: str) -> dict[str, Any]:
    required = spec.input_schema.get("required")
    if not isinstance(required, list) or len(required) != 1 or not isinstance(required[0], str):
        return {}
    prop = required[0]
    properties = spec.input_schema.get("properties", {})
    prop_schema = properties.get(prop, {}) if isinstance(properties, dict) else {}
    if not isinstance(prop_schema, dict):
        return {}
    prop_type = prop_schema.get("type")
    if prop_type == "string":
        return {prop: instruction}
    if prop_type == "array":
        items = prop_schema.get("items", {})
        if isinstance(items, dict) and items.get("type") == "string":
            parts = [part for part in re.split(r"[,\s]+", instruction.strip()) if part]
            return {prop: parts}
    return {}


def resolve_payload(
    spec: AgentSpec,
    *,
    input_payload: dict[str, Any] | None,
    instruction: str,
) -> dict[str, Any]:
    """Resolve an agent payload from an explicit input or fallback instruction."""
    if input_payload is not None:
        if not isinstance(input_payload, dict):
            msg = "agent input payload must be a JSON object"
            raise PayloadValidationError(msg)
        return input_payload
    decoded = _instruction_json(instruction)
    if decoded is not None:
        return decoded
    return _fallback_payload(spec, instruction)


__all__ = [
    "ERROR_DETAIL_METADATA_KEY",
    "agent_spec_to_proto",
    "artifact_ref_to_proto",
    "encode_step_result",
    "error_code_for_status",
    "error_detail_to_json",
    "error_detail_to_metadata",
    "error_status_code",
    "format_error_message",
    "make_error_detail",
    "parse_error_detail",
    "proto_to_agent_spec",
    "proto_to_artifact_ref",
    "proto_to_runtime_spec",
    "proto_to_step_result",
    "resolve_payload",
    "result_artifact_name",
    "runtime_spec_to_proto",
    "step_result_to_proto",
]
