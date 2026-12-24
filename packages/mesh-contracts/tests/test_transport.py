"""Tests for gRPC contract conversions and result encoding."""

from __future__ import annotations

import hashlib
import json

import grpc
import pytest
from mesh_contracts import AgentSpec, ArtifactRef, ContractError, RuntimeSpec, StepResult
from mesh_contracts.proto import agent_pb2
from mesh_contracts.transport import (
    agent_spec_to_proto,
    encode_step_result,
    error_code_for_status,
    error_detail_to_json,
    error_detail_to_metadata,
    format_error_message,
    make_error_detail,
    parse_error_detail,
    proto_to_agent_spec,
    proto_to_step_result,
    resolve_payload,
    step_result_to_proto,
)


def _spec() -> AgentSpec:
    return AgentSpec(
        id="demo",
        version="1.0.0",
        capabilities=["demo"],
        description="Demo agent.",
        input_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        output_schema={
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
        },
        runtime=RuntimeSpec(kind="grpc", endpoint="127.0.0.1:50051"),
        artifacts=[
            ArtifactRef(
                name="weights.bin",
                uri="file:///tmp/weights.bin",
                sha256="a" * 64,
                size_bytes=42,
            )
        ],
    )


def test_agent_spec_roundtrips_through_proto() -> None:
    """AgentSpec survives proto conversion without losing metadata."""
    spec = _spec()
    restored = proto_to_agent_spec(agent_spec_to_proto(spec))
    assert restored == spec


def test_step_result_roundtrips_through_proto() -> None:
    """Inline, artifact-ref, and failed StepResults roundtrip through proto."""
    inline = StepResult.success({"answer": 42})
    assert proto_to_step_result(step_result_to_proto(inline)) == inline

    ref = ArtifactRef(name="result.json", uri="file:///tmp/result.json", sha256="b" * 64, size_bytes=99)
    with_ref = StepResult.success_ref(ref)
    assert proto_to_step_result(step_result_to_proto(with_ref)) == with_ref

    failed = StepResult.failure("boom")
    assert proto_to_step_result(step_result_to_proto(failed)) == failed


def test_error_detail_parses_from_metadata_and_json_details() -> None:
    """ErrorDetail is recovered from binary trailing metadata or JSON details."""
    detail = make_error_detail(
        agent_pb2.ERROR_CODE_TIMEOUT,
        "deadline exceeded",
        metadata={"step": "s1"},
    )
    from_metadata = parse_error_detail(None, error_detail_to_metadata(detail))
    assert from_metadata is not None
    assert from_metadata.code == agent_pb2.ERROR_CODE_TIMEOUT
    assert dict(from_metadata.metadata) == {"step": "s1"}

    from_json = parse_error_detail(error_detail_to_json(detail), None)
    assert from_json is not None
    assert from_json.code == detail.code
    assert from_json.message == "deadline exceeded"
    assert from_json.retryable == detail.retryable

    assert error_code_for_status(grpc.StatusCode.DEADLINE_EXCEEDED) == agent_pb2.ERROR_CODE_TIMEOUT
    assert format_error_message(agent_pb2.ERROR_CODE_TIMEOUT, "late") == "timeout: late"


def test_encode_step_result_inline_and_artifact_ref() -> None:
    """Large outputs are stored via the artifact store and referenced."""

    class Store:
        def __init__(self) -> None:
            self.calls: list[tuple[bytes, str]] = []

        def put(self, data: bytes, *, name: str) -> ArtifactRef:
            self.calls.append((data, name))
            return ArtifactRef(
                name=name,
                uri=f"file:///tmp/{name}",
                sha256=hashlib.sha256(data).hexdigest(),
                size_bytes=len(data),
            )

    store = Store()
    inline = encode_step_result({"text": "short"}, workflow_id="w", step_id="s", artifact_store=store)
    assert inline.output == {"text": "short"}
    assert store.calls == []

    large_output = {"text": "x" * 1000}
    stored = encode_step_result(
        large_output,
        workflow_id="w",
        step_id="s",
        artifact_store=store,
        max_inline_bytes=64,
    )
    assert stored.result_ref is not None
    assert len(store.calls) == 1
    assert json.loads(store.calls[0][0]) == large_output

    with pytest.raises(ContractError, match="no artifact store"):
        encode_step_result({"text": "x" * 1000}, workflow_id="w", step_id="s", max_inline_bytes=64)


def test_resolve_payload_uses_explicit_input_json_or_instruction_fallback() -> None:
    """Payload resolution prefers explicit input, then JSON or schema fallback."""
    spec = _spec()
    assert resolve_payload(spec, input_payload={"text": "hi"}, instruction="ignored") == {"text": "hi"}
    assert resolve_payload(spec, input_payload=None, instruction='{"text": "json"}') == {"text": "json"}
    assert resolve_payload(spec, input_payload=None, instruction="plain text") == {"text": "plain text"}
