"""Contract tests for Balshoy Mesh Pydantic models."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from mesh_contracts import (
    PROTOCOL_VERSION,
    Agent,
    AgentManifest,
    AgentSpec,
    ArtifactRef,
    ManifestValidationError,
    PayloadValidationError,
    Plan,
    RuntimeSpec,
    SchemaDefinitionError,
    Step,
    StepResult,
    parse_manifest,
    validate_json_schema,
    validate_payload,
)
from pydantic import ValidationError


def _spec_dict() -> dict[str, Any]:
    return {
        "id": "keyword_lookup",
        "version": "1.0.0",
        "capabilities": ["keyword_lookup"],
        "description": "Deterministic keyword lookup tool.",
        "input_schema": {
            "type": "object",
            "properties": {"keywords": {"type": "array", "items": {"type": "string"}}},
            "required": ["keywords"],
            "additionalProperties": False,
        },
        "output_schema": {
            "type": "object",
            "properties": {"matches": {"type": "array", "items": {"type": "string"}}},
            "required": ["matches"],
            "additionalProperties": False,
        },
        "runtime": {"kind": "inprocess", "entrypoint": "mesh_agents.stubs:keyword_lookup"},
        "artifacts": [
            {
                "name": "index",
                "uri": "s3://mesh-artifacts/keyword-index.json",
                "sha256": "a" * 64,
                "size_bytes": 128,
            }
        ],
    }


def _manifest_dict() -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "spec": _spec_dict(),
    }


def _mutated_manifest(mutator: Any) -> dict[str, Any]:
    data = copy.deepcopy(_manifest_dict())
    mutator(data)
    return data


def test_valid_manifest_parses_and_roundtrips() -> None:
    """A valid manifest parses from JSON, validates, and serializes losslessly."""
    raw = json.dumps(_manifest_dict())
    manifest = parse_manifest(raw)

    assert manifest.protocol_version == PROTOCOL_VERSION
    assert manifest.spec.id == "keyword_lookup"
    assert manifest.spec.runtime.kind == "inprocess"
    assert manifest.spec.artifacts[0].sha256 == "a" * 64

    restored = AgentManifest.model_validate_json(manifest.model_dump_json())
    assert restored == manifest


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param("{", id="broken-json"),
        pytest.param("[]", id="not-an-object"),
        pytest.param({}, id="missing-spec"),
    ],
)
def test_parse_manifest_rejects_unparseable_input(payload: str | dict[str, Any]) -> None:
    """Broken JSON or a non-object manifest raises a domain error."""
    with pytest.raises(ManifestValidationError):
        parse_manifest(payload)


@pytest.mark.parametrize(
    "mutated",
    [
        pytest.param(
            _mutated_manifest(lambda d: d.update(protocol_version="9.9.9")),
            id="unsupported-protocol",
        ),
        pytest.param(
            _mutated_manifest(lambda d: d["spec"].update(extra="field")),
            id="extra-field",
        ),
        pytest.param(
            _mutated_manifest(lambda d: d["spec"].update(id="")),
            id="empty-id",
        ),
        pytest.param(
            _mutated_manifest(lambda d: d["spec"].update(capabilities=[])),
            id="no-capabilities",
        ),
        pytest.param(
            _mutated_manifest(lambda d: d["spec"].update(capabilities=["a", "a"])),
            id="duplicate-capabilities",
        ),
        pytest.param(
            _mutated_manifest(lambda d: d["spec"].update(input_schema={"type": 123})),
            id="invalid-input-schema",
        ),
        pytest.param(
            _mutated_manifest(lambda d: d["spec"].update(output_schema={"type": "string"})),
            id="non-object-output-schema",
        ),
        pytest.param(
            _mutated_manifest(lambda d: d["spec"]["artifacts"][0].update(sha256="xyz")),
            id="bad-sha256",
        ),
        pytest.param(
            _mutated_manifest(lambda d: d["spec"]["artifacts"][0].update(size_bytes=-1)),
            id="negative-size",
        ),
        pytest.param(
            _mutated_manifest(lambda d: d["spec"]["runtime"].update(kind="grpc")),
            id="grpc-without-endpoint",
        ),
        pytest.param(
            _mutated_manifest(lambda d: d["spec"]["runtime"].update(kind="grpc", endpoint="localhost:50051")),
            id="grpc-with-entrypoint",
        ),
        pytest.param(
            _mutated_manifest(lambda d: d["spec"]["runtime"].update(entrypoint="")),
            id="inprocess-blank-entrypoint",
        ),
        pytest.param(
            _mutated_manifest(lambda d: d["spec"]["runtime"].update(kind="unknown", entrypoint="x")),
            id="unknown-runtime",
        ),
    ],
)
def test_manifest_rejects_broken_contract(mutated: dict[str, Any]) -> None:
    """Malformed manifests are rejected with an explicit domain error."""
    with pytest.raises(ManifestValidationError):
        parse_manifest(json.dumps(mutated))


def test_artifact_ref_normalizes_sha256() -> None:
    """SHA-256 values are canonicalized to lowercase hexadecimal."""
    ref = ArtifactRef(name="weights", uri="s3://bucket/weights.bin", sha256="A" * 64)
    assert ref.sha256 == "a" * 64


def test_runtime_spec_accepts_remote_and_local_kinds() -> None:
    """Remote runtimes use endpoint, local runtimes use entrypoint."""
    grpc_runtime = RuntimeSpec(kind="grpc", endpoint="localhost:50051")
    http_runtime = RuntimeSpec(kind="http", endpoint="http://localhost:8000")
    local_runtime = RuntimeSpec(kind="subprocess", entrypoint="python -m my_agent")
    assert grpc_runtime.endpoint == "localhost:50051"
    assert http_runtime.endpoint == "http://localhost:8000"
    assert local_runtime.entrypoint == "python -m my_agent"


def test_agent_spec_validates_schemas() -> None:
    """Agent specs accept valid schemas and reject malformed ones."""
    spec = AgentSpec.model_validate(_spec_dict())
    assert spec.capabilities == ["keyword_lookup"]

    broken = _spec_dict()
    broken["input_schema"] = {"type": "array"}
    with pytest.raises(ValidationError):
        AgentSpec.model_validate(broken)


def test_plan_roundtrips_with_fan_in_and_repeated_task_type() -> None:
    """Plan, Step, and StepResult serialize and deserialize without loss."""
    plan = Plan(
        steps=[
            Step(id="extract_a", task_type="extract", instruction="extract A"),
            Step(id="extract_b", task_type="extract", instruction="extract B"),
            Step(
                id="merge",
                task_type="summarize",
                instruction="merge results",
                depends_on=["extract_a", "extract_b"],
            ),
        ]
    )
    restored = Plan.model_validate_json(plan.model_dump_json())
    assert restored == plan
    assert restored.steps[2].depends_on == ["extract_a", "extract_b"]


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param([], id="empty-plan"),
        pytest.param(
            [
                {"id": "a", "task_type": "t", "instruction": "one"},
                {"id": "a", "task_type": "t", "instruction": "two"},
            ],
            id="duplicate-id",
        ),
        pytest.param(
            [{"id": "a", "task_type": "t", "instruction": "one", "depends_on": ["ghost"]}],
            id="unknown-dependency",
        ),
        pytest.param(
            [
                {"id": "a", "task_type": "t", "instruction": "one", "depends_on": ["b"]},
                {"id": "b", "task_type": "t", "instruction": "two", "depends_on": ["a"]},
            ],
            id="cycle",
        ),
        pytest.param(
            [{"id": "a", "task_type": "t", "instruction": "one", "depends_on": ["a"]}],
            id="self-dependency",
        ),
        pytest.param(
            [{"id": "a", "task_type": "t", "instruction": "one", "depends_on": ["b", "b"]}],
            id="duplicate-dependency",
        ),
        pytest.param(
            [{"id": "a", "task_type": "t", "instruction": "   "}],
            id="blank-instruction",
        ),
    ],
)
def test_plan_rejects_invalid_graph(steps: list[dict[str, Any]]) -> None:
    """Plan validation rejects duplicates, dangling dependencies, and cycles."""
    with pytest.raises(ValidationError):
        Plan.model_validate({"steps": steps})


def test_step_result_helpers_and_roundtrip() -> None:
    """StepResult helpers produce valid results and serialize losslessly."""
    output = StepResult.success({"text": "ok"})
    ref = ArtifactRef(name="large", uri="s3://mesh-artifacts/result.json", sha256="b" * 64, size_bytes=10)
    stored = StepResult.success_ref(ref)
    failed = StepResult.failure("agent crashed")

    assert output.status == "ok"
    assert stored.result_ref == ref
    assert failed.status == "error"
    for result in (output, stored, failed):
        assert StepResult.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"status": "ok"}, id="ok-without-output"),
        pytest.param({"status": "ok", "output": {}, "error": "bad"}, id="ok-with-error"),
        pytest.param(
            {
                "status": "ok",
                "output": {},
                "result_ref": {"name": "x", "uri": "s3://mesh-artifacts/x", "sha256": "c" * 64},
            },
            id="ok-with-both-output-and-ref",
        ),
        pytest.param({"status": "error"}, id="error-without-message"),
        pytest.param({"status": "error", "error": "   "}, id="error-blank-message"),
        pytest.param({"status": "error", "error": "bad", "output": {}}, id="error-with-output"),
        pytest.param(
            {
                "status": "error",
                "error": "bad",
                "result_ref": {"name": "x", "uri": "s3://mesh-artifacts/x", "sha256": "c" * 64},
            },
            id="error-with-ref",
        ),
        pytest.param({"status": "unknown", "output": {}}, id="invalid-status"),
    ],
)
def test_step_result_rejects_inconsistent_outcomes(payload: dict[str, Any]) -> None:
    """StepResult enforces explicit and unambiguous success or failure."""
    with pytest.raises(ValidationError):
        StepResult.model_validate(payload)


def test_payload_validation_against_agent_schemas() -> None:
    """Input and output payloads are validated against their JSON schemas."""
    spec = AgentSpec.model_validate(_spec_dict())

    validate_payload({"keywords": ["mesh", "dag"]}, spec.input_schema, name="input")
    with pytest.raises(PayloadValidationError, match=r"keywords"):
        validate_payload({"keywords": "mesh"}, spec.input_schema, name="input")

    validate_payload({"matches": ["mesh"]}, spec.output_schema, name="output")
    with pytest.raises(PayloadValidationError, match=r"matches"):
        validate_payload({"matches": [1]}, spec.output_schema, name="output")


def test_validate_json_schema_rejects_malformed_schema() -> None:
    """Malformed JSON Schema definitions raise SchemaDefinitionError."""
    with pytest.raises(SchemaDefinitionError):
        validate_json_schema({"type": 123}, name="input_schema")
    with pytest.raises(SchemaDefinitionError):
        validate_json_schema({"type": "array"}, name="input_schema")


def test_agent_protocol_runtime_check() -> None:
    """Classes with a spec and run method satisfy the Agent protocol."""

    class StubAgent:
        spec = AgentSpec.model_validate(_spec_dict())

        def run(self, payload: dict[str, Any]) -> dict[str, Any]:
            return {"matches": payload.get("keywords", [])}

    class IncompleteAgent:
        spec = AgentSpec.model_validate(_spec_dict())

    assert isinstance(StubAgent(), Agent)
    assert not isinstance(IncompleteAgent(), Agent)
