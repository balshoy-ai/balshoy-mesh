"""Tests for the AgentService proto definition and generated stubs."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from mesh_contracts import PROTO_PACKAGE, PROTOCOL_VERSION

PROTO_DIR = Path(__file__).resolve().parent.parent / "src" / "mesh_contracts" / "proto"
PROTO_FILE = PROTO_DIR / "agent.proto"
PB2_FILE = PROTO_DIR / "agent_pb2.py"
PB2_GRPC_FILE = PROTO_DIR / "agent_pb2_grpc.py"


def test_proto_declares_agent_service_and_version() -> None:
    """The proto defines the required RPCs, messages, and protocol version."""
    source = PROTO_FILE.read_text(encoding="utf-8")

    assert f"package {PROTO_PACKAGE};" in source
    assert f"Protocol version: {PROTOCOL_VERSION}" in source
    assert "service AgentService {" in source
    for rpc in ("rpc GetSpec(", "rpc Health(", "rpc Run("):
        assert rpc in source
    for message in (
        "message ArtifactRef",
        "message RuntimeSpec",
        "message AgentSpec",
        "message StepResult",
        "message RunRequest",
        "message RunResponse",
        "message HealthStatus",
        "message ErrorDetail",
    ):
        assert message in source
    for field in ("result_ref", "dependencies", "timeout_ms", "protocol_version"):
        assert field in source


@pytest.mark.parametrize("path", [PB2_FILE, PB2_GRPC_FILE])
def test_generated_stubs_exist_and_are_valid_python(path: Path) -> None:
    """Generated gRPC stubs are committed and parse as Python source."""
    assert path.exists()
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_proto_compiles_with_grpc_tools(tmp_path: Path) -> None:
    """The proto compiles into message and service stubs when grpc_tools is installed."""
    pytest.importorskip("grpc_tools")
    from grpc_tools import protoc  # noqa: PLC0415

    out_dir = tmp_path / "gen"
    out_dir.mkdir()
    rc = protoc.main(
        [
            "grpc_tools.protoc",
            f"-I{PROTO_DIR}",
            f"--python_out={out_dir}",
            f"--grpc_python_out={out_dir}",
            str(PROTO_FILE),
        ]
    )
    assert rc == 0
    assert (out_dir / "agent_pb2.py").exists()
    assert (out_dir / "agent_pb2_grpc.py").exists()


def test_generated_stubs_expose_service_descriptor() -> None:
    """Generated stubs expose the AgentService descriptor when runtimes are installed."""
    pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")

    from mesh_contracts.proto import agent_pb2, agent_pb2_grpc  # noqa: PLC0415

    service = agent_pb2.DESCRIPTOR.services_by_name["AgentService"]
    assert service.full_name == f"{PROTO_PACKAGE}.AgentService"
    assert set(service.methods_by_name) == {"GetSpec", "Health", "Run"}

    request_fields = agent_pb2.RunRequest.DESCRIPTOR.fields_by_name
    assert {"workflow_id", "step_id", "task_type", "instruction", "dependencies"} <= set(request_fields)
    assert hasattr(agent_pb2_grpc, "AgentServiceStub")
    assert hasattr(agent_pb2_grpc, "AgentServiceServicer")
    assert hasattr(agent_pb2_grpc, "add_AgentServiceServicer_to_server")
