"""Generate Python gRPC stubs for the Balshoy Mesh contracts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent.parent
PROTO_DIR = PACKAGE_DIR / "src" / "mesh_contracts" / "proto"
PROTO_FILE = PROTO_DIR / "agent.proto"
GRPC_STUB_FILE = PROTO_DIR / "agent_pb2_grpc.py"


def generate() -> None:
    """Compile agent.proto into Python message and gRPC service stubs."""
    subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "grpc_tools.protoc",
            f"-I{PROTO_DIR}",
            f"--python_out={PROTO_DIR}",
            f"--grpc_python_out={PROTO_DIR}",
            str(PROTO_FILE),
        ],
        check=True,
    )
    content = GRPC_STUB_FILE.read_text(encoding="utf-8")
    content = content.replace(
        "import agent_pb2 as agent__pb2",
        "from . import agent_pb2 as agent__pb2",
    )
    GRPC_STUB_FILE.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    generate()
