"""Contract tests for artifact store backends."""

from __future__ import annotations

import importlib.util
import io
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

import pytest
from mesh_artifacts import (
    ArtifactError,
    ArtifactIntegrityError,
    ArtifactNotFoundError,
    ArtifactStore,
    ArtifactURIError,
    InvalidArtifactKeyError,
    LocalArtifactStore,
    S3ArtifactStore,
    sha256_hex,
)


class _MissingS3KeyError(Exception):
    def __init__(self) -> None:
        super().__init__("missing key")
        self.response = {"Error": {"Code": "NoSuchKey"}, "ResponseMetadata": {"HTTPStatusCode": 404}}


class FakeS3Client:
    """Minimal S3 client double backing a single in-memory bucket."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, **kwargs: Any) -> dict[str, Any]:
        """Store object bytes in memory."""
        self.objects[(kwargs["Bucket"], kwargs["Key"])] = bytes(kwargs["Body"])
        return {}

    def get_object(self, **kwargs: Any) -> dict[str, Any]:
        """Return an in-memory object body stream."""
        key = (kwargs["Bucket"], kwargs["Key"])
        if key not in self.objects:
            raise _MissingS3KeyError
        return {"Body": io.BytesIO(self.objects[key])}

    def head_object(self, **kwargs: Any) -> dict[str, Any]:
        """Report metadata for a stored object or raise not found."""
        key = (kwargs["Bucket"], kwargs["Key"])
        if key not in self.objects:
            raise _MissingS3KeyError
        return {"ContentLength": len(self.objects[key])}


@pytest.fixture(params=["local", "s3"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> ArtifactStore:
    """Provide each artifact store backend behind one common contract."""
    if request.param == "local":
        return LocalArtifactStore(tmp_path / "artifacts")
    return S3ArtifactStore("mesh-artifacts", prefix="agents", client=FakeS3Client())


def test_put_get_exists_roundtrip(store: ArtifactStore) -> None:
    """Every backend stores bytes, returns metadata, and reads them back."""
    payload = b"model weights payload"
    ref = store.put(payload, name="models/tiny.bin")

    assert ref.name == "models/tiny.bin"
    assert ref.sha256 == sha256_hex(payload)
    assert ref.size_bytes == len(payload)
    assert ref.uri.startswith(f"{store.scheme}://")
    assert store.exists(ref)
    assert store.exists(ref.uri)
    assert store.get(ref) == payload
    assert store.get(ref.uri) == payload


def test_get_uri_with_expected_checksum(store: ArtifactStore) -> None:
    """A URI lookup verifies an explicit checksum and size."""
    payload = b"small artifact"
    ref = store.put(payload, name="checksum.txt")

    assert store.get(ref.uri, sha256=ref.sha256, size_bytes=ref.size_bytes) == payload
    with pytest.raises(ArtifactIntegrityError, match="sha256"):
        store.get(ref.uri, sha256="0" * 64)


def test_corrupted_payload_is_rejected(store: ArtifactStore) -> None:
    """Reading modified bytes fails integrity verification against the reference."""
    payload = b"original content"
    ref = store.put(payload, name="corruptible.bin")

    if isinstance(store, LocalArtifactStore):
        (store.root / "corruptible.bin").write_bytes(b"tampered content")
    else:
        client = store._client_or_create()
        key = store._key_from_uri(ref.uri)
        client.objects[(store.bucket, key)] = b"tampered content"

    with pytest.raises(ArtifactIntegrityError):
        store.get(ref)


def test_missing_artifact_raises_and_exists_is_false(store: ArtifactStore) -> None:
    """Missing keys report a domain error and exists returns False."""
    ref = store.put(b"present", name="present.txt")
    missing_uri = ref.uri.replace("present.txt", "missing.txt")

    assert not store.exists(missing_uri)
    with pytest.raises(ArtifactNotFoundError):
        store.get(missing_uri, sha256=ref.sha256)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("", id="empty"),
        pytest.param("   ", id="blank"),
        pytest.param("/absolute/path", id="absolute"),
        pytest.param("../escape.bin", id="parent-traversal"),
        pytest.param("nested/../escape.bin", id="nested-traversal"),
        pytest.param("nested//file.bin", id="empty-segment"),
        pytest.param("dir/", id="trailing-slash"),
        pytest.param("windows\\path.bin", id="backslash"),
    ],
)
def test_invalid_artifact_names_are_rejected(store: ArtifactStore, name: str) -> None:
    """Unsafe or malformed keys are rejected by every backend."""
    with pytest.raises(InvalidArtifactKeyError):
        store.put(b"data", name=name)


def test_local_store_rejects_foreign_paths(tmp_path: Path) -> None:
    """Local store cannot read arbitrary files outside its root."""
    store = LocalArtifactStore(tmp_path / "root")
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"secret")

    with pytest.raises(ArtifactURIError):
        store.get(outside.as_uri())
    with pytest.raises(ArtifactURIError):
        store.get("s3://bucket/key")
    with pytest.raises(ArtifactURIError):
        store.exists(outside.as_uri())


def test_s3_store_rejects_foreign_uri() -> None:
    """S3 store rejects wrong schemes, buckets, and prefixes."""
    store = S3ArtifactStore("mesh-artifacts", prefix="agents", client=FakeS3Client())
    store.put(b"data", name="file.bin")

    with pytest.raises(ArtifactURIError):
        store.get("s3://other-bucket/agents/file.bin")
    with pytest.raises(ArtifactURIError):
        store.get("s3://mesh-artifacts/other/file.bin")
    with pytest.raises(ArtifactURIError):
        store.get("file:///tmp/file.bin")


def test_s3_store_requires_client_or_boto3() -> None:
    """Without an injected client, S3 store reports a clear dependency error."""
    store = S3ArtifactStore("mesh-artifacts")
    if importlib.util.find_spec("boto3") is None:
        with pytest.raises(ArtifactError, match="boto3"):
            store.put(b"data", name="file.bin")


def test_store_rejects_non_bytes_payload(store: ArtifactStore) -> None:
    """Stores accept bytes-like payloads only."""
    with pytest.raises(ArtifactError, match="bytes"):
        store.put("text", name="file.txt")  # type: ignore[arg-type]
