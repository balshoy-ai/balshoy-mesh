"""Artifact store interface with local directory and S3-compatible backends."""

from __future__ import annotations

import hashlib
import os
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import unquote, urlparse

from mesh_contracts import ArtifactRef

from mesh_artifacts.errors import (
    ArtifactError,
    ArtifactIntegrityError,
    ArtifactNotFoundError,
    ArtifactURIError,
    InvalidArtifactKeyError,
)

_HTTP_NOT_FOUND = 404


def sha256_hex(data: bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def validate_key(name: str) -> str:
    """Validate an artifact name as a safe relative key and return it normalized.

    Raises:
        InvalidArtifactKeyError: If the name is blank, absolute, or contains
            traversal segments.
    """
    if not isinstance(name, str) or not name.strip():
        msg = "artifact name must not be blank"
        raise InvalidArtifactKeyError(msg)
    if "\\" in name:
        msg = f"artifact name must use '/' separators: {name!r}"
        raise InvalidArtifactKeyError(msg)
    if name.startswith("/") or name.endswith("/"):
        msg = f"artifact name must be a relative key: {name!r}"
        raise InvalidArtifactKeyError(msg)
    parts = name.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        msg = f"artifact name contains an invalid path segment: {name!r}"
        raise InvalidArtifactKeyError(msg)
    return name


def _normalize_expected(
    ref: ArtifactRef | str,
    *,
    sha256: str | None,
    size_bytes: int | None,
) -> tuple[str, str | None, int | None]:
    if isinstance(ref, ArtifactRef):
        expected_sha = ref.sha256 if sha256 is None else sha256.lower()
        expected_size = ref.size_bytes if size_bytes is None else size_bytes
        if expected_sha != ref.sha256:
            msg = f"expected sha256 {expected_sha!r} conflicts with artifact ref {ref.sha256!r}"
            raise ArtifactIntegrityError(msg)
        return ref.uri, expected_sha, expected_size
    return ref, (None if sha256 is None else sha256.lower()), size_bytes


def _verify_payload(
    data: bytes,
    *,
    uri: str,
    expected_sha256: str | None,
    expected_size: int | None,
) -> None:
    if expected_size is not None and len(data) != expected_size:
        msg = f"artifact {uri!r} size mismatch: expected {expected_size}, got {len(data)}"
        raise ArtifactIntegrityError(msg)
    if expected_sha256 is not None:
        actual = sha256_hex(data)
        if actual != expected_sha256.lower():
            msg = f"artifact {uri!r} sha256 mismatch: expected {expected_sha256}, got {actual}"
            raise ArtifactIntegrityError(msg)


class ArtifactStore(ABC):
    """Common contract for artifact storage backends."""

    scheme: ClassVar[str]

    @abstractmethod
    def put(self, data: bytes, *, name: str) -> ArtifactRef:
        """Store ``data`` under ``name`` and return its reference with checksums."""

    @abstractmethod
    def get(
        self,
        ref: ArtifactRef | str,
        *,
        sha256: str | None = None,
        size_bytes: int | None = None,
    ) -> bytes:
        """Return artifact bytes and verify checksum and size when provided."""

    @abstractmethod
    def exists(self, ref: ArtifactRef | str) -> bool:
        """Return whether the referenced artifact exists in the store."""


class LocalArtifactStore(ArtifactStore):
    """Artifact store backed by a local directory with ``file://`` URIs."""

    scheme: ClassVar[str] = "file"

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root).expanduser().resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        """Return the absolute root directory of the store."""
        return self._root

    def uri_for(self, name: str) -> str:
        """Build the canonical ``file://`` URI for an artifact name."""
        key = validate_key(name)
        return (self._root / key).as_uri()

    def put(self, data: bytes, *, name: str) -> ArtifactRef:
        """Write bytes atomically under the store root and return their reference."""
        if not isinstance(data, bytes | bytearray | memoryview):
            msg = "artifact data must be bytes"
            raise ArtifactError(msg)
        payload = bytes(data)
        key = validate_key(name)
        target = self._root / key
        target.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_write(target, payload)
        return ArtifactRef(
            name=key,
            uri=target.as_uri(),
            sha256=sha256_hex(payload),
            size_bytes=len(payload),
        )

    def get(
        self,
        ref: ArtifactRef | str,
        *,
        sha256: str | None = None,
        size_bytes: int | None = None,
    ) -> bytes:
        """Read artifact bytes from disk and verify expected checksum and size."""
        uri, expected_sha, expected_size = _normalize_expected(ref, sha256=sha256, size_bytes=size_bytes)
        path = self._path_from_uri(uri)
        try:
            data = path.read_bytes()
        except FileNotFoundError as exc:
            msg = f"artifact not found: {uri}"
            raise ArtifactNotFoundError(msg) from exc
        except OSError as exc:
            msg = f"failed to read artifact {uri!r}: {exc}"
            raise ArtifactError(msg) from exc
        _verify_payload(data, uri=uri, expected_sha256=expected_sha, expected_size=expected_size)
        return data

    def exists(self, ref: ArtifactRef | str) -> bool:
        """Return whether the artifact file exists under the store root."""
        uri = ref.uri if isinstance(ref, ArtifactRef) else ref
        path = self._path_from_uri(uri)
        return path.is_file()

    def _atomic_write(self, target: Path, payload: bytes) -> None:
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                tmp_path = Path(handle.name)
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            tmp_path.replace(target)
        except OSError as exc:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            msg = f"failed to write artifact {target}: {exc}"
            raise ArtifactError(msg) from exc

    def _path_from_uri(self, uri: str) -> Path:
        parsed = urlparse(uri)
        if parsed.scheme == "file":
            if parsed.netloc not in {"", "localhost"}:
                msg = f"unsupported file URI host in {uri!r}"
                raise ArtifactURIError(msg)
            raw_path = Path(unquote(parsed.path))
        elif parsed.scheme:
            msg = f"local artifact store cannot handle URI scheme {parsed.scheme!r}"
            raise ArtifactURIError(msg)
        else:
            raw_path = Path(uri)
        resolved = raw_path.expanduser().resolve()
        try:
            resolved.relative_to(self._root)
        except ValueError as exc:
            msg = f"artifact URI points outside store root: {uri!r}"
            raise ArtifactURIError(msg) from exc
        return resolved


class S3ArtifactStore(ArtifactStore):
    """Artifact store backed by an S3-compatible bucket such as MinIO."""

    scheme: ClassVar[str] = "s3"

    def __init__(
        self,
        bucket: str,
        *,
        prefix: str = "",
        client: Any | None = None,
        endpoint_url: str | None = None,
        region_name: str | None = None,
    ) -> None:
        if not bucket.strip():
            msg = "bucket name must not be blank"
            raise ValueError(msg)
        if prefix:
            prefix = prefix.strip("/") + "/"
        self._bucket = bucket
        self._prefix = prefix
        self._client = client
        self._endpoint_url = endpoint_url
        self._region_name = region_name

    @property
    def bucket(self) -> str:
        """Return the configured bucket name."""
        return self._bucket

    def uri_for(self, name: str) -> str:
        """Build the canonical ``s3://`` URI for an artifact name."""
        key = validate_key(name)
        return f"s3://{self._bucket}/{self._prefix}{key}"

    def put(self, data: bytes, *, name: str) -> ArtifactRef:
        """Upload bytes to the bucket and return their reference with checksums."""
        if not isinstance(data, bytes | bytearray | memoryview):
            msg = "artifact data must be bytes"
            raise ArtifactError(msg)
        payload = bytes(data)
        key = validate_key(name)
        object_key = f"{self._prefix}{key}"
        try:
            self._client_or_create().put_object(
                Bucket=self._bucket,
                Key=object_key,
                Body=payload,
                ContentLength=len(payload),
            )
        except Exception as exc:
            msg = f"failed to upload artifact {object_key!r}: {exc}"
            raise ArtifactError(msg) from exc
        return ArtifactRef(
            name=key,
            uri=self.uri_for(key),
            sha256=sha256_hex(payload),
            size_bytes=len(payload),
        )

    def get(
        self,
        ref: ArtifactRef | str,
        *,
        sha256: str | None = None,
        size_bytes: int | None = None,
    ) -> bytes:
        """Download artifact bytes and verify expected checksum and size."""
        uri, expected_sha, expected_size = _normalize_expected(ref, sha256=sha256, size_bytes=size_bytes)
        key = self._key_from_uri(uri)
        try:
            response = self._client_or_create().get_object(Bucket=self._bucket, Key=key)
        except Exception as exc:
            if _is_not_found(exc):
                msg = f"artifact not found: {uri}"
                raise ArtifactNotFoundError(msg) from exc
            msg = f"failed to download artifact {uri!r}: {exc}"
            raise ArtifactError(msg) from exc
        data = _read_response_body(response, uri=uri)
        _verify_payload(data, uri=uri, expected_sha256=expected_sha, expected_size=expected_size)
        return data

    def exists(self, ref: ArtifactRef | str) -> bool:
        """Return whether the object exists in the bucket."""
        uri = ref.uri if isinstance(ref, ArtifactRef) else ref
        key = self._key_from_uri(uri)
        try:
            self._client_or_create().head_object(Bucket=self._bucket, Key=key)
        except Exception as exc:
            if _is_not_found(exc):
                return False
            msg = f"failed to check artifact {uri!r}: {exc}"
            raise ArtifactError(msg) from exc
        return True

    def _client_or_create(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import boto3  # noqa: PLC0415
        except ImportError as exc:
            msg = "boto3 is required for S3ArtifactStore; install mesh-artifacts[s3]"
            raise ArtifactError(msg) from exc
        kwargs: dict[str, Any] = {}
        if self._endpoint_url is not None:
            kwargs["endpoint_url"] = self._endpoint_url
        if self._region_name is not None:
            kwargs["region_name"] = self._region_name
        self._client = boto3.client("s3", **kwargs)
        return self._client

    def _key_from_uri(self, uri: str) -> str:
        parsed = urlparse(uri)
        if parsed.scheme != self.scheme:
            msg = f"S3 artifact store requires s3:// URIs, got {uri!r}"
            raise ArtifactURIError(msg)
        if parsed.netloc != self._bucket:
            msg = f"artifact URI bucket {parsed.netloc!r} does not match store bucket {self._bucket!r}"
            raise ArtifactURIError(msg)
        key = unquote(parsed.path).lstrip("/")
        if not key:
            msg = f"artifact URI has no object key: {uri!r}"
            raise ArtifactURIError(msg)
        if self._prefix and not key.startswith(self._prefix):
            msg = f"artifact URI is outside store prefix {self._prefix!r}: {uri!r}"
            raise ArtifactURIError(msg)
        validate_key(key)
        return key


def _is_not_found(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error = response.get("Error")
        if isinstance(error, dict) and error.get("Code") in {"NoSuchKey", "NotFound", "404"}:
            return True
        meta = response.get("ResponseMetadata")
        if isinstance(meta, dict) and meta.get("HTTPStatusCode") == _HTTP_NOT_FOUND:
            return True
    return getattr(exc, "status_code", None) == _HTTP_NOT_FOUND


def _read_response_body(response: Any, *, uri: str) -> bytes:
    if not isinstance(response, dict) or "Body" not in response:
        msg = f"artifact backend returned malformed response for {uri!r}"
        raise ArtifactError(msg)
    body = response["Body"]
    data = body.read() if hasattr(body, "read") else body
    if not isinstance(data, bytes | bytearray | memoryview):
        msg = f"artifact backend returned non-bytes body for {uri!r}"
        raise ArtifactError(msg)
    return bytes(data)


__all__ = [
    "ArtifactStore",
    "LocalArtifactStore",
    "S3ArtifactStore",
    "sha256_hex",
    "validate_key",
]
