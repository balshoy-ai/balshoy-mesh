"""Domain errors raised by artifact storage implementations."""

from __future__ import annotations


class ArtifactError(Exception):
    """Base class for artifact storage failures."""


class ArtifactNotFoundError(ArtifactError):
    """Raised when an artifact does not exist in the store."""


class ArtifactIntegrityError(ArtifactError):
    """Raised when stored bytes do not match the expected checksum or size."""


class InvalidArtifactKeyError(ArtifactError):
    """Raised when an artifact name is not a safe relative storage key."""


class ArtifactURIError(ArtifactError):
    """Raised when an artifact URI is malformed or points outside the store."""
