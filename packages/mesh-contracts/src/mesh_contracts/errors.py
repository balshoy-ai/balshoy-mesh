"""Domain errors raised by contract validation."""

from __future__ import annotations


class ContractError(Exception):
    """Base class for contract violations."""


class SchemaDefinitionError(ContractError):
    """Raised when a JSON schema in an agent contract is malformed."""


class PayloadValidationError(ContractError):
    """Raised when a payload does not satisfy an agent JSON schema."""


class ManifestValidationError(ContractError):
    """Raised when an agent manifest cannot be parsed or validated."""
