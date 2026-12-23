"""JSON Schema validation helpers for agent contract schemas and payloads."""

from __future__ import annotations

from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from mesh_contracts.errors import PayloadValidationError, SchemaDefinitionError


def validate_json_schema(
    schema: dict[str, Any],
    *,
    name: str,
    require_object_root: bool = True,
) -> None:
    """Validate that ``schema`` is a valid JSON Schema for an agent payload.

    Agent inputs and outputs are objects, so an explicit non-object root type
    is rejected while schemas that omit ``type`` remain allowed.

    Raises:
        SchemaDefinitionError: If the schema is structurally invalid or does
            not describe an object payload.
    """
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        msg = f"{name} is not a valid JSON Schema: {exc.message}"
        raise SchemaDefinitionError(msg) from exc

    root_type = schema.get("type")
    if require_object_root and root_type is not None and root_type != "object":
        msg = f"{name} must describe a JSON object, got type {root_type!r}"
        raise SchemaDefinitionError(msg)


def validate_payload(payload: dict[str, Any], schema: dict[str, Any], *, name: str = "payload") -> None:
    """Validate ``payload`` against an agent input or output JSON Schema.

    Raises:
        PayloadValidationError: If the payload does not match the schema.
    """
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(payload), key=lambda error: [str(part) for part in error.path])
    if not errors:
        return

    first = errors[0]
    location = ".".join(str(part) for part in first.path) or "<root>"
    msg = f"{name} failed validation at {location}: {first.message}"
    raise PayloadValidationError(msg)
