"""Deterministic seed stub agents for registry and transport validation."""

from __future__ import annotations

import re
from typing import Any

from mesh_contracts import (
    PROTOCOL_VERSION,
    AgentManifest,
    AgentSpec,
    RuntimeSpec,
    parse_manifest,
    validate_payload,
)

_KEYWORD_GLOSSARY: dict[str, str] = {
    "dag": "directed acyclic graph of dependent steps",
    "grpc": "synchronous remote procedure call transport",
    "mesh": "framework routing tasks across specialized agents",
    "registry": "capability and agent metadata catalog",
}

_KEYWORD_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "keywords": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["keywords"],
    "additionalProperties": False,
}

_KEYWORD_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "matches": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["matches"],
    "additionalProperties": False,
}

_TEXT_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
    "additionalProperties": False,
}


def _summary_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"summary": {"type": "string"}},
        "required": ["summary"],
        "additionalProperties": False,
    }


def _items_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "items": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["items"],
        "additionalProperties": False,
    }


def _translation_input_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "target_lang": {"type": "string"},
        },
        "required": ["text", "target_lang"],
        "additionalProperties": False,
    }


def _translation_output_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    }


class KeywordLookupAgent:
    """Non-transformer deterministic keyword lookup tool."""

    spec = AgentSpec(
        id="keyword_lookup",
        version="1.0.0",
        capabilities=["keyword_lookup"],
        description="Deterministic tool that looks up keywords in a built-in glossary.",
        input_schema=_KEYWORD_INPUT_SCHEMA,
        output_schema=_KEYWORD_OUTPUT_SCHEMA,
        runtime=RuntimeSpec(kind="inprocess", entrypoint="mesh_agents.stubs:keyword_lookup"),
    )

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Return glossary matches for requested keywords."""
        validate_payload(payload, self.spec.input_schema, name="input")
        matches = [keyword for keyword in payload["keywords"] if keyword.lower() in _KEYWORD_GLOSSARY]
        output = {"matches": matches}
        validate_payload(output, self.spec.output_schema, name="output")
        return output


class SummarizeAgent:
    """Deterministic extractive summary stub."""

    spec = AgentSpec(
        id="summarize",
        version="1.0.0",
        capabilities=["summarize"],
        description="Stub summarizer that returns the first sentence of the input text.",
        input_schema=_TEXT_INPUT_SCHEMA,
        output_schema=_summary_schema(),
        runtime=RuntimeSpec(kind="inprocess", entrypoint="mesh_agents.stubs:summarize"),
    )

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Return a short deterministic summary of the input text."""
        validate_payload(payload, self.spec.input_schema, name="input")
        text = payload["text"].strip()
        match = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0] if text else ""
        output = {"summary": match[:200]}
        validate_payload(output, self.spec.output_schema, name="output")
        return output


class ExtractAgent:
    """Deterministic line-based extraction stub."""

    spec = AgentSpec(
        id="extract",
        version="1.0.0",
        capabilities=["extract"],
        description="Stub extractor that returns non-empty trimmed input lines as items.",
        input_schema=_TEXT_INPUT_SCHEMA,
        output_schema=_items_schema(),
        runtime=RuntimeSpec(kind="inprocess", entrypoint="mesh_agents.stubs:extract"),
    )

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Split input text into non-empty lines."""
        validate_payload(payload, self.spec.input_schema, name="input")
        items = [line.strip() for line in payload["text"].splitlines() if line.strip()]
        output = {"items": items}
        validate_payload(output, self.spec.output_schema, name="output")
        return output


class TranslateAgent:
    """Deterministic translation stub with explicit target language marker."""

    spec = AgentSpec(
        id="translate",
        version="1.0.0",
        capabilities=["translate"],
        description="Stub translator that prefixes text with the requested language tag.",
        input_schema=_translation_input_schema(),
        output_schema=_translation_output_schema(),
        runtime=RuntimeSpec(kind="inprocess", entrypoint="mesh_agents.stubs:translate"),
    )

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Return deterministic translated placeholder text."""
        validate_payload(payload, self.spec.input_schema, name="input")
        output = {"text": f"[{payload['target_lang']}] {payload['text']}"}
        validate_payload(output, self.spec.output_schema, name="output")
        return output


keyword_lookup = KeywordLookupAgent()
summarize = SummarizeAgent()
extract = ExtractAgent()
translate = TranslateAgent()

SEED_AGENTS: tuple[KeywordLookupAgent | SummarizeAgent | ExtractAgent | TranslateAgent, ...] = (
    keyword_lookup,
    summarize,
    extract,
    translate,
)


def seed_manifests() -> list[AgentManifest]:
    """Return validated manifests for all seed stub agents."""
    return [
        parse_manifest({"protocol_version": PROTOCOL_VERSION, "spec": agent.spec.model_dump(mode="json")})
        for agent in SEED_AGENTS
    ]


def seed_agents() -> list[KeywordLookupAgent | SummarizeAgent | ExtractAgent | TranslateAgent]:
    """Return all seed stub agent instances."""
    return list(SEED_AGENTS)


__all__ = [
    "SEED_AGENTS",
    "ExtractAgent",
    "KeywordLookupAgent",
    "SummarizeAgent",
    "TranslateAgent",
    "extract",
    "keyword_lookup",
    "seed_agents",
    "seed_manifests",
    "summarize",
    "translate",
]
