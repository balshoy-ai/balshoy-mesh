"""Deterministic plan fixtures for planner tests and stub-first demos."""

from __future__ import annotations

from typing import Any

from mesh_core.plan_validation import DEFAULT_MAX_PLAN_STEPS

PLAN_FIXTURES: dict[str, dict[str, Any]] = {
    "simple": {
        "steps": [
            {
                "id": "summary",
                "task_type": "summarize",
                "instruction": "Hello world. More detail follows.",
                "depends_on": [],
            }
        ]
    },
    "chain": {
        "steps": [
            {
                "id": "extract",
                "task_type": "extract",
                "instruction": "alpha\nbeta",
                "depends_on": [],
            },
            {
                "id": "summary",
                "task_type": "summarize",
                "instruction": "alpha beta",
                "depends_on": ["extract"],
            },
        ]
    },
    "fan-in": {
        "steps": [
            {
                "id": "lookup_a",
                "task_type": "keyword_lookup",
                "instruction": "mesh grpc",
                "depends_on": [],
            },
            {
                "id": "lookup_b",
                "task_type": "keyword_lookup",
                "instruction": "dag missing",
                "depends_on": [],
            },
            {
                "id": "summary",
                "task_type": "summarize",
                "instruction": "Combined results.",
                "depends_on": ["lookup_a", "lookup_b"],
            },
        ]
    },
    "same-task-type": {
        "steps": [
            {
                "id": "first",
                "task_type": "summarize",
                "instruction": "First sentence. Second sentence.",
                "depends_on": [],
            },
            {
                "id": "second",
                "task_type": "summarize",
                "instruction": "Third sentence. Fourth sentence.",
                "depends_on": [],
            },
        ]
    },
}

BROKEN_PLANS: dict[str, dict[str, Any] | str] = {
    "cycle": {
        "steps": [
            {
                "id": "a",
                "task_type": "summarize",
                "instruction": "step a",
                "depends_on": ["b"],
            },
            {
                "id": "b",
                "task_type": "summarize",
                "instruction": "step b",
                "depends_on": ["a"],
            },
        ]
    },
    "dangling-dependency": {
        "steps": [
            {
                "id": "a",
                "task_type": "summarize",
                "instruction": "step a",
                "depends_on": ["missing"],
            }
        ]
    },
    "unknown-task-type": {
        "steps": [
            {
                "id": "a",
                "task_type": "unregistered_task",
                "instruction": "step a",
                "depends_on": [],
            }
        ]
    },
    "duplicate-ids": {
        "steps": [
            {
                "id": "dup",
                "task_type": "summarize",
                "instruction": "first step",
                "depends_on": [],
            },
            {
                "id": "dup",
                "task_type": "summarize",
                "instruction": "second step",
                "depends_on": [],
            },
        ]
    },
    "too-many-steps": {
        "steps": [
            {
                "id": f"step_{index}",
                "task_type": "summarize",
                "instruction": f"step {index}",
                "depends_on": [],
            }
            for index in range(DEFAULT_MAX_PLAN_STEPS + 1)
        ]
    },
    "self-dependency": {
        "steps": [
            {
                "id": "a",
                "task_type": "summarize",
                "instruction": "step a",
                "depends_on": ["a"],
            }
        ]
    },
    "empty": {"steps": []},
    "not-json": "{not json",
}

__all__ = ["BROKEN_PLANS", "PLAN_FIXTURES"]
