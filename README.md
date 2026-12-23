# Balshoy Mesh

**Balshoy Mesh** is an experimental framework for building multi-agent AI
systems from small, specialized models. Instead of sending every request to one
large model, it decomposes a request into a DAG of typed subtasks and routes
each subtask to the agent or tool that handles it best.

The goal is not raw throughput or scale. It is **decomposition over hardware**:
making useful multi-agent systems from small models and deterministic tools
that run on modest hardware such as CPU machines, small shared GPUs, and edge
devices.

> **Status:** Experimental proof of concept. Contracts, architecture, and
> implementation are subject to change and are not ready for production.

## How It Works

1. A client sends a request through an OpenAI-compatible API.
2. A small planner model decomposes the request into a DAG of typed steps.
3. The plan is validated against a capability registry.
4. A router maps each task type to a registered agent.
5. An executor runs ready steps in topological order and passes all dependency
   results to each step.
6. A finalizer combines the step results into one answer.
7. The gateway returns an OpenAI-compatible response.

An agent can be a small language model, an external service, a Python function,
or another runtime. The core talks to agents through a model-agnostic contract
over gRPC, with an in-process adapter for local runs and tests.

The current development strategy is **stub-first**: contracts, registry
metadata, routing, gRPC transport, DAG execution, finalization, and the
gateway are validated with deterministic fakes before real models, NATS, or
vector memory are introduced.

## Documentation

- [CONCEPT.md](./CONCEPT.md) — full concept: goals, contracts, components,
  request flow, validation strategy, and target evolution.

## Project Status

This repository is at an early PoC stage. `src/` contains an exploratory
prototype created before the current concept was fixed. Treat its modules and
APIs as unstable; the contracts and component boundaries are defined in
[CONCEPT.md](./CONCEPT.md), and the code will be reorganized into the planned uv
workspace packages as the PoC progresses.

Planned packages:

- `mesh-contracts` — contracts and gRPC protocol definitions.
- `mesh-registry` — capability registry metadata and catalog.
- `mesh-artifacts` — local and S3-compatible artifact storage.
- `mesh-core` — planner, router, executor, finalizer, and orchestrator.
- `mesh-agents` — stub agents and gRPC agent servers.
- `mesh-gateway` — FastAPI OpenAI-compatible gateway.

## Development

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), and optionally
Docker for the local Ollama and Open WebUI environment.

```bash
uv sync
uv run pytest
uv run ruff check .
```

The existing exploratory prototype can be run with Docker Compose, which starts
the mesh container together with Ollama and Open WebUI:

```bash
docker compose up --build
```

## Layout

```text
src/        Exploratory prototype (unstable)
tests/      Tests for the current prototype
CONCEPT.md  Framework concept and design decisions
```

## License

MIT
